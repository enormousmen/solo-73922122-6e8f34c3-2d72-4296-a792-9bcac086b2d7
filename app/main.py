"""单步梯度归并服务.

面向分布式训练中"某 rank 进程掉线, 只重传该 rank 梯度"的场景:

- 登记各 rank 的进程代号和各桶长度, 全 step 共用同一量化尺度;
- 按桶上传有符号 8 位梯度向量; 同一进程重传同桶同值只计一次, 异值拒绝;
- 每个桶收齐当前全部 rank 的贡献后独立归并(逐元素整数和);
- 归并期间仍可接班和上传其他桶(归不在持锁状态下在后台线程完成);
- 接班后保留其他 rank 的贡献, 作废旧进程的贡献及由此算出的桶结果,
  并拒收旧进程迟到的上传;
- 所有桶都按当前进程的贡献算好后, 才向优化器一并发布各桶逐元素整数和;
- 发布后拒绝接班, 重读结果仍返回原值.
"""
from __future__ import annotations

import asyncio
import os
import threading
from enum import Enum
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

INT8_MIN = -128
INT8_MAX = 127


def _conflict(detail: str) -> HTTPException:
    return HTTPException(status_code=409, detail=detail)


def _not_found(detail: str) -> HTTPException:
    return HTTPException(status_code=404, detail=detail)


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


class BucketStatus(str, Enum):
    PENDING = "pending"    # 等待贡献
    MERGING = "merging"    # 收齐, 归并进行中
    DONE = "done"          # 归并完成, 结果可用


class BucketState:
    """单个桶的归并状态."""

    __slots__ = ("index", "length", "contributions", "status", "result", "generation")

    def __init__(self, index: int, length: int) -> None:
        self.index = index
        self.length = length
        self.contributions: dict[int, np.ndarray] = {}  # rank -> int8 向量
        self.status = BucketStatus.PENDING
        self.result: np.ndarray | None = None           # 逐元素整数和 (int64)
        self.generation = 0  # 贡献集合每变化一次 +1, 用于作废在途归并结果


def _sum_snapshot(snapshot: list[np.ndarray]) -> np.ndarray:
    """对收齐的 int8 贡献求逐元素整数和 (int64, 不溢出)."""
    return np.sum(np.stack(snapshot), axis=0, dtype=np.int64)


class Store:
    """一个训练 step 的全部内存状态."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.scale: float | None = None
            self.bucket_lengths: list[int] | None = None
            self.ranks: dict[int, str] = {}  # rank -> 当前进程代号
            self.buckets: list[BucketState] = []
            self.published = False
            self.published_result: dict[str, Any] | None = None
        return {"reset": True}

    # ---------------- 登记 ----------------

    def register(
        self, rank: int, process_id: str, bucket_lengths: list[int], scale: float
    ) -> dict[str, Any]:
        with self.lock:
            if self.published:
                raise _conflict("step already published; POST /reset to start a new step")
            existing = self.ranks.get(rank)
            if existing is not None:
                # 同一登记的幂等重试放行; 换进程必须走 /takeover
                if (
                    existing == process_id
                    and self.bucket_lengths == list(bucket_lengths)
                    and self.scale == scale
                ):
                    return self._register_reply(rank, process_id, changed=False)
                raise _conflict(
                    f"rank {rank} already registered with process '{existing}'; "
                    "use /takeover to replace its process"
                )
            if self.bucket_lengths is not None and self.bucket_lengths != list(bucket_lengths):
                raise _conflict(
                    f"bucket_lengths {bucket_lengths} do not match registered layout "
                    f"{self.bucket_lengths}"
                )
            if self.scale is not None and self.scale != scale:
                raise _conflict(
                    f"scale {scale} does not match registered scale {self.scale}"
                )
            if any(b.contributions for b in self.buckets):
                raise _conflict(
                    "step membership is frozen once uploads begin; use /takeover"
                )
            if self.bucket_lengths is None:
                self.bucket_lengths = list(bucket_lengths)
                self.scale = scale
                self.buckets = [
                    BucketState(i, n) for i, n in enumerate(self.bucket_lengths)
                ]
            self.ranks[rank] = process_id
            return self._register_reply(rank, process_id, changed=True)

    def _register_reply(self, rank: int, process_id: str, changed: bool) -> dict[str, Any]:
        return {
            "registered": True,
            "changed": changed,
            "rank": rank,
            "process_id": process_id,
            "bucket_lengths": self.bucket_lengths,
            "scale": self.scale,
            "known_ranks": sorted(self.ranks),
        }

    # ---------------- 上传 ----------------

    def upload(
        self, bucket_idx: int, rank: int, process_id: str, values: list[int]
    ) -> tuple[dict[str, Any], tuple[int, int, list[np.ndarray]] | None]:
        """校验并记录一份贡献; 若该桶因此收齐, 返回待执行的归并任务."""
        with self.lock:
            if self.published:
                raise _conflict("step already published; uploads are closed")
            if rank not in self.ranks:
                raise _not_found(f"rank {rank} is not registered")
            current = self.ranks[rank]
            if current != process_id:
                # 旧进程迟到的上传: 拒收
                raise _conflict(
                    f"stale process_id '{process_id}' for rank {rank}; "
                    f"current process is '{current}'"
                )
            if bucket_idx < 0 or bucket_idx >= len(self.buckets):
                raise _not_found(f"bucket {bucket_idx} does not exist")
            bucket = self.buckets[bucket_idx]
            if len(values) != bucket.length:
                raise _bad_request(
                    f"bucket {bucket_idx} expects {bucket.length} values, "
                    f"got {len(values)}"
                )
            if any(v < INT8_MIN or v > INT8_MAX for v in values):
                raise _bad_request(
                    "values must be signed 8-bit integers in [-128, 127]"
                )
            arr = np.asarray(values, dtype=np.int8)
            prev = bucket.contributions.get(rank)
            if prev is not None:
                if np.array_equal(prev, arr):
                    # 同一进程重传同桶同值: 只计一次
                    return (
                        {
                            "accepted": True,
                            "deduplicated": True,
                            "merged": False,
                            "bucket": bucket_idx,
                            "rank": rank,
                            "bucket_status": bucket.status.value,
                            "received_ranks": sorted(bucket.contributions),
                        },
                        None,
                    )
                # 同桶异值: 拒绝
                raise _conflict(
                    f"rank {rank} already uploaded different values for "
                    f"bucket {bucket_idx}"
                )
            bucket.contributions[rank] = arr
            bucket.generation += 1
            job = None
            if (
                bucket.status is BucketStatus.PENDING
                and len(bucket.contributions) == len(self.ranks)
            ):
                # 收齐当前全部 rank: 触发本桶归并 (快照在锁外求和)
                bucket.status = BucketStatus.MERGING
                job = (
                    bucket_idx,
                    bucket.generation,
                    list(bucket.contributions.values()),
                )
            return (
                {
                    "accepted": True,
                    "deduplicated": False,
                    "merged": job is not None,  # 提交归并后由端点修正为实际生效结果
                    "bucket": bucket_idx,
                    "rank": rank,
                    "bucket_status": bucket.status.value,
                    "received_ranks": sorted(bucket.contributions),
                },
                job,
            )

    async def finish_merge(
        self, bucket_idx: int, generation: int, snapshot: list[np.ndarray]
    ) -> bool:
        """在锁外求和, 再持锁提交; 期间若发生接班则作作废处理.

        MERGE_DELAY_SECONDS 仅用于演示/测试, 人为拉大"归并期间"的窗口.
        """
        total = await asyncio.to_thread(_sum_snapshot, snapshot)
        delay = float(os.getenv("MERGE_DELAY_SECONDS", "0") or 0)
        if delay > 0:
            await asyncio.sleep(delay)
        with self.lock:
            bucket = self.buckets[bucket_idx]
            if (
                bucket.status is BucketStatus.MERGING
                and bucket.generation == generation
            ):
                bucket.result = total
                bucket.status = BucketStatus.DONE
                return True
            return False  # 归并期间发生接班, 结果作废

    def bucket_status_value(self, bucket_idx: int) -> str:
        with self.lock:
            return self.buckets[bucket_idx].status.value

    # ---------------- 接班 ----------------

    def takeover(self, rank: int, new_process_id: str) -> dict[str, Any]:
        with self.lock:
            if self.published:
                raise _conflict("step already published; takeover is rejected")
            if rank not in self.ranks:
                raise _not_found(f"rank {rank} is not registered")
            old_process_id = self.ranks[rank]
            if old_process_id == new_process_id:
                return {
                    "changed": False,
                    "rank": rank,
                    "process_id": new_process_id,
                    "detail": "process_id unchanged; nothing to do",
                }
            dropped: list[int] = []
            invalidated: list[int] = []
            for bucket in self.buckets:
                if rank in bucket.contributions:
                    # 作废旧进程的贡献
                    del bucket.contributions[rank]
                    bucket.generation += 1
                    dropped.append(bucket.index)
                    if bucket.status in (BucketStatus.MERGING, BucketStatus.DONE):
                        # 作废由此算出的(或在算的)桶结果
                        bucket.status = BucketStatus.PENDING
                        bucket.result = None
                        invalidated.append(bucket.index)
            # 其他 rank 的贡献原样保留; 换当前进程代号, 旧进程上传随之被拒
            self.ranks[rank] = new_process_id
            return {
                "changed": True,
                "rank": rank,
                "old_process_id": old_process_id,
                "new_process_id": new_process_id,
                "dropped_contributions": dropped,
                "invalidated_buckets": invalidated,
                "buckets": self._bucket_views_locked(),
            }

    # ---------------- 状态 / 发布 ----------------

    def status(self) -> dict[str, Any]:
        with self.lock:
            done = [b.index for b in self.buckets if b.status is BucketStatus.DONE]
            return {
                "published": self.published,
                "scale": self.scale,
                "ranks": {str(r): p for r, p in sorted(self.ranks.items())},
                "num_buckets": len(self.buckets),
                "done_buckets": done,
                "all_buckets_done": len(done) == len(self.buckets) and len(done) > 0,
                "buckets": self._bucket_views_locked(),
            }

    def _bucket_views_locked(self) -> list[dict[str, Any]]:
        expected = set(self.ranks)
        views = []
        for b in self.buckets:
            received = sorted(b.contributions)
            views.append(
                {
                    "index": b.index,
                    "length": b.length,
                    "status": b.status.value,
                    "received_ranks": received,
                    "expected_ranks": sorted(expected),
                    "missing_ranks": sorted(expected - set(received)),
                }
            )
        return views

    def publish(self) -> dict[str, Any]:
        with self.lock:
            if self.published:
                # 幂等: 重复发布返回原结果
                return self.published_result  # type: ignore[return-value]
            if not self.ranks:
                raise _conflict("no ranks registered")
            incomplete = [
                b.index for b in self.buckets if b.status is not BucketStatus.DONE
            ]
            if incomplete:
                raise _conflict(f"buckets not merged yet: {incomplete}")
            result = {
                "published": True,
                "scale": self.scale,
                "processes": {str(r): p for r, p in sorted(self.ranks.items())},
                "bucket_sums": [b.result.tolist() for b in self.buckets],
            }
            self.published = True
            self.published_result = result
            return result

    def result(self) -> dict[str, Any]:
        with self.lock:
            if not self.published:
                raise _conflict("not published yet")
            return self.published_result  # type: ignore[return-value]


# ---------------- HTTP 层 ----------------


class RegisterRequest(BaseModel):
    rank: int = Field(ge=0)
    process_id: str = Field(min_length=1)
    bucket_lengths: list[int] = Field(min_length=1)
    scale: float = Field(gt=0)


class UploadRequest(BaseModel):
    rank: int = Field(ge=0)
    process_id: str = Field(min_length=1)
    values: list[int]


class TakeoverRequest(BaseModel):
    rank: int = Field(ge=0)
    new_process_id: str = Field(min_length=1)


app = FastAPI(title="Gradient Bucket Merger", version="1.0.0")
store = Store()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/reset")
def reset() -> dict[str, Any]:
    """清空全部状态, 开始新的一步 (运维/演示用)."""
    return store.reset()


@app.post("/register", status_code=201)
def register(req: RegisterRequest) -> dict[str, Any]:
    """登记某 rank 的进程代号、各桶长度与量化尺度."""
    for n in req.bucket_lengths:
        if n <= 0:
            raise _bad_request("bucket_lengths must be positive integers")
    return store.register(req.rank, req.process_id, req.bucket_lengths, req.scale)


@app.post("/buckets/{bucket_idx}/upload")
async def upload(bucket_idx: int, req: UploadRequest) -> dict[str, Any]:
    """按桶上传有符号 8 位梯度向量; 收齐后触发本桶归并."""
    resp, job = store.upload(bucket_idx, req.rank, req.process_id, req.values)
    if job is not None:
        merged = await store.finish_merge(*job)
        resp["merged"] = merged
        resp["bucket_status"] = store.bucket_status_value(bucket_idx)
    return resp


@app.post("/takeover")
def takeover(req: TakeoverRequest) -> dict[str, Any]:
    """接班: 换当前进程代号, 作废旧进程贡献及其桶结果, 保留其他 rank."""
    return store.takeover(req.rank, req.new_process_id)


@app.get("/status")
def status() -> dict[str, Any]:
    """列出各桶状态与已算好的桶."""
    return store.status()


@app.post("/publish")
def publish() -> dict[str, Any]:
    """全部桶算好后, 向优化器一并发布各桶逐元素整数和."""
    return store.publish()


@app.get("/result")
def result() -> dict[str, Any]:
    """优化器读取已发布结果; 重读返回原结果."""
    return store.result()
