"""关键操作的自测: 登记、上传、幂等、归并、接班、发布."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app

LENGTHS = [4, 3]
SCALE = 0.02


@pytest.fixture()
def client():
    with TestClient(app) as c:
        c.post("/reset")
        yield c


def register(c, rank, pid, lengths=LENGTHS, scale=SCALE):
    return c.post(
        "/register",
        json={
            "rank": rank,
            "process_id": pid,
            "bucket_lengths": list(lengths),
            "scale": scale,
        },
    )


def upload(c, bucket, rank, pid, values):
    return c.post(
        f"/buckets/{bucket}/upload",
        json={"rank": rank, "process_id": pid, "values": values},
    )


def setup_two_ranks(c):
    assert register(c, 0, "proc-a").status_code == 201
    assert register(c, 1, "proc-b").status_code == 201


def fill_all(c, pid0="proc-a"):
    assert upload(c, 0, 0, pid0, [1, -2, 3, -4]).status_code == 200
    assert upload(c, 1, 0, pid0, [5, -6, 7]).status_code == 200
    assert upload(c, 0, 1, "proc-b", [10, 20, 30, 40]).status_code == 200
    assert upload(c, 1, 1, "proc-b", [7, 8, 9]).status_code == 200


# ---------------- 正常流程 ----------------

def test_happy_path_merge_and_publish(client):
    setup_two_ranks(client)

    r = upload(client, 0, 0, "proc-a", [1, -2, 3, -4])
    assert r.status_code == 200
    assert r.json()["bucket_status"] == "pending"

    r = upload(client, 0, 1, "proc-b", [10, 20, 30, 40])
    assert r.status_code == 200
    assert r.json()["merged"] is True
    assert r.json()["bucket_status"] == "done"

    upload(client, 1, 0, "proc-a", [5, -6, 7])
    r = upload(client, 1, 1, "proc-b", [7, 8, 9])
    assert r.json()["bucket_status"] == "done"

    st = client.get("/status").json()
    assert st["done_buckets"] == [0, 1]
    assert st["all_buckets_done"] is True

    pub = client.post("/publish")
    assert pub.status_code == 200
    body = pub.json()
    assert body["published"] is True
    assert body["scale"] == SCALE
    # 逐元素整数和: 桶0 [1+10, -2+20, 3+30, -4+40], 桶1 [5+7, -6+8, 7+9]
    assert body["bucket_sums"] == [[11, 18, 33, 36], [12, 2, 16]]

    # 重读仍返回原结果
    assert client.get("/result").json() == body
    assert client.get("/result").json() == body
    # 重复发布幂等
    assert client.post("/publish").json() == body


def test_int8_boundaries_and_integer_sums(client):
    setup_two_ranks(client)
    assert upload(client, 0, 0, "proc-a", [-128, 127, 0, 1]).status_code == 200
    assert upload(client, 0, 1, "proc-b", [-128, 127, 0, 1]).status_code == 200
    assert upload(client, 1, 0, "proc-a", [127, 127, 127]).status_code == 200
    assert upload(client, 1, 1, "proc-b", [127, 127, 127]).status_code == 200
    sums = client.post("/publish").json()["bucket_sums"]
    assert sums[0] == [-256, 254, 0, 2]
    assert sums[1] == [254, 254, 254]  # int8 和不回绕


# ---------------- 幂等与冲突 ----------------

def test_retransmit_same_value_counted_once(client):
    setup_two_ranks(client)
    upload(client, 0, 0, "proc-a", [1, 2, 3, 4])
    r = upload(client, 0, 0, "proc-a", [1, 2, 3, 4])
    assert r.status_code == 200
    assert r.json()["deduplicated"] is True
    assert r.json()["received_ranks"] == [0]  # 只计一次

    upload(client, 0, 1, "proc-b", [10, 10, 10, 10])
    upload(client, 1, 0, "proc-a", [1, 1, 1])
    upload(client, 1, 1, "proc-b", [2, 2, 2])
    sums = client.post("/publish").json()["bucket_sums"]
    assert sums[0] == [11, 12, 13, 14]  # 重传未被重复累加


def test_conflicting_value_rejected(client):
    setup_two_ranks(client)
    upload(client, 0, 0, "proc-a", [1, 2, 3, 4])
    r = upload(client, 0, 0, "proc-a", [1, 2, 3, 5])
    assert r.status_code == 409


# ---------------- 接班 ----------------

def test_takeover_invalidates_and_rejects_stale(client):
    setup_two_ranks(client)
    fill_all(client)
    assert client.get("/status").json()["done_buckets"] == [0, 1]

    r = client.post("/takeover", json={"rank": 0, "new_process_id": "proc-a2"})
    assert r.status_code == 200
    body = r.json()
    assert body["old_process_id"] == "proc-a"
    assert sorted(body["dropped_contributions"]) == [0, 1]
    assert sorted(body["invalidated_buckets"]) == [0, 1]
    # 其他 rank 的贡献保留
    for b in body["buckets"]:
        assert b["status"] == "pending"
        assert b["received_ranks"] == [1]

    # 旧进程迟到的上传被拒
    r = upload(client, 0, 0, "proc-a", [1, -2, 3, -4])
    assert r.status_code == 409
    assert "stale" in r.json()["detail"]

    # 接班进程只需重传本 rank 的梯度
    assert upload(client, 0, 0, "proc-a2", [1, -2, 3, -4]).json()["bucket_status"] == "done"
    assert upload(client, 1, 0, "proc-a2", [5, -6, 7]).json()["bucket_status"] == "done"

    pub = client.post("/publish").json()
    assert pub["bucket_sums"] == [[11, 18, 33, 36], [12, 2, 16]]
    assert pub["processes"] == {"0": "proc-a2", "1": "proc-b"}


def test_takeover_after_publish_rejected(client):
    setup_two_ranks(client)
    fill_all(client)
    client.post("/publish")
    r = client.post("/takeover", json={"rank": 0, "new_process_id": "proc-a2"})
    assert r.status_code == 409
    # 上传也随之关闭
    assert upload(client, 0, 0, "proc-a", [1, -2, 3, -4]).status_code == 409


def test_takeover_unknown_rank_and_noop(client):
    setup_two_ranks(client)
    assert (
        client.post("/takeover", json={"rank": 9, "new_process_id": "x"}).status_code
        == 404
    )
    r = client.post("/takeover", json={"rank": 0, "new_process_id": "proc-a"})
    assert r.status_code == 200
    assert r.json()["changed"] is False


def test_publish_requires_all_buckets_done(client):
    setup_two_ranks(client)
    upload(client, 0, 0, "proc-a", [1, 2, 3, 4])
    upload(client, 0, 1, "proc-b", [1, 1, 1, 1])  # 只有桶0收齐
    r = client.post("/publish")
    assert r.status_code == 409
    assert client.get("/result").status_code == 409


# ---------------- 参数校验与登记规则 ----------------

def test_upload_validation(client):
    setup_two_ranks(client)
    assert upload(client, 0, 9, "proc-a", [1, 2, 3, 4]).status_code == 404  # 未知 rank
    assert upload(client, 5, 0, "proc-a", [1]).status_code == 404           # 未知桶
    assert upload(client, 0, 0, "proc-a", [1, 2]).status_code == 400        # 长度不符
    assert upload(client, 0, 0, "proc-a", [1, 2, 3, 128]).status_code == 400
    assert upload(client, 0, 0, "proc-a", [1, 2, 3, -129]).status_code == 400


def test_registration_rules(client):
    assert register(client, 0, "proc-a").status_code == 201
    # 幂等重试同一登记
    r = register(client, 0, "proc-a")
    assert r.status_code == 201 and r.json()["changed"] is False
    # 换进程必须走接班
    assert register(client, 0, "proc-other").status_code == 409
    # 各 rank 桶长度 / 量化尺度必须一致
    assert register(client, 1, "proc-b", lengths=[4, 4]).status_code == 409
    assert register(client, 1, "proc-b", scale=0.5).status_code == 409
    assert register(client, 1, "proc-b").status_code == 201
    # 开始上传后冻结成员, 新 rank 只能走接班语义
    upload(client, 0, 0, "proc-a", [1, 2, 3, 4])
    assert register(client, 2, "proc-c").status_code == 409


# ---------------- 归并期间的并发行为 ----------------

def test_takeover_during_merge_invalidates_inflight_and_other_buckets_still_merge(
    client, monkeypatch
):
    """归并期间仍可接班和上传其他桶; 在途归并若含旧进程贡献则作废."""
    monkeypatch.setenv("MERGE_DELAY_SECONDS", "0.3")

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as c:
            await c.post("/reset")
            await register(c, 0, "proc-a")
            await register(c, 1, "proc-b")
            await upload(c, 0, 0, "proc-a", [1, 2, 3, 4])
            await upload(c, 1, 0, "proc-a", [5, 6, 7])

            # 桶0 收齐, 进入归并 (0.3s 窗口)
            merge_task0 = asyncio.create_task(
                upload(c, 0, 1, "proc-b", [10, 20, 30, 40])
            )
            await asyncio.sleep(0.05)
            st = (await c.get("/status")).json()
            assert st["buckets"][0]["status"] == "merging"

            # 归并期间: 上传另一个桶 (同样触发归并), 并对 rank0 接班
            merge_task1 = asyncio.create_task(upload(c, 1, 1, "proc-b", [7, 8, 9]))
            await asyncio.sleep(0.05)
            tk = await c.post(
                "/takeover", json={"rank": 0, "new_process_id": "proc-a2"}
            )
            assert tk.status_code == 200
            assert sorted(tk.json()["invalidated_buckets"]) == [0, 1]

            resp0, resp1 = await asyncio.gather(merge_task0, merge_task1)
            assert resp0.status_code == 200
            assert resp1.status_code == 200
            assert resp0.json()["merged"] is False  # 在途归并被接班作废
            assert resp1.json()["merged"] is False

            st = (await c.get("/status")).json()
            assert st["done_buckets"] == []
            for b in st["buckets"]:
                assert b["received_ranks"] == [1]  # rank1 贡献保留

            # 新进程重传后两桶重新归并, 可正常发布
            await upload(c, 0, 0, "proc-a2", [1, 2, 3, 4])
            await upload(c, 1, 0, "proc-a2", [5, 6, 7])
            pub = (await c.post("/publish")).json()
            assert pub["bucket_sums"] == [[11, 22, 33, 44], [12, 14, 16]]

    asyncio.run(scenario())
