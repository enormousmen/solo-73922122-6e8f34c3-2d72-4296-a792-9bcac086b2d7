# 单步梯度归并服务 (Gradient Bucket Merger)

分布式训练中某 rank 进程掉线时，**只重传该 rank 的梯度**即可完成单步梯度归并。
基于 FastAPI + NumPy 的内存态服务：登记各 rank 的进程代号与各桶长度，按桶接收
同一量化尺度的有符号 8 位梯度向量，收齐后分桶归并，全部算好后一并发布给优化器。

## 运行

```bash
# Docker Compose (推荐)
docker compose up --build          # 服务监听 8000 端口
docker compose --profile demo up --build   # 顺带跑接班演示脚本

# 本地开发
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
python -m pytest                   # 自测
sh demo/takeover_demo.sh           # 接班演示 (需服务已启动)
```

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/register` | 登记 rank 的进程代号、各桶长度、量化尺度（幂等；换进程须走接班） |
| POST | `/buckets/{i}/upload` | 上传桶 i 的 int8 梯度向量；收齐即触发本桶归并 |
| POST | `/takeover` | 接班：更换 rank 的进程代号，作废旧进程贡献及其桶结果 |
| GET  | `/status` | 各桶状态，列出已算好的桶 (`done_buckets`) |
| POST | `/publish` | 全部桶算好后一并发布逐元素整数和（幂等） |
| GET  | `/result` | 优化器读取已发布结果，重读返回原结果 |
| POST | `/reset` | 清空状态开始新一步（运维/演示用） |
| GET  | `/health` | 健康检查 |

## 已做好的功能

- **登记**：各 rank 登记进程代号 + 各桶长度 + 量化尺度；后续登记的桶长度/尺度
  必须与首个一致（409）；同一登记幂等重试放行；开始上传后冻结成员。
- **按桶上传**：校验 rank 已登记、进程代号当前有效、桶存在、长度匹配、
  值域 [-128, 127]（越界 400）。
- **幂等重传**：同一进程重传同桶同值只计一次（`deduplicated: true`）；
  同桶异值拒绝（409）。
- **分桶归并**：每桶独立跟踪 `pending → merging → done`；收齐当前全部 rank
  即触发本桶归并，逐元素整数和以 int64 计算（int8 求和不回绕）。
- **归并期间不阻塞**：求和在锁外后台线程完成，接班和其他桶的上传照常受理
  （可用环境变量 `MERGE_DELAY_SECONDS` 人为拉大归并窗口观察该行为）。
- **接班语义**：保留其他 rank 的贡献；作废旧进程的全部贡献及由此算出/在算的
  桶结果（基于每桶 generation 计数，在途归并提交时发现代次不符即丢弃）；
  旧进程迟到的上传被拒（409 stale）。
- **发布门槛**：所有桶都按当前进程的贡献算好才允许发布；一次发布全部桶的
  逐元素整数和；发布后拒绝接班（409）与上传（409）；重读/重复发布返回原结果。

## 实测结果

- `python -m pytest`：**11 项全部通过**，覆盖正常归并与发布、int8 边界求和、
  幂等重传、异值拒绝、接班作废与拒收旧进程、发布后拒绝接班、发布门槛、
  参数校验、登记规则，以及"归并期间接班使在途归并作废、其他桶照常上传"的
  并发场景。
- 真实服务（uvicorn）+ `demo/takeover_demo.sh` 端到端跑通：两 rank 各两桶
  （长度 4、3，尺度 0.02），rank0 掉线后由新进程接班，仅重传 rank0 梯度，
  最终发布 `bucket_sums = [[11,18,33,36],[12,2,16]]`，与手工核算一致；
  发布后接班返回 409，`/result` 两次重读结果相同。
- 本环境无 Docker，`docker-compose.yml` 仅做了 YAML 语法校验，镜像构建与
  compose 联调未实测。

## 待完成项

- 状态仅存内存，重启即丢；需持久化（如 Redis/磁盘快照）才能支撑真实故障恢复。
- 单 step 设计；多 step/流水线（按 step_id 隔离状态）未实现。
- 无认证鉴权；`/reset` 等管理接口未做访问控制。
- 上传为 JSON 数组，大桶建议改二进制（raw int8 字节流）以降低开销。
- 发布目前是优化器主动拉取（`GET /result`）；未做 webhook 主动推送与确认重试。
- 缺少进程心跳/租约：掉线目前靠外部调用 `/takeover`，未自动检测。
- 无指标与链路追踪（Prometheus/OTel）。
