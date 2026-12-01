#!/bin/sh
# 接班演示: rank0 的进程 proc-a "掉线", 由 proc-a2 接班, 只重传 rank0 的梯度.
# 用法: API_URL=http://localhost:8000 sh demo/takeover_demo.sh
set -u
API="${API_URL:-http://localhost:8000}"

req() { # req METHOD PATH [JSON]
  printf '\n=== %s %s ===\n' "$1" "$2"
  if [ $# -ge 3 ]; then
    curl -s -X "$1" "$API$2" -H 'Content-Type: application/json' -d "$3" -w '\nHTTP %{http_code}\n'
  else
    curl -s -X "$1" "$API$2" -w '\nHTTP %{http_code}\n'
  fi
}

echo '# 0. 清空状态, 开始新的一步'
req POST /reset

echo '# 1. 登记两个 rank 的进程代号、各桶长度与同一量化尺度'
req POST /register '{"rank":0,"process_id":"proc-a","bucket_lengths":[4,3],"scale":0.02}'
req POST /register '{"rank":1,"process_id":"proc-b","bucket_lengths":[4,3],"scale":0.02}'

echo '# 2. 正常按桶上传 int8 梯度'
req POST /buckets/0/upload '{"rank":0,"process_id":"proc-a","values":[1,-2,3,-4]}'
req POST /buckets/1/upload '{"rank":0,"process_id":"proc-a","values":[5,-6,7]}'
req POST /buckets/0/upload '{"rank":1,"process_id":"proc-b","values":[10,20,30,40]}'

echo '# 3. 同一进程重传同桶同值: 只计一次; 异值: 拒绝'
req POST /buckets/0/upload '{"rank":1,"process_id":"proc-b","values":[10,20,30,40]}'
req POST /buckets/0/upload '{"rank":1,"process_id":"proc-b","values":[10,20,30,41]}'

echo '# 4. rank1 上传桶1, 两个桶都收齐并分别归并'
req POST /buckets/1/upload '{"rank":1,"process_id":"proc-b","values":[7,8,9]}'
req GET /status

echo '# 5. rank0 掉线, proc-a2 接班: 旧进程贡献作废, 两个桶结果作废, rank1 贡献保留'
req POST /takeover '{"rank":0,"new_process_id":"proc-a2"}'
req GET /status

echo '# 6. 旧进程 proc-a 迟到的上传被拒收'
req POST /buckets/1/upload '{"rank":0,"process_id":"proc-a","values":[5,-6,7]}'

echo '# 7. 新进程 proc-a2 只需重传 rank0 的梯度, 两桶重新归并'
req POST /buckets/0/upload '{"rank":0,"process_id":"proc-a2","values":[1,-2,3,-4]}'
req POST /buckets/1/upload '{"rank":0,"process_id":"proc-a2","values":[5,-6,7]}'
req GET /status

echo '# 8. 全部桶按当前进程贡献算好, 一并发布给优化器'
req POST /publish

echo '# 9. 发布后拒绝接班; 重读结果不变'
req POST /takeover '{"rank":1,"new_process_id":"proc-b2"}'
req GET /result
req GET /result
