# 先等训练进程出现（vllm 启动期最长可占数分钟），避免把启动空窗误判为死亡
for i in $(seq 1 60); do
  pgrep -f "[G]RPO_stage_rl.py" > /dev/null && break
  sleep 20
done

miss=0
while true; do
  if grep -q "V2_DONE" /data/liuchang25/v2.log 2>/dev/null; then
    echo "OUTCOME=SUCCESS" > /data/liuchang25/v2_status.txt; break
  fi
  if pgrep -f "[G]RPO_stage_rl.py" > /dev/null; then
    miss=0
  else
    miss=$((miss+1))
    # 连续 3 次（约 5 分钟）都查不到才判定死亡，容忍瞬时抖动
    if [ $miss -ge 3 ]; then echo "OUTCOME=DIED" > /data/liuchang25/v2_status.txt; break; fi
  fi
  echo "steps=$(grep -oE "[0-9]+/60 \[" /data/liuchang25/v2.log 2>/dev/null | tail -1) $(date +%H:%M)" >> /data/liuchang25/v2_progress.txt
  sleep 100
done
grep -oE "\{.loss.*\}" /data/liuchang25/v2.log | tail -1 >> /data/liuchang25/v2_status.txt
