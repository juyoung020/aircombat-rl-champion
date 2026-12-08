#!/bin/bash
# 스위스 본 실행이 끝날 때까지 기다린다 (all_final.csv 가 생기거나 드라이버 PID 가 사라지면) -- 완료 알림용
W=/c/aircombat-ab/hunt/swiss_1202
PID=${1:?드라이버 윈도 PID}
while [ ! -f $W/run/all_final.csv ]; do
  powershell -NoProfile -Command "if (Get-Process -Id $PID -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" || break
  sleep 20
done
grep "라운드\|실패\|다시 띄움" $W/run.log | cut -c1-160 | tail -16
head -30 $W/run/swiss_final.txt 2>/dev/null | cut -c1-230
