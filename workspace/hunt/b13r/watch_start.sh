#!/bin/bash
# b13r 첫 이터까지 지켜본다: 진짜 오류 (경고 줄 "W<날짜>" 빼고) 면 STOP (재시작 반복 막기) 하고 오류를 찍는다,
# 이터가 3 번 찍히면 첫 줄들을 찍는다.
R=/c/aircombat-ab/hunt/b13r
t0=$(date +%s)
errs() { grep -a -v "^W[0-9]" "$1" | grep -a -n "Traceback\|Error\|오류\|out of memory"; }
while [ $(( $(date +%s) - t0 )) -lt 1200 ]; do
  sleep 10
  L=$(ls -t $R/train_*.log 2>/dev/null | head -1); [ -z "$L" ] && continue
  if [ -n "$(errs $L)" ]; then
    touch $R/STOP
    echo "오류 -> STOP"; errs $L | head -5 | cut -c1-300; grep -a -v "^W[0-9]" $L | tail -25 | cut -c1-300
    exit 1
  fi
  [ $(grep -a -c "steps  it" $L) -ge 3 ] && break
done
L=$(ls -t $R/train_*.log | head -1)
grep -a "흡수\|선생\|출발별\|라이벌\|좌석표\|Main 머리" $L | head -14 | cut -c1-260
grep -a "steps  it" $L | tail -3 | cut -c1-250
nvidia-smi --query-gpu=memory.used --format=csv,noheader
