#!/bin/bash
# 학습 속도 기록 -- 실험마다 시작 뒤 경과 분 · 이터 · 학습 판 승패 (얼린 s68 상대, 확률 행동) 를 1 분마다 curve.tsv 에,
# 15 · 30 · 45 분에 last.zip 을 ckpt_<실험>_m<분>.zip 으로 떠 둔다 (끝나면 결정론 평가).
E=/c/aircombat-ab/hunt/eh
NAMES="e4_h30v20 e1_cont e2_q27p15 e3_v20only e5_dense"
while true; do
  all=1
  for n in $NAMES; do
    [ -f $E/$n/DONE ] && continue
    all=0
    [ -f $E/$n/restarts.txt ] || continue
    el=$(( $(date +%s) - $(stat -c %Y $E/$n/restarts.txt) ))
    L=$(ls -t $E/$n/train_*.log 2>/dev/null | head -1)
    [ -n "$L" ] || continue
    line=$(grep -a " it " $L | grep -a steps | tail -1)
    it=$(echo "$line" | grep -o 'it *[0-9]*' | head -1 | grep -o '[0-9]*')
    w=$(echo "$line" | grep -o '승 *[0-9.]*%' | head -1 | grep -o '[0-9.]*')
    l=$(echo "$line" | grep -o '패 *[0-9.]*%' | head -1 | grep -o '[0-9.]*')
    d=$(echo "$line" | grep -o '동시 *[0-9.]*%' | head -1 | grep -o '[0-9.]*')
    h=$(echo "$line" | grep -o ' H [0-9.]*' | head -1 | grep -o '[0-9.]*')
    [ -n "$it" ] && echo -e "$n\t$((el / 60))\t$it\t$w\t$l\t$d\t$h" >> $E/curve.tsv
    for m in 15 30 45; do
      if [ $el -ge $((m * 60)) ] && [ ! -f $E/ckpt_${n}_m$m.zip ] && [ -f $E/$n/$n/last.zip ]; then
        cp $E/$n/$n/last.zip $E/ckpt_${n}_m$m.zip
      fi
    done
  done
  [ $all = 1 ] && break
  sleep 60
done
# 결정론 평가 (queue.sh 의 최종 평가가 끝난 뒤) -- 15 · 30 · 45 분 · 끝 모델을 얼린 s68 과 32 판
until grep -q "평가 끝" $E/queue.log 2>/dev/null; do sleep 60; done
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
cd /c/aircombat-rl-private/student
for n in $NAMES; do
  for m in 0 15 30 45 60; do
    z=$E/ckpt_${n}_m$m.zip; [ $m = 0 ] && z=$E/init_$n.zip; [ $m = 60 ] && z=$E/final_$n.zip
    [ -f $z ] || continue
    r=$(AIRCOMBAT_ACTION_GRID=q27 PYTHONUTF8=1 "$P" -u my_h2h.py $z $E/s68_it8200.zip --games 16 --procs 16 --deterministic 2>&1 | grep -a "  전체 ")
    echo -e "$n\t$m\t$r" >> $E/curve_eval.tsv
  done
done
echo "$(date +%T) 학습 속도 평가 끝" >> $E/queue.log
