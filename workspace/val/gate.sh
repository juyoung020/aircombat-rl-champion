#!/usr/bin/env bash
# 회차가 끝날 때마다 그 스타일들을 교수님 연습 정책 1 · 2 와 붙인다 (검증 모델 자격 시험)
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
T=C:/aircombat-rl-private/templates/project_wvr/players
OUT=/c/aircombat-ab/val/gate.txt
done_waves=""
for wave in "aggro cautious hitrun" "turtle energy turnfight" "headon"; do
  first=${wave%% *}
  until grep -q "wave done: ${wave// /,}" /c/aircombat-ab/val/waves.log 2>/dev/null; do sleep 60; done
  for st in $wave; do
    cp /c/aircombat-ab/val/$st/v2obs/last.zip /c/aircombat-ab/val/$st.zip
    PYTHONUTF8=1 "$P" -u my_gauntlet.py C:/aircombat-ab/val/$st.zip --games 50 --procs 6 \
      --opp "연습1=team:$T/policy_01_share" "연습2=team:$T/policy_02_share" 2>/dev/null \
      | grep -v "^$\|JSBSim\|startup\|\[JSB" >> $OUT
  done
done
echo "$(date +%H:%M) 자격 시험 끝" >> $OUT
