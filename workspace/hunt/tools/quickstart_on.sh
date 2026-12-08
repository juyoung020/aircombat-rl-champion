#!/bin/bash
# 퀵스타터 켜기 (한 번 쓰는 기술, 11-26 사용자) -- **학습을 멈추지 않는다** (스킬은 학습 중에 쓰는 것).
#   검증 모델 전부의 사본을 <실행>/rivals/qs_<이름>.zip 으로 두고 `rivals_sync_request.txt` 를 남기면
#   리그가 다음 이터에 라이벌 폴더를 다시 읽어 좌석을 다시 짠다.  승률 50 % 를 넘는 대로 감시가 하나씩 뺀다.
#   사용: quickstart_on.sh <실행 이름>.  규칙 봇 bt · bt2 는 좌석 인자라 학습 중에 못 넣어 이 스킬에서 뺐다.
RN=${1:?실행 이름}; H=/c/aircombat-ab/hunt; R=$H/$RN; RIV=$R/rivals; mkdir -p $RIV
n=0; for z in /c/aircombat-ab/comp/results/round3.zips/*.zip $H/val_past/*.zip $H/x512/rivals/*.zip; do cp "$z" "$RIV/qs_$(basename "$z")"; n=$((n+1)); done
nr=$(ls -d $RIV/policy_0*_share 2>/dev/null | wc -l)
sed -i -E "s/--rival-seats [0-9]+/--rival-seats $((nr * 4 + n))/" $R/train.sh       # 나중 재시작 때의 좌석 수만 맞춰 둔다
touch $R/$RN/rivals_sync_request.txt
echo "== $(date '+%m-%d %H:%M') 퀵스타터 켬 (학습 중, 재시작 없음): 검증 모델 $n 개" >> $R/restarts.txt
rm -f $R/STOP_QS $R/qs_streak.json
wt -w 0 nt --title "quickstart-$RN" "C:\Program Files\Git\bin\bash.exe" -l -c "bash $H/tools/quickstart_run.sh $RN"
echo "퀵스타터 켬: $RN, 상대 $n -- 다음 이터에 리그가 싣는다"
