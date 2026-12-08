#!/bin/bash
# 퀵스타터 켜기 (한 번 쓰는 기술, 11-26 사용자): 검증 모델 전부를 학습 고정 상대로 올리고, 승률 50 % 를 넘는 대로 하나씩 검증으로 되돌린다.
#   사용: quickstart_on.sh <실행 이름>   (예 v10).  끝나면 감시가 스스로 멈춘다.
#   올리는 것: 검증 6 팀 (comp/results/round3.zips) · 과거 모델 (val_past) · 옛 고정 상대 (x512/rivals) -> <실행>/rivals/qs_<이름>.zip, 규칙 봇 bt · bt2 -> --bot-seats.
#   못 올리는 것: bt3 · bt4 (GPU 판 없음) -- 검증에 그대로.  ace · 연습1 · 연습2 는 원래 고정 상대 규칙 (100 % 졸업 -> 재검증) 을 따른다.
RN=${1:?실행 이름}; H=/c/aircombat-ab/hunt; R=$H/$RN; RIV=$R/rivals; mkdir -p $RIV
n=0; for z in /c/aircombat-ab/comp/results/round3.zips/*.zip $H/val_past/*.zip $H/x512/rivals/*.zip; do cp "$z" "$RIV/qs_$(basename "$z")"; n=$((n+1)); done
nr=$(ls -d $RIV/policy_0*_share 2>/dev/null | wc -l)
touch $R/STOP
powershell -NoProfile -Command "Get-CimInstance Win32_Process | ? { (\$_.CommandLine -like ('*run_cap'+'ped*') -or \$_.CommandLine -like ('*train_'+'gpu*')) -and \$_.CommandLine -like '*hunt/$RN*' -and \$_.Name -eq 'python.exe' } | % { Stop-Process -Id \$_.ProcessId -Force }"
for i in $(seq 60); do powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like ('*$RN/train'+'.sh*') -and \$_.Name -eq 'bash.exe' }) { exit 0 } else { exit 1 }" || break; sleep 3; done
cp $R/train.sh $R/train_before_qs_$(date +%m%d_%H%M).sh
sed -i -E "s/--rival-seats [0-9]+/--rival-seats $((nr * 4 + n))/" $R/train.sh
grep -q -- "--bot-seats" $R/train.sh || sed -i -E "s/ > \\$R\/train_/ --bot-seats bt=3,bt2=3 > \$R\/train_/" $R/train.sh
echo "== $(date '+%m-%d %H:%M') 퀵스타터 켬: 검증 모델 $n 개 + bt · bt2 학습 고정 상대로 (승률 50 % 면 검증으로)" >> $R/restarts.txt
rm -f $R/STOP $R/STOP_QS $R/qs_streak.json
wt -w 0 nt --title "train-$RN" "C:\Program Files\Git\bin\bash.exe" -l -c "bash $R/train.sh"
wt -w 0 nt --title "quickstart-$RN" "C:\Program Files\Git\bin\bash.exe" -l -c "bash $H/tools/quickstart_run.sh $RN"
echo "퀵스타터 켬: $RN, 상대 $n + bt · bt2"
