#!/bin/bash
# 졸업 감시 (실행 일반판, 11-26): graduate_run.sh <실행 이름> <허용 접두사>
#   10 분마다 graduate.py.  졸업(최근 2 만 판 100.0 % 가 10 번 연속)이 나오면 학습을 멈추고
#   라이벌은 <실행>/rivals 에서 hunt/recheck(zip) 또는 hunt/rivals_graduated(팀 폴더) 로 옮기고, ace 는 --ace-seats 0 으로,
#   bt · bt2 는 --bot-seats 에서 뺀 뒤 학습을 다시 띄운다.  멈추기: hunt/<실행>/STOP_GRAD
RN=$1; ALLOW=${2:-rival_,ace}
H=/c/aircombat-ab/hunt; R=$H/$RN; RIV=$R/rivals; RC=$H/recheck; mkdir -p $RC
# 한 실행에 감시는 하나만 (11-26: 여러 번 띄워 여섯 개가 겹쳐 돌며 학습을 번갈아 재시작했다)
LOCK=$R/.graduate.pid
if [ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "이미 돌고 있다 (pid $(cat $LOCK))"; exit 0; fi
echo $$ > $LOCK
while [ ! -f $R/STOP_GRAD ]; do
  sleep 600
  [ -f $R/STOP ] && continue
  G=$(PYTHONIOENCODING=utf-8 python $H/tools/graduate.py $R/$RN/league.json $R/grad_streak.json "$ALLOW" 2>/dev/null | tr -d '\r')
  [ -z "$G" ] && continue
  touch $R/STOP
  powershell -NoProfile -Command "Get-CimInstance Win32_Process | ? { (\$_.CommandLine -like ('*run_cap'+'ped*') -or \$_.CommandLine -like ('*train_'+'gpu*')) -and \$_.CommandLine -like '*hunt/$RN*' -and \$_.Name -eq 'python.exe' } | % { Stop-Process -Id \$_.ProcessId -Force }"
  for i in $(seq 60); do powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like ('*$RN/train'+'.sh*') -and \$_.Name -eq 'bash.exe' }) { exit 0 } else { exit 1 }" || break; sleep 3; done
  for t in $G; do
    case $t in
      ace) sed -i -E "s/--ace-seats [0-9]+/--ace-seats 0/" $R/train.sh ;;
      bt|bt2)
        sed -i -E "s/--bot-seats ([^ ]*)/--bot-seats \1,/; s/(--bot-seats [^ ]*)\b$t=[0-9]+,?/\1/; s/--bot-seats ([^ ]*),( |$)/--bot-seats \1\2/" $R/train.sh
        grep -qx "$t" $RC/bots.txt 2>/dev/null || echo $t >> $RC/bots.txt ;;
      rival_*)
        n=${t#rival_}; n=${n#share_}
        if [ -f "$RIV/$n.zip" ]; then mv "$RIV/$n.zip" "$RC/"; elif [ -d "$RIV/$n" ]; then mkdir -p $H/rivals_graduated; mv "$RIV/$n" $H/rivals_graduated/; fi ;;
    esac
    echo "$(date '+%m-%d %H:%M') 졸업 $t (최근 2 만 판 100.0 %, 10 번 연속) -> 학습에서 뺌" | tee -a $R/graduation.txt
  done
  sed -i -E "s/ --bot-seats +(--|>)/ \1/" $R/train.sh
  echo "== $(date '+%m-%d %H:%M') 졸업 재시작: $G" >> $R/restarts.txt
  rm -f $R/STOP
  wt -w 0 nt --title "train-$RN" "C:\Program Files\Git\bin\bash.exe" -l -c "bash $R/train.sh"
done
