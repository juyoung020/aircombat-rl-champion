#!/bin/bash
# 퀵스타터 (11-26 사용자): 검증 모델 전부를 잠깐 학습 고정 상대로 넣었다가, 승률 50 % 를 넘기면 학습에서 사라진다 (검증은 처음부터 끝까지 그대로 돈다).
#   라이벌 사본 <실행>/rivals/qs_<이름>.zip (태그 rival_qs_<이름>), 규칙 봇 bt · bt2 는 --bot-seats.  검증 루프(eval_iter.sh)는
#   학습 중인 것(qs_ 사본 · --bot-seats 의 봇)을 검증에서 빼므로, 사본을 지우면 다음 검증부터 저절로 돌아온다.
#   검증은 그대로 돈다 (빼지 않는다).  기준: 최근 1,000 판 승률 >= 0.5 (1 분마다, 넘자마자 -- 검증 오염 방지).  남은 상대가 없으면 스스로 끝난다 (한 번 쓰는 기술).  졸업하면 학습을 멈추고 라이벌 좌석을 다시 세어 띄운다.
#   사용: quickstart_run.sh <실행 이름>.  멈추기: hunt/<실행>/STOP_QS
RN=$1; H=/c/aircombat-ab/hunt; R=$H/$RN; RIV=$R/rivals
# 한 실행에 감시는 하나만 (11-26: 여러 번 띄워 여섯 개가 겹쳐 돌며 학습을 번갈아 재시작했다)
LOCK=$R/.quickstart.pid
if [ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "이미 돌고 있다 (pid $(cat $LOCK))"; exit 0; fi
echo $$ > $LOCK
while [ ! -f $R/STOP_QS ]; do
  # 한 번 쓰는 기술: 남은 퀵스타터 상대(qs_ 사본 · 퀵스타터로 넣은 bt · bt2)가 없으면 끝낸다
  if [ $(ls $RIV/qs_*.zip 2>/dev/null | wc -l) -eq 0 ] && ! grep -qE -- "--bot-seats [^ ]*bt" $R/train.sh; then
    echo "$(date '+%m-%d %H:%M') 퀵스타터 끝 -- 모두 검증으로 돌아감" | tee -a $R/graduation.txt; break; fi
  sleep 60
  [ -f $R/STOP ] && continue
  G=$(GRAD_TH=0.5 GRAD_NMIN=1000 GRAD_STREAK=1 GRAD_RECENT=1000 PYTHONIOENCODING=utf-8 python $H/tools/graduate.py $R/$RN/league.json $R/qs_streak.json "rival_qs_,bt" 2>/dev/null | tr -d '\r')
  [ -z "$G" ] && continue
  # 라이벌 (qs_ 사본) 은 **학습을 멈추지 않고** 뺀다 (11-26 사용자: "재시작 말고 그냥 빠지게") --
  # 리그가 다음 이터에 `retire_request.txt` 를 읽어 은퇴시키고 좌석을 다시 짠다.  사본은 지워 다음 재시작에도 안 올라오게.
  # 규칙 봇 bt · bt2 는 좌석 인자라 학습을 다시 띄워야 한다.
  HOT=""; BOTS=""
  for t in $G; do
    case $t in
      rival_qs_*) [ -f "$RIV/${t#rival_}.zip" ] || continue      # 이미 뺀 것 (리그 기록에만 남음) 은 건너뛴다
                  HOT="$HOT $t"; rm -f "$RIV/${t#rival_}.zip" ;;
      bt|bt2) grep -oE -- "--bot-seats [^ ]*" $R/train.sh | grep -qE "[ ,]$t=" || continue
              BOTS="$BOTS $t" ;;
    esac
    echo "$(date '+%m-%d %H:%M') 퀵스타터 졸업 $t (최근 1,000 판 승률 50 % 넘음) -> 학습에서 사라짐" | tee -a $R/graduation.txt
  done
  for t in $HOT; do echo $t >> $R/$RN/retire_request.txt; done
  nq=$(ls $RIV/qs_*.zip 2>/dev/null | wc -l)
  sed -i -E "s/--rival-seats [0-9]+/--rival-seats $((8 + nq))/" $R/train.sh       # 다음 재시작 때의 좌석 (연습1 · 2 몫 8 + 남은 사본)
  if [ -n "$BOTS" ]; then
    touch $R/STOP
    powershell -NoProfile -Command "Get-CimInstance Win32_Process | ? { (\$_.CommandLine -like ('*run_cap'+'ped*') -or \$_.CommandLine -like ('*train_'+'gpu*')) -and \$_.CommandLine -like '*hunt/$RN*' -and \$_.Name -eq 'python.exe' } | % { Stop-Process -Id \$_.ProcessId -Force }"
    for i in $(seq 60); do powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like ('*$RN/train'+'.sh*') -and \$_.Name -eq 'bash.exe' }) { exit 0 } else { exit 1 }" || break; sleep 3; done
    for t in $BOTS; do sed -i -E "s/--bot-seats ([^ ]*)/--bot-seats \1,/; s/(--bot-seats [^ ]*)\b$t=[0-9]+,?/\1/; s/--bot-seats ([^ ]*),( |$)/--bot-seats \1\2/" $R/train.sh; done
    sed -i -E "s/ --bot-seats +(--|>)/ \1/" $R/train.sh
    # 봇이 다 빠져 --bot-seats 값이 비고 바로 줄 이음이 오는 경우 (11-26: 이 때문에 학습이 "expected one argument" 로 계속 죽었다)
    python -c "import sys;p=sys.argv[1];b=open(p,'rb').read();bs=bytes([92]);b=b.replace(b' --bot-seats  '+bs,b' '+bs).replace(b' --bot-seats '+bs,b' '+bs);open(p,'wb').write(b)" $R/train.sh
    echo "== $(date '+%m-%d %H:%M') 퀵스타터 졸업 재시작 (봇):$BOTS" >> $R/restarts.txt
    rm -f $R/STOP
    wt -w 0 nt --title "train-$RN" "C:\Program Files\Git\bin\bash.exe" -l -c "bash $R/train.sh"
  elif [ -n "$HOT" ]; then
    echo "== $(date '+%m-%d %H:%M') 퀵스타터 졸업 (학습 중 은퇴, 재시작 없음):$HOT (남은 사본 $nq)" >> $R/restarts.txt
  fi
done
