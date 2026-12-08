#!/bin/bash
# 12-02 사용자 "셀프플레이 1 자리였는데 다시 띄울 때마다 복구된다 -- 기본으로 한 자리": 시작 인자를 지금 좌석으로
#   --rival-seats 128 -> 82, --bot-seats bt2=3,bt3=3,bt4=3 -> bt3=10,bt4=10,bt5=44  (자가대전 = 372 - 착취자 147 - ace 1 - 착취자 사본 77 - 82 - 64 = 1)
#   live.json self_seats 56 -> 1 (시작 좌석과 같게 -- 56 이 남아 있으면 시작 뒤 자가대전 56 · 라이벌 27 로 바뀐다)
# 같이 실리는 것: 보상 플러그인 체력 차 항 (앞서면 버티기 · 뒤지면 따라붙기) · 판정승 +0.7.
set -u
H=/c/aircombat-ab/hunt; R=$H/s68; RUN=$R/s68
cp $R/train.sh $H/backups/s68_train_before_seats_default_1202.sh
cp $RUN/live.json $H/backups/s68_live_before_seats_default_1202.json
Z=$RUN/last.zip
t0=$(stat -c %Y $Z)
echo "$(date +%T) 저장 기다림"
while [ "$(stat -c %Y $Z)" = "$t0" ]; do sleep 5; done
sleep 30
touch $R/STOP
echo "$(date +%T) 저장됨 -> 학습 멈춤"
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*run_cap'+'ped.py*' -and \$_.CommandLine -like '*--resume s68*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'killed ' + \$_.ProcessId }"
for i in $(seq 1 30); do
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*exec bash train'+'.sh*' -or \$_.CommandLine -eq '\"C:\Program Files\Git\usr\bin\bash.exe\" train.sh' }) { exit 0 } else { exit 1 }" || break
  sleep 3
done
echo "$(date +%T) 루프 끝남 -> 시작 인자 · live.json 고침"
sed -i 's/--rival-seats 128 /--rival-seats 82 /; s/--bot-seats bt2=3,bt3=3,bt4=3 /--bot-seats bt3=10,bt4=10,bt5=44 /' $R/train.sh
grep -o "rival-seats [0-9]*\|bot-seats [^ ]*" $R/train.sh
PYTHONUTF8=1 "C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -c "
import json, os
f = 'C:/aircombat-ab/hunt/s68/s68/live.json'
d = json.load(open(f, encoding='utf-8'))
d['self_seats'] = 1
d['_memo_1202k'] = '12-02 사용자 \"셀프플레이 기본 한 자리\": train.sh 시작 인자를 라이벌 82 · 봇 bt3 10 · bt4 10 · bt5 44 로 (시작부터 자가대전 1), self_seats 56 -> 1'
t = f + '.tmp'; json.dump(d, open(t, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(t, f)
print('live.json self_seats', d['self_seats'], 'bots', d['bots'])
"
rm -f $R/STOP
cd $R && nohup bash -lc 'cd /c/aircombat-ab/hunt/s68 && exec bash train.sh' > /dev/null 2>&1 &
echo "$(date +%T) 다시 띄움"
