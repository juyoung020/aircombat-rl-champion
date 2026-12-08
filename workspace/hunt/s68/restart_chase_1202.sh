#!/bin/bash
# 12-02 사용자 "고고": 학습에서만 도주 15 초 + 추격 출발 36 -> 45 % (MATCH5_P 0.6 -> 0.75).  체크포인트 저장 직후 바깥 루프째 멈추고
# train.sh 를 (아무도 안 읽을 때) 고친 뒤 다시 띄운다.
set -u
H=/c/aircombat-ab/hunt; R=$H/s68; RUN=$R/s68
cp $R/train.sh $H/backups/s68_train_before_chase_1202.sh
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
echo "$(date +%T) 루프 끝남 -> train.sh 고침"
PYTHONUTF8=1 "C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" - <<'PY'
from pathlib import Path
f = Path("C:/aircombat-ab/hunt/s68/train.sh")
s = f.read_text(encoding="utf-8")
old = "export AIRCOMBAT_MATCH5_P=0.6   #"
assert old in s, "MATCH5_P 줄이 없다"
s = s.replace(old, "export AIRCOMBAT_MATCH5_P=0.75   # 12-02 사용자 \"쫓김 · 쫓음을 못한다\": 0.6 -> 0.75 (추격 36 -> 45 %, 정면 18 -> 22.5 %, 나란히 36 -> 22.5 %) | 전:", 1)
anchor = "export AIRCOMBAT_FLEE_LOSS=1"
i = s.index(anchor)
j = s.index("\n", i) + 1
if "AIRCOMBAT_FLEE_TIME_S" not in s:
    s = s[:j] + "export AIRCOMBAT_FLEE_TIME_S=15   # 12-02 사용자: 학습에서만 도주 15 초 (대회 30) -- 쫓기면 곧게 가속해 달아나는 버릇이 이득이 안 되게 (docs/추격_출발_진단_1202.md). 검증 서버는 안 가져가 30 초\n" + s[j:]
f.write_text(s, encoding="utf-8", newline="\n")
print("train.sh 고침")
PY
grep -n "MATCH5_P=\|FLEE_TIME_S" $R/train.sh
rm -f $R/STOP
cd $R && nohup bash -lc 'cd /c/aircombat-ab/hunt/s68 && exec bash train.sh' > /dev/null 2>&1 &
echo "$(date +%T) 다시 띄움"
