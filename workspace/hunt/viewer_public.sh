#!/bin/bash
# 공개용 학습 뷰어 (11-21, 사용자 "서버로 공개") -- 0.0.0.0:7801, 공유기 포트포워딩 TCP 7801 -> 이 PC.  읽기 전용 서버.
# 닫기: 이 창을 닫고 방화벽 규칙 "aircombat viewer public 7801" 을 지운다.
R=${1:-/c/aircombat-ab/hunt/x512}
cd /c/aircombat-rl-private/student
while true; do
  echo "== 공개 뷰어 시작 $(date +%m-%d\ %T) $R"
  "/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -u viewer/server.py --runs "$(cygpath -m $R)" --host 0.0.0.0 --port 7801
  echo "== 공개 뷰어 꺼짐 $(date +%T) (코드 $?)"; sleep 5
done
