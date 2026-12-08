#!/bin/bash
# 학습 뷰어 -- 꺼지면 5 초 뒤 다시 띄운다.  사용: viewer_loop.sh <실행 묶음 폴더>.  127.0.0.1:7800 (테일스케일 serve 가 https 로 이어 준다)
R=${1:-/c/aircombat-ab/hunt/w128}
cd /c/aircombat-rl-private/student
while true; do
  echo "== 뷰어 시작 $(date +%m-%d\ %T) $R"
  "/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -u viewer/server.py --runs "$(cygpath -m $R)" --host 127.0.0.1 --port 7800
  echo "== 뷰어 꺼짐 $(date +%T) (코드 $?)"; sleep 5
done
