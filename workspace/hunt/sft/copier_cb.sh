#!/bin/bash
# 쫓음 학습 (05:26 띄움) 의 이터 100 · 150 사본 -- 그 학습의 사본 루프가 경로 문제로 못 읽어서 따로 붙인다
last=50
until [ -f /c/aircombat-ab/hunt/sft/chase_behind/snaps/chase_behind_final.zip ]; do
  sleep 10
  it=$("/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -c "import json;print(json.load(open(r'C:/aircombat-ab/hunt/sft/chase_behind/chase_behind/last.json'))['iters'])" 2>/dev/null || echo 0)
  if [ "$it" -ge $((last + 50)) ]; then last=$(( it / 50 * 50 )); cp /c/aircombat-ab/hunt/sft/chase_behind/chase_behind/last.zip /c/aircombat-ab/hunt/sft/chase_behind/snaps/chase_behind_it${last}.zip; echo "$(date +%T) 사본 it $last (last.json $it)" >> /c/aircombat-ab/hunt/sft/chase_behind/restarts.txt; fi
done
