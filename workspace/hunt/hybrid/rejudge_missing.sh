#!/bin/bash
# 12-03: 판정 셋을 같이 돌리다 페이징 파일 부족 (WinError 1455) 으로 빠진 대진만 다시 -- 3100 판정이 끝난 뒤 차례로
cd /c/aircombat-ab/hunt/match5
until grep -q "== .* 끝" /c/aircombat-ab/hunt/hybrid/judge_s68ad_it3100.log 2>/dev/null; do sleep 20; done
for m in s68ad_it3100 s68ad_it2800 s68ad_it2700; do GPAR=10 bash gauntlet_c64.sh C:/aircombat-ab/hunt/single/$m; done
echo "== 다시 돌림 끝 $(date +%T)"
