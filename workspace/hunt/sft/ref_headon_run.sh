#!/bin/bash
# 정면 판만 기준 경로 판정 (12-03): s68ad 이터 700 · 1110 (다른 PC 정면 학습) 대 지금 제출본의 정면 담당 headon_final 대 이전 제출본 -- 같은 판
H=/c/aircombat-ab/hunt/sft
for x in "ad700 C:/aircombat-ab/hunt/legend/s68ad_it700.zip" "ad1110 C:/aircombat-ab/hunt/legend/s68ad_it1110.zip" "ho_final C:/aircombat-ab/hunt/sft/headon/snaps/headon_final.zip" "sub C:/aircombat-ab/hunt/keep/s68_it24600_submitted.zip"; do
  set -- $x; [ -f $H/ref_headon/$1.pt ] && continue
  bash $H/ref_headon.sh s68 $H/ref_headon/$1.pt $2
done
echo "== 끝 $(date +%T)"
