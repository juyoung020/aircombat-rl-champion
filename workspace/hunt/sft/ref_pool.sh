#!/bin/bash
# 100 개 풀리그 (swiss_1202/rr100) 상위 30 출발별 재측정 (12-03 사용자 "검증 오류 고친 뒤 -- 100 위에서 잰 토너먼트 상위 30 위권을 출발별로 다시").
#   기준 경로 (gpu.val_gpu) 로 후보 F 와 같은 상대 125 · 같은 판 (상대마다 100 판, 씨앗 0) -- 모델 하나씩 차례로 (컴파일 캐시 경합 피함)
#   목록 sft/ref_pool.tsv (r<순위>_<이름> · zip · s68|other · 격자),  결과 sft/ref/pool_<이름>.pt (+ .log),  집계 ref_pool_tally.py
#   bash ref_pool.sh        이미 있는 결과는 건너뛴다 (이어 돌리기).  멈추기: sft/ref/STOP
H=/c/aircombat-ab/hunt/sft
while IFS=$'\t' read -r tag z fam grid; do
  [ -f $H/ref/STOP ] && { echo "STOP"; break; }
  out=$H/ref/pool_$tag.pt
  [ -f $out ] && continue
  bash $H/ref_gauntlet.sh "$fam" "$out" "$z" "$grid"
done < $H/ref_pool.tsv
echo "== 끝 $(date +%T)"
