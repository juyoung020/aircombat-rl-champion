# 대조 기준 (관측 판 1 fp32, 64 판 = 출발 32 x 좌석 2) -- SEED=87200 bash gpu/val_ref/make_ref.sh  (student/ 에서)
#   개체 = val_ref/*.zip 넷, 상대 = opps.sh 39 개.  ref64_<시드>.pt (판 단위) · ref64_<시드>.txt (표)
cd /c/aircombat-wt/valk/student
source gpu/val_ref/opps.sh
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
PYTHONUTF8=1 "$P" -u -m gpu.val_kernel "${zs[@]}" --games 64 --seed $SEED --dump gpu/val_ref/ref64_$SEED.pt --opp "${opps[@]}" \
  2>&1 | tee gpu/val_ref/ref64_$SEED.txt
