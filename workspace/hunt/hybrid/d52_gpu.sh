# D52 출발별 GPU 토너먼트 (12-03 23:4x): 출발마다 담당 모델 (+ 비교 후보), 같은 상대 29 x 32 판, 결정론
cd /c/aircombat-ab/hunt/hybrid; P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; L=C:/aircombat-ab/hunt/legend
run() { echo "=== $1"; SPAWN=$1 VAL_MEM_CAP_MB=6000 PYTHONUTF8=1 "$P" spawn_gpu.py "${@:2}" 2>&1 | grep -A9 "^상대"; }
run abeam $L/s68ad_it5200.zip C:/aircombat-ab/hunt/s68ab/snaps/s68ab_it500.zip
run behind C:/aircombat-ab/hunt/sft/chase_behind/snaps/chase_behind_final.zip $L/s68ac_behind2_it400.zip
run ahead C:/aircombat-ab/hunt/sft/chase_ahead_hit/snaps/chase_ahead_hit_final.zip C:/aircombat-ab/hunt/s68ae/snaps/s68ae_it3000.zip
run headon $L/s68ad_it3100.zip
echo "=== 끝 $(date +%T)"
