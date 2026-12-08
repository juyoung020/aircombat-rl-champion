# D52e 출발별 GPU 대전 (12-03 23:5x): 스위스 상위 300 + 팀6 · 고정 · ext_team, 출발마다 담당 모델, 상대마다 16 판
cd /c/aircombat-ab/hunt/hybrid; P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; L=C:/aircombat-ab/hunt/legend
for x in "abeam $L/s68ad_it5200.zip" "behind C:/aircombat-ab/hunt/sft/chase_behind/snaps/chase_behind_final.zip" "ahead C:/aircombat-ab/hunt/s68ae/snaps/s68ae_it3000.zip" "headon $L/s68ad_it3100.zip"; do
  set -- $x; echo "=== $1"; SPAWN=$1 VAL_MEM_CAP_MB=1200 PYTHONUTF8=1 "$P" spawn_hunt.py $2 --games 16 --chunk 80 --out d52e 2>&1 | grep -E "^전체|뺌|Error" 
done; echo "=== 끝 $(date +%T)"
