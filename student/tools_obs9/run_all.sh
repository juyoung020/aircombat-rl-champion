#!/bin/bash
# docs/관측_판9_설계.md 7 절의 표를 전부 다시 낸다 (CPU 4 스레드, 차례로 약 50 분).
# 먼저 collect.py 로 특징을 모아 둔다.  결과는 자료 폴더의 logs/final_*.log
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
L="${AIRCOMBAT_OBS9_DATA:-C:/aircombat-ab/obs9}/logs"
T=student/tools_obs9
G=("v9-기하" "v9-나" "v9-상대" "v9-무기 · 판정" "v9-전술" "v9-내 명령" "v9-상대 명령 추정" "v9-기억")
mkdir -p "$L"
"$PY" $T/stats.py --thr 0.9 > "$L/final_stats.log" 2>&1
"$PY" $T/distill.py --seeds 3 --epochs 20 --exp v8 v9 pca94 "v9+후보" > "$L/final_action.log" 2>&1
"$PY" $T/distill.py --seeds 3 --epochs 20 --target intent --exp v8 v9 pca94 > "$L/final_intent.log" 2>&1
"$PY" $T/probe.py --epochs 20 --exp v9 pca94 ae94 "v9+후보" "v9-기억" "v9-상대 명령 추정" "v9-전술" "v9-내 명령" > "$L/final_probe.log" 2>&1
"$PY" $T/recon.py --exp v9 --top 30 --epochs 15 > "$L/final_recon.log" 2>&1
"$PY" $T/distill.py --seeds 2 --epochs 20 --exp \
    "v9+mass,own_g_margin,opp_g_margin,since_hit_dealt,since_hit_taken" \
    "v9+edge_own,edge_opp,center_sin,center_cos" \
    "v9+act3_hdg,init_speed" \
    "v9+act3_hdg,act3_spd,act4_hdg,act5_hdg" \
    "v9+v8[182:202]" \
    "v9+v8[367:387]" \
    "v9+pred1_dist,pred2_threat_x,inv_ttc,point_margin_own,point_margin_opp" \
    "v9+own_r,opp_r,own_nx,opp_nx" \
    "v9+mem05_opp_nz,mem05_ata_rate_own,mem05_los_rate,lmem8_range_rate,mem2_range_rate,mem2_los_rate_down" \
    "v9+opp_lift_align,opp_lift_side" \
    "v9+opp_act_snap_hdg,opp_act_snap_spd-opp_cmd_bank,opp_cmd_thrust" \
    "v9-cmd_bank" "v9-act2_hdg,act2_spd" "v9-act_mean_hdg,act_mean_spd" > "$L/final_cand.log" 2>&1
"$PY" $T/distill.py --seeds 2 --epochs 20 --exp "v9+v8[41:182]" "v9+v8[266:325]" "v9+v8[232:266]" "v9+v8[0:41]" > "$L/final_blocks.log" 2>&1
"$PY" $T/distill.py --seeds 2 --epochs 20 --exp "${G[@]}" > "$L/final_ablate.log" 2>&1
"$PY" $T/distill.py --seeds 2 --epochs 20 --target intent --exp "${G[@]}" > "$L/final_ablate_intent.log" 2>&1
"$PY" $T/distill.py --seeds 2 --epochs 40 --frac 0.05 --exp v8 v9 > "$L/final_frac05.log" 2>&1
"$PY" $T/distill.py --seeds 2 --epochs 30 --frac 0.2 --exp v8 v9 > "$L/final_frac20.log" 2>&1
"$PY" $T/distill.py --seeds 1 --epochs 20 --hidden 512,512 --exp v8 v9 > "$L/final_wide.log" 2>&1
