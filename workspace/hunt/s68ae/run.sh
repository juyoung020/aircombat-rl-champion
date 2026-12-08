#!/bin/bash
# s68ae (12-03 18:2x 사용자 "쫓김 상태일 때 -- 깃허브 릴리스에 올라온 거 -- 그거를 학습을 해야 돼"): 이 PC 의 쫓김 전용 이어 학습.
#   리눅스 쫓김 실행 (s68ac_ahead) 과 같은 설정: 저장소 linux-port 브랜치 hunt/s68ac/train.sh (사본 hunt/s68ae_cfg/train.sh) +
#   쫓김 보상 판 21 (hunt/s68ae_cfg/reward_v21, off.txt 로 K_D_ACC 뗌) + 학습 중 설정 live_ahead.json (엔트로피 계수 1e-4 고정 · 안전장치 바닥 0.8).
#   시작 = 릴리스 linux1-1203 s68ac_ahead_it1200.zip (가중치 + 옵티마이저).  출발 = 추격 쫓김만 (SIDE_P 1).  미니배치 65,536 (이 PC).
#   멈추기: hunt/s68ae/STOP + 학습 python.  검증 hunt/s68ae/val.sh, 뷰어 viewer_loop.sh hunt/s68ae
export AIRCOMBAT_AB=/c/aircombat-ab AIRCOMBAT_REPO=/c/aircombat-rl-private AIRCOMBAT_PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export S68AC_RUN=s68ae S68_SIDE_P=1 S68_ENVS=130944 S68AC_INIT=C:/aircombat-ab/hunt/legend/s68ac_ahead_it1200.zip
export S68_REWARD=/c/aircombat-ab/hunt/s68ae_cfg/reward_v21 S68_PLUGIN=plugin_v21.py
export AIRCOMBAT_WIDE_BATCH=65536
exec bash /c/aircombat-ab/hunt/s68ae_cfg/train.sh
