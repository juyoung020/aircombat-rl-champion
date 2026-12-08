#!/bin/bash
# 흡수 (킥스타팅) 켜기 -- 한 번 쓰는 기술 (11-26 사용자).  선생 행동을 학습 초반에만 따라 배우고 저절로 끝난다.
#   사용: absorb_on.sh <실행 이름> <선생 zip> [이터 수=400] [시작 λ=1]
#   train.sh 에 --absorb <선생>:<이터>:<λ> 를 넣고 학습을 다시 띄운다.  일정 · 끝남은 run.json 의 absorb 가 기억하므로
#   끝난 뒤에도 인자를 남겨 둬도 다시 켜지지 않는다 (다시 하려면 이터 수나 λ 를 바꿔 이 스크립트를 다시 부른다).
#   일찍 떼기: Main 평균 최저 고도가 선생 수준에 닿거나 (자동 측정, --absorb-alt), 선생이 라이벌로 앉아 있으면 그 승률 50 %.
RN=${1:?실행 이름}; T=${2:?선생 zip 또는 전술 이름}; N=${3:-400}; L=${4:-1}; TG=${5:-all}
# 5 번째 인자 = 대상 (PBT 없는 실행만 뜻이 있다, PBT 실행은 흡수 동안 Main 하나로 합쳐 전부에 건다)
H=/c/aircombat-ab/hunt; R=$H/$RN
# 세기 이름 (11-26): 3 번째 인자에 기본 · 약한 · 살짝 · 아주약하게 를 주면 이터 수 · λ 를 정한다
case $N in 기본) N=400; L=1 ;; 약한|약하게) N=100; L=0.5 ;; 살짝) N=10; L=0.5 ;; 아주약하게) N=100; L=0.3 ;; esac
# 전술 이름이면 선생 목록 (tools/absorb_teachers.tsv) 에서 찾는다
if [ ! -f "$T" ]; then
  TT=$(awk -F"	" -v k="$T" '$1==k {print $2}' $H/tools/absorb_teachers.tsv)
  [ -n "$TT" ] && { echo "전술 $T -> $(basename $TT)"; T=$TT; }
fi
[ -f "$T" ] || { echo "선생 없음: $T"; exit 1; }
T=$(cygpath -m "$T")
# 🔴 학습을 멈추지 않는다 (11-26 사용자: "흡수할 때도 재시작 말고 이어서") -- 실행 폴더에 요청 파일을 두면
#    학습기가 다음 이터에 읽고 그 이터부터 일정을 건다.  train.sh 의 --absorb 도 같은 값으로 바꿔 두어,
#    나중에 다른 이유로 재시작해도 같은 일정 (run.json 의 시작 이터) 으로 이어진다.
echo "$T:$N:$L@$TG" > $R/$RN/absorb_request.txt
python -c "import sys,re;p=sys.argv[1];s=open(p,encoding='utf-8').read();s=re.sub(r' --absorb [^ ]+','',s);a=' > \$R/train_';s=s.replace(a,' --absorb '+sys.argv[2]+a,1);open(p,'w',encoding='utf-8').write(s)" $R/train.sh "$T:$N:$L"
grep -o -- "--absorb [^ ]*" $R/train.sh || { echo "train.sh 고치기 실패"; exit 1; }
echo "== $(date '+%m-%d %H:%M') 흡수 켬 (학습 중, 재시작 없음): 선생 $(basename $T), $N 이터, λ $L, 대상 $TG" >> $R/restarts.txt
echo "흡수 요청: $RN <- $(basename $T) ($N 이터, λ $L) -- 다음 이터에 걸린다"
