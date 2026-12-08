#!/bin/bash
# 흡수 (킥스타팅) 켜기 -- 한 번 쓰는 기술 (11-26 사용자).  선생 행동을 학습 초반에만 따라 배우고 저절로 끝난다.
#   사용: absorb_on.sh <실행 이름> <선생 zip> [이터 수=400] [시작 λ=1]
#   train.sh 에 --absorb <선생>:<이터>:<λ> 를 넣고 학습을 다시 띄운다.  일정 · 끝남은 run.json 의 absorb 가 기억하므로
#   끝난 뒤에도 인자를 남겨 둬도 다시 켜지지 않는다 (다시 하려면 이터 수나 λ 를 바꿔 이 스크립트를 다시 부른다).
#   일찍 떼기: Main 평균 최저 고도가 선생 수준에 닿거나 (자동 측정, --absorb-alt), 선생이 라이벌로 앉아 있으면 그 승률 50 %.
RN=${1:?실행 이름}; T=${2:?선생 zip 또는 전술 이름}; N=${3:-400}; L=${4:-1}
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
touch $R/STOP
powershell -NoProfile -Command "Get-CimInstance Win32_Process | ? { (\$_.CommandLine -like ('*run_cap'+'ped*') -or \$_.CommandLine -like ('*train_'+'gpu*')) -and \$_.CommandLine -like '*hunt/$RN*' -and \$_.Name -eq 'python.exe' } | % { Stop-Process -Id \$_.ProcessId -Force }"
for i in $(seq 60); do powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like ('*$RN/train'+'.sh*') -and \$_.Name -eq 'bash.exe' }) { exit 0 } else { exit 1 }" || break; sleep 3; done
cp $R/train.sh $R/train_before_absorb_$(date +%m%d_%H%M).sh
sed -i -E "s# --absorb [^ ]+##" $R/train.sh
python -c "import sys;p=sys.argv[1];s=open(p,encoding='utf-8').read();a=' > \$R/train_';s=s.replace(a,' --absorb '+sys.argv[2]+a,1);open(p,'w',encoding='utf-8').write(s)" $R/train.sh "$T:$N:$L"
grep -o -- "--absorb [^ ]*" $R/train.sh || { echo "train.sh 고치기 실패"; exit 1; }
echo "== $(date '+%m-%d %H:%M') 흡수 켬: 선생 $(basename $T), $N 이터, λ $L" >> $R/restarts.txt
rm -f $R/STOP
wt -w 0 nt --title "train-$RN" "C:\Program Files\Git\bin\bash.exe" -l -c "bash $R/train.sh"
echo "흡수 켬: $RN <- $(basename $T) ($N 이터, λ $L)"
