#!/bin/bash
# 모델 보관: 실행별로 모델 파일(.zip/.pt/.npz)만 tar 로 묶어 1.9 GB 조각으로 나눠 aircombat-rl-private 릴리스에 올린다.
# 사용: release_models.sh <태그>   (조각은 올린 뒤 지운다)
set -u
TAG=${1:-models-20261125}; REPO=juyoung020/aircombat-rl-private
T=/c/aircombat-ab/_release_tmp; mkdir -p $T
gh release view $TAG -R $REPO >/dev/null 2>&1 || gh release create $TAG -R $REPO --title "모델 보관 $TAG" --notes "공중전 학습 모델 전부 (실행별 tar, 1.9 GB 조각).  복원: cat <이름>.tar.part_* | tar x -C /  (경로는 /c/... 기준)" || exit 1
pack() {  # 이름, 찾을 경로들...
  local name=$1; shift
  ( for p in "$@"; do [ -e "$p" ] && find "$p" -type f \( -name "*.zip" -o -name "*.pt" -o -name "*.npz" -o -name "*.yaml" -o -name "*.py" -o -name "*.txt" -o -name "*.json" -a -size -2M \) -not -path "*/__pycache__/*"; done ) > $T/$name.list
  echo "$(date +%T) $name : $(wc -l < $T/$name.list) 파일"
  tar cf - -T $T/$name.list 2>/dev/null | split -b 1900m -d - $T/$name.tar.part_
  cp $T/$name.list $T/$name.manifest.txt
  for f in $T/$name.tar.part_* $T/$name.manifest.txt; do
    for k in 1 2 3; do gh release upload $TAG "$f" -R $REPO --clobber && break; sleep 30; done
    rm -f "$f"
  done
  rm -f $T/$name.list
  echo "$(date +%T) $name 올림"
}
H=/c/aircombat-ab/hunt
pack val      $H/val_past $H/x512/rivals $H/recheck /c/aircombat-ab/comp/results /c/aircombat-ab/comp/pack /c/aircombat-ab/val
pack v9q      $H/v9q/snaps $H/v9q/v9q/last.zip $H/v9q/v9q/exp_aggro.zip $H/v9q/v9q/exp_cautious.zip $H/v9q/v9q/exp_mirror_a.zip $H/v9q/v9q/exp_mirror_b.zip $H/v9q/v9q/exp_mirror_c.zip /c/aircombat-ab/obs9/init $H/reward_v10
pack x512     $H/x512/snaps $H/x512/v2obs/last.zip $H/x512/v2obs/exp_aggro.zip $H/x512/v2obs/exp_cautious.zip $H/x512/v2obs/exp_mirror_a.zip $H/x512/v2obs/exp_mirror_b.zip $H/x512/v2obs/exp_mirror_c.zip $H/x512/submit $H/x512/cand
pack c512     $H/c512/snaps $H/c512/v2obs/last.zip $H/c512/v2obs/exp_aggro.zip $H/c512/v2obs/exp_cautious.zip $H/c512/v2obs/exp_mirror_a.zip $H/c512/v2obs/exp_mirror_b.zip $H/c512/v2obs/league $H/c512/cand
pack early    $H/w64/v2obs $H/w128/v2obs $H/w256/v2obs $H/w512/v2obs $H/w512b/v2obs $H/h1/snaps $H/h1/last_keep.zip $H/m512/snaps $H/p512 $H/d512 /c/aircombat-ab/e2 /c/aircombat-ab/snap /c/aircombat-ab/bt3
pack legacy   /c/aircombat-rl-private/model /c/aircombat-rl-private/student/runs
echo "$(date +%T) 전부 끝"
