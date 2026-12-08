#!/bin/bash
# 모델 자동 보관 (11-25 사용자: "착취자들도 갱신될 때마다 다 올리자, 자동으로").
# 1 시간마다 새로 생기거나 바뀐 모델 파일을 모아 tar 하나로 aircombat-rl-private 릴리스 auto-models-<YYYYMM> 에 올린다.
#   대상: v9q 스냅샷 · 본체 last · 착취자 5 명 (바뀔 때마다, 이터를 이름에 붙여) · 리그의 착취자 사본(expsnap) · 라이벌 · 재검증 · 보상 설정
#   이미 올린 것은 sha1 로 기억한다 (hunt/auto_release_index.txt).  멈추기: hunt/STOP_AUTOREL
REPO=juyoung020/aircombat-rl-private; H=/c/aircombat-ab/hunt; IDX=$H/auto_release_index.txt; T=/c/aircombat-ab/_autorel; mkdir -p $T; touch $IDX
while [ ! -f $H/STOP_AUTOREL ]; do
  TAG=auto-models-$(date +%Y%m)
  gh release view $TAG -R $REPO >/dev/null 2>&1 || gh release create $TAG -R $REPO --title "모델 자동 보관 $(date +%Y-%m)" --notes "1 시간마다 새 · 바뀐 모델 묶음.  복원: tar xf <묶음>.tar -C /  (경로는 /c/... 기준, 착취자는 <이름>@it<이터>.zip 사본)" >/dev/null
  B=$(date +%m%d_%H%M); S=$T/stage_$B; rm -rf $S; mkdir -p $S; : > $T/new_$B.txt
  add() {  # 파일, 보관 이름(경로)
    local f=$1 dst=$2 h; [ -f "$f" ] || return
    h=$(sha1sum "$f" | cut -c1-40); grep -q "$h" $IDX && return
    mkdir -p "$(dirname "$S/$dst")"; cp "$f" "$S/$dst" && echo "$h $dst" >> $T/new_$B.txt
  }
  for RN in v9q v10 v10pbt k66; do   # 실행 폴더 hunt/<RN>, 실행 이름 <RN> (11-26 v10 추가)
    RD=$H/$RN/$RN; [ -d $RD ] || continue
    it=$(grep -o '"iters": *[0-9]*' $RD/last.json 2>/dev/null | grep -o '[0-9]*$')
    for f in $H/$RN/snaps/*.zip; do add "$f" "${f#/}"; done
    for f in $RD/exp_*.zip $RD/last.zip; do n=$(basename $f .zip); add "$f" "c/aircombat-ab/hunt/$RN/$RN/history/${n}@it${it}.zip"; done
    for f in $RD/league/*.pt; do add "$f" "${f#/}"; done
    for f in $H/$RN/train.sh $H/$RN/eval.sh $H/$RN/exploiters.yaml $RD/league.json; do add "$f" "${f#/}"; done
  done
  for f in $H/x512/rivals/*.zip $H/recheck/*.zip $H/val_past/*.zip $H/val_past/to_train/*.zip; do add "$f" "${f#/}"; done
  for f in $H/reward_v10/*.py $H/reward_v10/*.yaml ; do add "$f" "${f#/}"; done
  n=$(wc -l < $T/new_$B.txt)
  if [ "$n" -gt 0 ]; then
    cp $T/new_$B.txt $S/MANIFEST_$B.txt
    ( cd $S && tar cf $T/models_$B.tar . ) && split -b 1900m -d $T/models_$B.tar $T/models_$B.tar.part_ && rm -f $T/models_$B.tar
    ok=1
    for p in $T/models_$B.tar.part_*; do
      up=0; for k in 1 2 3; do gh release upload $TAG "$p" -R $REPO --clobber >/dev/null 2>&1 && { up=1; break; }; sleep 60; done
      [ $up = 1 ] || ok=0; rm -f "$p"
    done
    [ $ok = 1 ] && cat $T/new_$B.txt >> $IDX
    echo "$(date '+%m-%d %H:%M') $n 파일 올림 ($([ $ok = 1 ] && echo 성공 || echo 실패, 다음에 다시))"
  else
    echo "$(date '+%m-%d %H:%M') 새 파일 없음"
  fi
  rm -rf $S $T/new_$B.txt
  sleep 3600
done
