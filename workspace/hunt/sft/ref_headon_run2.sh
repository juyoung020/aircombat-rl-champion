#!/bin/bash
H=/c/aircombat-ab/hunt/sft
for x in "ad2800 C:/aircombat-ab/hunt/legend/s68ad_it2800.zip" "ad2700 C:/aircombat-ab/hunt/legend/s68ad_it2700.zip"; do
  set -- $x; [ -f $H/ref_headon/$1.pt ] && continue
  bash $H/ref_headon.sh s68 $H/ref_headon/$1.pt $2
done
echo "== 끝 $(date +%T)"
