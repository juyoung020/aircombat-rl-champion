H=/c/aircombat-ab/hunt
T=C:/aircombat-rl-private/templates/project_wvr/players
opps=()
for z in /c/aircombat-ab/comp/results/round3.zips/*.zip; do opps+=("$(basename $z .zip)=$z"); done
for z in $H/val_past/*.zip; do opps+=("$(basename $z .zip)=$z"); done
opps+=("bt3=bt3" "bt4=bt4")
for z in $H/x512/rivals/*.zip; do opps+=("고정_$(basename $z .zip)=$z"); done
opps+=("bt2=bt2")
for k in 1 2; do opps+=("재검_연습$k=team:$T/policy_0${k}_share"); done
for rz in $H/recheck/*.zip; do [ -f "$rz" ] && opps+=("재검_$(basename "$rz" .zip)=$rz"); done
for b in $(cat $H/recheck/bots.txt 2>/dev/null); do opps+=("재검_$b=$b"); done
zs=(); for z in $(ls /c/aircombat-wt/valk/student/gpu/val_ref/*.zip | sort); do zs+=("$z"); done
