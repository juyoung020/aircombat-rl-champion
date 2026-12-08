cd /c/aircombat-ab/bt2
export FAST2_EXTRA="a=C:/aircombat-ab/hunt/v9q/snaps/v9q_it48380.zip;b=C:/aircombat-ab/hunt/v9q/snaps/v9q_it47910.zip" FAST2_PROCS=6 TICK=1 BOT=dv PYTHONIOENCODING=utf-8
"/c/Users/user one/.venvs/aircombat/Scripts/python.exe" -u es2.py hunt2.json 12 6 70 hunt2.out.json 2>&1 | grep -v "JSBSim\|^\s*$\|JSBSim-ML" > hunt2.log
echo 끝 >> hunt2.log
