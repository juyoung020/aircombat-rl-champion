cd /c/aircombat-ab/bt2
export FAST2_EXTRA="new=C:/aircombat-ab/hunt/v9q/snaps/v9q_it49380.zip;a=C:/aircombat-ab/hunt/v9q/snaps/v9q_it48380.zip;c=C:/aircombat-ab/hunt/v9q/snaps/v9q_it43980.zip" FAST2_PROCS=6 TICK=1 BOT=dv PYTHONIOENCODING=utf-8
"/c/Users/user one/.venvs/aircombat/Scripts/python.exe" -u es2.py hunt3.json 8 6 70 hunt3.out.json 2>&1 | grep -v "JSBSim\|^\s*$\|JSBSim-ML" > hunt3.log
echo 끝 >> hunt3.log
