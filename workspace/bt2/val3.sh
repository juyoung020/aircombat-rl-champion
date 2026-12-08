cd /c/aircombat-ab/bt2
S=C:/aircombat-ab/hunt/v9q/snaps
export FAST2_EXTRA="n50500=$S/v9q_it50500.zip;n49380=$S/v9q_it49380.zip;n48380=$S/v9q_it48380.zip;n43980=$S/v9q_it43980.zip" FAST2_PROCS=6 BOT=dv PYTHONIOENCODING=utf-8
"/c/Users/user one/.venvs/aircombat/Scripts/python.exe" -u cat1.py "$(cat hunt3.final.json)" n50500,n49380,n48380,n43980 10 90000 2>&1 | grep -v "JSBSim\|^\s*$" > hunt3.val.log
echo 끝 >> hunt3.val.log
