while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { $_.CommandLine -like ('*my_gaunt'+'let.py*') }) { exit 0 } else { exit 1 }"; do sleep 10; done
RUN=v9q EVAL_EVERY_IT=100 EVAL_TIMEOUT=1800 EVAL_PROCS=6 /c/aircombat-ab/hunt/eval_iter.sh /c/aircombat-ab/hunt/v9q v9q
