while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { $_.CommandLine -like ('*my_gaunt'+'let.py*hunt/v10*') }) { exit 0 } else { exit 1 }"; do sleep 10; done
bash /c/aircombat-ab/hunt/v10/eval.sh
