# validation style training -- 3 runs per wave (about 3.8 GB VRAM each on a 16 GB GPU)
$py = "$env:USERPROFILE\.venvs\aircombat-cu\Scripts\python.exe"
$waves = @(@('aggro','cautious','hitrun'), @('turtle','energy','turnfight'), @('headon'))
foreach ($w in $waves) {
  $dl = [DateTimeOffset]::Now.AddMinutes(60).ToUnixTimeSeconds()
  foreach ($st in $w) {
    Start-Process cmd.exe -WorkingDirectory "C:\aircombat-rl-private\student" -ArgumentList '/k', "title VAL_$st & set AIRCOMBAT_REWARD_FILE=C:\aircombat-rl-private\student\val_styles\$st.yaml& set AIRCOMBAT_DEADLINE=$dl& `"$py`" -u gpu\train_gpu.py --seed 0 --resume v2obs --runs-dir C:\aircombat-ab\val\$st --envs 8160 --no-exploiters --steps 50000000000"
    Start-Sleep 20
  }
  Start-Sleep 120
  while ((Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'aircombat-ab\val\' }).Count -gt 0) { Start-Sleep 30 }
  "$(Get-Date -Format HH:mm) wave done: $($w -join ',')" | Out-File -Append C:\aircombat-ab\val\waves.log -Encoding utf8
  Get-CimInstance Win32_Process -Filter "name='cmd.exe'" | Where-Object { $_.CommandLine -match 'VAL_' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
"$(Get-Date -Format HH:mm) all done" | Out-File -Append C:\aircombat-ab\val\waves.log -Encoding utf8
