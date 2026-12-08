# 착취자 출력층 실험 5 개를 학습 뷰어의 "실험" 목록에 한글 이름으로 (s68 뷰어 폴더의 labs\<이름> -> eh\<실험>\<실험> 정션).
# 학습 폴더가 생기는 대로 잇는다 (차례로 시작하므로 5 개 다 이을 때까지 1 분마다 본다).
$labs = "C:\aircombat-ab\hunt\s68\labs"
New-Item -ItemType Directory -Force $labs | Out-Null
$map = [ordered]@{
  "e1_cont" = "연속조종"; "e2_q27p15" = "중간각추가"; "e3_v20only" = "속도양끝"; "e4_h30v20" = "네칸극단"; "e5_dense" = "촘촘균등"
}
while ($true) {
  $left = 0
  foreach ($k in $map.Keys) {
    $link = Join-Path $labs $map[$k]
    $target = "C:\aircombat-ab\hunt\eh\$k\$k"
    if (Test-Path $link) { continue }
    if (Test-Path (Join-Path $target "run.json")) {
      New-Item -ItemType Junction -Path $link -Target $target | Out-Null
      "$(Get-Date -Format HH:mm:ss) $($map[$k]) -> $target" | Out-File -Append -Encoding utf8 "C:\aircombat-ab\hunt\eh\labs_link.log"
    } else { $left++ }
  }
  if ($left -eq 0) { break }
  Start-Sleep 60
}
