#!/bin/bash
# 공개 링크 (11-21): Cloudflare 빠른 터널 -> 127.0.0.1:7800 (읽기 전용 뷰어).  공유기 · 방화벽 안 건드림.  창을 닫으면 링크도 사라진다.
# 링크는 x512/tunnel.log 의 trycloudflare.com 줄.  다시 띄우면 주소가 바뀐다.
CF="/c/Users/user one/AppData/Local/Microsoft/WinGet/Packages/Cloudflare.cloudflared_Microsoft.Winget.Source_8wekyb3d8bbwe/cloudflared"
"$CF" tunnel --no-autoupdate --url http://127.0.0.1:7800 > /c/aircombat-ab/hunt/x512/tunnel.log 2>&1
