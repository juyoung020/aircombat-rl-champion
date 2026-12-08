#!/bin/bash
# 교수님 원본 (upstream inmo-jang/aircombat-rl main) 을 새로 받아 새 venv 에 깔고 D52 제출 zip 을 그대로 넣어 돌린다 (12-03 사용자 "우리 베이스 말고 새로 깔아서")
set -e; cd /c/aircombat-fresh
rm -rf src venv; mkdir src
gh api repos/inmo-jang/aircombat-rl/tarball/main > up.tgz; tar -xzf up.tgz -C src --strip-components=1; rm up.tgz
echo "== 원본 받음 $(date +%T)"; ls src
"/c/Users/user one/AppData/Roaming/uv/python/cpython-3.11-windows-x86_64-none/python.exe" -m venv venv; V=venv/Scripts/python.exe
$V -m pip install -q --upgrade pip
[ -f src/requirements.txt ] && $V -m pip install -q -r src/requirements.txt
[ -f src/pyproject.toml -o -f src/setup.py ] && $V -m pip install -q -e src
$V -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
echo "== 설치 끝 $(date +%T)"; $V -m pip list 2>/dev/null | grep -iE "torch|numpy|gymnasium|jsbsim|stable" 
W=$(dirname $(find src -name match.py | head -1)); echo "match.py 위치 $W"
rm -rf $W/players/2024130045_JuyoungKim; mkdir -p $W/players
$V -c "import zipfile; zipfile.ZipFile(r'C:/aircombat-ab/submit_hybD52/2024130045_JuyoungKim.zip').extractall(r'$W/players')"
ls $W/players
cp /c/aircombat-fresh/probe.py $W/
cd $W
for o in ace pursuit lead circler evader; do echo "== $o"; PYTHONUTF8=1 ../../venv/Scripts/python.exe probe.py $o 2>&1 | tail -14; done
