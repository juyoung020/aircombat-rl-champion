#!/bin/bash
# 10 분마다 auto_retire.py (11-29)
R=$1
while true; do python /c/aircombat-ab/hunt/tools/auto_retire.py "$R" 1000 0; sleep 600; done
