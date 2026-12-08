@echo off
rem Dashboard window.
rem
rem ASCII ONLY.  cmd reads .cmd files in the console codepage (949 here), not UTF-8,
rem so any Korean byte - even inside rem - can split a line and run garbage as a
rem command.  Checked by gpu/guards.py [10].  All logic lives in my_run.py.
rem
rem Uses the venv python first.  Plain `python` on PATH is a system python
rem without torch here, and training would die silently.
title VIEWER
cd /d %~dp0
set "PY=%USERPROFILE%\.venvs\aircombat-cu\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -u my_run.py --viewer %*
