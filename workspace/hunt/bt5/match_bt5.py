"""교수님 match.py 를 bt5 (student/my_bt5.py 등록) 상대로 -- python match_bt5.py --red <팀폴더> --blue bt5 --n 4 --seed0 4000000"""
import sys, pathlib
STUDENT = pathlib.Path("C:/aircombat-rl-private/student")
WVR = pathlib.Path("C:/aircombat-rl-private/templates/project_wvr")
sys.path.insert(0, str(WVR)); sys.path.insert(1, str(STUDENT))
import my_bt5  # noqa: F401  -- BY_NAME 에 bt5 등록
import my_bt4  # noqa: F401
sys.path.remove(str(STUDENT))
import os; os.chdir(WVR)
import match
sys.exit(match.main(sys.argv[1:]))
