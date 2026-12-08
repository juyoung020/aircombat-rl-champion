#!/bin/bash
# v10pbt 검증 루프 (v10 과 같은 상대 44 개, 200 이터마다).  멈추기: v10pbt/STOP_EVAL
RUN=v10pbt EVAL_EVERY_IT=200 EVAL_TIMEOUT=2400 EVAL_PROCS=6 /c/aircombat-ab/hunt/eval_iter.sh /c/aircombat-ab/hunt/v10pbt v10pbt
