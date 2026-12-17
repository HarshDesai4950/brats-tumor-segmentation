#!/bin/bash
# Wait for the neighbour-slice 2D training; resume it if it stopped early (up to 3 times); then compare A, B, C.
cd "/home/deep/Desktop/harsh project" || exit 1
log=outputs_compare/automation.txt
say() { echo "$(date '+%F %T') $*" >> "$log"; }
done_epochs() { [ -f outputs_2d_context/log.csv ] && tail -n +2 outputs_2d_context/log.csv | wc -l || echo 0; }
mkdir -p outputs_compare
say "waiting for training (pid $(cat outputs_2d_context/pid.txt))"
while pgrep -f "^.venv/bin/python -u train_2d_context.py" >/dev/null; do sleep 60; done
for try in 1 2 3; do
  [ "$(done_epochs)" -ge 20 ] && break
  say "training stopped after $(done_epochs) rounds: $(tail -n 1 outputs_2d_context/train.txt); waiting 5 min, then resume (try $try)"
  sleep 300
  .venv/bin/python -u train_2d_context.py --resume >> outputs_2d_context/train.txt 2>&1
done
if [ "$(done_epochs)" -lt 20 ]; then say "GAVE UP: training has only $(done_epochs) rounds"; exit 1; fi
say "training complete, comparing A, B, C"
if .venv/bin/python -u compare_options.py > outputs_compare/compare.txt 2>&1; then say "DONE: see outputs_compare/report.md"
else say "COMPARISON FAILED: see outputs_compare/compare.txt"; exit 1; fi
