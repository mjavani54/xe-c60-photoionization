#!/usr/bin/env bash
# Repeat the whole study. Run from study/ :  ./run_all.sh            all steps, in order
#                                            ./run_all.sh levels     one step
# Steps: classical totals quantum register route1 route3 levels shots spsa_many route2c tables figures
# New tables go to results_new/ and new figures to figures_new/; raw results in data/ are overwritten.
set -euo pipefail
cd "$(dirname "$0")"; PY=${PYTHON:-python}; mkdir -p data
SYSTEMS=(Xe Xe+ Xe@C60 Xe+@C60 Xe@C60+)
step() { case $1 in
  classical) $PY code/run_classical.py ;;
  totals)    $PY code/totals.py Xe Xe+ Xe@C60 Xe+@C60 C60 ;;
  quantum)   for s in "${SYSTEMS[@]}"; do case $s in Xe|Xe@C60) $PY code/run_quantum.py "$s" noise ;; *) $PY code/run_quantum.py "$s" ;; esac; done ;;
  register)  $PY code/register_size.py ;;
  route1)    $PY code/route1_vqe.py ;;
  route3)    $PY code/route3_qeom.py ;;
  levels)    $PY code/levels.py "${SYSTEMS[@]}" Xe_nr Xe@C60_nr ;;
  shots)     for c in "Xe 5p3/2" "Xe 4d5/2" "Xe+ 5p3/2" "Xe@C60 5p3/2" "Xe+@C60 5p3/2" "Xe@C60 5p3/2 shift 3" "Xe+@C60 5p3/2 shift 3"; do $PY code/levels_shots.py "$c"; done
             for c in "Xe 5p3/2" "Xe 4d5/2" "Xe+ 5p3/2" "Xe@C60 5p3/2" "Xe+@C60 5p3/2"; do $PY code/levels_shots_warm.py "$c"; done ;;
  spsa_many) $PY code/spsa_many.py 200 ;;
  route2c)   for s in Xe Xe+ Xe@C60 Xe+@C60; do $PY code/route2c.py "$s" 5; done; $PY code/route2c_seeds.py ;;
  tables)    $PY code/export_tables.py ;;
  figures)   $PY code/figures.py ;;
  *) echo "unknown step: $1" >&2; exit 2 ;;
esac; }
for s in "${@:-classical totals quantum register route1 route3 levels shots spsa_many route2c tables figures}"; do for t in $s; do echo "== $t"; t0=$SECONDS; step "$t"; echo "== $t done in $((SECONDS-t0)) s"; done; done
