#!/bin/bash
# Repeats all checks, tables and figures of the paper from the stored data.
set -e
cd "$(dirname "$0")"
for script in theory.check_equations theory.leak_table theory.leak_zeros theory.check_theorem \
              analysis.memory3 analysis.variations analysis.longer_memory analysis.counting; do
    echo "$script"
    python3 -m $script > results/${script#*.}.txt
done
echo "analysis.figures"
python3 -m analysis.figures
