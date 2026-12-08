#!/usr/bin/env bash
# End-to-end test WITHOUT ChromHMM: a mock `java` writes ChromHMM-format model files.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); cd "$W"
mkdir bin && cp "$HERE/mock_java" bin/java && chmod +x bin/java && export PATH=$PWD/bin:$PATH
sed 's/^heldout_chromosomes:.*/heldout_chromosomes: [chr5, chr6]/' "$HERE/../config.yaml" > config.yaml
S="python3 $HERE/../chromhmm_ps.py"
$S simulate --n-chrom 6 --bins 30000
$S sweep --K 2 4 7 10 --seeds 1 2 3 4
$S sweep --K 7 --delta 0.1 0.0001 --seeds 1 2
$S evaluate && $S report && echo "OK -> $W/results/report.html"
