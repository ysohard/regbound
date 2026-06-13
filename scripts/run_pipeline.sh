#!/usr/bin/env bash

set -euo pipefail

python scripts/train.py "$@"
python scripts/evaluate.py "$@"
python scripts/plot.py "$@"
