#!/usr/bin/env bash
set -euo pipefail

# MOABB background downloader for DBConformer (exclude MI1 / MI1-7)
# Run with: nohup bash scripts/download_moabb_bg.sh > /tmp/moabb_bg.log 2>&1 &

export MNE_DATA_DIR="${MNE_DATA_DIR:-/root/autodl-tmp/mne_data}"
export MNE_DATA=${MNE_DATA_DIR}

PYTHON=${PYTHON:-}
if [ -z "$PYTHON" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  elif command -v python >/dev/null 2>&1; then
    PYTHON=python
  elif [ -x /root/miniconda3/bin/python3 ]; then
    PYTHON=/root/miniconda3/bin/python3
  elif [ -x /root/miniconda3/bin/python ]; then
    PYTHON=/root/miniconda3/bin/python
  else
    echo "Error: python executable not found." >&2
    exit 1
  fi
fi
MAX_ATTEMPTS=6
BASE_SLEEP=15

cat <<'PY' > /tmp/moabb_bg_download.py
import os
import time
import traceback

from moabb.datasets import (
    BNCI2014_001,
    BNCI2014_002,
    BNCI2014_004,
    BNCI2014_008,
    BNCI2014_009,
    BNCI2015_001,
    BNCI2015_003,
    BNCI2015_004,
)

DATA_DIR = os.environ.get("MNE_DATA_DIR", "/root/autodl-tmp/mne_data")

datasets = [
    ("BNCI2014_001", BNCI2014_001()),
    ("BNCI2014_002", BNCI2014_002()),
    ("BNCI2014_004", BNCI2014_004()),
    ("BNCI2014_008", BNCI2014_008()),
    ("BNCI2014_009", BNCI2014_009()),
    ("BNCI2015_001", BNCI2015_001()),
    ("BNCI2015_003", BNCI2015_003()),
    ("BNCI2015_004", BNCI2015_004()),
]

def dl(name, ds, attempt):
    print(f"\n===== {name} attempt {attempt} =====")
    print(f"download root: {DATA_DIR}")
    ds.download(path=DATA_DIR)
    print(f"[{name}] done\n")


def main():
    max_attempts = int(os.environ.get("MAX_DOWNLOAD_ATTEMPTS", 0))
    base_sleep = int(os.environ.get("BASE_SLEEP_SECONDS", 15))

    # Force non-interactive, resumable-friendly mode.
    # max_attempts=0 means retry indefinitely.
    for name, ds in datasets:
        attempt = 0
        while True:
            attempt += 1
            try:
                dl(name, ds, attempt)
                break
            except Exception as e:
                print(f"{name} failed: {repr(e)}")
                traceback.print_exc()
                if max_attempts and attempt >= max_attempts:
                    print(f"skip {name} after {attempt} retries")
                    break
                wait = base_sleep * attempt
                print(f"sleep {wait}s then retry {name}")
                time.sleep(wait)

if __name__ == '__main__':
    main()
PY

$PYTHON /tmp/moabb_bg_download.py
