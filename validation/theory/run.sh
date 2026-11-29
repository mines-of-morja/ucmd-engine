#!/bin/sh
# Compare docs/theory.md with the release binary. PYTHON must have NumPy. About a minute.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
rm -rf "$here/out"
mkdir -p "$here/out"
"$python" "$here/check.py" "$here/../../target/release/ucmd" "$here/out" | tee "$here/out/check.txt"
