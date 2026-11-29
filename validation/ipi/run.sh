#!/bin/sh
# The i-PI provider against ASE's SocketClient. PYTHON must have ASE (3.29) and NumPy; the
# release binary must be built. About a minute.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
spec=${UCMD_SPEC_DIR:-"$here/../../../spec"}
rm -rf "$here/out"
mkdir -p "$here/out"
status=0
"$python" "$here/check.py" "$here/../../target/release/ucmd" "$spec" "$here/out" \
    >"$here/out/check.txt" || status=$?
cat "$here/out/check.txt"
exit $status
