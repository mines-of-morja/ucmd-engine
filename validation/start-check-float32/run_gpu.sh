#!/usr/bin/env bash
# The start check of a recorded run again, with this checkout's bridge, on the GPU in HIP double (REPORT.md §4).
# A queue command job of about a minute; never by hand:
#   run_gpu.sh RUN_DIR OUT_DIR
# RUN_DIR holds the run.toml whose start check is repeated (read only); OUT_DIR is new. The package is copied, the
# seed kept, so the engine writes the same displaced configuration. 100 steps follow a passed check; they are not a result.
# UCMD: the engine binary (default: this checkout's release build).
# SMOKE=1 SMOKE_BRIDGE=<a venv's ucmd-openmm>: OpenMM's Reference platform, no GPU (plumbing check; no offset there).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$(cd "$HERE/../.." && pwd)"
RUN="$(cd "${1:?run directory with run.toml}" && pwd)"
OUT="${2:?new output directory}"
UCMD="${UCMD:-$ENGINE/target/release/ucmd}"
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 2; }
[ -x "$UCMD" ] || { echo "no engine binary at $UCMD (cargo build --release -p ucmd-cli)" >&2; exit 2; }
[ -z "$(git -C "$ENGINE" status --porcelain -- bridge)" ] || { echo "the bridge in $ENGINE has local changes" >&2; exit 2; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
SYSTEM="$(sed -n 's/^system = "\(.*\)"$/\1/p' "$RUN/run.toml")"
cp -rL "$RUN/$SYSTEM" "$OUT/system.ucsys"
sed -e 's|^system = .*|system = "system.ucsys"|' -e 's/^steps = .*/steps = 100/' -e 's/^every = .*/every = 50/' \
  "$RUN/run.toml" > "$OUT/run.toml"
bridge="$ENGINE/bridge/docker/ucmd-openmm-docker-hip.sh" platform=HIP
[ -z "${SMOKE:-}" ] || { bridge="${SMOKE_BRIDGE:?a venv ucmd-openmm}"; platform=Reference; }
printf '[executables]\nucmd-openmm = "%s"\n\n[backend]\nkind = "openmm"\nplatform = "%s"\nprecision = "double"\n' \
  "$bridge" "$platform" > "$OUT/machine.toml"  # absolute paths, not in git
cd "$OUT"
{ git -C "$ENGINE" rev-parse HEAD; "$UCMD" --version; } | tee versions.txt
UCMD_MACHINE_PROFILE="$OUT/machine.toml" nice -n 10 "$UCMD" run run.toml 2>&1 | tee run.log
