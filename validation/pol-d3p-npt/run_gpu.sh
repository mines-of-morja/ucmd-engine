#!/usr/bin/env bash
# POL-D3p GPU check (queue command job, ~10 min; never by hand):
#   A. `ucmd run` of npt.toml (NPT, 50 ps) on this worktree's engine binary, handed to this worktree's bridge in the
#      HIP image (double precision: the mixed-precision conformance energy of this box fails, 1.9e-6 > 1e-6,
#      umbrella study 2026-12-12_pol-chain-smoke);
#   B. tensor_precision.py: the pressure tensor of three configurations in HIP double and mixed precision.
#   run_gpu.sh RUN_DIR      RUN_DIR (on the ext4 disk) holds system.ucsys; outputs go there.
# POLNPT_SMOKE=1: 20 steps on OpenMM's CPU platform with the venv's bridge, no GPU (plumbing check).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$(cd "$HERE/../.." && pwd)"
W="$(cd "$ENGINE/.." && pwd)"
RUN="$(cd "${1:?run directory with system.ucsys}" && pwd)"
IMAGE=ucmd-openmm:gfx906-hip
DEV="${UCMD_OPENMM_DEVICES:-/dev/dri/renderD129}"
UCMD="${UCMD:-$ENGINE/target/release/ucmd}"
PROFILE="$RUN/machine.toml"   # generated here, absolute paths, not in git
printf '[executables]\nucmd-openmm = "%s"\n\n[backend]\nkind = "openmm"\nplatform = "HIP"\nprecision = "double"\n' \
  "$ENGINE/bridge/docker/ucmd-openmm-docker-hip.sh" > "$PROFILE"
cp "$HERE/npt.toml" "$RUN/run.toml"
if [ -n "${POLNPT_SMOKE:-}" ]; then
  printf '[executables]\nucmd-openmm = "%s"\n\n[backend]\nkind = "openmm"\nplatform = "CPU"\nprecision = "double"\n' \
    "${POLNPT_BRIDGE:?the venv ucmd-openmm}" > "$PROFILE"
  sed -i 's/^steps = 50000/steps = 20/; s/^every = 100$/every = 10/; s/^every = 5000$/every = 10/' "$RUN/run.toml"
fi
cd "$RUN"
echo "== A. NPT ($(date -Is))"
UCMD_MACHINE_PROFILE="$PROFILE" nice -n 10 "$UCMD" run run.toml
[ -n "${POLNPT_SMOKE:-}" ] && exit 0
echo "== B. tensor precision ($(date -Is))"
NAME="ucmd-polnpt-$$-$(date +%s)"
setsid bash -c "while kill -0 $$ 2>/dev/null; do sleep 5; done; docker rm -f $NAME" < /dev/null > /dev/null 2>&1 &
docker run --rm --init --name "$NAME" --device /dev/kfd --group-add "$(stat -c %g /dev/kfd)" \
  --device "$DEV" --group-add "$(stat -c %g "$DEV")" -v "$W:$W" -v "$RUN:$RUN" -w "$RUN" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$ENGINE/bridge/src" -e PYTHONDONTWRITEBYTECODE=1 \
  "$IMAGE" python "$HERE/tensor_precision.py" "$RUN/system.ucsys" "$RUN/precision"
echo "== done ($(date -Is))"
