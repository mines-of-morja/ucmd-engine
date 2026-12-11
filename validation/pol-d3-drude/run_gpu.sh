#!/usr/bin/env bash
# Run a Python script with the bridge of this checkout in the HIP OpenMM image on the GPU, as a
# queue command job (modelled on tools/abinitio/run_gpu.sh of the umbrella repo). Never by hand.
# Devices and image as in bridge/docker/ucmd-openmm-docker.sh. The container is removed when
# this process ends, however it ends.
set -euo pipefail
engine="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="$(cd "$engine/.." && pwd)"
IMAGE="${UCMD_OPENMM_IMAGE:-ucmd-openmm:gfx906-hip}"
args=(--rm -i --init --device /dev/kfd --group-add "$(stat -c %g /dev/kfd)")
for dev in ${UCMD_OPENMM_DEVICES:-/dev/dri/renderD129}; do
  args+=(--device "$dev" --group-add "$(stat -c %g "$dev")")
done
NAME="ucmd-drude-timing-$$-$(date +%s)"
setsid bash -c "while kill -0 $$ 2>/dev/null; do sleep 5; done; docker rm -f $NAME" \
  < /dev/null > /dev/null 2>&1 &
exec docker run "${args[@]}" --name "$NAME" -v "$workspace:$workspace" -w "$PWD" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$engine/bridge/src" \
  -e PYTHONDONTWRITEBYTECODE=1 "$IMAGE" python "$@"
