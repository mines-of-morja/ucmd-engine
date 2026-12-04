#!/usr/bin/env bash
# V-1 GPU validation (queue command job, about 1.7 h; design docs/design/V-1-viscosity-gpu.md):
#   A. single points on HIP (mixed, double) and on OpenMM's CPU platform, against the CPU engine
#      (states made by `single_points.py prepare` on the host, in out/<name>/);
#   B. every-step tensor runs of pure EMC (40 ps) and the 1 M box (25 ps): the sampling interval;
#   C. Green–Kubo run of SPC/Fw at Wu 2006's conditions (NVT, 300.2 K, 1.012 g/cm³, 1 fs,
#      tensor every 4 steps, up to 2 ns, stopped gracefully after 75 min).
# Uses this worktree's engine binary and bridge source in the image ucmd-openmm:gfx906-hip.
#   bash ucmd-engine-visc/validation/v1-pressure-tensor/run_gpu.sh    (from the UnitcellMD root)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$(cd "$HERE/../.." && pwd)"
W="$(cd "$ENGINE/.." && pwd)"
OUT="$HERE/out"
IMAGE=ucmd-openmm:gfx906-hip
DEV="${UCMD_OPENMM_DEVICES:-/dev/dri/renderD129}"
UCMD="$ENGINE/target/release/ucmd"
mkdir -p "$OUT"
PROFILE="$OUT/machine-hip-mixed.toml"   # generated here, absolute paths, not in git
cat > "$PROFILE" <<TOML
[executables]
ucmd-openmm = "$ENGINE/bridge/docker/ucmd-openmm-docker-hip.sh"

[backend]
kind = "openmm"
platform = "HIP"
precision = "mixed"
TOML
SMOKE="${V1_SMOKE:-}"   # V1_SMOKE=1: a few steps on OpenMM's CPU platform, no GPU (plumbing check)
if [ -n "$SMOKE" ]; then
  OUT="$HERE/out/smoke"; mkdir -p "$OUT"
  PROFILE="$OUT/machine-cpu-smoke.toml"
  printf '[executables]\nucmd-openmm = "%s"\n\n[backend]\nkind = "openmm"\nplatform = "CPU"\nprecision = "double"\n' \
    "$ENGINE/bridge/.venv/bin/ucmd-openmm" > "$PROFILE"
fi

dock() {  # python in the image with this worktree's bridge
  docker run --rm --init --device /dev/kfd --group-add "$(stat -c %g /dev/kfd)" \
    --device "$DEV" --group-add "$(stat -c %g "$DEV")" -v "$W:$W" -w "$HERE" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$ENGINE/bridge/src" \
    --entrypoint python "$IMAGE" "$@"
}

echo "== A. single points $(date -Is)"
[ -n "$SMOKE" ] || for name in water m1_1M emc; do
  for prec in mixed double; do
    dock single_points.py bridge "$name" --out "$OUT" --platform HIP --precision "$prec" --calls 10 \
      || echo "single point $name $prec: failed (the runs below go on)"
  done
done
[ -n "$SMOKE" ] || dock single_points.py bridge water --out "$OUT" --platform CPU --precision double --calls 2 \
  || echo "single point water CPU: failed"

steps() { if [ -n "$SMOKE" ]; then echo "$2"; else echo "$1"; fi; }

run_case() {  # name package temperature steps every seconds diagnostics provider-run.toml
  local name=$1 pkg=$2 temp=$3 steps=$4 every=$5 seconds=$6 diag=${7:-}
  local d="$OUT/run_$name"
  rm -rf "$d"; mkdir -p "$d"
  cp -r "$pkg" "$d/system.ucsys"
  local velocities=""
  if [ ! -f "$d/system.ucsys/velocities.npy" ]; then
    velocities=$'[velocities]\ngenerate = "maxwell-boltzmann"\ntemperature_K = '"$temp"$'\n'
  fi
  cat > "$d/run.toml" <<TOML
spec_version = "0.1.1"
system = "system.ucsys"
title = "V-1 GPU validation: $name"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = $steps
seed = 20261128

$velocities
[momentum]
remove_com_every = 100

[thermostat]
kind = "nose-hoover-chain"
temperature_K = $temp
tau_ps = 1.0
chain_length = 3

$(python3 -c "import json,tomllib,sys; p=tomllib.load(open(sys.argv[1],'rb'))['providers'][0]; print('[[providers]]'); [print(f'{k} = {json.dumps(v)}') for k,v in p.items()]" "$8")

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = $every
pressure_tensor = true

[output.trajectory]
file = "trajectory.h5"
every = 10000
precision = "float32"

[output.checkpoint]
file = "checkpoint.ucchk"
every = 100000
TOML
  echo "== $name $(date -Is)"
  (cd "$d" && env UCMD_MACHINE_PROFILE="$PROFILE" ${diag:+UCMD_BRIDGE_TENSOR_DIAGNOSTICS="$d/out/diagnostics.tsv"} \
     timeout --signal=TERM --kill-after=120 "$seconds" "$UCMD" run run.toml > run.log 2>&1) || \
     echo "$name: exit $? (124/143 = stopped by the time limit, the outputs up to there are kept)"
  tail -3 "$d/run.log"
}

echo "== B. sampling interval (tensor every step)"
run_case emc_every1 "$HERE/out/emc/state.ucsys" 298.15 "$(steps 40000 20)" 1 900 "" "$W/studies/2026-11-25_timestep-emc-1fs/runs/emc_500_s1/T25C/run.toml"
run_case m1_every1 "$HERE/out/m1_1M/state.ucsys" 293.15 "$(steps 25000 10)" 1 600 "" "$W/studies/2026-11-25_timestep-1M-0p5fs/runs/base_s1/T20C/run.toml"

echo "== C. Green–Kubo SPC/Fw (Wu 2006 conditions)"
run_case water_gk "$W/studies/2026-11-20_water-spcfw-viscosity-cpu/systems/spcfw_512/minimized.ucsys" \
  300.2 "$(steps 2000000 40)" 4 4500 diag "$W/studies/2026-11-20_water-spcfw-viscosity-cpu/runs/spcfw_512/T27.05C/run.toml"
echo "== done $(date -Is)"
