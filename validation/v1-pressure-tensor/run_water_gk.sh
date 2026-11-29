#!/usr/bin/env bash
# V-1, criterion 4 (design §7): Green–Kubo η of SPC/Fw at Wu 2006's conditions on the GPU, queue command job.
#   bash ucmd-engine-visc/validation/v1-pressure-tensor/run_water_gk.sh [final]    (from the UnitcellMD root)
# NVT 300.2 K at 1.012 g/cm³ (512 molecules, the CPU validation's package), Nosé–Hoover chain τ 1 ps, 1 fs, 1.5 ns,
# the tensor every 4 fs with the validation side file. HIP *double* precision: in mixed precision this package fails
# the model-identity check (energy 1.1e-6 relative against 1e-6, job 5487), and ADR 0012 runs validations in double.
# 4 fs for water rests on water's own CPU series (2, 4, 6 fs equal to 0.2 %, REPORT §4).
# Each job stops gracefully after LIMIT_S; submit it again and it continues from the checkpoint. When the run is
# complete, gpu_report.py judges it and the job fails if the criterion fails, so that jobs queued --after it wait.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$(cd "$HERE/../.." && pwd)"
W="$(cd "$ENGINE/.." && pwd)"
LIMIT_S=${LIMIT_S:-6600}
STEPS=1500000
d="$HERE/out/run_water_gk_double"
mkdir -p "$d"
if [ -n "$(git -C "$ENGINE" status --porcelain -- bridge crates)" ]; then
  echo "the engine worktree has uncommitted changes in bridge/ or crates/; refusing to run" >&2
  exit 2
fi
[ -d "$d/system.ucsys" ] || cp -r "$W/studies/2026-11-20_water-spcfw-viscosity-cpu/systems/spcfw_512/minimized.ucsys" "$d/system.ucsys"
cat > "$d/run.toml" <<'TOML'
spec_version = "0.1.1"
system = "system.ucsys"
title = "V-1 GPU validation: SPC/Fw Green-Kubo at Wu 2006 conditions (double)"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = 1500000
seed = 20261129

[velocities]
generate = "maxwell-boltzmann"
temperature_K = 300.2

[momentum]
remove_com_every = 100

[thermostat]
kind = "nose-hoover-chain"
temperature_K = 300.2
tau_ps = 1.0
chain_length = 3

[[providers]]
kind = "force-field"
cutoff_nm = 0.9
coulomb = "pme"
ewald_tolerance = 1e-06
dispersion_correction = true

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 4
pressure_tensor = true

[output.trajectory]
file = "trajectory.h5"
every = 10000
precision = "float32"

[output.checkpoint]
file = "checkpoint.ucchk"
every = 50000
TOML
cat > "$d/machine.toml" <<TOML
[executables]
ucmd-openmm = "$ENGINE/bridge/docker/ucmd-openmm-docker-hip.sh"

[backend]
kind = "openmm"
platform = "HIP"
precision = "double"
TOML
git -C "$ENGINE" rev-parse HEAD >> "$d/engine_commits.txt"
args=()
[ -f "$d/out/checkpoint.ucchk" ] && args=(--restart out/checkpoint.ucchk)
echo "water_gk_double: $(date -Is) start ${args[*]:-fresh}"
status=0
(cd "$d" && UCMD_MACHINE_PROFILE="$d/machine.toml" UCMD_BRIDGE_TENSOR_DIAGNOSTICS="$d/out/diagnostics.tsv" \
  timeout --signal=TERM --kill-after=180 "$LIMIT_S" "$ENGINE/target/release/ucmd" run run.toml "${args[@]}" \
  >> run.log 2>&1) || status=$?
tail -3 "$d/run.log"
last=$(tail -1 "$d/out/thermo.tsv" 2>/dev/null | cut -f1)
echo "water_gk_double: $(date -Is) exit $status, last step ${last:-none} of $STEPS"
if [ "${last:-0}" -lt "$STEPS" ]; then
  if [ "$status" -eq 124 ] || [ "$status" -eq 143 ]; then
    echo "stopped at the time limit; submit again to continue"
    # the last planned part ("final") must finish the run, or the study jobs queued after it would start unjudged
    [ "${1:-}" = final ] && { echo "the final part ended before the run was complete" >&2; exit 4; }
    exit 0
  fi
  echo "the run failed (exit $status); see $d/run.log" >&2
  exit "${status:-1}"
fi
"$W/ucmd-analysis/.venv/bin/python" "$HERE/gpu_report.py" --dir "$HERE/out" --out "$HERE/out/gpu_report.json" > /dev/null
python3 - "$HERE/out/gpu_report.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["C_water_gk"]
print(json.dumps(c, indent=1))
sys.exit(0 if c.get("pass_wu") and c.get("pass_cpu") else 3)
PY
