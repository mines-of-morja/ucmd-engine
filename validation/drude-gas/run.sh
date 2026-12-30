#!/usr/bin/env bash
# The gas phase of a Drude package (umbrella ADR 0032 draft): ⟨U_gas⟩ of one molecule with
# Born–Oppenheimer Drude dynamics, `ucmd run` with the machine-profile key
# `[backend] drude_dynamics = "scf"`. CPU only (OpenMM's Reference platform, one core per run).
#
# Cases (each a single molecule, non-periodic, no cutoff, direct Coulomb, Langevin BAOAB at 1 fs,
# friction 5 ps⁻¹, 298.15 K: the protocol of the umbrella's fixed-charge gas phase, ADR 0017/0020):
#   emc-fixed  the fixed-charge EMC gas package of studies/2026-11-27_emc-dhvap-baseline. Its CPU
#              engine result is -21.84 ± 0.03 kJ/mol (3 × 10 ns); the same number through the
#              Born–Oppenheimer path checks that path where it must change nothing.
#   emc-r0     the first molecule of C0's polarizable EMC box (studies/2026-12-12_pol-c0-neat-r0,
#              OPLS&Pol, 15 atoms + 7 Drude particles): C0's missing ⟨U_gas⟩.
#   dmc-r0     the same for DMC (12 atoms + 6 Drude particles).
#
# Usage, from anywhere:
#   validation/drude-gas/run.sh UMBRELLA OUT [NS] [SEEDS] [CASE ...]
#     UMBRELLA  the UnitcellMD workspace; packages are read from its studies/, never written
#     OUT       a directory for the runs (created; an existing run directory is not overwritten)
#     NS        nanoseconds per run (default 10; 1 fs steps, so 0.001 is one step)
#     SEEDS     runs per case, seeds 1..SEEDS (default 3)
#     CASE      emc-fixed, emc-r0, dmc-r0 (default all three)
# Environment:
#   UCMD        the engine binary built from this branch (default: target/release/ucmd here)
#   PYTHON      the bridge's Python (OpenMM 8.6.1, NumPy); default UMBRELLA/ucmd-engine/bridge/.venv
#   JOBS        runs at the same time (default: all of them; each uses one core)
# Then: $PYTHON validation/drude-gas/analyze.py OUT --reference emc-fixed=-21.84,0.03
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
engine=$(cd "$here/../.." && pwd)
umbrella=$(cd "${1:?usage: run.sh UMBRELLA OUT [NS] [SEEDS] [CASE ...]}" && pwd)
out=${2:?usage: run.sh UMBRELLA OUT [NS] [SEEDS] [CASE ...]}
ns=${3:-10}
seeds=${4:-3}
shift $(( $# < 4 ? $# : 4 ))
cases=("$@")
[ ${#cases[@]} -gt 0 ] || cases=(emc-fixed emc-r0 dmc-r0)
ucmd=${UCMD:-$engine/target/release/ucmd}
python=${PYTHON:-$umbrella/ucmd-engine/bridge/.venv/bin/python}
bridge_exe=$(dirname "$python")/ucmd-openmm

# This branch's bridge, ahead of any editable install of another checkout. Every run checks that
# the bridge it starts has the option: an older bridge would refuse the [drude] table of a
# Langevin run, and the fixed-charge case would run without the option it is meant to test.
export PYTHONPATH="$engine/bridge/src${PYTHONPATH:+:$PYTHONPATH}"
"$python" -c "import ucmd_bridge.drude_scf, sys; f = ucmd_bridge.drude_scf.__file__; \
sys.exit(0 if f.startswith('$engine/') else f'bridge from {f}, not from $engine')"
"$ucmd" --version

steps=$(awk -v n="$ns" 'BEGIN { printf "%d", n * 1000000 }')
mkdir -p "$out"
out=$(cd "$out" && pwd)

# The package of a case, made once into OUT/packages (gas_package.py: first molecule, centred).
package() {
    local case=$1 pkg="$out/packages/$1.ucsys"
    if [ ! -d "$pkg" ]; then
        mkdir -p "$out/packages"
        case $case in
            emc-fixed) cp -r "$umbrella/studies/2026-11-27_emc-dhvap-baseline/packages/emc_gas_s1.ucsys" "$pkg" ;;
            emc-r0) "$python" "$here/gas_package.py" "$umbrella/studies/2026-12-12_pol-c0-neat-r0/packages/emc_200.ucsys" "$pkg" ;;
            dmc-r0) "$python" "$here/gas_package.py" "$umbrella/studies/2026-12-12_pol-c0-neat-r0/packages/dmc_200.ucsys" "$pkg" ;;
            *) echo "unknown case $case" >&2; exit 2 ;;
        esac
        "$ucmd" check "$pkg"
    fi
    echo "$pkg"
}

# One run directory: run.toml, the machine profile with the Born–Oppenheimer key, the package.
prepare() {
    local case=$1 seed=$2 dir="$out/$1/s$2" pkg
    pkg=$(package "$case" | tail -1)
    if [ -e "$dir" ]; then
        echo "$dir exists, kept" >&2
        return
    fi
    mkdir -p "$dir"
    ln -s "$pkg" "$dir/system.ucsys"
    local spec='0.1.0' drude=''
    if [ "$case" != emc-fixed ]; then
        # spec 0.2.0 requires these two keys with a Langevin thermostat; Born–Oppenheimer dynamics
        # has no Drude thermostat and does not use them (the run log and the provenance say so)
        spec='0.2.0'
        drude=$'\n[drude]\ntemperature_K = 1.0\nfriction_per_ps = 20.0\n'
    fi
    cat > "$dir/run.toml" <<EOF
spec_version = "$spec"
system = "system.ucsys"
title = "drude gas phase (ADR 0032 draft): $case, seed $seed"

[run]
integrator = "langevin-baoab"
timestep_fs = 1.0
steps = $steps
seed = $seed

[velocities]
generate = "maxwell-boltzmann"
temperature_K = 298.15

[thermostat]
kind = "langevin"
temperature_K = 298.15
friction_per_ps = 5.0
$drude
[[providers]]
kind = "force-field"
coulomb = "direct"

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 100

[output.checkpoint]
file = "checkpoint.ucchk"
every = 1000000
EOF
    cat > "$dir/machine.toml" <<EOF
[executables]
ucmd-openmm = "$bridge_exe"

[backend]
kind = "openmm"
platform = "Reference"
precision = "double"
drude_dynamics = "scf"
EOF
    echo "$dir"
}

# One run: from its checkpoint if there is one (a stopped job continues where it stopped).
run_one() {
    local dir=$1 restart=()
    [ -f "$dir/out/checkpoint.ucchk" ] && restart=(--restart out/checkpoint.ucchk)
    if [ -f "$dir/done" ]; then
        echo "$dir done before, skipped"
        return
    fi
    (cd "$dir" && UCMD_MACHINE_PROFILE="$dir/machine.toml" "$ucmd" run run.toml "${restart[@]}" \
        >> run.log 2>&1) && touch "$dir/done" && echo "$dir done" || { echo "$dir FAILED (run.log)"; return 1; }
}
export -f run_one
export ucmd

dirs=()
for case in "${cases[@]}"; do
    for seed in $(seq 1 "$seeds"); do
        prepare "$case" "$seed" > /dev/null
        dirs+=("$out/$case/s$seed")
    done
done
printf '%s\n' "${dirs[@]}" | xargs -P "${JOBS:-${#dirs[@]}}" -I{} bash -c 'run_one "$@"' _ {}
