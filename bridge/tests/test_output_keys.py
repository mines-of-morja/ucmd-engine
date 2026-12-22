"""The outputs a run.toml asks for: the backend writes each of them or refuses the run.

UnitcellMD#117: a bridge that did not know `[output.trajectory] velocities` and `forces` ran
`velocities = true` to the end with exit status 0 and wrote a trajectory without them. `ucmd`
checks run.toml against its own spec version, and the bridge may come from another build (the
machine profile names it), so the bridge checks the output keys itself: a key it does not write
is refused (E_UNSUPPORTED), never ignored (invariant 7).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ucmd_bridge.openmm_backend import OUTPUT_KEYS, ConfigError, read_plan

ENGINE = Path(__file__).resolve().parents[2]
SPEC = Path(os.environ.get("UCMD_SPEC_DIR", ENGINE.parent / "spec"))

# every output key of the spec (run-config.md [output]) with a value the backend accepts
EVERY_OUTPUT = """\
spec_version = "0.1.3"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 2.0
steps = 10
seed = 1

[thermostat]
kind = "nose-hoover-chain"
temperature_K = 300.0
tau_ps = 0.5

[[providers]]
kind = "force-field"
cutoff_nm = 0.9

[output]
directory = "out"

[output.trajectory]
file = "trajectory.h5"
every = 5
velocities = true
forces = true
precision = "float32"

[output.thermo]
file = "thermo.tsv"
every = 1
pressure_tensor = true
pressure_molecular = true

[output.checkpoint]
file = "checkpoint.ucchk"
every = 10
"""


def plan_of(tmp: Path, text: str):
    path = tmp / "run.toml"
    path.write_text(text)
    return read_plan(path)


def test_every_output_of_the_spec_is_accepted(tmp_path: Path) -> None:
    plan = plan_of(tmp_path, EVERY_OUTPUT)
    assert plan.trajectory["velocities"] and plan.trajectory["forces"]
    assert plan.thermo["pressure_tensor"] and plan.thermo["pressure_molecular"]


@pytest.mark.parametrize(
    ("after", "line", "named"),
    [
        ('precision = "float32"\n', 'selection = "solvent"\n', "[output.trajectory] selection"),
        ("pressure_molecular = true\n", "heat_flux = true\n", "[output.thermo] heat_flux"),
        ("every = 10\n", "keep = 3\n", "[output.checkpoint] keep"),
        ('directory = "out"\n', "compress = true\n", "[output] compress"),
        ('directory = "out"\n', '\n[output.rdf]\nfile = "g.tsv"\nevery = 10\n', "[output] rdf"),
    ],
)
def test_an_output_this_backend_does_not_write_is_refused(
    tmp_path: Path, after: str, line: str, named: str
) -> None:
    text = EVERY_OUTPUT.replace(after, after + line, 1)
    assert text != EVERY_OUTPUT
    with pytest.raises(ConfigError) as exc:
        plan_of(tmp_path, text)
    message = str(exc.value)
    assert message.startswith("E_UNSUPPORTED") and named in message, message


def test_an_output_table_must_be_a_table(tmp_path: Path) -> None:
    text = EVERY_OUTPUT.replace("[output]\n", "[output]\ncheckpoint = true\n", 1).replace(
        '[output.checkpoint]\nfile = "checkpoint.ucchk"\nevery = 10\n', ""
    )
    with pytest.raises(ConfigError, match=r"E_SCHEMA  \[output\] checkpoint"):
        plan_of(tmp_path, text)
    text = EVERY_OUTPUT.split("[output]")[0].replace(
        'system = "system.ucsys"', 'system = "system.ucsys"\noutput = 1'
    )
    with pytest.raises(ConfigError, match="E_SCHEMA  output must be a table"):
        plan_of(tmp_path, text)


@pytest.mark.skipif(
    not (SPEC / "schemas/run-config.schema.json").is_file(), reason="needs the spec schemas"
)
def test_the_output_keys_are_the_specs() -> None:
    """A new output key of the spec needs a decision here: written by this backend (and added
    to OUTPUT_KEYS with its test), or refused, which this test then has to name."""
    schema = json.loads((SPEC / "schemas/run-config.schema.json").read_text())
    output = schema["properties"]["output"]["properties"]
    spec = {name: set(table.get("properties", {})) for name, table in output.items()}
    spec_tables = {name for name, table in output.items() if table.get("type") == "object"}
    assert set(OUTPUT_KEYS) == spec_tables
    assert {name: set(keys) for name, keys in OUTPUT_KEYS.items()} == {
        name: spec[name] for name in spec_tables
    }
    assert set(output) - spec_tables == {"directory"}


@pytest.mark.parametrize("key", ["velocities", "forces"])
def test_an_xyz_trajectory_with_velocities_or_forces_is_refused(tmp_path: Path, key: str) -> None:
    """The bridge's own check: `ucmd` refuses this first, but the bridge may be started by an
    older `ucmd` or by hand."""
    other = "forces" if key == "velocities" else "velocities"
    text = EVERY_OUTPUT.replace('file = "trajectory.h5"', 'file = "t.xyz"').replace(
        f"{other} = true\n", ""
    )
    text = text.replace('precision = "float32"\n', "")
    with pytest.raises(ConfigError, match=rf"E_UNSUPPORTED  \[output.trajectory\] {key}"):
        plan_of(tmp_path, text)
