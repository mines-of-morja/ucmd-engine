//! Input and output for the UnitcellMD engine.
//!
//! - [`read_package`]: system packages (spec/system-package.md), with the spec's stable error
//!   codes ([`ErrorCode`]) in the spec's order, shared with the Python validator.
//! - [`load_run_config`], [`RunConfig`], [`MachineProfile`]: `run.toml` and the machine profile
//!   (spec/run-config.md).
//! - [`npy`]: strict NPY reader and writer for the state arrays.
//!
//! - Writers (observers): [`ThermoWriter`] (TSV), [`XyzWriter`] (extended XYZ, Å, for viewers),
//!   `H5mdWriter` (feature `h5md`, spec/trajectory-h5md.md).
//! - Reader (feature `h5md`): `H5mdReader`, positions and box frame by frame, for `ucmd rerun`;
//!   `read_restarts`, the restart records of a trajectory.
//!
//! - [`Checkpoint`]: exact restart files (spec/checkpoint.md).

pub mod checkpoint;
pub mod config;
pub mod elements;
pub mod error;
#[cfg(feature = "h5md")]
pub mod h5md;
pub mod npy;
pub mod package;
pub mod thermo;
pub mod xyz;

pub use checkpoint::{Checkpoint, CheckpointError, CheckpointMeta, RestartRecord};
pub use config::{
    BackendSection, FileOutput, Integrator, MachineProfile, MomentumSection, OutputSection,
    RunConfig, ThermoOutput, ThermostatSection, TrajectoryOutput, VelocitiesSection,
    load_run_config,
};
pub use error::{ErrorCode, SpecError};
#[cfg(feature = "h5md")]
pub use h5md::{H5mdFrame, H5mdOptions, H5mdProvenance, H5mdReader, H5mdWriter, read_restarts};
pub use package::{Package, read_package};
pub use thermo::ThermoWriter;
pub use xyz::XyzWriter;
