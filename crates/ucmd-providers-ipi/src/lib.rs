//! Out-of-process force providers over the i-PI socket protocol (spec/force-provider.md §5,
//! ADR 0007).
//!
//! The engine is the i-PI **server**: it binds a Unix or TCP socket, waits for one client (for
//! example ASE's `SocketClient`) and then asks it, once per force evaluation:
//!
//! 1. `STATUS` → `READY`, or `NEEDINIT` (then `INIT`, bead 0, one zero byte, and `STATUS` again);
//! 2. `POSDATA`: the cell, its inverse, N and the positions;
//! 3. `STATUS` → `HAVEDATA`;
//! 4. `GETFORCE` → `FORCEREADY`: energy, N, forces, virial, extra string.
//!
//! `EXIT` is sent when the provider is finalized or dropped. Any other answer, a closed
//! connection or a timeout is an error; nothing is ever taken from an earlier configuration.
//!
//! **On the wire:** atomic units (bohr, hartree), native byte order.
//! - The cell goes out as h with the lattice vectors as **columns**, row-major, followed by the
//!   inverse of the cell with the lattice vectors as rows. Without a cell both are zero.
//! - The virial arrives as Wᵀ row-major, with W = −∂E/∂ε (spec/units.md §4).
//!
//! **Keys of `[[providers]] kind = "i-pi"`:**
//! - `socket` (path of a Unix socket), or `host` (default `127.0.0.1`) and `port`;
//! - `timeout_ms` (default 30000): how long to wait for the client to connect and for each
//!   answer, the time of one force evaluation included;
//! - `virial` (default `true`): set `false` for a client that cannot compute the stress. The run
//!   then has no pressure and no barostat. An isolated system never has a virial.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use ucmd_core::units::{KJMOL_PER_HARTREE, NM_PER_BOHR};
use ucmd_core::{Cell, Mat3, System, Vec3};
use ucmd_force::{
    Capabilities, EvalRequest, ForceError, ForceProvider, ForceResult, Observable, ObservableValue,
};

const HEADER_BYTES: usize = 12;
const DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Longest extra string accepted from a client.
const MAX_EXTRA_BYTES: usize = 1 << 24;
/// Pause between two looks for a connecting client.
const ACCEPT_POLL: Duration = Duration::from_millis(10);

fn protocol(detail: impl Into<String>) -> ForceError {
    ForceError::Protocol(detail.into())
}

fn io_error(action: &str, e: &std::io::Error) -> ForceError {
    match e.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => {
            protocol(format!("timed out {action} the i-PI client"))
        }
        ErrorKind::UnexpectedEof
        | ErrorKind::BrokenPipe
        | ErrorKind::ConnectionReset
        | ErrorKind::ConnectionAborted => protocol("the i-PI client disconnected"),
        _ => protocol(format!("failed {action} the i-PI client: {e}")),
    }
}

/// A socket address accepted by [`IpiProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpiAddress {
    /// Unix-domain socket path.
    Unix(PathBuf),
    /// TCP host and port.
    Tcp(String, u16),
}

impl IpiAddress {
    /// Build a Unix-domain address.
    pub fn unix(path: impl Into<PathBuf>) -> Self {
        Self::Unix(path.into())
    }

    /// Build a TCP address.
    pub fn tcp(host: impl Into<String>, port: u16) -> Self {
        Self::Tcp(host.into(), port)
    }
}

/// Configuration for an i-PI server provider.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IpiProviderConfig {
    /// Unix socket path, mutually exclusive with host/port.
    #[serde(default)]
    pub socket: Option<PathBuf>,
    /// TCP host name or address.
    #[serde(default)]
    pub host: Option<String>,
    /// TCP port.
    #[serde(default)]
    pub port: Option<u16>,
    /// Longest wait for the connection and for each answer, in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// The client computes the virial of periodic systems.
    #[serde(default = "default_virial")]
    pub virial: bool,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_virial() -> bool {
    true
}

impl IpiProviderConfig {
    /// Create a Unix-socket configuration.
    pub fn unix(path: impl Into<PathBuf>) -> Self {
        Self {
            socket: Some(path.into()),
            ..Self::default()
        }
    }

    /// Create a TCP configuration.
    pub fn tcp(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: Some(host.into()),
            port: Some(port),
            ..Self::default()
        }
    }

    fn address(&self) -> Result<IpiAddress, ForceError> {
        if let Some(socket) = &self.socket {
            if self.host.is_some() || self.port.is_some() {
                return Err(ForceError::InvalidInput(
                    "i-PI socket cannot be combined with host or port".into(),
                ));
            }
            Ok(IpiAddress::Unix(socket.clone()))
        } else {
            let host = self.host.as_deref().unwrap_or("127.0.0.1");
            let port = self
                .port
                .ok_or_else(|| ForceError::InvalidInput("i-PI TCP provider needs port".into()))?;
            Ok(IpiAddress::Tcp(host.to_string(), port))
        }
    }
}

impl Default for IpiProviderConfig {
    fn default() -> Self {
        Self {
            socket: None,
            host: None,
            port: None,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            virial: true,
        }
    }
}

/// Alias for [`IpiProviderConfig`].
pub type IpiConfig = IpiProviderConfig;

/// Convert nanometres to i-PI bohr.
pub fn nm_to_bohr(value_nm: f64) -> f64 {
    value_nm / NM_PER_BOHR
}

/// Convert i-PI bohr to nanometres.
pub fn bohr_to_nm(value_bohr: f64) -> f64 {
    value_bohr * NM_PER_BOHR
}

/// Convert i-PI energy in hartree to engine kJ/mol.
pub fn hartree_to_kjmol(value_hartree: f64) -> f64 {
    value_hartree * KJMOL_PER_HARTREE
}

/// Convert engine force in kJ mol⁻¹ nm⁻¹ to i-PI hartree/bohr.
pub fn force_nm_to_hartree_bohr(value: f64) -> f64 {
    value * NM_PER_BOHR / KJMOL_PER_HARTREE
}

/// Convert i-PI force in hartree/bohr to engine kJ mol⁻¹ nm⁻¹.
pub fn force_hartree_bohr_to_nm(value: f64) -> f64 {
    value * KJMOL_PER_HARTREE / NM_PER_BOHR
}

enum IpiListener {
    /// A Unix-domain socket listener and the path it created.
    Unix(UnixListener, PathBuf),
    /// A TCP listener.
    Tcp(TcpListener),
}

enum IpiStream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl IpiStream {
    /// Blocking reads and writes that give up after `timeout`.
    fn configure(&self, timeout: Duration) -> std::io::Result<()> {
        match self {
            Self::Unix(s) => {
                s.set_nonblocking(false)?;
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))
            }
            Self::Tcp(s) => {
                s.set_nonblocking(false)?;
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))
            }
        }
    }
}

fn is_socket(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
}

impl IpiListener {
    fn bind(address: &IpiAddress) -> Result<Self, ForceError> {
        match address {
            IpiAddress::Unix(path) => {
                // a socket left by an earlier run is replaced; anything else is not ours
                match std::fs::symlink_metadata(path) {
                    Ok(m) if m.file_type().is_socket() => {
                        std::fs::remove_file(path).map_err(|e| {
                            protocol(format!(
                                "failed to remove stale socket {}: {e}",
                                path.display()
                            ))
                        })?;
                    }
                    Ok(_) => {
                        return Err(ForceError::InvalidInput(format!(
                            "{} exists and is not a socket",
                            path.display()
                        )));
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(protocol(format!("cannot look at {}: {e}", path.display())));
                    }
                }
                let listener = UnixListener::bind(path).map_err(|e| {
                    protocol(format!(
                        "failed to bind Unix socket {}: {e}",
                        path.display()
                    ))
                })?;
                Ok(Self::Unix(listener, path.clone()))
            }
            IpiAddress::Tcp(host, port) => {
                let failed =
                    |e: String| protocol(format!("failed to bind i-PI {host}:{port}: {e}"));
                let addresses: Vec<_> = format!("{host}:{port}")
                    .to_socket_addrs()
                    .map_err(|e| failed(e.to_string()))?
                    .collect();
                TcpListener::bind(&addresses[..])
                    .map(Self::Tcp)
                    .map_err(|e| failed(e.to_string()))
            }
        }
    }

    /// The first client that connects within `timeout`.
    fn accept(&self, timeout: Duration) -> Result<IpiStream, ForceError> {
        let failed = |e: std::io::Error| protocol(format!("failed to accept an i-PI client: {e}"));
        match self {
            Self::Unix(l, _) => l.set_nonblocking(true),
            Self::Tcp(l) => l.set_nonblocking(true),
        }
        .map_err(failed)?;
        let start = Instant::now();
        loop {
            let accepted = match self {
                Self::Unix(l, _) => l.accept().map(|(s, _)| IpiStream::Unix(s)),
                Self::Tcp(l) => l.accept().map(|(s, _)| IpiStream::Tcp(s)),
            };
            match accepted {
                Ok(stream) => {
                    stream.configure(timeout).map_err(failed)?;
                    return Ok(stream);
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if start.elapsed() >= timeout {
                        return Err(protocol(format!(
                            "no i-PI client connected within {} ms",
                            timeout.as_millis()
                        )));
                    }
                    std::thread::sleep(ACCEPT_POLL);
                }
                Err(e) => return Err(failed(e)),
            }
        }
    }
}

/// A header: the text padded with spaces to 12 bytes.
fn header(text: &str) -> [u8; HEADER_BYTES] {
    let mut out = [b' '; HEADER_BYTES];
    for (to, from) in out.iter_mut().zip(text.bytes()) {
        *to = from;
    }
    out
}

/// What a client returns for one configuration, in wire units.
struct Reply {
    energy_hartree: f64,
    forces_hartree_bohr: Vec<Vec3>,
    /// Wᵀ row-major in hartree.
    virial_hartree: [f64; 9],
    extra: Vec<u8>,
}

struct Connection(IpiStream);

impl Connection {
    fn send(&mut self, bytes: &[u8]) -> Result<(), ForceError> {
        match &mut self.0 {
            IpiStream::Unix(s) => s.write_all(bytes),
            IpiStream::Tcp(s) => s.write_all(bytes),
        }
        .map_err(|e| io_error("writing to", &e))
    }

    fn receive(&mut self, bytes: &mut [u8]) -> Result<(), ForceError> {
        match &mut self.0 {
            IpiStream::Unix(s) => s.read_exact(bytes),
            IpiStream::Tcp(s) => s.read_exact(bytes),
        }
        .map_err(|e| io_error("waiting for", &e))
    }

    fn receive_header(&mut self) -> Result<String, ForceError> {
        let mut bytes = [0u8; HEADER_BYTES];
        self.receive(&mut bytes)?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(text.trim_end_matches([' ', '\0']).to_string())
    }

    fn receive_f64(&mut self) -> Result<f64, ForceError> {
        let mut bytes = [0u8; 8];
        self.receive(&mut bytes)?;
        Ok(f64::from_ne_bytes(bytes))
    }

    fn receive_length(&mut self, what: &str) -> Result<usize, ForceError> {
        let mut bytes = [0u8; 4];
        self.receive(&mut bytes)?;
        usize::try_from(i32::from_ne_bytes(bytes))
            .map_err(|_| protocol(format!("the i-PI client sent a negative {what}")))
    }

    /// Ask for the client's state.
    fn status(&mut self) -> Result<String, ForceError> {
        self.send(&header("STATUS"))?;
        self.receive_header()
    }

    /// Bring the client to `READY`.
    fn make_ready(&mut self) -> Result<(), ForceError> {
        let mut state = self.status()?;
        if state == "NEEDINIT" {
            let mut message = header("INIT").to_vec();
            message.extend_from_slice(&0i32.to_ne_bytes()); // bead index
            message.extend_from_slice(&1i32.to_ne_bytes()); // length of the init string
            message.push(0);
            self.send(&message)?;
            state = self.status()?;
        }
        match state.as_str() {
            "READY" => Ok(()),
            "HAVEDATA" => Err(protocol(
                "the i-PI client still holds the results of an earlier configuration",
            )),
            other => Err(protocol(format!(
                "the i-PI client answered {other:?}, expected READY"
            ))),
        }
    }

    fn evaluate(&mut self, positions: &[Vec3], cell: Option<&Cell>) -> Result<Reply, ForceError> {
        self.make_ready()?;
        let n = positions.len();
        let count = i32::try_from(n)
            .map_err(|_| ForceError::InvalidInput("i-PI atom count does not fit i32".into()))?;
        let (direct, inverse) = wire_cell(cell);
        let mut message = header("POSDATA").to_vec();
        for value in direct.iter().chain(&inverse) {
            message.extend_from_slice(&value.to_ne_bytes());
        }
        message.extend_from_slice(&count.to_ne_bytes());
        for r in positions {
            for x in r.to_array() {
                message.extend_from_slice(&nm_to_bohr(x).to_ne_bytes());
            }
        }
        self.send(&message)?;
        let state = self.status()?;
        if state != "HAVEDATA" {
            return Err(protocol(format!(
                "the i-PI client answered {state:?} after POSDATA, expected HAVEDATA"
            )));
        }
        self.send(&header("GETFORCE"))?;
        let answer = self.receive_header()?;
        if answer != "FORCEREADY" {
            return Err(protocol(format!(
                "the i-PI client answered {answer:?}, expected FORCEREADY"
            )));
        }
        let energy_hartree = self.receive_f64()?;
        let returned = self.receive_length("atom count")?;
        if returned != n {
            return Err(protocol(format!(
                "i-PI returned {returned} forces for {n} atoms"
            )));
        }
        let mut forces_hartree_bohr = Vec::with_capacity(n);
        for _ in 0..n {
            let x = self.receive_f64()?;
            let y = self.receive_f64()?;
            let z = self.receive_f64()?;
            forces_hartree_bohr.push(Vec3::new(x, y, z));
        }
        let mut virial_hartree = [0.0; 9];
        for value in &mut virial_hartree {
            *value = self.receive_f64()?;
        }
        let length = self.receive_length("length of the extra string")?;
        if length > MAX_EXTRA_BYTES {
            return Err(protocol(format!(
                "the i-PI client announced an extra string of {length} bytes"
            )));
        }
        let mut extra = vec![0u8; length];
        self.receive(&mut extra)?;
        Ok(Reply {
            energy_hartree,
            forces_hartree_bohr,
            virial_hartree,
            extra,
        })
    }
}

/// The two matrices of `POSDATA`, row-major: h with the lattice vectors as columns (bohr), and
/// the inverse of the cell with the lattice vectors as rows (bohr⁻¹). Zeros without a cell.
fn wire_cell(cell: Option<&Cell>) -> ([f64; 9], [f64; 9]) {
    let Some(cell) = cell else {
        return ([0.0; 9], [0.0; 9]);
    };
    let h = cell.h();
    let inverse = h.inverse();
    (
        // element (i, j) of h is component i of lattice vector j
        std::array::from_fn(|n| nm_to_bohr(h.col(n % 3)[n / 3])),
        // (hᵀ)⁻¹ = (h⁻¹)ᵀ: element (i, j) is element (j, i) of h⁻¹
        std::array::from_fn(|n| inverse.col(n / 3)[n % 3] * NM_PER_BOHR),
    )
}

/// The observables in a client's extra string: nothing for an empty string or a single zero byte
/// (ASE always sends one), else a JSON object whose members are numbers or arrays of numbers.
fn observables(extra: &[u8]) -> Result<Vec<Observable>, ForceError> {
    if extra.is_empty() || extra == [0] {
        return Ok(Vec::new());
    }
    let bad = |detail: String| ForceError::Parse {
        file: "i-PI extra string".into(),
        detail,
    };
    let end = extra.iter().rposition(|&b| b != 0).map_or(0, |k| k + 1);
    let value: serde_json::Value =
        serde_json::from_slice(&extra[..end]).map_err(|e| bad(e.to_string()))?;
    let object = value
        .as_object()
        .ok_or_else(|| bad("not a JSON object".into()))?;
    object
        .iter()
        .map(|(name, value)| {
            let value = match value {
                serde_json::Value::Number(x) => x.as_f64().map(ObservableValue::Scalar),
                serde_json::Value::Array(a) => a
                    .iter()
                    .map(serde_json::Value::as_f64)
                    .collect::<Option<Vec<f64>>>()
                    .map(ObservableValue::Array),
                _ => None,
            }
            .ok_or_else(|| bad(format!("{name:?} is not a number or an array of numbers")))?;
            Ok(Observable {
                name: name.clone(),
                unit: String::new(),
                value,
            })
        })
        .collect()
}

/// i-PI server force provider.
pub struct IpiProvider {
    config: IpiProviderConfig,
    listener: Option<IpiListener>,
    connection: Option<Connection>,
    atom_count: Option<usize>,
    periodic: bool,
    name: String,
}

impl IpiProvider {
    /// Create a provider from an i-PI configuration.
    pub fn new(config: IpiProviderConfig) -> Self {
        Self {
            config,
            listener: None,
            connection: None,
            atom_count: None,
            periodic: false,
            name: "i-PI".to_string(),
        }
    }

    /// Create a provider for a Unix-domain socket.
    pub fn unix(path: impl Into<PathBuf>) -> Self {
        Self::new(IpiProviderConfig::unix(path))
    }

    /// Create a provider for a TCP host and port.
    pub fn tcp(host: impl Into<String>, port: u16) -> Self {
        Self::new(IpiProviderConfig::tcp(host, port))
    }

    /// Set the longest wait for the client in milliseconds.
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.config.timeout_ms = timeout_ms;
        self
    }

    /// Tell the client to stop, close the connection and remove the socket this provider made.
    fn close(&mut self) {
        if let Some(mut connection) = self.connection.take() {
            // nothing is left to do if the client is already gone
            let _ = connection.send(&header("EXIT"));
            let _ = match &connection.0 {
                IpiStream::Unix(s) => s.shutdown(Shutdown::Both),
                IpiStream::Tcp(s) => s.shutdown(Shutdown::Both),
            };
        }
        if let Some(IpiListener::Unix(_, path)) = self.listener.take()
            && is_socket(&path)
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Drop for IpiProvider {
    fn drop(&mut self) {
        self.close();
    }
}

impl ForceProvider for IpiProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            periodic: true,
            virial: self.periodic && self.config.virial,
            energy_terms: false,
            deterministic: false,
        }
    }

    fn initialize(&mut self, system: &System) -> Result<(), ForceError> {
        if self.config.timeout_ms == 0 {
            return Err(ForceError::InvalidInput(
                "i-PI timeout_ms must be > 0".into(),
            ));
        }
        if system.n_drude() > 0 {
            // the protocol carries atoms only (spec 0.2 draft, force-provider.md)
            return Err(ForceError::Unsupported(
                "i-PI providers cannot serve a package with Drude particles".into(),
            ));
        }
        self.close();
        self.atom_count = Some(system.n_atoms());
        self.periodic = system.is_periodic();
        let listener = IpiListener::bind(&self.config.address()?)?;
        let accepted = listener.accept(Duration::from_millis(self.config.timeout_ms));
        self.listener = Some(listener);
        match accepted {
            Ok(stream) => {
                self.connection = Some(Connection(stream));
                Ok(())
            }
            Err(e) => {
                self.close();
                Err(e)
            }
        }
    }

    fn evaluate(
        &mut self,
        positions: &[Vec3],
        cell: Option<&Cell>,
        request: &EvalRequest,
        out: &mut ForceResult,
    ) -> Result<(), ForceError> {
        let atom_count = self.atom_count.unwrap_or(positions.len());
        if positions.len() != atom_count {
            return Err(ForceError::InvalidInput(format!(
                "i-PI provider expected {atom_count} atoms, got {}",
                positions.len()
            )));
        }
        // after a failed exchange the connection is dropped: its position in the stream is unknown
        let mut connection = self
            .connection
            .take()
            .ok_or_else(|| protocol("i-PI client is not connected"))?;
        let reply = connection.evaluate(positions, cell)?;
        let observables = observables(&reply.extra)?;
        out.reset(atom_count);
        for (force, f) in out.forces.iter_mut().zip(&reply.forces_hartree_bohr) {
            *force = Vec3::from_array(f.to_array().map(force_hartree_bohr_to_nm));
        }
        out.energy = request
            .need_energy
            .then(|| hartree_to_kjmol(reply.energy_hartree));
        if request.need_virial && self.capabilities().virial {
            // ASE sends zeros when it did not compute the stress; that is not a virial
            if reply.virial_hartree.iter().all(|&w| w == 0.0)
                && out.forces.iter().any(|&f| f != Vec3::ZERO)
            {
                return Err(ForceError::Unsupported(
                    "the i-PI client sent an all-zero virial: let it compute the stress (ASE: \
                     periodic atoms, use_stress=True), or set virial = false in [[providers]]"
                        .into(),
                ));
            }
            // Wᵀ row-major is W column by column
            out.virial = Some(Mat3::from_cols_array(
                &reply.virial_hartree.map(hartree_to_kjmol),
            ));
        }
        out.observables = observables;
        self.connection = Some(connection);
        Ok(())
    }

    fn finalize(&mut self) -> Result<(), ForceError> {
        self.close();
        Ok(())
    }
}

/// Alias for [`IpiProvider`].
pub type IpiServer = IpiProvider;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversions_use_core_constants() {
        let bohr = nm_to_bohr(NM_PER_BOHR);
        assert!((bohr - 1.0).abs() < 1.0e-15);
        assert!((bohr_to_nm(1.0) - NM_PER_BOHR).abs() < 1.0e-15);
        assert!((hartree_to_kjmol(1.0) - KJMOL_PER_HARTREE).abs() < 1.0e-12);
    }

    #[test]
    fn headers_are_padded_with_spaces() {
        assert_eq!(&header("INIT"), b"INIT        ");
        assert_eq!(&header("FORCEREADY"), b"FORCEREADY  ");
    }
}
