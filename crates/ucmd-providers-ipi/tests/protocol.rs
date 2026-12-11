//! The i-PI wire protocol (spec/force-provider.md §5, ADR 0007) against a mock client that
//! behaves as ASE's `SocketClient`: it waits to be asked, answers `STATUS` with its state, and
//! reads the cell and sends the virial in the orientation of the ADR. A real ASE client is
//! compared in `validation/ipi`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use ucmd_core::units::{KJMOL_PER_HARTREE, NM_PER_BOHR};
use ucmd_core::{AtomTemplate, Cell, MoleculeType, System, Vec3};
use ucmd_force::testkit::{FdOptions, evaluate_all, fd_force_check, fd_virial_check};
use ucmd_force::{EvalRequest, ForceError, ForceProvider, ForceResult, ObservableValue};
use ucmd_providers_ipi::{IpiProvider, IpiProviderConfig};

/// What the client was sent in one `POSDATA`, in wire units and order.
#[derive(Debug, Clone)]
struct PosData {
    cell: [f64; 9],
    inverse: [f64; 9],
    positions: Vec<[f64; 3]>,
}

/// What the client answers, in wire units and order.
struct Answer {
    energy: f64,
    forces: Vec<[f64; 3]>,
    virial: [f64; 9],
    extra: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq)]
enum Behaviour {
    Normal,
    /// Starts in NEEDINIT and returns to it after every GETFORCE.
    NeedsInit,
    /// Claims to hold results before any POSDATA.
    StaleData,
    /// Closes the connection when it receives positions.
    DiesOnPositions,
}

/// Everything the client saw.
#[derive(Default)]
struct Log {
    messages: Vec<String>,
    posdata: Vec<PosData>,
}

trait Stream: Read + Write + Send + 'static {}
impl Stream for UnixStream {}
impl Stream for TcpStream {}

fn read_array<const N: usize>(s: &mut dyn Stream) -> [u8; N] {
    let mut b = [0u8; N];
    s.read_exact(&mut b).unwrap();
    b
}

fn read_f64(s: &mut dyn Stream) -> f64 {
    f64::from_ne_bytes(read_array(s))
}

fn read_i32(s: &mut dyn Stream) -> i32 {
    i32::from_ne_bytes(read_array(s))
}

/// ASE reads 12 bytes and strips white space only, so a header padded with anything else is
/// unknown to it.
fn send_header(s: &mut dyn Stream, text: &str) {
    s.write_all(format!("{text:<12}").as_bytes()).unwrap();
}

fn client(
    mut stream: Box<dyn Stream>,
    behaviour: Behaviour,
    answer: impl Fn(&PosData) -> Answer,
) -> Log {
    let s = &mut *stream;
    let mut log = Log::default();
    let mut state = match behaviour {
        Behaviour::NeedsInit => "NEEDINIT",
        Behaviour::StaleData => "HAVEDATA",
        _ => "READY",
    };
    let mut pending: Option<Answer> = None;
    loop {
        let mut header = [0u8; 12];
        if s.read_exact(&mut header).is_err() {
            return log; // the server closed the connection
        }
        let message = String::from_utf8(header.to_vec())
            .unwrap()
            .trim_end_matches(' ')
            .to_string();
        log.messages.push(message.clone());
        match message.as_str() {
            "STATUS" => send_header(s, state),
            "INIT" => {
                assert_eq!(state, "NEEDINIT");
                assert_eq!(read_i32(s), 0, "bead index");
                let n = read_i32(s);
                let mut text = vec![0u8; usize::try_from(n).unwrap()];
                s.read_exact(&mut text).unwrap();
                state = "READY";
            }
            "POSDATA" => {
                assert_eq!(state, "READY");
                let cell = std::array::from_fn(|_| read_f64(s));
                let inverse = std::array::from_fn(|_| read_f64(s));
                let n = usize::try_from(read_i32(s)).unwrap();
                let positions = (0..n)
                    .map(|_| std::array::from_fn(|_| read_f64(s)))
                    .collect();
                let data = PosData {
                    cell,
                    inverse,
                    positions,
                };
                if behaviour == Behaviour::DiesOnPositions {
                    log.posdata.push(data);
                    return log;
                }
                pending = Some(answer(&data));
                log.posdata.push(data);
                state = "HAVEDATA";
            }
            "GETFORCE" => {
                assert_eq!(state, "HAVEDATA");
                let a = pending.take().unwrap();
                send_header(s, "FORCEREADY");
                s.write_all(&a.energy.to_ne_bytes()).unwrap();
                s.write_all(&i32::try_from(a.forces.len()).unwrap().to_ne_bytes())
                    .unwrap();
                for x in a.forces.iter().flatten().chain(&a.virial) {
                    s.write_all(&x.to_ne_bytes()).unwrap();
                }
                s.write_all(&i32::try_from(a.extra.len()).unwrap().to_ne_bytes())
                    .unwrap();
                s.write_all(&a.extra).unwrap();
                state = if behaviour == Behaviour::NeedsInit {
                    "NEEDINIT"
                } else {
                    "READY"
                };
            }
            "EXIT" => return log,
            other => panic!("unknown message {other:?}"),
        }
    }
}

fn socket_path() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "ucmd-ipi-test-{}-{}.sock",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

fn connect_unix(path: &PathBuf) -> UnixStream {
    for _ in 0..500 {
        if let Ok(stream) = UnixStream::connect(path) {
            return stream;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("no server at {}", path.display());
}

fn system(n: usize, periodic: bool) -> System {
    let atom = AtomTemplate {
        name: "X".into(),
        element: 0,
        mass_amu: 1.0,
        charge_e: None,
        atom_type: None,
        drude: None,
    };
    let molecule = MoleculeType {
        name: "X".into(),
        formal_charge_e: 0,
        atoms: vec![atom],
        bonds: Vec::new(),
        angles: Vec::new(),
        dihedrals: Vec::new(),
        impropers: Vec::new(),
        constraints: Vec::new(),
    };
    System::new("ipi-test", vec![molecule], &[(0, n)], None, [periodic; 3]).unwrap()
}

/// A provider with its client, initialized.
fn pair(
    n: usize,
    periodic: bool,
    behaviour: Behaviour,
    virial: bool,
    answer: impl Fn(&PosData) -> Answer + Send + 'static,
) -> (IpiProvider, JoinHandle<Log>) {
    let path = socket_path();
    let client_path = path.clone();
    let handle =
        std::thread::spawn(move || client(Box::new(connect_unix(&client_path)), behaviour, answer));
    let mut config = IpiProviderConfig::unix(path);
    config.timeout_ms = 5_000;
    config.virial = virial;
    let mut provider = IpiProvider::new(config);
    provider.initialize(&system(n, periodic)).unwrap();
    (provider, handle)
}

/// Nine distinct values, so that any wrong orientation shows.
fn constant(n: usize) -> Answer {
    Answer {
        energy: 2.0,
        forces: (0..n).map(|i| [0.1 * i as f64, -0.2, 0.3]).collect(),
        virial: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        extra: vec![0],
    }
}

fn triclinic() -> Cell {
    Cell::new(
        [[2.0, 0.0, 0.0], [0.5, 1.9, 0.0], [-0.3, 0.4, 1.8]],
        [true; 3],
    )
    .unwrap()
}

fn positions(n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            Vec3::new(0.31 * x + 0.05, 0.17 * x * x % 0.9, (0.43 * x) % 1.1)
        })
        .collect()
}

#[test]
fn the_server_asks_and_converts_units() {
    let (mut provider, handle) = pair(2, true, Behaviour::Normal, true, |_| constant(2));
    let x = positions(2);
    for _ in 0..2 {
        let out = evaluate_all(&mut provider, &x, Some(&triclinic())).unwrap();
        assert!((out.energy.unwrap() - 2.0 * KJMOL_PER_HARTREE).abs() < 1e-9);
        let f = KJMOL_PER_HARTREE / NM_PER_BOHR;
        assert!((out.forces[1] - Vec3::new(0.1, -0.2, 0.3) * f).length() < 1e-6);
        assert!(out.observables.is_empty(), "a single zero byte is no extra");
    }
    drop(provider);
    let log = handle.join().unwrap();
    let once = ["STATUS", "POSDATA", "STATUS", "GETFORCE"];
    let mut expected: Vec<&str> = [once, once].concat();
    expected.push("EXIT");
    assert_eq!(log.messages, expected);
    for (sent, r) in log.posdata[0].positions.iter().zip(&x) {
        for (a, b) in sent.iter().zip(r.to_array()) {
            assert!((a * NM_PER_BOHR - b).abs() < 1e-14);
        }
    }
}

#[test]
fn a_client_that_needs_it_is_initialized_each_time() {
    let (mut provider, handle) = pair(1, true, Behaviour::NeedsInit, true, |_| constant(1));
    for _ in 0..2 {
        evaluate_all(&mut provider, &positions(1), Some(&triclinic())).unwrap();
    }
    drop(provider);
    let once = ["STATUS", "INIT", "STATUS", "POSDATA", "STATUS", "GETFORCE"];
    let mut expected: Vec<&str> = [once, once].concat();
    expected.push("EXIT");
    assert_eq!(handle.join().unwrap().messages, expected);
}

#[test]
fn the_cell_goes_out_with_lattice_vectors_as_columns() {
    let (mut provider, handle) = pair(1, true, Behaviour::Normal, true, |_| constant(1));
    let cell = triclinic();
    evaluate_all(&mut provider, &positions(1), Some(&cell)).unwrap();
    drop(provider);
    let data = handle.join().unwrap().posdata[0].clone();
    let [a, b, c] = cell.rows().map(|v| v.to_array());
    for i in 0..3 {
        for (j, vector) in [a, b, c].iter().enumerate() {
            assert!((data.cell[3 * i + j] * NM_PER_BOHR - vector[i]).abs() < 1e-14);
        }
        // the second matrix is the inverse of the cell with the lattice vectors as rows
        for j in 0..3 {
            let product: f64 = (0..3)
                .map(|k| [a, b, c][i][k] * data.inverse[3 * k + j] / NM_PER_BOHR)
                .sum();
            assert!((product - f64::from(u8::from(i == j))).abs() < 1e-12);
        }
    }
}

#[test]
fn the_virial_is_transposed_on_receipt() {
    let (mut provider, handle) = pair(1, true, Behaviour::Normal, true, |_| constant(1));
    let w = evaluate_all(&mut provider, &positions(1), Some(&triclinic()))
        .unwrap()
        .virial
        .unwrap();
    // the wire holds Wᵀ row-major: value 3a + b is W[b][a]; element (row, col) is w.col(col)[row]
    for row in 0..3 {
        for col in 0..3 {
            let expected = (3 * col + row + 1) as f64 * KJMOL_PER_HARTREE;
            assert!((w.col(col)[row] - expected).abs() < 1e-9, "({row}, {col})");
        }
    }
    drop(provider);
    handle.join().unwrap();
}

/// Springs between all pairs, minimum image in the received cell, in atomic units.
fn springs(data: &PosData) -> Answer {
    let (k, r0) = (0.05, 1.5);
    // value 3i + j of the received matrix is component i of lattice vector j
    let h = ucmd_core::Mat3::from_cols_array(&data.cell).transpose();
    let hinv = h.inverse();
    let x: Vec<Vec3> = data
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    let mut energy = 0.0;
    let mut forces = vec![Vec3::ZERO; x.len()];
    let mut w = [[0.0; 3]; 3];
    for i in 0..x.len() {
        for j in i + 1..x.len() {
            let s = hinv * (x[i] - x[j]);
            let d = h * (s - s.round());
            let r = d.length();
            energy += 0.5 * k * (r - r0) * (r - r0);
            let f = d * (-k * (r - r0) / r);
            forces[i] += f;
            forces[j] -= f;
            for (a, row) in w.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    *value += d[a] * f[b];
                }
            }
        }
    }
    Answer {
        energy,
        forces: forces.iter().map(|f| f.to_array()).collect(),
        virial: std::array::from_fn(|n| w[n % 3][n / 3]),
        extra: vec![0],
    }
}

#[test]
fn the_provider_passes_the_test_kit_through_the_socket() {
    let (mut provider, handle) = pair(5, true, Behaviour::Normal, true, springs);
    let (x, cell) = (positions(5), triclinic());
    let forces = fd_force_check(&mut provider, &x, Some(&cell), &FdOptions::default()).unwrap();
    assert!(forces.max_rel_error < 1e-5, "{forces:?}");
    let virial = fd_virial_check(&mut provider, &x, Some(&cell), 1e-6).unwrap();
    assert!(virial.max_rel_error < 1e-5, "{virial:?}");
    drop(provider);
    handle.join().unwrap();
}

#[test]
fn json_extras_become_observables_and_garbage_is_an_error() {
    let with = |extra: &'static [u8]| {
        pair(1, true, Behaviour::Normal, true, move |_| Answer {
            extra: extra.to_vec(),
            ..constant(1)
        })
    };
    let (mut provider, handle) = with(br#"{"dipole":[1.0,2.0],"spin":3.0}"#);
    let out = evaluate_all(&mut provider, &positions(1), Some(&triclinic())).unwrap();
    assert_eq!(out.observables.len(), 2);
    assert!(
        out.observables
            .iter()
            .any(|o| o.name == "spin" && o.value == ObservableValue::Scalar(3.0))
    );
    // the next exchange still lines up: the extras were read to their stated length
    evaluate_all(&mut provider, &positions(1), Some(&triclinic())).unwrap();
    drop(provider);
    handle.join().unwrap();

    for bad in [&b"not json"[..], br#"[1.0]"#, br#"{"name":"text"}"#] {
        let (mut provider, handle) = with(bad);
        let error = evaluate_all(&mut provider, &positions(1), Some(&triclinic())).unwrap_err();
        assert!(matches!(error, ForceError::Parse { .. }), "{error}");
        drop(provider);
        handle.join().unwrap();
    }
}

#[test]
fn an_all_zero_virial_is_not_taken_for_a_virial() {
    let zero = |_: &PosData| Answer {
        virial: [0.0; 9],
        ..constant(2)
    };
    let (mut provider, handle) = pair(2, true, Behaviour::Normal, true, zero);
    let error = evaluate_all(&mut provider, &positions(2), Some(&triclinic())).unwrap_err();
    assert!(error.to_string().contains("virial"), "{error}");
    drop(provider);
    handle.join().unwrap();
    // declared as absent, the run goes on without one
    let (mut provider, handle) = pair(2, true, Behaviour::Normal, false, zero);
    assert!(!provider.capabilities().virial);
    let out = evaluate_all(&mut provider, &positions(2), Some(&triclinic())).unwrap();
    assert!(out.virial.is_none());
    drop(provider);
    handle.join().unwrap();
}

#[test]
fn an_isolated_system_has_no_virial_and_a_zero_cell() {
    let (mut provider, handle) = pair(2, false, Behaviour::Normal, true, |_| constant(2));
    assert!(!provider.capabilities().virial);
    let out = evaluate_all(&mut provider, &positions(2), None).unwrap();
    assert!(out.virial.is_none());
    drop(provider);
    let data = handle.join().unwrap().posdata[0].clone();
    assert_eq!(data.cell, [0.0; 9]);
    assert_eq!(data.inverse, [0.0; 9]);
}

#[test]
fn stale_results_and_a_dead_client_are_errors() {
    for (behaviour, word) in [
        (Behaviour::StaleData, "earlier"),
        (Behaviour::DiesOnPositions, "disconnected"),
    ] {
        let (mut provider, handle) = pair(1, true, behaviour, true, |_| constant(1));
        let mut out = ForceResult::default();
        out.reset(1);
        let error = provider
            .evaluate(
                &positions(1),
                Some(&triclinic()),
                &EvalRequest::everything(),
                &mut out,
            )
            .unwrap_err();
        assert!(matches!(error, ForceError::Protocol(_)), "{error}");
        assert!(error.to_string().contains(word), "{error}");
        drop(provider);
        handle.join().unwrap();
    }
}

#[test]
fn waiting_for_a_client_ends() {
    let path = socket_path();
    let mut config = IpiProviderConfig::unix(path.clone());
    config.timeout_ms = 200;
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut provider = IpiProvider::new(config);
        let _ = send.send(provider.initialize(&system(1, true)));
    });
    let result = receive
        .recv_timeout(Duration::from_secs(10))
        .expect("initialize waited for ever");
    assert!(result.unwrap_err().to_string().contains("no i-PI client"));
    assert!(!path.exists(), "the socket is removed again");
}

#[test]
fn a_file_at_the_socket_path_is_kept() {
    let path = socket_path();
    std::fs::write(&path, "precious").unwrap();
    let mut config = IpiProviderConfig::unix(path.clone());
    config.timeout_ms = 200;
    let mut provider = IpiProvider::new(config);
    assert!(provider.initialize(&system(1, true)).is_err());
    drop(provider);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "precious");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn tcp_works_as_the_unix_socket() {
    // a free port, found by asking for any and releasing it
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let handle = std::thread::spawn(move || {
        for _ in 0..500 {
            if let Ok(stream) = TcpStream::connect(("127.0.0.1", port)) {
                return client(Box::new(stream), Behaviour::Normal, |_| constant(1));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("no server on port {port}");
    });
    let mut config = IpiProviderConfig::tcp("127.0.0.1", port);
    config.timeout_ms = 5_000;
    let mut provider = IpiProvider::new(config);
    provider.initialize(&system(1, true)).unwrap();
    evaluate_all(&mut provider, &positions(1), Some(&triclinic())).unwrap();
    drop(provider);
    assert_eq!(handle.join().unwrap().messages.last().unwrap(), "EXIT");
}
