#![cfg(unix)]
//! Execute the product shell installer against local HTTP assets and tiny native Rust binaries.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::fs::{symlink, PermissionsExt},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;

#[path = "support/http_fixture.rs"]
mod http_fixture;
use http_fixture::Server;

#[path = "unix_bootstrap/candidate.rs"]
mod candidate;

#[path = "unix_bootstrap/reuse.rs"]
mod reuse;

#[path = "unix_bootstrap/cuda.rs"]
mod cuda;

fn installer_functions() -> String {
    let source =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/install.sh"))
            .unwrap();
    // Load actual product functions, omitting only the top-level installation call.
    source.strip_suffix("main \"$@\"\n").unwrap().to_owned()
}

#[test]
fn transfer_diagnostics_distinguish_network_failures_from_http_responses() {
    let functions = installer_functions();
    // Inject curl's final exit code and HTTP status instead of depending on
    // external DNS, proxy behavior or a 600-second timeout.
    for (code, status, reason) in [
        ("5", "000", "DNS"),
        ("6", "000", "DNS"),
        ("7", "000", "Connection failed"),
        ("28", "200", "timed out"),
        ("22", "404", "HTTP 404"),
        ("22", "503", "HTTP 503 server error"),
        ("23", "200", "free space"),
    ] {
        let output = Command::new("sh")
            .args([
                "-c",
                &format!("{functions}\ntransfer_error \"$1\" \"$2\" \"$3\""),
                "transfer-test",
                "https://user:secret@mirror.invalid:8443/private/ferrum.tar.gz",
                code,
                status,
            ])
            .output()
            .unwrap();
        success(&output);
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(log.contains(reason), "{code} {status}: {log}");
        assert!(log.contains("mirror.invalid:8443") && log.contains("ferrum.tar.gz"));
        assert!(!log.contains("secret") && !log.contains("/private/"));
    }
}

#[test]
fn cdn_transfer_fallback_replaces_partial_bytes_and_propagates_failure() {
    let payload = b"official release payload";
    let server = Server::responses(BTreeMap::from([
        ("/official".into(), payload.to_vec().into()),
        (
            "/partial".into(),
            http_fixture::Response {
                body: b"partial".to_vec(),
                declared_length: Some(payload.len()),
            },
        ),
    ]));
    let functions = installer_functions();
    let root = tempfile::tempdir().unwrap();
    // Public SM120 installation verification records the successful download
    // using curl write-out. Diagnostics must leave that channel intact.
    fs::write(
        root.path().join(".curlrc"),
        "write-out = \"receipt %{http_code} %{size_download}\\n\"\n",
    )
    .unwrap();
    let destination = root.path().join("asset");
    for (first, second, success) in [
        ("/missing", "/official", true),
        ("/partial", "/official", true),
        ("/official", "/missing", true),
        ("/missing", "/missing", false),
    ] {
        let output = Command::new("sh")
            .args([
                "-c",
                &format!("{functions}\nprotocols='=http,https'\ndownload \"$1\" \"$2\" \"$3\""),
                "installer-test",
            ])
            .arg(format!("{}{first}", server.url))
            .arg(&destination)
            .arg(format!("{}{second}", server.url))
            .env("CURL_HOME", root.path())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .output()
            .unwrap();
        assert_eq!(output.status.success(), success, "{output:?}");
        if success {
            assert_eq!(fs::read(&destination).unwrap(), payload);
            assert!(
                String::from_utf8_lossy(&output.stdout)
                    .contains(&format!("receipt 200 {}", payload.len())),
                "{output:?}"
            );
            fs::remove_file(&destination).unwrap();
        }
        let log = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            log.contains("retrying the official GitHub"),
            first != "/official"
        );
        assert_eq!(log.contains("HTTP 404"), first == "/missing");
        assert_eq!(log.contains("Incomplete download"), first == "/partial");
        assert_eq!(log.contains("--release-base-url"), !success);
    }
}

#[derive(Clone, Copy)]
enum CudaArch {
    Sm89,
    Sm120,
}
impl CudaArch {
    fn suffix(self) -> &'static str {
        match self {
            Self::Sm89 => "-cuda-sm89",
            Self::Sm120 => "-cuda-sm120",
        }
    }
}

struct Fixture {
    root: TempDir,
    executable: PathBuf,
    assets: BTreeMap<String, Vec<u8>>,
}
impl Fixture {
    fn new(version: &str) -> Self {
        let root = tempfile::Builder::new()
            .prefix("ferrum bootstrap 中文 ")
            .tempdir()
            .unwrap();
        let executable = root.path().join("program");
        let result = Command::new("rustc")
            .args(["--edition=2021", "-C", "debuginfo=0"])
            .arg(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/unix_bootstrap_program.rs"),
            )
            .arg("-o")
            .arg(&executable)
            .env("BOOTSTRAP_FIXTURE_VERSION", version)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Self {
            root,
            executable,
            assets: BTreeMap::new(),
        }
    }
    fn asset(&mut self, version: &str, platform: &str, cuda: bool, extra: bool) {
        self.asset_with_arch(version, platform, cuda.then_some(CudaArch::Sm89), extra);
    }
    fn asset_with_arch(
        &mut self,
        version: &str,
        platform: &str,
        cuda: Option<CudaArch>,
        extra: bool,
    ) {
        let name = format!(
            "ferrum-{platform}{}.tar.gz",
            cuda.map_or("", CudaArch::suffix)
        );
        let directory = tempfile::tempdir_in(self.root.path()).unwrap();
        fs::copy(&self.executable, directory.path().join("ferrum")).unwrap();
        fs::write(directory.path().join("LICENSE"), b"fixture license").unwrap();
        fs::write(directory.path().join("README.md"), b"fixture readme").unwrap();
        let mut members = vec!["ferrum", "LICENSE", "README.md"];
        if cuda.is_some() {
            fs::write(
                directory.path().join("CUDA-BUILD.txt"),
                b"fixture CUDA runtime",
            )
            .unwrap();
            members.push("CUDA-BUILD.txt");
        }
        if extra {
            fs::write(directory.path().join("unexpected"), b"must reject").unwrap();
            members.push("unexpected");
        }
        let archive = directory.path().join("asset.tar.gz");
        assert!(Command::new("tar")
            .env("LC_ALL", "C")
            .env("LANG", "C")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(directory.path())
            .args(members)
            .status()
            .unwrap()
            .success());
        let bytes = fs::read(&archive).unwrap();
        let prefix = format!("/v{version}/{name}");
        self.assets.insert(
            format!("{prefix}.sha256"),
            format!("{:x}  {name}\n", Sha256::digest(&bytes)).into_bytes(),
        );
        self.assets.insert(
            format!("{prefix}.binary.sha256"),
            format!(
                "{:x}  ferrum\n",
                Sha256::digest(fs::read(&self.executable).unwrap())
            )
            .into_bytes(),
        );
        self.assets.insert(prefix, bytes);
    }
    fn host(&self) -> TempDir {
        let root = tempfile::Builder::new()
            .prefix("ferrum user 中文 ")
            .tempdir()
            .unwrap();
        fs::create_dir(root.path().join("commands")).unwrap();
        for command in ["uname", "nvidia-smi", "system_profiler"] {
            symlink(&self.executable, root.path().join("commands").join(command)).unwrap();
        }
        root
    }
    fn run(
        &self,
        host: &Path,
        server: &Server,
        version: &str,
        os: &str,
        backend: &str,
        caps: Option<&str>,
        missing: bool,
    ) -> Output {
        self.command(host, server, version, os, backend, caps, missing)
            .output()
            .unwrap()
    }
    fn command(
        &self,
        host: &Path,
        server: &Server,
        version: &str,
        os: &str,
        backend: &str,
        caps: Option<&str>,
        missing: bool,
    ) -> Command {
        let path = format!(
            "{}:{}:/usr/bin:/bin:/usr/sbin:/sbin",
            host.join(".local/bin").display(),
            host.join("commands").display()
        );
        let mut command = Command::new("sh");
        command
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/install.sh"))
            .args([
                "--version",
                version,
                "--backend",
                backend,
                "--release-base-url",
                &server.url,
            ])
            .env("HOME", host)
            .env("SHELL", "/bin/bash")
            .env("PATH", path)
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .env("FIXTURE_OS", os)
            .env(
                "FIXTURE_ARCH",
                if os == "Darwin" { "arm64" } else { "x86_64" },
            )
            .env_remove("FIXTURE_GPU_CAPABILITIES")
            .env_remove("FIXTURE_METAL_INFO")
            .env_remove("FIXTURE_MISSING_CUDA");
        if let Some(caps) = caps {
            command.env("FIXTURE_GPU_CAPABILITIES", caps);
        }
        if missing {
            command.env("FIXTURE_MISSING_CUDA", "1");
        }
        command
    }
}

#[test]
fn macos_without_metal_installs_cpu_and_explicit_gpu_fails_before_download() {
    let mut fixture = Fixture::new("1.2.3");
    fixture.asset("1.2.3", "macos-aarch64-cpu", false, false);
    let server = Server::new(fixture.assets.clone());
    for backend in ["auto", "cpu", "metal"] {
        let host = fixture.host();
        let output = fixture
            .command(
                host.path(),
                &server,
                "1.2.3",
                "Darwin",
                backend,
                None,
                false,
            )
            .env("FIXTURE_METAL_INFO", r#"{"SPDisplaysDataType":[]}"#)
            .output()
            .unwrap();
        if backend == "metal" {
            assert!(!output.status.success());
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("Metal requires a supported GPU")
            );
            assert!(!host.path().join(".local/bin/ferrum").exists());
        } else {
            success(&output);
            let installed = fs::read_link(host.path().join(".local/bin/ferrum")).unwrap();
            assert!(installed.to_str().unwrap().contains("/1.2.3-cpu-"));
            let startup = Command::new(installed).arg("--version").output().unwrap();
            success(&startup);
            assert_eq!(
                String::from_utf8(startup.stdout).unwrap().trim(),
                "ferrum 1.2.3"
            );
        }
    }
}

fn success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

struct VersionSession {
    child: Child,
    replies: mpsc::Receiver<String>,
}
impl VersionSession {
    fn start(binary: &Path) -> Self {
        let mut child = Command::new(binary)
            .arg("--version-session")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (send, replies) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if send.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self { child, replies }
    }
    fn version(&mut self) -> String {
        assert!(self.child.try_wait().unwrap().is_none());
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(b"version\n")
            .unwrap();
        self.replies.recv_timeout(Duration::from_secs(5)).unwrap()
    }
    fn finish(mut self) {
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(b"quit\n")
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "fixture did not exit normally: {status}");
                return;
            }
            assert!(Instant::now() < deadline, "fixture did not finish normally");
            thread::sleep(Duration::from_millis(10));
        }
    }
}
impl Drop for VersionSession {
    fn drop(&mut self) {
        // A failed assertion still owns and cleans up only this test's child.
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

#[test]
fn actual_download_install_repeat_and_upgrade_preserve_profiles_and_models() {
    let mut first = Fixture::new("1.2.3");
    first.asset("1.2.3", "macos-aarch64", false, false);
    let mut next = Fixture::new("1.2.4");
    next.asset("1.2.4", "macos-aarch64", false, false);
    let mut assets = first.assets.clone();
    assets.extend(next.assets.clone());
    let server = Server::new(assets);
    let host = first.host();
    fs::write(host.path().join(".bashrc"), b"# existing user settings\n").unwrap();
    fs::write(
        host.path().join(".bash_login"),
        b"# existing login settings\n",
    )
    .unwrap();
    fs::create_dir(host.path().join("models")).unwrap();
    fs::write(host.path().join("models/weights"), b"keep model bytes").unwrap();
    let output = first.run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false);
    success(&output);
    // Feedback must remain visible when the installer is captured by a pipe or
    // CI job, and identify each payload/checksum rather than only the release.
    let log = String::from_utf8_lossy(&output.stderr);
    for suffix in ["", ".sha256", ".binary.sha256"] {
        let name = format!("ferrum-macos-aarch64.tar.gz{suffix}");
        assert!(log.contains(&format!("Downloading {name}...")), "{log}");
        assert!(log.contains(&format!("Downloaded {name}.")), "{log}");
    }
    let first_link = fs::read_link(host.path().join(".local/bin/ferrum")).unwrap();
    let mut session = VersionSession::start(&host.path().join(".local/bin/ferrum"));
    let original_pid = session.child.id();
    assert_eq!(session.version(), "ferrum 1.2.3");
    let before_repeat = server.requests();
    success(&first.run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false));
    assert_eq!(
        &server.requests()[before_repeat.len()..],
        [
            "/v1.2.3/ferrum-macos-aarch64.tar.gz.sha256",
            "/v1.2.3/ferrum-macos-aarch64.tar.gz.binary.sha256"
        ]
    );
    assert_eq!(session.version(), "ferrum 1.2.3");
    let profile = fs::read_to_string(host.path().join(".bashrc")).unwrap();
    assert!(profile.starts_with("# existing user settings\n"));
    let login = fs::read_to_string(host.path().join(".bash_login")).unwrap();
    assert!(login.starts_with("# existing login settings\n"));
    assert_eq!(login.matches("# >>> Ferrum installer PATH >>>").count(), 1);
    assert!(!host.path().join(".profile").exists());
    assert_eq!(
        profile.matches("# >>> Ferrum installer PATH >>>").count(),
        1
    );
    success(&first.run(
        host.path(),
        &server,
        "1.2.4",
        "Darwin",
        "metal",
        None,
        false,
    ));
    assert_ne!(
        fs::read_link(host.path().join(".local/bin/ferrum")).unwrap(),
        first_link
    );
    assert!(first_link.is_file());
    assert_eq!(session.child.id(), original_pid);
    assert_eq!(session.version(), "ferrum 1.2.3");
    let new_entry = Command::new(host.path().join(".local/bin/ferrum"))
        .arg("--version")
        .output()
        .unwrap();
    success(&new_entry);
    assert_eq!(
        String::from_utf8(new_entry.stdout).unwrap().trim(),
        "ferrum 1.2.4"
    );
    session.finish();
    assert_eq!(
        fs::read(host.path().join("models/weights")).unwrap(),
        b"keep model bytes"
    );
}

#[test]
fn readonly_profile_failure_keeps_the_previous_version_selected() {
    let mut first = Fixture::new("1.2.3");
    first.asset("1.2.3", "macos-aarch64", false, false);
    let mut next = Fixture::new("1.2.4");
    next.asset("1.2.4", "macos-aarch64", false, false);
    let mut assets = first.assets.clone();
    assets.extend(next.assets.clone());
    let server = Server::new(assets);
    let host = first.host();
    success(&first.run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false));
    let binary = host.path().join(".local/bin/ferrum");
    let old_link = fs::read_link(&binary).unwrap();
    let old_bytes = fs::read(&binary).unwrap();
    // A user can create a login profile after the first installation. It is a
    // regular readable file, but the product must handle actual append failure.
    let profile = host.path().join(".bash_login");
    let contents = b"# existing protected login settings\n";
    fs::write(&profile, contents).unwrap();
    fs::set_permissions(&profile, fs::Permissions::from_mode(0o400)).unwrap();
    assert!(
        fs::OpenOptions::new().append(true).open(&profile).is_err(),
        "this permissions regression requires an unprivileged process; append to mode 0400 unexpectedly succeeded"
    );
    let failed = first.run(host.path(), &server, "1.2.4", "Darwin", "auto", None, false);
    assert!(!failed.status.success());
    assert_eq!(fs::read_link(&binary).unwrap(), old_link);
    assert_eq!(fs::read(&binary).unwrap(), old_bytes);
    assert_eq!(fs::read(&profile).unwrap(), contents);
    let selected = Command::new(&binary).arg("--version").output().unwrap();
    success(&selected);
    assert_eq!(
        String::from_utf8(selected.stdout).unwrap().trim(),
        "ferrum 1.2.3"
    );
}

#[test]
fn cuda_auto_uses_actual_capability_and_loader_failure_falls_back_explicit_cuda_fails() {
    let mut fixture = Fixture::new("1.2.3");
    fixture.asset("1.2.3", "linux-x86_64", false, false);
    fixture.asset("1.2.3", "linux-x86_64", true, false);
    fixture.asset_with_arch("1.2.3", "linux-x86_64", Some(CudaArch::Sm120), false);
    let server = Server::new(fixture.assets.clone());
    for (caps, missing, expected) in [
        (None, false, "-cpu-"),
        (Some("8.9"), false, "-cuda-"),
        (Some("12.0"), false, "-cuda-"),
        (Some("8.6"), false, "-cpu-"),
        (Some("8.9"), true, "-cpu-"),
        (Some("12.0"), true, "-cpu-"),
    ] {
        let host = fixture.host();
        let result = fixture.run(
            host.path(),
            &server,
            "1.2.3",
            "Linux",
            "auto",
            caps,
            missing,
        );
        success(&result);
        assert!(fs::read_link(host.path().join(".local/bin/ferrum"))
            .unwrap()
            .to_string_lossy()
            .contains(expected));
        if missing {
            assert!(String::from_utf8_lossy(&result.stderr).contains("selecting CPU"));
        }
    }
    for caps in ["8.9", "12.0"] {
        let host = fixture.host();
        let before = server.requests().len();
        let result = fixture.run(
            host.path(),
            &server,
            "1.2.3",
            "Linux",
            "cuda",
            Some(caps),
            true,
        );
        assert!(!result.status.success());
        assert!(!host.path().join(".local/bin/ferrum").exists());
        let log = String::from_utf8_lossy(&result.stderr);
        assert!(
            log.contains("libcudart.so.12") && log.contains("CUDA runtime"),
            "{log}"
        );
        assert!(
            log.contains("--backend cuda") && !log.contains("--release-base-url"),
            "{log}"
        );
        assert!(server.requests()[before..]
            .iter()
            .all(|path| path.contains(if caps == "8.9" {
                "-cuda-sm89."
            } else {
                "-cuda-sm120."
            })));
    }
}

#[test]
fn corrupt_hash_and_unexpected_archive_member_cannot_install() {
    for extra in [false, true] {
        let mut fixture = Fixture::new("1.2.3");
        fixture.asset("1.2.3", "macos-aarch64", false, extra);
        if !extra {
            fixture
                .assets
                .get_mut("/v1.2.3/ferrum-macos-aarch64.tar.gz")
                .unwrap()
                .push(1);
        }
        let server = Server::new(fixture.assets.clone());
        let host = fixture.host();
        let result = fixture.run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false);
        assert!(!result.status.success());
        assert!(!host.path().join(".local/bin/ferrum").exists());
        assert!(String::from_utf8_lossy(&result.stderr).contains(if extra {
            "archive member"
        } else {
            "SHA-256 mismatch"
        }));
    }
}

#[test]
fn unmanaged_binary_and_edited_managed_binary_are_preserved() {
    let mut fixture = Fixture::new("1.2.3");
    fixture.asset("1.2.3", "macos-aarch64", false, false);
    let server = Server::new(fixture.assets.clone());
    let host = fixture.host();
    fs::create_dir_all(host.path().join(".local/bin")).unwrap();
    fs::write(host.path().join(".local/bin/ferrum"), b"other installer").unwrap();
    assert!(!fixture
        .run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false)
        .status
        .success());
    assert_eq!(
        fs::read(host.path().join(".local/bin/ferrum")).unwrap(),
        b"other installer"
    );
    fs::remove_file(host.path().join(".local/bin/ferrum")).unwrap();
    success(&fixture.run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false));
    fs::write(host.path().join(".local/bin/ferrum"), b"user edited").unwrap();
    assert!(!fixture
        .run(host.path(), &server, "1.2.3", "Darwin", "auto", None, false)
        .status
        .success());
    assert_eq!(
        fs::read(host.path().join(".local/bin/ferrum")).unwrap(),
        b"user edited"
    );
}
