//! Dependency-free unified build, test, and verification runner (`cargo xtask`).
//!
//! Commands:
//!   cargo xtask test                  - Run Rust workspace unit & integration tests
//!   cargo xtask verify-c99            - Build cdylib and compile/run C99 ABI smoke test
//!   cargo xtask build-python [--cuda] - Build Python SDK (maturin or cargo) and run pytest
//!   cargo xtask check-all             - Run fmt check, clippy, tests, and C99 smoke

use std::env;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask must sit at repo root")
        .to_path_buf()
}

fn run(mut cmd: Command, desc: &str) -> Result<(), String> {
    eprintln!("==> {desc}");
    let status = cmd
        .status()
        .map_err(|e| format!("{desc}: failed to spawn: {e}"))?;
    if !status.success() {
        return Err(format!("{desc}: exited with status {status}"));
    }
    Ok(())
}

fn cmd_test() -> Result<(), String> {
    let root = repo_root();
    let mut c1 = Command::new("cargo");
    c1.current_dir(&root)
        .args(["test", "--release", "-p", "darkforest-core", "--lib"]);
    run(c1, "darkforest-core unit tests (release)")?;

    let mut c2 = Command::new("cargo");
    c2.current_dir(&root)
        .args(["test", "--release", "-p", "darkforest-core", "--tests"]);
    run(c2, "darkforest-core integration tests (release)")?;
    Ok(())
}

fn cmd_verify_c99() -> Result<(), String> {
    let root = repo_root();
    let mut build = Command::new("cargo");
    build
        .current_dir(&root)
        .args(["build", "--release", "-p", "darkforest-core", "--lib"]);
    run(build, "Build darkforest-core cdylib")?;

    let tmp_exe = env::temp_dir().join(if cfg!(windows) {
        "darkforest_c_qec_smoke.exe"
    } else {
        "darkforest_c_qec_smoke"
    });

    if cfg!(windows) {
        let mut cc = Command::new("cl");
        cc.current_dir(&root).args([
            "/nologo",
            "/TC",
            "/O2",
            r"/Idarkforest-core\include",
            r"darkforest-core\examples\c_qec_smoke.c",
            &format!("/Fe:{}", tmp_exe.display()),
            "/link",
            r"target\release\darkforest_core.dll.lib",
        ]);
        run(cc, "Compile c_qec_smoke.c with MSVC")?;

        let mut exe = Command::new(&tmp_exe);
        let release_dir = root.join("target").join("release");
        let path_val = match env::var_os("PATH") {
            Some(old) => format!("{};{}", release_dir.display(), old.to_string_lossy()),
            None => release_dir.display().to_string(),
        };
        exe.current_dir(&root).env("PATH", path_val);
        run(exe, "Run C99 FFI smoke test")?;
    } else {
        let mut cc = Command::new("cc");
        let release_dir = root.join("target").join("release");
        cc.current_dir(&root).args([
            "-O2",
            "-Idarkforest-core/include",
            "darkforest-core/examples/c_qec_smoke.c",
            "-Ltarget/release",
            "-ldarkforest_core",
            &format!("-Wl,-rpath,{}", release_dir.display()),
            "-o",
            tmp_exe.to_str().unwrap(),
        ]);
        run(cc, "Compile c_qec_smoke.c with cc")?;

        let mut exe = Command::new(&tmp_exe);
        exe.current_dir(&root);
        run(exe, "Run C99 FFI smoke test")?;
    }
    Ok(())
}

fn has_cmd(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn cmd_build_python(use_cuda: bool) -> Result<(), String> {
    let root = repo_root();
    let features = if use_cuda { "python,cuda" } else { "python" };
    let py = if has_cmd("python") {
        "python"
    } else {
        "python3"
    };
    let in_venv = env::var_os("VIRTUAL_ENV").is_some() || env::var_os("CONDA_PREFIX").is_some();
    let mut use_pythonpath = false;

    if has_cmd("maturin") && in_venv {
        let mut m = Command::new("maturin");
        m.current_dir(&root).args([
            "develop",
            "--release",
            "--manifest-path",
            "darkforest-py/Cargo.toml",
            "--features",
            features,
        ]);
        run(m, "Build & install darkforest-py via maturin develop")?;
    } else if has_cmd("maturin") {
        let wheels_dir = root.join("target").join("wheels");
        if wheels_dir.exists() {
            let _ = std::fs::remove_dir_all(&wheels_dir);
        }
        std::fs::create_dir_all(&wheels_dir)
            .map_err(|e| format!("failed to create {}: {e}", wheels_dir.display()))?;

        let mut m = Command::new("maturin");
        m.current_dir(&root).args([
            "build",
            "--release",
            "--manifest-path",
            "darkforest-py/Cargo.toml",
            "--features",
            features,
            "-i",
            py,
            "--out",
            "target/wheels",
        ]);
        run(m, "Build darkforest-py wheel via maturin build")?;

        let whl = std::fs::read_dir(&wheels_dir)
            .map_err(|e| format!("failed to read {}: {e}", wheels_dir.display()))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("whl"))
            .ok_or_else(|| format!("no .whl artifact found in {}", wheels_dir.display()))?;

        let mut pip = Command::new(py);
        pip.current_dir(&root).args([
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-deps",
            whl.to_str().unwrap(),
        ]);
        run(pip, &format!("Install wheel {}", whl.display()))?;
    } else {
        let mut b = Command::new("cargo");
        b.current_dir(&root)
            .args(["build", "--release", "-p", "darkforest-py", "--features", features]);
        run(b, "Build darkforest-py cdylib via cargo")?;

        let dst_dir = root.join("darkforest-py").join("python").join("darkforest");
        let (src_name, dst_name) = if cfg!(windows) {
            ("darkforest_py.dll", "_darkforest_py.pyd")
        } else if cfg!(target_os = "macos") {
            ("libdarkforest_py.dylib", "_darkforest_py.so")
        } else {
            ("libdarkforest_py.so", "_darkforest_py.so")
        };
        let src = root.join("target").join("release").join(src_name);
        let dst = dst_dir.join(dst_name);
        std::fs::copy(&src, &dst)
            .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
        eprintln!("==> Installed {}", dst.display());
        use_pythonpath = true;
    }

    let mut pt = Command::new(py);
    pt.current_dir(&root);
    if use_pythonpath {
        pt.env("PYTHONPATH", root.join("darkforest-py").join("python"));
    }
    pt.args(["-m", "pytest", "-v", "darkforest-py/tests/test_qec_sdk.py"]);
    run(pt, "Run Python SDK pytest suite")?;
    Ok(())
}

fn cmd_check_all() -> Result<(), String> {
    let root = repo_root();
    let mut fmt = Command::new("cargo");
    fmt.current_dir(&root).args(["fmt", "--all", "--", "--check"]);
    if let Err(e) = run(fmt, "cargo fmt --check (advisory)") {
        eprintln!("[warn] {e}");
    }
    let mut clippy = Command::new("cargo");
    clippy.current_dir(&root).args([
        "clippy",
        "-p",
        "darkforest-core",
        "--lib",
        "--",
        "-D",
        "warnings",
    ]);
    if let Err(e) = run(clippy, "cargo clippy (advisory)") {
        eprintln!("[warn] {e}");
    }
    cmd_test()?;
    cmd_verify_c99()?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(|s| s.as_str()) {
        Some("test") => cmd_test(),
        Some("verify-c99") => cmd_verify_c99(),
        Some("build-python") => {
            let cuda = args.iter().any(|a| a == "--cuda");
            cmd_build_python(cuda)
        }
        Some("check-all") => cmd_check_all(),
        _ => {
            eprintln!("Usage: cargo xtask <test | verify-c99 | build-python [--cuda] | check-all>");
            return ExitCode::FAILURE;
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("[xtask ERROR] {msg}");
            ExitCode::FAILURE
        }
    }
}
