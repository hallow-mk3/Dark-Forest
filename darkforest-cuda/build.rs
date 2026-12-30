//! Cross-platform, multi-architecture build script for darkforest-cuda.
//!
//! - Supports Windows (MSVC `cl.exe`) and Linux/Unix (`nvcc` directly).
//! - Targets Ampere, Ada, Hopper, and Blackwell (`sm_80, sm_86, sm_89, sm_90, sm_120`)
//!   plus forward-compatible PTX (`compute_80`) by default on CUDA >= 12.8.
//! - Respects `DARKFOREST_CUDA_ARCH` (e.g. `"sm_89"` or `"sm_80;sm_90"`) to override
//!   target architectures and speed up local dev builds.

use std::env;
use std::path::{Path, PathBuf};

fn parse_cuda_version(name: &str) -> (u32, u32, u32) {
    let stripped = name.strip_prefix('v').unwrap_or(name);
    let mut parts = stripped.split('.').map(|s| s.parse::<u32>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

fn detect_nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = std::process::Command::new(nvcc)
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Look for "release X.Y"
    let idx = text.find("release ")?;
    let rest = &text[idx + "release ".len()..];
    let ver_str = rest.split(|c: char| c == ',' || c.is_whitespace()).next()?;
    let mut parts = ver_str.split('.').map(|s| s.parse::<u32>().ok());
    Some((parts.next()??, parts.next()??))
}

fn nvcc_filename() -> &'static str {
    if cfg!(windows) { "nvcc.exe" } else { "nvcc" }
}

fn find_cuda_root() -> Option<PathBuf> {
    let bin_name = nvcc_filename();
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(cuda_root) = env::var(var) {
            let p = PathBuf::from(&cuda_root);
            if p.join("bin").join(bin_name).exists() {
                return Some(p);
            }
        }
    }

    if cfg!(windows) {
        let cuda_base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(&cuda_base) {
            let mut versions: Vec<((u32, u32, u32), PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    if p.is_dir() && p.join("bin").join(bin_name).exists() {
                        let name = e.file_name().to_string_lossy().to_string();
                        Some((parse_cuda_version(&name), p))
                    } else {
                        None
                    }
                })
                .collect();
            versions.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, best)) = versions.into_iter().next() {
                return Some(best);
            }
        }
        None
    } else {
        for cand in [
            PathBuf::from("/usr/local/cuda"),
            PathBuf::from("/opt/cuda"),
            PathBuf::from("/usr"),
        ] {
            if cand.join("bin").join(bin_name).exists() {
                return Some(cand);
            }
        }
        if let Ok(out) = std::process::Command::new("which").arg("nvcc").output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = s.lines().next() {
                    let nvcc = PathBuf::from(line.trim());
                    return nvcc.parent().and_then(|b| b.parent()).map(|r| r.to_path_buf());
                }
            }
        }
        None
    }
}

#[cfg(windows)]
fn find_cl_from_vs() -> Option<PathBuf> {
    let roots = [
        PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools"),
        PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\2022\Community"),
        PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise"),
        PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\2022\Professional"),
        PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"),
        PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\Community"),
        PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\2019\Community"),
        PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"),
    ];

    for root in roots {
        let candidate = root.join("VC").join("Tools").join("MSVC");
        if !candidate.exists() {
            continue;
        }
        if let Ok(entries) = std::fs::read_dir(&candidate) {
            for entry in entries.flatten() {
                let versioned = entry.path();
                for host in ["Hostx64", "Hostx86"] {
                    let cl = versioned.join("bin").join(host).join("x64").join("cl.exe");
                    if cl.exists() {
                        return Some(cl);
                    }
                }
            }
        }
    }
    None
}

#[cfg(windows)]
fn find_cl() -> Option<PathBuf> {
    if let Ok(msvc_path) = env::var("MSVC_PATH") {
        let p = PathBuf::from(msvc_path);
        let cl = if p.is_file() {
            p
        } else {
            p.join("bin").join("Hostx64").join("x64").join("cl.exe")
        };
        if cl.exists() {
            return Some(cl);
        }
    }
    if let Ok(output) = std::process::Command::new("where.exe").arg("cl.exe").output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                let path = line.trim();
                if !path.is_empty() && Path::new(path).exists() {
                    return Some(PathBuf::from(path));
                }
            }
        }
    }
    find_cl_from_vs()
}

fn build_gencode_args(nvcc_ver: Option<(u32, u32)>) -> Vec<String> {
    if let Ok(override_arch) = env::var("DARKFOREST_CUDA_ARCH") {
        let mut args = Vec::new();
        for tok in override_arch.split(|c: char| c == ';' || c == ',' || c.is_whitespace()) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(num) = t.strip_prefix("sm_") {
                args.push("-gencode".to_string());
                args.push(format!("arch=compute_{num},code=sm_{num}"));
            } else if t.starts_with("arch=") {
                args.push("-gencode".to_string());
                args.push(t.to_string());
            } else {
                args.push(format!("-arch={t}"));
            }
        }
        if !args.is_empty() {
            return args;
        }
    }

    let (maj, min) = nvcc_ver.unwrap_or((12, 8));
    let mut sms: Vec<&str> = vec!["80", "86", "89", "90"];
    if (maj, min) >= (12, 8) {
        sms.push("120");
    }
    let mut args = Vec::new();
    for sm in sms {
        args.push("-gencode".to_string());
        args.push(format!("arch=compute_{sm},code=sm_{sm}"));
    }
    // Emit PTX for forward compatibility on future GPUs
    args.push("-gencode".to_string());
    args.push("arch=compute_80,code=compute_80".to_string());
    args
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(darkforest_cuda_kernels)");
    println!("cargo:rerun-if-changed=kernels/");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DARKFOREST_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    let Some(cuda_path) = find_cuda_root() else {
        println!("cargo:warning=nvcc not found. CUDA kernel compilation skipped (CPU/wgpu still available).");
        return;
    };
    let nvcc = cuda_path.join("bin").join(nvcc_filename());
    if !nvcc.exists() {
        println!("cargo:warning=nvcc not found at {nvcc:?}. Kernel compilation skipped.");
        return;
    }

    #[cfg(windows)]
    let cl_path = {
        let Some(cl) = find_cl() else {
            println!("cargo:warning=MSVC compiler (cl.exe) not found. CUDA kernel compilation skipped.");
            return;
        };
        println!("cargo:warning=Using MSVC cl.exe: {}", cl.display());
        Some(cl)
    };
    #[cfg(not(windows))]
    let cl_path: Option<PathBuf> = None;

    let nvcc_ver = detect_nvcc_version(&nvcc);
    let gencode_args = build_gencode_args(nvcc_ver);
    println!("cargo:warning=Using NVCC: {} (version={:?})", nvcc.display(), nvcc_ver);
    println!("cargo:warning=CUDA targets: {}", gencode_args.join(" "));
    println!("cargo:rustc-cfg=darkforest_cuda_kernels");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernel_dir = PathBuf::from("kernels");
    let cuda_bin = cuda_path.join("bin");
    let sep = if cfg!(windows) { ";" } else { ":" };
    let mut path_entries = Vec::new();
    if let Some(ref cl) = cl_path {
        if let Some(cl_dir) = cl.parent() {
            path_entries.push(cl_dir.to_string_lossy().to_string());
        }
    }
    path_entries.push(cuda_bin.to_string_lossy().to_string());
    if let Some(existing) = env::var_os("PATH") {
        path_entries.push(existing.to_string_lossy().to_string());
    }
    let path_value = path_entries.join(sep);

    let kernels = [
        "elementwise.cu",
        "softmax.cu",
        "layernorm.cu",
        "matmul.cu",
        "attention_fused.cu",
        "bf16_cast.cu",
        "quantization.cu",
        "quantum_adjoint.cu",
        "delta_scan.cu",
        "gated_delta_scan.cu",
        "gated_delta_wy.cu",
        "qec_bp.cu",
    ];

    let mut objs = Vec::new();
    for kernel in &kernels {
        let src = kernel_dir.join(kernel);
        if !src.exists() {
            println!("cargo:warning=Kernel {src:?} not found, skipping.");
            continue;
        }
        let obj = out_dir.join(kernel.replace(".cu", ".o"));
        let mut command = std::process::Command::new(&nvcc);
        command
            .env("PATH", &path_value)
            .env("CUDA_PATH", &cuda_path)
            .env("CUDA_HOME", &cuda_path)
            .args(&gencode_args);
        if let Some(ref cl) = cl_path {
            if let Some(cl_dir) = cl.parent() {
                command.args(["--compiler-bindir", cl_dir.to_str().unwrap()]);
            }
        } else {
            command.args(["-Xcompiler", "-fPIC"]);
        }
        command.args([
            "-O3",
            "-std=c++17",
            "-c",
            src.to_str().unwrap(),
            "-o",
            obj.to_str().unwrap(),
        ]);

        let status = command.status().expect("Failed to run nvcc");
        if !status.success() {
            panic!("nvcc compilation failed for {kernel}");
        }
        objs.push(obj.to_str().unwrap().to_string());
    }

    let lib_name = "darkforest_kernels";
    let is_msvc = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default() == "msvc";
    let lib_filename = if is_msvc {
        format!("{lib_name}.lib")
    } else {
        format!("lib{lib_name}.a")
    };
    let mut command = std::process::Command::new(&nvcc);
    command
        .env("PATH", &path_value)
        .env("CUDA_PATH", &cuda_path)
        .env("CUDA_HOME", &cuda_path)
        .args(["--lib", "-o", out_dir.join(&lib_filename).to_str().unwrap()])
        .args(&objs);
    let status = command.status().expect("Failed to link CUDA library");
    if !status.success() {
        panic!("Failed to create CUDA static library");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={lib_name}");
    if cfg!(windows) {
        println!("cargo:rustc-link-search=native={}/lib/x64", cuda_path.display());
    } else {
        let lib64 = cuda_path.join("lib64");
        if lib64.exists() {
            println!("cargo:rustc-link-search=native={}", lib64.display());
        } else {
            println!("cargo:rustc-link-search=native={}/lib", cuda_path.display());
        }
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
}
