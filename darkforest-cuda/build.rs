//! Build script for darkforest-cuda.
//!
//! Compiles CUDA kernels with nvcc targeting sm_120 (Blackwell, RTX 5070).
//! Set CUDA_PATH or ensure Visual Studio tools are installed when nvcc is not on PATH.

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

fn find_cuda_root() -> PathBuf {
    if let Ok(cuda_root) = env::var("CUDA_PATH") {
        let p = PathBuf::from(&cuda_root);
        if p.join("bin").join("nvcc.exe").exists() {
            return p;
        }
    }
    if let Ok(cuda_root) = env::var("CUDA_HOME") {
        let p = PathBuf::from(&cuda_root);
        if p.join("bin").join("nvcc.exe").exists() {
            return p;
        }
    }

    let cuda_base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(entries) = std::fs::read_dir(&cuda_base) {
        let mut versions: Vec<((u32, u32, u32), PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.is_dir() && p.join("bin").join("nvcc.exe").exists() {
                    let name = e.file_name().to_string_lossy().to_string();
                    Some((parse_cuda_version(&name), p))
                } else {
                    None
                }
            })
            .collect();
        versions.sort_by(|a, b| b.0.cmp(&a.0));
        if let Some((_, best)) = versions.into_iter().next() {
            return best;
        }
    }

    let candidates = [
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"),
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"),
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"),
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"),
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"),
    ];

    candidates
        .into_iter()
        .find(|p| p.join("bin").join("nvcc.exe").exists())
        .unwrap_or_else(|| {
            PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
        })
}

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
                let cl = versioned
                    .join("bin")
                    .join("Hostx64")
                    .join("x64")
                    .join("cl.exe");
                if cl.exists() {
                    return Some(cl);
                }
                let cl_alt = versioned
                    .join("bin")
                    .join("Hostx86")
                    .join("x64")
                    .join("cl.exe");
                if cl_alt.exists() {
                    return Some(cl_alt);
                }
            }
        }
    }

    None
}

fn find_cl() -> Option<PathBuf> {
    if let Ok(msvc_path) = std::env::var("MSVC_PATH") {
        let p = PathBuf::from(msvc_path);
        let cl = if p.is_file() { p } else { p.join("bin").join("Hostx64").join("x64").join("cl.exe") };
        if cl.exists() {
            return Some(cl);
        }
    }

    if let Ok(output) = std::process::Command::new("where.exe")
        .arg("cl.exe")
        .output()
    {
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

fn main() {
    println!("cargo:rustc-check-cfg=cfg(darkforest_cuda_kernels)");
    println!("cargo:rerun-if-changed=kernels/");
    println!("cargo:rerun-if-changed=build.rs");

    let cuda_path = find_cuda_root();
    let nvcc = cuda_path.join("bin").join("nvcc.exe");

    if !nvcc.exists() {
        println!("cargo:warning=nvcc not found at {nvcc:?}. Kernel compilation skipped.");
        println!(
            "cargo:warning=Install CUDA Toolkit 13.3 and set CUDA_PATH to enable GPU support."
        );
        return;
    }

    let cl = find_cl();
    if cl.is_none() {
        println!("cargo:warning=MSVC compiler (cl.exe) was not found. CUDA kernel compilation skipped.");
        return;
    }

    let cl_path = cl.as_ref().unwrap();
    println!("cargo:warning=Using NVCC: {}", nvcc.display());
    println!("cargo:warning=Using MSVC cl.exe: {}", cl_path.display());
    println!("cargo:rustc-cfg=darkforest_cuda_kernels");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernel_dir = PathBuf::from("kernels");
    let cl_path = cl.expect("cl.exe path missing after validation");
    let cl_dir = cl_path.parent().unwrap();
    let cuda_bin = cuda_path.join("bin");
    let mut path_entries = vec![
        cl_dir.to_string_lossy().to_string(),
        cuda_bin.to_string_lossy().to_string(),
    ];
    if let Some(existing) = env::var_os("PATH") {
        path_entries.push(existing.to_string_lossy().to_string());
    }
    let path_value = path_entries.join(";");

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

    for kernel in &kernels {
        let src = kernel_dir.join(kernel);
        if !src.exists() {
            println!("cargo:warning=Kernel {src:?} not found, skipping.");
            continue;
        }

        let obj_name = kernel.replace(".cu", ".o");
        let obj = out_dir.join(&obj_name);

        let mut command = std::process::Command::new(&nvcc);
        command
            .env("PATH", &path_value)
            .env("CUDA_PATH", &cuda_path)
            .env("CUDA_HOME", &cuda_path)
            .args([
                "-arch=sm_120",
                "--compiler-bindir",
                cl_dir.to_str().unwrap(),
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
        .args([
            "--lib",
            "-o",
            out_dir.join(&lib_filename).to_str().unwrap(),
        ])
        .args(kernels.iter().map(|k| {
            out_dir
                .join(k.replace(".cu", ".o"))
                .to_str()
                .unwrap()
                .to_string()
        }));

    let status = command.status().expect("Failed to link CUDA library");
    if !status.success() {
        panic!("Failed to create CUDA static library");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={lib_name}");
    println!(
        "cargo:rustc-link-search=native={}/lib/x64",
        cuda_path.display()
    );
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-cfg=darkforest_cuda_kernels");
}
