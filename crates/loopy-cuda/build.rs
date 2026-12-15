use std::env;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn find_nvcc() -> PathBuf {
    let binary = format!("nvcc{}", env::consts::EXE_SUFFIX);
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(base) = env::var(var) {
            let p = PathBuf::from(base).join("bin").join(&binary);
            if p.exists() {
                return p;
            }
        }
    }
    let std_path = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if std_path.exists() {
        return std_path;
    }
    env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join(&binary))
        .find(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(binary))
}

fn parse_cuda_version(text: &str) -> Option<(u32, u32)> {
    // Looks for "release 12.8," or "release 13.0,"
    let marker = "release ";
    let pos = text.find(marker)?;
    let rest = &text[pos + marker.len()..];
    let ver_str: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let mut parts = ver_str.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn gencode_flags(version: &str) -> Vec<String> {
    if let Ok(archs) = env::var("LOOPY_CUDA_ARCHS") {
        let mut parsed: Vec<(u32, String)> = archs
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| {
                let digits = s.strip_suffix('a').unwrap_or(s);
                digits.parse::<u32>().ok().map(|n| (n, s.to_string()))
            })
            .collect();
        if !parsed.is_empty() {
            parsed.sort_by_key(|(n, s)| (*n, !s.ends_with('a')));
            parsed.dedup_by_key(|(n, _)| *n);
            let mut flags = Vec::with_capacity(parsed.len() * 2 + 2);
            for (_, arch) in &parsed {
                flags.push("-gencode".into());
                flags.push(format!("arch=compute_{arch},code=sm_{arch}"));
            }
            if let Some((_, highest)) = parsed.last() {
                let ptx_arch = highest.strip_suffix('a').unwrap_or(highest);
                flags.push("-gencode".into());
                flags.push(format!("arch=compute_{ptx_arch},code=compute_{ptx_arch}"));
            }
            return flags;
        }
    }
    if let Ok(arch) = env::var("LOOPY_CUDA_ARCH") {
        let trimmed = arch.trim();
        if !trimmed.is_empty() {
            let ptx_arch = trimmed.strip_suffix('a').unwrap_or(trimmed);
            return vec![
                "-gencode".into(),
                format!("arch=compute_{trimmed},code=sm_{trimmed}"),
                "-gencode".into(),
                format!("arch=compute_{ptx_arch},code=compute_{ptx_arch}"),
            ];
        }
    }
    let supports_sm120 = matches!(parse_cuda_version(version), Some((maj, min)) if maj > 12 || (maj == 12 && min >= 8));
    if supports_sm120 {
        // sm_120a SASS for the RTX 5090, so kernels can use the arch-specific instructions
        // (cvt e2m1x2, block-scaled MMA) behind __CUDA_ARCH_FEAT_SM120_ALL, plus portable
        // compute_120 PTX, compiled without those features, for anything else.
        vec![
            "-gencode".into(),
            "arch=compute_120a,code=sm_120a".into(),
            "-gencode".into(),
            "arch=compute_120,code=compute_120".into(),
        ]
    } else {
        // Fallback to sm_89 + PTX so CUDA < 12.8 still builds and PTX JITs on RTX 5090.
        vec![
            "-gencode".into(),
            "arch=compute_89,code=sm_89".into(),
            "-gencode".into(),
            "arch=compute_89,code=compute_89".into(),
        ]
    }
}

// Timestamps alone cannot detect a restored source file or a deleted header.
// Keep one deterministic fingerprint per translation unit in the build stamp.
fn hash_input(state: &mut DefaultHasher, path: &Path) {
    path.file_name().hash(state);
    fs::read(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
        .hash(state);
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=LOOPY_NVCC_THREADS");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_INKLING2_FMAD");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_INKLING2_TRIG_RUNTIME");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels_dir = manifest_dir.join("kernels");
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let obj_ext = if msvc { "obj" } else { "o" };
    for var in [
        "PATH",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "NVCC_CCBIN",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let nvcc = find_nvcc();
    let resolved = nvcc
        .canonicalize()
        .unwrap_or_else(|e| panic!("cannot locate nvcc ({}): {e}", nvcc.display()));
    println!("cargo:rerun-if-changed={}", nvcc.display());
    let version = Command::new(&nvcc)
        .arg("--version")
        .output()
        .expect("failed to query nvcc version");
    assert!(version.status.success(), "nvcc --version failed");
    let version = String::from_utf8_lossy(&version.stdout);
    let gencodes = gencode_flags(&version);

    let cu_files = [
        "pack_kernels.cu",
        "gemv_decode.cu",
        "attention.cu",
        "gemm_mma.cu",
        "lm_head.cu",
        "assistant.cu",
        "qwen4_quant.cu",
        "qwen4_ops.cu",
        "qwen4_spec.cu",
        "cuda_api.cu",
        "qwen4_ref_f64.cu",
        "inkling2.cu",
        "inkling2_attn.cu",
        "inkling2_prefill.cu",
        "inkling2_prefill_attn.cu",
        "inkling2_dspark.cu",
        "inkling2_mega.cu",
        "inkling2_batch.cu",
    ];
    let ink2_fmad = env::var("LOOPY_CUDA_INKLING2_FMAD").is_ok_and(|v| v.trim() == "1");
    let ink2_trig_rt = env::var("LOOPY_CUDA_INKLING2_TRIG_RUNTIME").is_ok_and(|v| v.trim() == "1");
    let nvcc_threads_env = env::var("LOOPY_NVCC_THREADS")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());

    let env_flags = ["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN"].map(env::var_os);
    let mut shared = DefaultHasher::new();
    (
        &nvcc,
        &resolved,
        &version,
        &env_flags,
        &gencodes,
        ink2_fmad,
        ink2_trig_rt,
    )
        .hash(&mut shared);
    hash_input(&mut shared, &manifest_dir.join("build.rs"));
    let mut headers: Vec<_> = fs::read_dir(&kernels_dir)
        .expect("cannot list CUDA kernel sources")
        .map(|entry| entry.expect("cannot inspect CUDA header").path())
        .filter(|path| {
            matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("h" | "cuh")
            )
        })
        .collect();
    headers.sort_unstable();
    for header in headers {
        hash_input(&mut shared, &header);
    }
    fs::metadata(&nvcc)
        .and_then(|md| md.modified())
        .ok()
        .hash(&mut shared);
    let flags_stamp = out_dir.join(".nvcc_flags.stamp");
    let previous = fs::read_to_string(&flags_stamp).unwrap_or_default();
    let mut flags_sig = String::new();

    let mut objs = Vec::with_capacity(cu_files.len());
    let mut stale: Vec<(&str, PathBuf, PathBuf)> = Vec::new();
    for &file in &cu_files {
        let src = kernels_dir.join(file);
        let obj = out_dir.join(format!("{file}.{obj_ext}"));
        let mut unit = shared.clone();
        hash_input(&mut unit, &src);
        let fingerprint = format!("{file} {:016x}", unit.finish());
        flags_sig.push_str(&fingerprint);
        flags_sig.push('\n');
        let up_to_date = previous.lines().any(|line| line == fingerprint)
            && fs::metadata(&obj).is_ok_and(|meta| meta.len() > 0);
        if !up_to_date {
            stale.push((file, src, obj.clone()));
        }
        objs.push(obj);
    }

    let archive = out_dir.join(if msvc {
        "loopy_cuda_kernels.lib"
    } else {
        "libloopy_cuda_kernels.a"
    });
    let any_rebuilt = !stale.is_empty();
    if any_rebuilt {
        // Until all objects and the archive are published, a retry (even with
        // the old flags) must not reuse a mixture of toolchains.
        if flags_stamp.exists() {
            fs::remove_file(&flags_stamp).expect("failed to invalidate nvcc flags stamp");
        }
        // nvcc also parallelizes a single translation unit. Respect cargo -j
        // across both levels so a small job limit works on low-memory hosts.
        let jobs = env::var("NUM_JOBS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(8);
        let workers = stale.len().min(4).min(jobs);
        let nvcc_threads = nvcc_threads_env.unwrap_or_else(|| {
            let per_file = if stale.len() <= 2 { 4 } else { 2 };
            per_file.min(jobs / workers).to_string()
        });
        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| {
                    while let Some((file, src, obj)) = {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        stale.get(idx)
                    } {
                        let mut cmd = Command::new(&nvcc);
                        cmd.arg("-c")
                            .arg("-O3")
                            .arg("-std=c++17")
                            .arg("--generate-line-info")
                            .arg("--threads")
                            .arg(&nvcc_threads)
                            .arg("-Xcompiler")
                            .arg(if msvc { "/MD" } else { "-fPIC" })
                            .arg(format!("-I{}", kernels_dir.display()));
                        for g in &gencodes {
                            cmd.arg(g);
                        }
                        let no_fmad = match *file {
                            "qwen4_ref_f64.cu" | "inkling2_attn.cu" => true,
                            "inkling2.cu" => !ink2_fmad,
                            _ => false,
                        };
                        if no_fmad {
                            // The f64 reference kernels and Inkling 2 kernels require explicit fmaf rounding without contraction.
                            cmd.arg("--fmad=false");
                        }
                        if *file == "inkling2.cu" && ink2_trig_rt {
                            cmd.arg("-DINK2_TRIG_RUNTIME");
                        }
                        let tmp = obj.with_extension(format!("tmp.{obj_ext}"));
                        cmd.arg(src).arg("-o").arg(&tmp);
                        let status = cmd.status().unwrap_or_else(|e| {
                            panic!("failed to spawn nvcc ({}): {e}", nvcc.display())
                        });
                        assert!(
                            status.success(),
                            "nvcc failed compiling {} with status {status}",
                            src.display()
                        );
                        fs::rename(tmp, obj).expect("failed to publish CUDA object");
                    }
                }));
            }
            for h in handles {
                h.join().expect("nvcc worker panicked");
            }
        });
    }

    let archive_mtime = fs::metadata(&archive)
        .ok()
        .filter(|m| m.len() > 0)
        .and_then(|m| m.modified().ok());
    let archive_stale = archive_mtime.is_none_or(|mtime| {
        objs.iter().any(|obj| {
            fs::metadata(obj)
                .and_then(|m| m.modified())
                .map_or(true, |time| time > mtime)
        })
    });
    if any_rebuilt || archive_stale {
        let tmp = archive.with_extension(if msvc { "tmp.lib" } else { "tmp.a" });
        if tmp.exists() {
            fs::remove_file(&tmp).expect("failed to clear incomplete CUDA archive");
        }
        let mut ar_cmd = Command::new(if msvc { "lib.exe" } else { "ar" });
        if msvc {
            ar_cmd.arg("/NOLOGO").arg(format!("/OUT:{}", tmp.display()));
        } else {
            ar_cmd.arg("rcs").arg(&tmp);
        }
        for obj in &objs {
            ar_cmd.arg(obj);
        }
        let ar_status = ar_cmd
            .status()
            .expect("failed to invoke CUDA object archiver");
        assert!(ar_status.success(), "failed archiving CUDA objects");
        fs::rename(tmp, &archive).expect("failed to publish CUDA archive");
    }
    if any_rebuilt {
        fs::write(&flags_stamp, &flags_sig).expect("failed to write nvcc flags stamp");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(base) = env::var(var) {
            if msvc {
                let lib = PathBuf::from(&base).join("lib").join("x64");
                if lib.exists() {
                    println!("cargo:rustc-link-search=native={}", lib.display());
                }
                continue;
            }
            let lib64 = PathBuf::from(&base).join("lib64");
            if lib64.exists() {
                println!("cargo:rustc-link-search=native={}", lib64.display());
            }
            let lib64_stubs = lib64.join("stubs");
            if lib64_stubs.exists() {
                println!("cargo:rustc-link-search=native={}", lib64_stubs.display());
            }
        }
    }
    for sys_lib in [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
    ] {
        if Path::new(sys_lib).exists() {
            println!("cargo:rustc-link-search=native={sys_lib}");
        }
    }
    println!("cargo:rustc-link-lib=static=loopy_cuda_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    if !msvc {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
