//! Built-in model registry, cache resolution, `loopy pull`, and `loopy models`.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::Context;
use clap::Args;
use loopy_gguf::GgufFile;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::sys::format_bytes;

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub filename: &'static str,
    pub url: &'static str,
    pub env_url_override: Option<&'static str>,
    pub expected_bytes: Option<u64>,
    pub expected_sha256: Option<&'static str>,
    pub description: &'static str,
}

pub const BUILTIN_MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "qwen4-35b",
        aliases: &["qwen4", "qwen4-35b-a3b", "qwen4-35b-q4_k_m"],
        filename: "Qwen4-35B-A3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-Q4_K_M.gguf",
        env_url_override: Some("LOOPY_QWEN4_URL"),
        expected_bytes: Some(37_308_182_816),
        expected_sha256: Some("e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7"),
        description: "Qwen4-35B-A3B Q4_K_M MoE (CUDA RTX 5090, MTP + continuous batching)",
    },
    ModelSpec {
        name: "gemma4-26b",
        aliases: &["gemma4", "gemma4-26b-q4_0"],
        filename: "gemma-4-26B_q4_0-it.gguf",
        url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
        env_url_override: None,
        expected_bytes: Some(14_439_363_584),
        expected_sha256: Some("3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"),
        description: "Gemma 4 26B-A4B MoE QAT Q4_0 (Apple Silicon Metal + CUDA)",
    },
    ModelSpec {
        name: "gemma4-26b-q2k",
        aliases: &["gemma4-q2k"],
        filename: "google_gemma-4-26B-A4B-it-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/10f3b41bcf8d3047f4e136e7197ffc2dd1654c9d/google_gemma-4-26B-A4B-it-Q2_K.gguf",
        env_url_override: None,
        expected_bytes: Some(10_951_927_936),
        expected_sha256: Some("c9247d1f76eef1abd14aea173df4229bb7c298bece7d13e0cf4acd893dd754e4"),
        description: "Gemma 4 26B-A4B MoE Q2_K compact build",
    },
    ModelSpec {
        name: "gemma4-26b-mtp",
        aliases: &["gemma4-mtp"],
        filename: "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        env_url_override: None,
        expected_bytes: Some(461_766_816),
        expected_sha256: Some("6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"),
        description: "Gemma 4 26B-A4B MTP draft head (Q8_0)",
    },
    ModelSpec {
        name: "inkling2-mini",
        aliases: &["inkling2", "inkling2-mini-nvfp4"],
        filename: "Inkling-2-Mini-NVFP4.gguf",
        url: "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-NVFP4.gguf",
        env_url_override: Some("LOOPY_INKLING2_URL"),
        expected_bytes: Some(17_627_963_488),
        expected_sha256: Some("d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37"),
        description: "Inkling 2 Mini NVFP4 looped MoE (CUDA RTX 5090 + Metal)",
    },
    ModelSpec {
        name: "inkling2-mini-base",
        aliases: &["inkling2-base", "inkling2-mini-base-q4_k_m"],
        filename: "Inkling-2-Mini-Base-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Inkling-2-Mini-Base-GGUF/resolve/aee4648a088e059686bcc38054e3ca7477188c77/Inkling-2-Mini-Base-Q4_K_M.gguf",
        env_url_override: Some("LOOPY_INKLING2_BASE_URL"),
        expected_bytes: Some(18_313_042_240),
        expected_sha256: Some("342abda78d22e9b68591403a27b30648ec77959c737d8281be6e226a5b0f188b"),
        description: "Inkling 2 Mini Base Q4_K_M pretrained looped MoE (CUDA RTX 5090)",
    },
    ModelSpec {
        name: "inkling2-mini-dspark",
        aliases: &["inkling2-dspark", "dspark-inkling2"],
        filename: "dspark-Inkling-2-Mini-Q8_0.gguf",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf",
        env_url_override: Some("LOOPY_INKLING2_DSPARK_URL"),
        expected_bytes: Some(503_889_952),
        expected_sha256: Some("3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"),
        description: "Inkling 2 Mini DSpark speculative drafter (Q8_0)",
    },
];

/// Returns the local cache directory where Loopy stores and searches for GGUF models.
pub fn default_models_dir() -> PathBuf {
    for var in ["LOOPY_MODELS_DIR", "LOOPY_MODEL_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                return PathBuf::from(val);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(".cache").join("loopy").join("models");
    }
    PathBuf::from(".loopy/models")
}

/// Finds a built-in model entry by canonical name or alias (case-insensitive).
pub fn lookup_builtin_spec(name: &str) -> Option<&'static ModelSpec> {
    let key = name.trim().to_ascii_lowercase();
    BUILTIN_MODELS.iter().find(|spec| {
        spec.name == key
            || spec.aliases.iter().any(|a| *a == key)
            || spec.filename.eq_ignore_ascii_case(&key)
    })
}

/// Resolves a CLI `--model` argument that may be a path, a built-in alias, or a filename inside `default_models_dir()`.
pub fn resolve_model_arg(raw: &Path) -> anyhow::Result<PathBuf> {
    if raw.exists() {
        return Ok(raw.to_path_buf());
    }

    let raw_str = raw.to_string_lossy();
    let is_bare_name = !raw_str.contains('/') && !raw_str.contains('\\');
    let models_dir = default_models_dir();

    if is_bare_name {
        if let Some(spec) = lookup_builtin_spec(&raw_str) {
            let candidate = models_dir.join(spec.filename);
            if candidate.exists() {
                return Ok(candidate);
            }
            let local_candidate = PathBuf::from(spec.filename);
            if local_candidate.exists() {
                return Ok(local_candidate);
            }
            anyhow::bail!(
                "Model '{}' ({}) was not found at {}. Run `loopy pull {}` or pass a path to a local .gguf file.",
                spec.name,
                spec.filename,
                candidate.display(),
                spec.name
            );
        }

        for candidate_name in [raw_str.as_ref(), &format!("{raw_str}.gguf")] {
            let candidate = models_dir.join(candidate_name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }

    anyhow::bail!("Model file not found: {}", raw.display());
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDownload {
    pub url: String,
    pub filename: String,
    pub expected_bytes: Option<u64>,
    pub expected_sha256: Option<String>,
    pub canonical_name: Option<String>,
}

/// Parses a pull source (built-in alias, `hf://...`, or `https://...`) into a download URL and filename.
pub fn parse_pull_source(
    source: &str,
    custom_filename: Option<&str>,
) -> anyhow::Result<ResolvedDownload> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Model source cannot be empty");
    }

    if let Some(spec) = lookup_builtin_spec(trimmed) {
        let env_override = spec
            .env_url_override
            .and_then(|env_name| std::env::var(env_name).ok())
            .filter(|v| !v.trim().is_empty());
        let (url, expected_bytes, expected_sha256) = match env_override {
            Some(u) => (u, None, None),
            None => (
                spec.url.to_string(),
                spec.expected_bytes,
                spec.expected_sha256.map(str::to_string),
            ),
        };
        if url.is_empty() {
            anyhow::bail!(
                "Built-in model '{}' has no default download URL; set {} or place {} in {}.",
                spec.name,
                spec.env_url_override.unwrap_or("the override URL env var"),
                spec.filename,
                default_models_dir().display(),
            );
        }
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| spec.filename.to_string());
        return Ok(ResolvedDownload {
            url,
            filename,
            expected_bytes,
            expected_sha256,
            canonical_name: Some(spec.name.to_string()),
        });
    }

    if let Some(rest) = trimmed.strip_prefix("hf://") {
        // Supports:
        //   hf://owner/repo/path/to/file.gguf
        //   hf://owner/repo:path/to/file.gguf
        let (repo_and_file, explicit_colon) = if let Some((repo, file)) = rest.split_once(':') {
            (Some((repo, file)), true)
        } else {
            (None, false)
        };
        let (owner_repo, file_path) = if let Some((repo, file)) = repo_and_file {
            (repo.trim_matches('/'), file.trim_start_matches('/'))
        } else {
            let parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
            if parts.len() < 3 {
                anyhow::bail!(
                    "Invalid Hugging Face URI '{trimmed}'. Expected `hf://owner/repo/file.gguf` or `hf://owner/repo:file.gguf`."
                );
            }
            let prefix_len = parts[0].len() + 1 + parts[1].len() + 1;
            let trimmed_rest = rest.trim_start_matches('/');
            let repo = &trimmed_rest[..parts[0].len() + 1 + parts[1].len()];
            let file = &trimmed_rest[prefix_len..];
            (repo, file)
        };

        if owner_repo.split('/').filter(|s| !s.is_empty()).count() != 2 || file_path.is_empty() {
            let hint = if explicit_colon {
                "hf://owner/repo:file.gguf"
            } else {
                "hf://owner/repo/file.gguf"
            };
            anyhow::bail!("Invalid Hugging Face URI '{trimmed}'. Expected `{hint}`.");
        }

        let basename = Path::new(file_path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Cannot determine filename from '{trimmed}'"))?;
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| basename.to_string());

        return Ok(ResolvedDownload {
            url: format!("https://huggingface.co/{owner_repo}/resolve/main/{file_path}"),
            filename,
            expected_bytes: None,
            expected_sha256: None,
            canonical_name: None,
        });
    }

    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
        let inferred = Path::new(without_query)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty());
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .or_else(|| inferred.map(|s| s.to_string()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Cannot infer destination filename from URL '{trimmed}'. Pass `--filename <name.gguf>`."
                )
            })?;
        return Ok(ResolvedDownload {
            url: trimmed.to_string(),
            filename,
            expected_bytes: None,
            expected_sha256: None,
            canonical_name: None,
        });
    }

    let known: Vec<&str> = BUILTIN_MODELS.iter().map(|m| m.name).collect();
    anyhow::bail!(
        "Unknown model source '{trimmed}'. Pass a built-in alias ({}) or `hf://owner/repo/file.gguf` or an `https://` URL.",
        known.join(", ")
    );
}

#[derive(Debug, Args)]
pub struct PullArgs {
    /// Model alias (e.g. `qwen4-35b`, `gemma4-26b`), `hf://owner/repo/file.gguf`, or direct URL.
    pub source: String,
    /// Override destination directory (defaults to `$LOOPY_MODELS_DIR` or `~/.cache/loopy/models`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Override the saved filename.
    #[arg(long)]
    pub filename: Option<String>,
    /// Re-download even if the target file already exists.
    #[arg(long)]
    pub force: bool,
    /// Print the resolved download URL and destination path without downloading.
    #[arg(long)]
    pub dry_run: bool,
    /// Expected 64-character hex SHA-256 digest for new and cached files.
    #[arg(long)]
    pub sha256: Option<String>,
    /// Skip SHA-256 checksum verification for new and cached files.
    #[arg(long)]
    pub no_verify: bool,
}

/// Validates and lowercases a 64-hex-digit SHA-256 digest string.
fn normalize_sha256_hex(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!(
            "Invalid SHA-256 digest '{trimmed}': expected 64 hexadecimal characters"
        );
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn compute_file_sha256(mut file: File) -> anyhow::Result<String> {
    file.rewind()?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut hasher = Sha256::new();
    std::io::copy(&mut reader, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// Returns the host of an `https://` URL in lowercase.
///
/// Returns `None` for any other scheme and for an authority with anything besides a plain
/// host name and an optional `:443`. User info, other ports, IP literals, escapes and
/// backslashes all give `None`. The caller only sends credentials on `Some`, so a URL this
/// parser and curl could read differently never gets a token.
fn https_host(url: &str) -> Option<String> {
    const SCHEME: &str = "https://";
    let scheme = url.get(..SCHEME.len())?;
    if !scheme.eq_ignore_ascii_case(SCHEME) {
        return None;
    }
    let rest = &url[SCHEME.len()..];
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = match authority.split_once(':') {
        Some((host, "443")) => host,
        Some(_) => return None,
        None => authority,
    };
    let valid = !host.is_empty()
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-');
    valid.then(|| host.to_ascii_lowercase())
}

/// True when `url` is an `https://` URL on `huggingface.co` or one of its subdomains.
fn is_huggingface_url(url: &str) -> bool {
    match https_host(url) {
        Some(host) => host == "huggingface.co" || host.ends_with(".huggingface.co"),
        None => false,
    }
}

/// Builds the curl config text that adds the Hugging Face token header.
///
/// curl reads it from stdin (`--config -`), which keeps the token out of the process
/// arguments where other local users could see it. Tokens with characters that would
/// need escaping in a curl config file or an HTTP header are refused.
fn curl_auth_config(token: &str) -> anyhow::Result<String> {
    let ok = !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\');
    if !ok {
        anyhow::bail!(
            "The Hugging Face token in `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` has characters that are not valid in a token."
        );
    }
    Ok(format!("header = \"Authorization: Bearer {token}\"\n"))
}

/// Apply identical checks to a completed download and an existing destination.
fn verify_model_file(
    path: &Path,
    resolved: &ResolvedDownload,
    expected_sha256: Option<&str>,
    no_verify: bool,
) -> anyhow::Result<u64> {
    // Inspect the same open file throughout, even if a concurrent pull publishes a new one.
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    anyhow::ensure!(meta.is_file() && meta.len() > 0, "Model file is empty or not a regular file");
    if let Some(expected) = resolved.expected_bytes {
        anyhow::ensure!(
            meta.len() == expected,
            "Model size mismatch for {}. Expected {expected} bytes, got {}",
            resolved.filename,
            meta.len()
        );
    }
    if resolved.canonical_name.is_some() || resolved.filename.to_ascii_lowercase().ends_with(".gguf") {
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).context("Missing GGUF magic bytes")?;
        anyhow::ensure!(&magic == b"GGUF", "Missing GGUF magic bytes in {}", resolved.filename);
    }
    if let Some(expected) = expected_sha256 {
        if no_verify {
            eprintln!("Warning: skipping SHA-256 verification for {} (--no-verify)", resolved.filename);
        } else {
            eprintln!("Verifying SHA-256...");
            let actual = compute_file_sha256(file)?;
            anyhow::ensure!(
                actual == expected,
                "SHA-256 mismatch for {}: expected {expected}, got {actual}",
                resolved.filename
            );
        }
    }
    Ok(meta.len())
}

// Keep a stable lock file beside the resumable download. The OS releases
// the lock on exit. Unlinking the file could allow two independent locks.
fn lock_download(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).truncate(false).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0);
    }
    let file = options.open(path)?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: file owns this descriptor throughout the call.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(file)
}

pub fn execute_pull(args: PullArgs) -> anyhow::Result<()> {
    let resolved = parse_pull_source(&args.source, args.filename.as_deref())?;
    let cli_sha256 = args
        .sha256
        .as_deref()
        .map(normalize_sha256_hex)
        .transpose()?;
    let expected_sha256 = cli_sha256.or_else(|| resolved.expected_sha256.clone());
    anyhow::ensure!(
        Path::new(&resolved.filename).file_name() == Some(resolved.filename.as_ref()),
        "Use --dir for the destination directory and --filename for a single file name."
    );
    let dest_dir = args.dir.unwrap_or_else(default_models_dir);
    let dest_path = dest_dir.join(&resolved.filename);
    let part_path = dest_dir.join(format!("{}.part", resolved.filename));

    if args.dry_run {
        println!("source: {}", args.source);
        println!("url: {}", resolved.url);
        println!("destination: {}", dest_path.display());
        if let Some(bytes) = resolved.expected_bytes {
            println!("expected_size: {} ({bytes} bytes)", format_bytes(bytes));
        }
        if let Some(ref hex) = expected_sha256 {
            println!("expected_sha256: {hex}");
        }
        return Ok(());
    }

    let use_cached = || -> anyhow::Result<()> {
        let size = verify_model_file(&dest_path, &resolved, expected_sha256.as_deref(), args.no_verify)
            .map_err(|err| anyhow::anyhow!(
                "Cached model {} failed validation. {err:#}. Use --force to re-download.",
                dest_path.display()
            ))?;
        eprintln!(
            "Model already present at {} ({}). Pass --force to re-download.",
            dest_path.display(),
            format_bytes(size)
        );
        Ok(())
    };
    if !args.force && dest_path.try_exists()? {
        return use_cached();
    }

    std::fs::create_dir_all(&dest_dir)
        .with_context(|| format!("failed to create models dir {}", dest_dir.display()))?;

    let lock_path = dest_dir.join(format!(".{}.part.lock", resolved.filename));
    let _lock = lock_download(&lock_path).with_context(|| {
        format!(
            "Cannot lock {} for download. Another pull may be in progress or the directory may be read-only.",
            dest_path.display()
        )
    })?;
    // Another writer may have finished between the first check and the lock.
    if !args.force && dest_path.try_exists()? {
        return use_cached();
    }
    if args.force && part_path.try_exists()? {
        std::fs::remove_file(&part_path)
            .with_context(|| format!("Cannot restart partial download {}", part_path.display()))?;
    }

    eprintln!("Downloading {}", resolved.url);
    eprintln!("Destination {}", dest_path.display());

    let mut cmd = Command::new("curl");
    cmd.arg("--fail")
        .arg("--location")
        .arg("--continue-at")
        .arg("-")
        .arg("--output")
        .arg(&part_path);

    // The token goes only to Hugging Face over HTTPS. curl does not forward an
    // `Authorization` header to another host when it follows a redirect.
    let mut auth_config = None;
    if let Ok(token) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
    {
        if !token.trim().is_empty() && is_huggingface_url(&resolved.url) {
            auth_config = Some(curl_auth_config(token.trim())?);
        }
    }
    if auth_config.is_some() {
        cmd.arg("--config").arg("-");
    }
    cmd.arg(&resolved.url)
        .stdin(if auth_config.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    let mut child = cmd
        .spawn()
        .context("failed to spawn `curl` (install curl to use `loopy pull`)")?;
    let mut token_sent = Ok(());
    if let Some(config) = auth_config {
        // Dropping the handle closes the pipe, which ends curl's config input.
        if let Some(mut stdin) = child.stdin.take() {
            token_sent = stdin.write_all(config.as_bytes());
        }
    }
    let status = child.wait().context("failed to wait for `curl`")?;
    token_sent.context("failed to pass the Hugging Face token to `curl`")?;
    if !status.success() {
        anyhow::bail!(
            "`curl` failed with exit status {status} while downloading {}",
            resolved.url
        );
    }

    let size = match verify_model_file(&part_path, &resolved, expected_sha256.as_deref(), args.no_verify) {
        Ok(size) => size,
        Err(err) => {
            // Keep short partial downloads resumable. An invalid complete file
            // cannot be fixed by appending more data.
            let incomplete = resolved.expected_bytes.is_some_and(|expected| {
                std::fs::metadata(&part_path).is_ok_and(|meta| meta.len() > 0 && meta.len() < expected)
            });
            if !incomplete {
                let _ = std::fs::remove_file(&part_path);
            }
            return Err(err);
        }
    };
    // Publish only the validated download, keeping a previous good file in
    // place if the download or replacement fails.
    std::fs::rename(&part_path, &dest_path)?;

    eprintln!(
        "Saved {} ({}) to {}",
        resolved.filename,
        format_bytes(size),
        dest_path.display()
    );
    Ok(())
}

#[derive(Debug, Args)]
pub struct ModelsArgs {
    /// Override models cache directory (defaults to `$LOOPY_MODELS_DIR` or `~/.cache/loopy/models`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Emit machine-readable JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct LocalModelEntry {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub size_human: String,
    pub format: String,
    pub architecture: Option<String>,
    pub builtin_alias: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct BuiltinModelStatus {
    pub name: String,
    pub aliases: Vec<String>,
    pub filename: String,
    pub description: String,
    pub downloaded: bool,
    pub path: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelsReport {
    pub models_dir: String,
    pub local_models: Vec<LocalModelEntry>,
    pub catalog: Vec<BuiltinModelStatus>,
}

pub fn collect_models_report(dir: &Path) -> ModelsReport {
    let mut local_models = Vec::new();

    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("gguf") | Some("lpack")
                    )
            })
            .collect();
        paths.sort();

        for path in paths {
            let canon = path.display().to_string();
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("gguf")
                .to_ascii_lowercase();
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let arch = if ext == "gguf" {
                GgufFile::open(&path)
                    .ok()
                    .and_then(|g| g.get_str("general.architecture").map(|s| s.to_string()))
            } else {
                None
            };
            let builtin_alias = BUILTIN_MODELS
                .iter()
                .find(|spec| spec.filename == filename)
                .map(|spec| spec.name.to_string());
            local_models.push(LocalModelEntry {
                name: filename,
                path: canon,
                size_bytes,
                size_human: format_bytes(size_bytes),
                format: ext,
                architecture: arch,
                builtin_alias,
            });
        }
    }

    let catalog = BUILTIN_MODELS
        .iter()
        .map(|spec| {
            let candidate = dir.join(spec.filename);
            let exists = candidate.exists();
            BuiltinModelStatus {
                name: spec.name.to_string(),
                aliases: spec.aliases.iter().map(|s| s.to_string()).collect(),
                filename: spec.filename.to_string(),
                description: spec.description.to_string(),
                downloaded: exists,
                path: exists.then(|| candidate.display().to_string()),
            }
        })
        .collect();

    ModelsReport {
        models_dir: dir.display().to_string(),
        local_models,
        catalog,
    }
}

pub fn execute_models(args: ModelsArgs) -> anyhow::Result<()> {
    let dir = args.dir.unwrap_or_else(default_models_dir);
    let report = collect_models_report(&dir);

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Models directory: {}", report.models_dir);
    println!();
    if report.local_models.is_empty() {
        println!("No downloaded GGUF files found yet.");
    } else {
        println!(
            "Downloaded models:\n  {:<34} {:<10} {:<10} Path",
            "Filename", "Size", "Arch"
        );
        for item in &report.local_models {
            println!(
                "  {:<34} {:<10} {:<10} {}",
                item.name,
                item.size_human,
                item.architecture.as_deref().unwrap_or(&item.format),
                item.path
            );
        }
    }

    println!("\nBuilt-in catalog (`loopy pull <name>`):");
    println!(
        "  {:<18} {:<11} {:<32} Description",
        "Name", "Status", "Filename"
    );
    for entry in &report.catalog {
        println!(
            "  {:<18} {:<11} {:<32} {}",
            entry.name,
            if entry.downloaded { "ready" } else { "available" },
            entry.filename,
            entry.description
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_builtin_aliases_and_urls() {
        let qwen = parse_pull_source("qwen4", None).unwrap();
        assert_eq!(qwen.canonical_name.as_deref(), Some("qwen4-35b"));
        assert_eq!(qwen.filename, "Qwen4-35B-A3B-Q4_K_M.gguf");
        assert!(qwen.url.contains("Qwen4-35B-A3B-Q4_K_M.gguf"));

        let gemma = parse_pull_source("gemma4-26b", Some("custom.gguf")).unwrap();
        assert_eq!(gemma.filename, "custom.gguf");
        assert!(gemma.url.contains("gemma-4-26B_q4_0-it.gguf"));
    }

    #[test]
    fn resolves_hf_and_https_sources() {
        let slash = parse_pull_source("hf://bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf", None)
            .unwrap();
        assert_eq!(
            slash.url,
            "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf"
        );
        assert_eq!(slash.filename, "Qwen4-35B-A3B-Q4_K_M.gguf");

        let colon = parse_pull_source("hf://unsloth/test-repo:weights/model.gguf", None).unwrap();
        assert_eq!(
            colon.url,
            "https://huggingface.co/unsloth/test-repo/resolve/main/weights/model.gguf"
        );
        assert_eq!(colon.filename, "model.gguf");

        let https = parse_pull_source("https://example.com/path/model.gguf?download=1", None).unwrap();
        assert_eq!(https.filename, "model.gguf");
    }

    #[test]
    fn token_host_check_accepts_only_huggingface_over_https() {
        for url in [
            "https://huggingface.co/x.gguf",
            "https://huggingface.co",
            "https://huggingface.co/",
            "https://huggingface.co?download=1",
            "https://huggingface.co:443/x.gguf",
            "https://cdn-lfs.huggingface.co/x",
            "https://a.b.huggingface.co/x",
            "HTTPS://HuggingFace.CO/x.gguf",
            "https://huggingface.co/owner/repo/resolve/main/a@b.gguf",
            "https://huggingface.co/evil.tld/x.gguf",
        ] {
            assert!(is_huggingface_url(url), "{url} should get the token");
        }
        for url in [
            "https://huggingface.co.evil.tld/x.gguf",
            "https://evil.tld/huggingface.co/x.gguf",
            "http://huggingface.co/x.gguf",
            "https://evilhuggingface.co/x.gguf",
            "https://evil-huggingface.co/x.gguf",
            "https://huggingface.com/x.gguf",
            "https://huggingface.co@evil.tld/x.gguf",
            "https://user:pw@huggingface.co/x.gguf",
            "https://evil.tld/x.gguf?next=https://huggingface.co/",
            "https://evil.tld/x.gguf#huggingface.co",
            "https://evil.tld?.huggingface.co/x.gguf",
            "https://evil.tld#.huggingface.co/x.gguf",
            "https://evil.tld\\.huggingface.co/x.gguf",
            "https://evil.tld%2f.huggingface.co/x.gguf",
            "https://huggingface.co:8443/x.gguf",
            "https://huggingface.co:/x.gguf",
            "https://huggingface.co./x.gguf.evil",
            "https://{huggingface.co,evil.tld}/x.gguf",
            "https://[::1]/huggingface.co",
            "https:///huggingface.co/x.gguf",
            "https://",
            "https:/huggingface.co/x.gguf",
            "ftp://huggingface.co/x.gguf",
            "hf.co/x.gguf",
            "https://hf.co/x.gguf",
            " https://huggingface.co/x.gguf",
            "https://hugging\tface.co/x.gguf",
            "https://.huggingface.co.evil.tld/",
            "",
            "huggingface.co",
        ] {
            assert!(!is_huggingface_url(url), "{url} must not get the token");
        }
        assert_eq!(https_host("https://CDN.Example.com:443/a"), Some("cdn.example.com".into()));
        assert_eq!(https_host("https://example.com:80/a"), None);
    }

    #[test]
    fn builtin_and_hf_sources_resolve_to_huggingface_urls() {
        for spec in BUILTIN_MODELS {
            assert!(is_huggingface_url(spec.url), "{}", spec.url);
        }
        let hf = parse_pull_source("hf://owner/repo/file.gguf", None).unwrap();
        assert!(is_huggingface_url(&hf.url));
        let other = parse_pull_source("https://example.com/path/model.gguf", None).unwrap();
        assert!(!is_huggingface_url(&other.url));
    }

    #[test]
    fn curl_auth_config_quotes_the_token_and_rejects_unsafe_ones() {
        assert_eq!(
            curl_auth_config("hf_AbC123-._~").unwrap(),
            "header = \"Authorization: Bearer hf_AbC123-._~\"\n"
        );
        for bad in ["", "a b", "a\"b", "a\\b", "a\nb", "a\rurl = \"https://evil.tld\"", "tok\u{e9}n"] {
            assert!(curl_auth_config(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn rejects_invalid_sources() {
        assert!(parse_pull_source("hf://only-owner", None).is_err());
        assert!(parse_pull_source("unknown-alias-xyz", None).is_err());
        assert!(parse_pull_source("", None).is_err());
    }

    #[test]
    fn resolves_local_model_from_custom_dir() {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("loopy_models_test_{uniq}"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("local-test.gguf");
        std::fs::write(&file, b"GGUFtest").unwrap();

        let direct = resolve_model_arg(&file).unwrap();
        assert_eq!(direct, file);

        let report = collect_models_report(&dir);
        assert_eq!(report.local_models.len(), 1);
        assert_eq!(report.local_models[0].name, "local-test.gguf");
        assert!(!report.catalog.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pull_checks_cached_models_without_replacing_them_on_error() {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("loopy_cache_test_{uniq}"));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("cached.gguf");
        let good = b"GGUFmodel";
        let digest = format!("{:X}", Sha256::digest(good));
        let args = || PullArgs {
            source: "https://example.invalid/cached.gguf".into(),
            dir: Some(dir.clone()),
            filename: None,
            force: false,
            dry_run: false,
            sha256: Some(digest.clone()),
            no_verify: false,
        };
        std::fs::write(&path, good).unwrap();
        execute_pull(args()).unwrap();
        std::fs::write(&path, b"GGUFother").unwrap();
        let err = execute_pull(args()).unwrap_err().to_string();
        assert!(err.contains("SHA-256 mismatch") && err.contains("--force"), "{err}");
        assert_eq!(std::fs::read(&path).unwrap(), b"GGUFother");
        execute_pull(PullArgs { no_verify: true, ..args() }).unwrap();
        let mut spec = parse_pull_source(&args().source, None).unwrap();
        spec.expected_bytes = Some(8);
        assert!(verify_model_file(&path, &spec, None, true).is_err());
        std::fs::write(&path, b"not GGUF").unwrap();
        let err = execute_pull(PullArgs { no_verify: true, ..args() }).unwrap_err();
        assert!(err.to_string().contains("GGUF magic"));
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn concurrent_pulls_cannot_reset_an_active_partial_download() {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("loopy_pull_lock_{uniq}"));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(".test.gguf.part.lock");
        let partial = dir.join("test.gguf.part");
        let active = lock_download(&path).unwrap();
        std::fs::write(&partial, b"GGUF in progress").unwrap();
        for force in [false, true] {
            let err = execute_pull(PullArgs {
                source: "https://example.invalid/test.gguf".into(),
                dir: Some(dir.clone()),
                filename: None,
                force,
                dry_run: false,
                sha256: None,
                no_verify: false,
            })
            .unwrap_err();
            assert!(err.to_string().contains("Cannot lock"), "{err}");
            assert_eq!(std::fs::read(&partial).unwrap(), b"GGUF in progress");
        }
        drop(active);
        drop(lock_download(&path).unwrap());
        std::fs::remove_file(partial).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn sha256_matches_nist_vectors_and_file_hasher() {
        let hash_bytes = |data: &[u8]| {
            let mut h = Sha256::new();
            h.update(data);
            format!("{:x}", h.finalize())
        };
        assert_eq!(
            hash_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hash_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hash_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million_a = vec![b'a'; 1_000_000];
        let mut h = Sha256::new();
        for chunk in million_a.chunks(17) {
            h.update(chunk);
        }
        assert_eq!(
            format!("{:x}", h.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("loopy_sha256_test_{uniq}.bin"));
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(
            compute_file_sha256(File::open(&path).unwrap()).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn normalize_sha256_hex_validates_format() {
        let upper = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
        assert_eq!(
            normalize_sha256_hex(&format!("  {upper} \n")).unwrap(),
            upper.to_ascii_lowercase()
        );
        assert!(normalize_sha256_hex("deadbeef").is_err());
        assert!(normalize_sha256_hex(&"z".repeat(64)).is_err());
    }

    #[test]
    fn builtin_specs_are_revision_and_sha256_pinned() {
        for spec in BUILTIN_MODELS {
            assert!(is_huggingface_url(spec.url), "{}", spec.url);
            assert!(spec.expected_bytes.is_some(), "{} missing expected_bytes", spec.name);
            let sha = spec
                .expected_sha256
                .unwrap_or_else(|| panic!("{} missing expected_sha256", spec.name));
            assert_eq!(normalize_sha256_hex(sha).unwrap(), sha);
            let rev = spec
                .url
                .split("/resolve/")
                .nth(1)
                .and_then(|rest| rest.split('/').next())
                .unwrap();
            assert_eq!(rev.len(), 40, "{} revision {rev} not pinned", spec.name);
            assert!(rev.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }
}
