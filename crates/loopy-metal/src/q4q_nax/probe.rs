//! A driver crash can kill the process before a numeric check returns an error.
//! Each check skips a launch after an interruption and gets one retry per build and OS.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, TryLockError};

const IO_ERROR: &str = "cannot save check state";
const SKIP: &str = "check interrupted, retry next launch";
const STOP: &str = "check interrupted twice, await update";
const BUSY: &str = "another check in progress";

// Keep the original path and format for weight checks already in flight.
const WEIGHTS: &str = "loopy-nax-check.state";
const ATTENTION: &str = "loopy-nax-attn-check.state";

#[derive(Clone, Copy)]
pub(super) enum Check {
    Weights,
    Attention,
}

struct Marker {
    path: PathBuf,
    value: String,
}

fn replace(path: &Path, value: &str) -> Result<(), &'static str> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, value)
        .and_then(|_| fs::rename(&tmp, path))
        .map_err(|_| IO_ERROR)
}

impl Marker {
    fn open(path: PathBuf, key: &str) -> Result<Self, &'static str> {
        let previous = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(_) => return Err(IO_ERROR),
        };
        let value = if previous == format!("checking {key}") {
            replace(&path, &format!("retry {key}"))?;
            return Err(SKIP);
        } else if previous == format!("retry {key}") {
            format!("retrying {key}")
        } else if previous == format!("retrying {key}") {
            return Err(STOP);
        } else {
            format!("checking {key}")
        };
        Ok(Self { path, value })
    }
}

// The app can reload the model or attach a drafter. Decide once for the entire
// launch, even if a successful check removes its marker between loads.
struct Launch {
    weights: Result<Marker, &'static str>,
    attention: Result<Marker, &'static str>,
    lock: Mutex<()>,
}

impl Launch {
    fn open(dir: &Path, key: &str) -> Result<Self, &'static str> {
        fs::create_dir_all(dir).map_err(|_| IO_ERROR)?;
        Ok(Self {
            weights: Marker::open(dir.join(WEIGHTS), key),
            attention: Marker::open(dir.join(ATTENTION), key),
            lock: Mutex::new(()),
        })
    }

    fn begin(&self, check: Check) -> Result<Probe<'_>, &'static str> {
        // Attention requires working weight kernels. A failed attention check
        // or an unwritable attention marker must never disable the weights.
        let weights = self.weights.as_ref().map_err(|e| *e)?;
        let marker = match check {
            Check::Weights => weights,
            Check::Attention => self.attention.as_ref().map_err(|e| *e)?,
        };
        // A previous loader can still be running. The mutex protects no data,
        // so a panic in a completed check need not block the other check.
        let lock = match self.lock.try_lock() {
            Ok(lock) => lock,
            Err(TryLockError::WouldBlock) => return Err(BUSY),
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
        };
        replace(&marker.path, &marker.value)?;
        Ok(Probe {
            path: &marker.path,
            _lock: lock,
        })
    }
}

pub(super) struct Probe<'a> {
    path: &'a Path,
    _lock: MutexGuard<'a, ()>,
}

impl Drop for Probe<'_> {
    fn drop(&mut self) {
        // Both a successful check and a normal fallback are safe to repeat.
        let _ = fs::remove_file(self.path);
    }
}

#[cfg(target_os = "ios")]
pub(super) fn begin(check: Check) -> Result<Probe<'static>, &'static str> {
    static LAUNCH: std::sync::OnceLock<Result<Launch, &'static str>> = std::sync::OnceLock::new();
    LAUNCH
        .get_or_init(open_launch)
        .as_ref()
        .map_err(|e| *e)?
        .begin(check)
}

#[cfg(target_os = "ios")]
fn open_launch() -> Result<Launch, &'static str> {
    use objc2_foundation::{
        NSBundle, NSProcessInfo, NSSearchPathDirectory, NSSearchPathDomainMask,
        NSSearchPathForDirectoriesInDomains, NSString,
    };
    let dir = NSSearchPathForDirectoriesInDomains(
        NSSearchPathDirectory::ApplicationSupportDirectory,
        NSSearchPathDomainMask::UserDomainMask,
        true,
    )
    .firstObject()
    .ok_or(IO_ERROR)?;
    let build = NSBundle::mainBundle()
        .objectForInfoDictionaryKey(&NSString::from_str("CFBundleVersion"))
        .and_then(|v| v.downcast::<NSString>().ok())
        .ok_or("unknown app build")?;
    let os = NSProcessInfo::processInfo().operatingSystemVersion();
    let key = format!(
        "{build}/{}.{}.{}",
        os.majorVersion, os.minorVersion, os.patchVersion
    );
    Launch::open(Path::new(&dir.to_string()), &key)
}

#[cfg(test)]
mod tests {
    use super::Check::{Attention, Weights};
    use super::*;

    const KEY: &str = "15/27.2.1";

    fn dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("loopy-probe-{}-{name}", std::process::id()))
    }

    #[test]
    fn interrupted_weights_still_gate_both_checks_across_reloads() {
        let dir = dir("weights");
        let open = || Launch::open(&dir, KEY).unwrap();
        let first = open();
        std::mem::forget(first.begin(Weights).unwrap());
        assert!(!dir.join(ATTENTION).exists());
        let recovery = open();
        for _ in 0..3 {
            assert_eq!(recovery.begin(Weights).err(), Some(SKIP));
            assert_eq!(recovery.begin(Attention).err(), Some(SKIP));
        }
        let retry = open();
        drop(retry.begin(Weights).unwrap());
        // A later weight type is still part of the same retry.
        std::mem::forget(retry.begin(Weights).unwrap());
        for _ in 0..2 {
            let stopped = open();
            assert_eq!(stopped.begin(Weights).err(), Some(STOP));
            assert_eq!(stopped.begin(Attention).err(), Some(STOP));
        }
        for new_key in ["16/27.2.1", "15/27.2.2"] {
            let updated = Launch::open(&dir, new_key).unwrap();
            assert_eq!(
                updated.weights.unwrap().value,
                format!("checking {new_key}")
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn attention_cannot_disable_weights_or_reset_its_own_retry() {
        let dir = dir("attention");
        let open = || Launch::open(&dir, KEY).unwrap();
        let path = dir.join(ATTENTION);
        for attempt in 0..2 {
            let launch = open();
            drop(launch.begin(Weights).unwrap());
            std::mem::forget(launch.begin(Attention).unwrap());
            assert!(!dir.join(WEIGHTS).exists());
            let next = open();
            for _ in 0..3 {
                drop(next.begin(Weights).unwrap());
                assert_eq!(
                    next.begin(Attention).err(),
                    Some(if attempt == 0 { SKIP } else { STOP })
                );
            }
        }
        for _ in 0..2 {
            let next = open();
            drop(next.begin(Weights).unwrap());
            assert_eq!(next.begin(Attention).err(), Some(STOP));
            assert_eq!(
                fs::read_to_string(&path).unwrap(),
                format!("retrying {KEY}")
            );
        }
        let updated = Launch::open(&dir, "16/27.2.1").unwrap();
        drop(updated.begin(Attention).unwrap());
        assert!(!path.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_two_checks_cannot_overlap_even_on_different_threads() {
        let dir = dir("concurrent");
        let launch = Launch::open(&dir, KEY).unwrap();
        for check in [Weights, Attention] {
            let active = launch.begin(check).unwrap();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    assert_eq!(launch.begin(Weights).err(), Some(BUSY));
                    assert_eq!(launch.begin(Attention).err(), Some(BUSY));
                });
            });
            assert!(active.path.is_file());
            drop(active);
            assert!(!dir.join(WEIGHTS).exists() && !dir.join(ATTENTION).exists());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn normal_finish_clears_the_marker_even_after_a_retry() {
        let dir = dir("normal");
        let open = || Launch::open(&dir, KEY).unwrap();
        let first = open();
        std::mem::forget(first.begin(Attention).unwrap());
        let recovery = open();
        assert_eq!(recovery.begin(Attention).err(), Some(SKIP));
        // The weight check itself can be interrupted on the recovery launch.
        std::mem::forget(recovery.begin(Weights).unwrap());
        let next = open();
        assert_eq!(next.begin(Weights).err(), Some(SKIP));
        let retry = open();
        for (check, name) in [(Weights, WEIGHTS), (Attention, ATTENTION)] {
            let active = retry.begin(check).unwrap();
            assert_eq!(
                fs::read_to_string(dir.join(name)).unwrap(),
                format!("retrying {KEY}")
            );
            drop(active);
            assert!(!dir.join(name).exists());
        }
        let fresh = open();
        assert_eq!(fresh.weights.unwrap().value, format!("checking {KEY}"));
        assert_eq!(fresh.attention.unwrap().value, format!("checking {KEY}"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unwinding_attention_releases_the_lock_for_weights() {
        let dir = dir("unwind");
        let launch = Launch::open(&dir, KEY).unwrap();
        let result = std::panic::catch_unwind(|| {
            let _guard = launch.begin(Attention).unwrap();
            panic!("attention check failed");
        });
        assert!(result.is_err());
        assert!(!dir.join(ATTENTION).exists());
        drop(launch.begin(Weights).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failure_to_remove_the_attention_marker_leaves_weights_alone() {
        let dir = dir("cleanup");
        let launch = Launch::open(&dir, KEY).unwrap();
        let active = launch.begin(Attention).unwrap();
        // A directory cannot be removed with remove_file or read as a marker.
        fs::remove_file(active.path).unwrap();
        fs::create_dir(active.path).unwrap();
        drop(active);
        drop(launch.begin(Weights).unwrap());
        let next = Launch::open(&dir, KEY).unwrap();
        assert_eq!(next.begin(Attention).err(), Some(IO_ERROR));
        drop(next.begin(Weights).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn storage_errors_only_block_the_dependent_checks() {
        let dir = dir("unwritable");
        let open = || Launch::open(&dir, KEY).unwrap();
        let launch = open();
        let attention = dir.join(ATTENTION);
        fs::create_dir(attention.with_extension("tmp")).unwrap();
        assert_eq!(launch.begin(Attention).err(), Some(IO_ERROR));
        assert!(!attention.exists());
        drop(launch.begin(Weights).unwrap());
        fs::write(&attention, format!("checking {KEY}")).unwrap();
        let unavailable = open();
        assert_eq!(unavailable.begin(Attention).err(), Some(IO_ERROR));
        drop(unavailable.begin(Weights).unwrap());
        fs::create_dir(dir.join(WEIGHTS).with_extension("tmp")).unwrap();
        assert_eq!(launch.begin(Weights).err(), Some(IO_ERROR));
        fs::remove_dir_all(dir).unwrap();
    }
}
