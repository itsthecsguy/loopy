//! A driver crash can kill the process before the numeric check returns an error.
//! After an interruption, skip a launch, then allow one retry on this app build and OS.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

const IO_ERROR: &str = "cannot save check state";
const SKIP: &str = "check interrupted, retry next launch";
const STOP: &str = "check interrupted twice, await update";

pub(super) struct Launch {
    path: PathBuf,
    marker: String,
    lock: Mutex<()>,
}

fn replace(path: &Path, value: &str) -> Result<(), &'static str> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, value)
        .and_then(|_| fs::rename(&tmp, path))
        .map_err(|_| IO_ERROR)
}

impl Launch {
    fn open(dir: &Path, key: &str) -> Result<Self, &'static str> {
        fs::create_dir_all(dir).map_err(|_| IO_ERROR)?;
        let path = dir.join("loopy-nax-check.state");
        let previous = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(_) => return Err(IO_ERROR),
        };
        let marker = if previous == format!("checking {key}") {
            replace(&path, &format!("retry {key}"))?;
            return Err(SKIP);
        } else if previous == format!("retry {key}") {
            format!("retrying {key}")
        } else if previous == format!("retrying {key}") {
            return Err(STOP);
        } else {
            format!("checking {key}")
        };
        Ok(Self {
            path,
            marker,
            lock: Mutex::new(()),
        })
    }

    fn begin(&self) -> Result<Probe<'_>, &'static str> {
        // Only one loader can own the marker.
        let lock = self
            .lock
            .try_lock()
            .map_err(|_| "another check in progress")?;
        replace(&self.path, &self.marker)?;
        Ok(Probe {
            path: &self.path,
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

// Share the decision with every engine in this process, including fallback
// loads and drafter attachment. Only the initializer can claim an interruption.
type Decision = OnceLock<Result<Launch, &'static str>>;

fn take_interruption(cell: &Decision, open: impl FnOnce() -> Result<Launch, &'static str>) -> bool {
    let mut interrupted = false;
    cell.get_or_init(|| {
        let decision = open();
        // SKIP is returned only *after* checking -> retry is on disk.
        interrupted = matches!(decision, Err(SKIP));
        decision
    });
    interrupted
}

#[cfg(target_os = "ios")]
static LAUNCH: Decision = Decision::new();

/// Call once at app startup, even after a clean exit. True only for the first
/// interruption on this build and OS. The check stays off for the whole launch.
#[cfg(target_os = "ios")]
pub fn take_interrupted_check() -> bool {
    take_interruption(&LAUNCH, open_launch)
}

/// Whether loads must use the usual kernels for this recovery launch.
#[cfg(target_os = "ios")]
pub fn skipping_interrupted_check() -> bool {
    matches!(LAUNCH.get(), Some(&Err(SKIP)))
}

#[cfg(target_os = "ios")]
pub(super) fn begin() -> Result<Probe<'static>, &'static str> {
    LAUNCH
        .get_or_init(open_launch)
        .as_ref()
        .map_err(|e| *e)?
        .begin()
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
    use super::*;

    fn dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("loopy-probe-{}-{name}", std::process::id()))
    }

    #[test]
    fn interrupted_check_skips_a_launch_then_allows_one_retry() {
        let dir = dir("interrupted");
        let key = "15/27.2.1";
        let open = || Launch::open(&dir, key);
        let first = open().unwrap();
        std::mem::forget(first.begin().unwrap());

        let recovery = Decision::new();
        assert!(take_interruption(&recovery, open));
        assert_eq!(
            fs::read_to_string(&first.path).unwrap(),
            format!("retry {key}")
        );
        assert!(!take_interruption(&recovery, open));
        // Drafter attachment and fallback loads must still skip the check.
        assert_eq!(recovery.get_or_init(open).as_ref().err(), Some(&SKIP));

        // Killed on the recovery launch, even before a new check could run.
        let next = Decision::new();
        assert!(!take_interruption(&next, open));
        std::mem::forget(next.get_or_init(open).as_ref().unwrap().begin().unwrap());
        for _ in 0..2 {
            let stopped = Decision::new();
            assert!(!take_interruption(&stopped, open));
            assert_eq!(stopped.get_or_init(open).as_ref().err(), Some(&STOP));
        }
        for new_key in ["16/27.2.1", "15/27.2.2"] {
            assert!(Launch::open(&dir, new_key).is_ok());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stale_or_unconsumable_markers_do_not_defer_memory_recovery() {
        let dir = dir("stale");
        let open = || Launch::open(&dir, "15/27.2.1");
        let first = open().unwrap();
        assert!(!take_interruption(&Decision::new(), open));
        for marker in [
            "checking 14/27.2.1",
            "checking 15/27.2.0",
            "checking 15/27.2.1 extra",
        ] {
            fs::write(&first.path, marker).unwrap();
            assert!(!take_interruption(&Decision::new(), open));
        }
        std::mem::forget(first.begin().unwrap());
        fs::create_dir(first.path.with_extension("tmp")).unwrap();
        let unavailable = Decision::new();
        assert!(!take_interruption(&unavailable, open));
        assert_eq!(
            unavailable.get_or_init(open).as_ref().err(),
            Some(&IO_ERROR)
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn normal_finish_clears_the_marker_even_after_a_retry() {
        let dir = dir("normal");
        let key = "15/27.2";
        let first = Launch::open(&dir, key).unwrap();
        std::mem::forget(first.begin().unwrap());
        assert_eq!(Launch::open(&dir, key).err(), Some(SKIP));
        let retry = Launch::open(&dir, key).unwrap();
        {
            let _check = retry.begin().unwrap();
            assert!(retry.path.is_file());
            assert!(retry.begin().is_err());
            assert!(retry.path.is_file());
        }
        assert!(!retry.path.exists());
        let next = Launch::open(&dir, key).unwrap();
        assert_eq!(next.marker, first.marker);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unavailable_storage_skips_the_check() {
        let dir = dir("unwritable");
        let launch = Launch::open(&dir, "15/27.2").unwrap();
        fs::create_dir(launch.path.with_extension("tmp")).unwrap();
        assert_eq!(launch.begin().err(), Some(IO_ERROR));
        assert!(!launch.path.exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
