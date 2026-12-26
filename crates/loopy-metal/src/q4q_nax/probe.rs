//! A driver crash can kill the process before the numeric check returns an error.
//! After an interruption, skip a launch, then allow one retry on this app build and OS.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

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
        // A previous loader can still be checking weights after a failed load.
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

#[cfg(target_os = "ios")]
pub(super) fn begin() -> Result<Probe<'static>, &'static str> {
    use objc2_foundation::{
        NSBundle, NSProcessInfo, NSSearchPathDirectory, NSSearchPathDomainMask,
        NSSearchPathForDirectoriesInDomains, NSString,
    };
    // The app may attach a drafter, retry with fewer layers or compare several
    // memory setups. None of these is a new launch.
    static LAUNCH: std::sync::OnceLock<Result<Launch, &'static str>> = std::sync::OnceLock::new();
    let launch = LAUNCH.get_or_init(|| {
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
    });
    launch.as_ref().map_err(|e| *e)?.begin()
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
        let first = Launch::open(&dir, key).unwrap();
        // Leave exactly the file a process killed during the GPU check leaves.
        std::mem::forget(first.begin().unwrap());
        assert_eq!(Launch::open(&dir, key).err(), Some(SKIP));
        let retry = Launch::open(&dir, key).unwrap();
        std::mem::forget(retry.begin().unwrap());
        for _ in 0..2 {
            assert_eq!(Launch::open(&dir, key).err(), Some(STOP));
        }
        for new_key in ["16/27.2.1", "15/27.2.2"] {
            assert!(Launch::open(&dir, new_key).is_ok());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn finishing_weights_before_each_interrupted_attention_check_does_not_reset_retries() {
        let dir = dir("attention");
        let key = "15/27.2";
        for attempt in 0..2 {
            let launch = Launch::open(&dir, key).unwrap();
            drop(launch.begin().unwrap()); // weights passed
            assert!(!launch.path.exists());
            std::mem::forget(launch.begin().unwrap()); // interrupted in attention
            if attempt == 0 {
                assert_eq!(Launch::open(&dir, key).err(), Some(SKIP));
            }
        }
        assert_eq!(Launch::open(&dir, key).err(), Some(STOP));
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
