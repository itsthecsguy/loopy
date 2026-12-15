//! System and hardware measurement helpers.

/// M1 Max theoretical peak unified memory bandwidth in GB/s.
pub const M1_MAX_BANDWIDTH_GB_S: f64 = 400.0;

/// M1 Max GPU core count.
pub const M1_MAX_GPU_CORES: usize = 32;

/// RTX 5090 theoretical peak GDDR7 bandwidth in GB/s (512-bit GDDR7).
pub const RTX_5090_BANDWIDTH_GB_S: f64 = 1792.0;

/// RTX 5090 streaming multiprocessor count (Blackwell GB202).
pub const RTX_5090_SMS: usize = 170;

/// Returns peak resident set size of the current process in bytes.
pub fn peak_rss_bytes() -> u64 {
    #[cfg(unix)]
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            #[cfg(target_os = "macos")]
            {
                return usage.ru_maxrss.max(0) as u64;
            }
            #[cfg(not(target_os = "macos"))]
            {
                return (usage.ru_maxrss.max(0) as u64) * 1024;
            }
        }
        0
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::{
            ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
            Threading::GetCurrentProcess,
        };
        let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let mut counters = PROCESS_MEMORY_COUNTERS { cb: size, ..Default::default() };
        // SAFETY: the pseudo-handle refers to this process and counters is writable
        // for its full declared size for the duration of this synchronous call.
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } != 0 {
            return counters.PeakWorkingSetSize as u64;
        }
        0
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Formats a byte count into a human-readable string (GiB or MiB).
pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_rss_and_formatting() {
        assert!(peak_rss_bytes() > 0);
        assert_eq!(M1_MAX_GPU_CORES, 32);
        assert_eq!(M1_MAX_BANDWIDTH_GB_S, 400.0);
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(10 * 1024 * 1024), "10.00 MiB");
        assert_eq!(format_bytes(16 * 1024 * 1024 * 1024), "16.00 GiB");
    }
}
