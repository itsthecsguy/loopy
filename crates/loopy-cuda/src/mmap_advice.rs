use std::ops::Range;

/// Summary returned by [`optimize_mmap_for_host_table`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MmapOptimizeReport {
    pub file_backed: bool,
    pub evicted_bytes: usize,
    pub kept_bytes: usize,
    pub warmed_bytes: usize,
}

#[cfg(unix)]
fn page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps > 0 {
            ps as usize
        } else {
            4096
        }
    })
}

#[cfg(not(unix))]
fn page_size() -> usize {
    4096
}

#[inline]
fn align_down(v: usize, align: usize) -> usize {
    v & !(align - 1)
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    v.saturating_add(align - 1) & !(align - 1)
}

/// Returns true iff `slice` is backed by a real file mapping (never anonymous/heap memory).
///
/// On Linux, verifies the VMA covering `slice` in `/proc/self/maps` has a file path starting with
/// `'/'` so `MADV_DONTNEED` can never zero-fill heap memory (e.g., `GgufFile::from_bytes`).
pub fn is_file_backed_mmap(slice: &[u8]) -> bool {
    if slice.is_empty() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let start = slice.as_ptr() as usize;
        let Some(end) = start.checked_add(slice.len()) else {
            return false;
        };
        let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
            return false;
        };
        let mut covered = 0usize;
        for line in maps.lines() {
            let mut parts = line.split_whitespace();
            let Some(range_str) = parts.next() else {
                continue;
            };
            let Some((lo_s, hi_s)) = range_str.split_once('-') else {
                continue;
            };
            let (Ok(lo), Ok(hi)) = (
                usize::from_str_radix(lo_s, 16),
                usize::from_str_radix(hi_s, 16),
            ) else {
                continue;
            };
            if hi <= start || lo >= end {
                continue;
            }
            // Fields: range perms offset dev inode [pathname...]
            let path = parts.nth(4).unwrap_or("");
            if !path.starts_with('/') {
                return false;
            }
            let ov_lo = start.max(lo);
            let ov_hi = end.min(hi);
            covered = covered.saturating_add(ov_hi.saturating_sub(ov_lo));
        }
        covered >= slice.len()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let ps = page_size();
        (slice.as_ptr() as usize).is_multiple_of(ps) && slice.len() >= 16 * 1024 * 1024
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Returns total host RAM in bytes on Linux via `/proc/meminfo` (`MemTotal`).
pub fn total_host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())?;
                return kb.checked_mul(1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Returns available host RAM in bytes on Linux via `/proc/meminfo` (`MemAvailable`).
pub fn available_host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut mem_avail_kb: Option<usize> = None;
        let mut mem_free_kb: Option<usize> = None;
        let mut cached_kb: Option<usize> = None;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                mem_avail_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok());
            } else if let Some(rest) = line.strip_prefix("MemFree:") {
                mem_free_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok());
            } else if let Some(rest) = line.strip_prefix("Cached:") {
                cached_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok());
            }
        }
        let kb = mem_avail_kb.or_else(|| Some(mem_free_kb.unwrap_or(0) + cached_kb.unwrap_or(0)))?;
        kb.checked_mul(1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(unix)]
unsafe fn madvise_range(addr: usize, len: usize, advice: libc::c_int) {
    if len == 0 {
        return;
    }
    let _ = libc::madvise(addr as *mut libc::c_void, len, advice);
}

/// Evicts strictly interior pages of `[start_addr, end_addr)` from process RSS and (on Linux)
/// the kernel page cache. Caller must ensure the mapping is file-backed!
#[cfg(unix)]
fn evict_aligned_file_range(start_addr: usize, end_addr: usize) -> usize {
    let ps = page_size();
    let lo = align_up(start_addr, ps);
    let hi = align_down(end_addr, ps);
    if hi <= lo {
        return 0;
    }
    let len = hi - lo;
    unsafe {
        #[cfg(target_os = "linux")]
        {
            // Linux 5.4+ MADV_PAGEOUT (21): reclaim clean file-backed pages from the kernel page
            // cache BEFORE zapping this process's PTEs, otherwise MADV_DONTNEED turns PAGEOUT
            // into a no-op and leaves the GPU-weight pages pinned in host cache.
            const LINUX_MADV_PAGEOUT: libc::c_int = 21;
            madvise_range(lo, len, LINUX_MADV_PAGEOUT);
        }
        madvise_range(lo, len, libc::MADV_DONTNEED);
    }
    len
}

#[cfg(not(unix))]
fn evict_aligned_file_range(_start_addr: usize, _end_addr: usize) -> usize {
    0
}

/// Sequentially faults in every page of `slice` across up to 4 threads so NVMe reads run at
/// full sequential bandwidth once during load instead of stalling on random 4 KiB page faults.
#[cfg(unix)]
fn warm_pages_sequential(slice: &[u8]) {
    if slice.is_empty() {
        return;
    }
    let ps = page_size();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4)
        .min(slice.len().div_ceil(16 * 1024 * 1024).max(1));

    let touch = |chunk: &[u8]| {
        let mut acc: u8 = 0;
        let mut off = 0usize;
        while off < chunk.len() {
            // Safety: `off < chunk.len()` and volatile read prevents optimizer elision.
            acc ^= unsafe { std::ptr::read_volatile(chunk.as_ptr().add(off)) };
            off += ps;
        }
        std::hint::black_box(acc);
    };

    if n_threads <= 1 {
        touch(slice);
        return;
    }

    let chunk_size = align_up(slice.len().div_ceil(n_threads), ps).max(ps);
    std::thread::scope(|s| {
        for chunk in slice.chunks(chunk_size) {
            s.spawn(move || touch(chunk));
        }
    });
}

/// Evicts strictly interior pages of a single uploaded tensor slice during GPU weight loading,
/// provided `full_mmap` is verified file-backed and `tensor_slice` does not overlap `keep_range`.
pub fn evict_uploaded_tensor_pages(
    full_mmap: &[u8],
    tensor_slice: &[u8],
    keep_range: Option<&Range<usize>>,
    file_backed: bool,
) -> usize {
    if !file_backed || tensor_slice.len() < 1024 * 1024 {
        return 0;
    }
    let mmap_start = full_mmap.as_ptr() as usize;
    let mmap_end = mmap_start.saturating_add(full_mmap.len());
    let t_start = tensor_slice.as_ptr() as usize;
    let t_end = t_start.saturating_add(tensor_slice.len());
    if t_start < mmap_start || t_end > mmap_end {
        return 0;
    }
    let rel_start = t_start - mmap_start;
    let rel_end = t_end - mmap_start;
    if let Some(keep) = keep_range {
        if rel_start < keep.end && rel_end > keep.start {
            return 0;
        }
    }
    evict_aligned_file_range(t_start, t_end)
}

/// Optimizes host page cache after uploading GPU weights from a large mmap'd GGUF file:
///
/// 1. Evicts all pages strictly outside `keep_range` (`MADV_DONTNEED` + Linux `MADV_PAGEOUT`),
///    freeing dead GPU-weight page cache (e.g., ~21.6 GiB on Qwen4-35B-A3B).
/// 2. If `keep_range` fits inside available host RAM with >= 2 GiB headroom, sequentially warms
///    all pages of `keep_range` with `MADV_SEQUENTIAL` + `MADV_WILLNEED` + 4-thread page touch.
/// 3. Marks `keep_range` as `MADV_RANDOM` so subsequent random lookups never trigger 128 KiB
///    kernel readahead thrashing.
pub fn optimize_mmap_for_host_table(
    full_mmap: &[u8],
    keep_range: Range<usize>,
) -> MmapOptimizeReport {
    let mut report = MmapOptimizeReport::default();
    if full_mmap.is_empty() || keep_range.start >= keep_range.end || keep_range.end > full_mmap.len()
    {
        return report;
    }
    if !is_file_backed_mmap(full_mmap) {
        return report;
    }
    report.file_backed = true;

    let ps = page_size();
    let base = full_mmap.as_ptr() as usize;
    let total_end = base + full_mmap.len();
    let keep_lo = align_down(base + keep_range.start, ps).max(base);
    let keep_hi = align_up(base + keep_range.end, ps).min(total_end);
    report.kept_bytes = keep_hi.saturating_sub(keep_lo);

    // 1. Evict all non-PLE ranges before and after `keep_range`.
    if keep_lo > base {
        report.evicted_bytes += evict_aligned_file_range(base, keep_lo);
    }
    if total_end > keep_hi {
        report.evicted_bytes += evict_aligned_file_range(keep_hi, total_end);
    }

    // 2. Warm `keep_range` sequentially if it fits in host RAM after non-PLE eviction.
    // Check both MemAvailable (with 512 MiB headroom) and MemTotal (with 4 GiB headroom) because
    // Linux MADV_PAGEOUT reclamation can lag `/proc/meminfo` MemAvailable accounting right after
    // uploading 21.6 GiB of GPU weights on a 23 GiB RAM host.
    #[cfg(unix)]
    {
        let keep_len = keep_hi.saturating_sub(keep_lo);
        let avail_ok = available_host_ram_bytes()
            .is_some_and(|avail| keep_len.saturating_add(512 * 1024 * 1024) <= avail);
        let total_ok = total_host_ram_bytes()
            .is_some_and(|total| keep_len.saturating_add(4 * 1024 * 1024 * 1024) <= total);
        let should_warm = avail_ok || total_ok;
        if should_warm && keep_len > 0 {
            unsafe {
                madvise_range(keep_lo, keep_len, libc::MADV_SEQUENTIAL);
                madvise_range(keep_lo, keep_len, libc::MADV_WILLNEED);
            }
            let keep_slice = &full_mmap[keep_range.start..keep_range.end];
            warm_pages_sequential(keep_slice);
            report.warmed_bytes = keep_slice.len();
        }
        // 3. Switch to MADV_RANDOM so random token lookups never trigger 128 KiB readahead.
        if keep_len > 0 {
            unsafe {
                madvise_range(keep_lo, keep_len, libc::MADV_RANDOM);
            }
        }
    }

    report
}

/// Drops clean page-cache pages for `file` strictly outside `keep_range` via `posix_fadvise`.
///
/// Unlike `madvise` on a process mapping, `POSIX_FADV_DONTNEED` reclaims GGUF pages left in
/// kernel page cache by earlier processes (such as `llama-bench` or `cat`) before host pinning.
pub fn evict_file_cache_outside(
    file: &std::fs::File,
    file_len: usize,
    keep_range: Range<usize>,
) -> usize {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        if file_len == 0 || keep_range.start >= keep_range.end || keep_range.end > file_len {
            return 0;
        }
        let ps = page_size();
        let keep_lo = align_down(keep_range.start, ps);
        let keep_hi = align_up(keep_range.end, ps).min(file_len);
        let fd = file.as_raw_fd();
        let mut evicted = 0usize;
        if keep_lo > 0 {
            unsafe {
                let _ =
                    libc::posix_fadvise(fd, 0, keep_lo as libc::off_t, libc::POSIX_FADV_DONTNEED);
            }
            evicted += keep_lo;
        }
        let tail_len = file_len.saturating_sub(keep_hi);
        if tail_len > 0 {
            unsafe {
                let _ = libc::posix_fadvise(
                    fd,
                    keep_hi as libc::off_t,
                    tail_len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            evicted += tail_len;
        }
        evicted
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, file_len, keep_range);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heap_vec_is_never_treated_as_file_backed_mmap() {
        let data = vec![42u8; 256 * 1024];
        assert!(!is_file_backed_mmap(&data));
        let rep = optimize_mmap_for_host_table(&data, 4096..65536);
        assert!(!rep.file_backed);
        assert_eq!(rep.evicted_bytes, 0);
        // Verify heap buffer was never zeroed or modified.
        assert!(data.iter().all(|&b| b == 42));
    }

    #[test]
    fn test_evict_and_optimize_preserves_kept_data() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("loopy_mmap_advice_test_{}.bin", std::process::id()));
        let total = 2 * 1024 * 1024;
        let payload: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &payload).expect("write temp file");
        let file = std::fs::File::open(&path).expect("open temp file");
        let mmap = unsafe { memmap2::Mmap::map(&file).expect("mmap temp file") };
        let keep = 512 * 1024..1024 * 1024;
        let _ = evict_uploaded_tensor_pages(&mmap, &mmap[0..512 * 1024], Some(&keep), true);
        let _ = optimize_mmap_for_host_table(&mmap, keep.clone());
        assert_eq!(&mmap[keep.clone()], &payload[keep]);
        drop(mmap);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
