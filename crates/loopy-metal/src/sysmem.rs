//! Memory and page-in counters of this process and of the whole system, plus page-cache checks on
//! mapped weight files. All calls are public API that works inside the iOS sandbox.

use std::sync::OnceLock;

use crate::buffer::{align_down, align_up};

const TASK_EVENTS_INFO: u32 = 2;
const TASK_VM_INFO: u32 = 22;

/// Seconds on the clock that `MTLCommandBuffer` uses for `GPUStartTime` and `kernelStartTime`.
#[inline]
pub fn host_time() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

/// Pages read from storage so far. `app` counts faults of this process. `system` also has the pages
/// that the kernel reads while it wires GPU buffers, and the reads of every other process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageIns {
    pub app: u64,
    pub system: u64,
}

impl PageIns {
    pub fn since(self, earlier: PageIns) -> PageIns {
        PageIns {
            app: self.app.saturating_sub(earlier.app),
            system: self.system.saturating_sub(earlier.system),
        }
    }
}

fn task_words<const N: usize>(flavor: u32) -> Option<[u32; N]> {
    let mut out = [0u32; N];
    let mut count = N as libc::mach_msg_type_number_t;
    #[allow(deprecated)]
    let rc = unsafe {
        libc::task_info(libc::mach_task_self(), flavor, out.as_mut_ptr().cast::<libc::integer_t>(), &mut count)
    };
    (rc == 0).then_some(out)
}

/// The kernel may repeat its last answer when an app asks many times a second.
fn vm_stats() -> Option<libc::vm_statistics64> {
    // `mach_host_self` hands out a new port right on every call.
    static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
    #[allow(deprecated)]
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    let mut st: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of_val(&st) / 4) as libc::mach_msg_type_number_t;
    let rc = unsafe {
        libc::host_statistics64(host, libc::HOST_VM_INFO64, (&mut st as *mut libc::vm_statistics64).cast(), &mut count)
    };
    (rc == 0).then_some(st)
}

fn page_ins_with(vm: Option<libc::vm_statistics64>) -> PageIns {
    PageIns {
        app: task_words::<8>(TASK_EVENTS_INFO).map_or(0, |w| u64::from(w[1])),
        system: vm.map_or(0, |st| st.pageins),
    }
}

pub fn page_ins() -> PageIns {
    page_ins_with(vm_stats())
}

pub fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
        n if n > 0 => n as usize,
        _ => 16384,
    })
}

/// Memory state at one moment, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemSnapshot {
    /// What iOS still lets this app use (`os_proc_available_memory`), 0 on macOS.
    pub available: u64,
    pub footprint: u64,
    pub system_free: u64,
    pub system_file_backed: u64,
    pub system_wired: u64,
    pub page_ins: PageIns,
}

impl MemSnapshot {
    pub fn now() -> Self {
        // `phys_footprint` is the 64-bit field at byte 144 of `task_vm_info`.
        let footprint = task_words::<38>(TASK_VM_INFO).map_or(0, |w| u64::from(w[36]) | u64::from(w[37]) << 32);
        let vm = vm_stats();
        let bytes = |pages: Option<u32>| u64::from(pages.unwrap_or(0)) * page_size() as u64;
        Self {
            available: available_memory(),
            footprint,
            system_free: bytes(vm.map(|v| v.free_count)),
            system_file_backed: bytes(vm.map(|v| v.external_page_count)),
            system_wired: bytes(vm.map(|v| v.wire_count)),
            page_ins: page_ins_with(vm),
        }
    }
}

fn available_memory() -> u64 {
    #[cfg(target_os = "ios")]
    {
        extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        unsafe { os_proc_available_memory() as u64 }
    }
    #[cfg(not(target_os = "ios"))]
    0
}

/// Looks up `samples` evenly spaced pages of `ptr..ptr + len` and returns `(in RAM, looked up)`.
///
/// # Safety
/// The range must lie inside one live mapping.
pub unsafe fn pages_in_core(ptr: *const u8, len: usize, samples: usize) -> (usize, usize) {
    let page = page_size();
    let start = align_down(ptr as usize, page);
    let n_pages = (align_up(ptr as usize + len, page) - start) / page;
    let samples = samples.min(n_pages);
    let (mut hit, mut seen) = (0, 0);
    for i in 0..samples {
        let addr = start + (i * n_pages / samples) * page;
        let mut state: libc::c_char = 0;
        if libc::mincore(addr as *const libc::c_void, page, &mut state) == 0 {
            seen += 1;
            hit += usize::from(i32::from(state) & libc::MINCORE_INCORE != 0);
        }
    }
    (hit, seen)
}

/// Drops the clean file pages that lie fully inside `ptr..ptr + len` from RAM, so that the next read
/// comes from storage. Returns whether the kernel accepted the request.
///
/// # Safety
/// The range must lie inside one live, read-only file mapping that no GPU buffer uses.
pub unsafe fn evict_file_pages(ptr: *const u8, len: usize) -> bool {
    let page = page_size();
    let start = align_up(ptr as usize, page);
    let end = align_down(ptr as usize + len, page);
    end > start && libc::msync(start as *mut libc::c_void, end - start, libc::MS_INVALIDATE) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_read_something() {
        let m = MemSnapshot::now();
        assert!(m.footprint > (1 << 20) && m.footprint < (1 << 40), "footprint {}", m.footprint);
        assert!(m.system_file_backed > 0 && m.system_wired > 0);
        assert!(m.page_ins.system > 0);
        let t = host_time();
        assert!(t > 0.0 && host_time() >= t);
    }

    #[test]
    fn eviction_shows_up_in_the_page_check() {
        let path = std::env::temp_dir().join(format!("loopy_sysmem_{}", std::process::id()));
        let len = 4usize << 20;
        let file = std::fs::File::create_new(&path).unwrap();
        std::io::Write::write_all(&mut &file, &vec![7u8; len]).unwrap();
        file.sync_all().unwrap();
        let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&path).unwrap()).unwrap() };
        let sum: u64 = map.iter().step_by(4096).map(|&b| u64::from(b)).sum();
        assert!(sum > 0);
        unsafe {
            let (hit, seen) = pages_in_core(map.as_ptr(), len, 64);
            assert_eq!((hit, seen), (64, 64));
            assert!(evict_file_pages(map.as_ptr(), len));
            let (hit, seen) = pages_in_core(map.as_ptr(), len, 64);
            assert_eq!((hit, seen), (0, 64), "evicted pages must not count as in RAM");
        }
        assert!(map.iter().all(|&b| b == 7), "evicted pages must read back unchanged");
        let _ = std::fs::remove_file(&path);
    }
}
