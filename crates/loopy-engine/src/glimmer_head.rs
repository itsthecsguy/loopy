//! Fast CPU quantized row dot-product, selector scoring, and persistent worker-pool routines
//! for Muse Glimmer's disk-backed LM head refinement and DFlash-2 pairwise selector lattice.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use half::f16;
use loopy_gguf::iq_grids::{IQ3XXS_GRID, KSIGNS_IQ2XS};
use loopy_gguf::{dequantize_row, dot_row_f32, GgmlType};

use crate::error::{EngineError, Result};

fn use_cpu_neon() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("LOOPY_GLIMMER_CPU_NEON").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "off")
        )
    })
}

// ---------------------------------------------------------------------------
// Persistent lightweight CPU worker pool (eliminates per-step pthread_create)
// ---------------------------------------------------------------------------

type TaskFn = unsafe fn(*const (), usize);

struct JobSlot {
    generation: u64,
    total_tasks: usize,
    active_workers: usize,
    ctx: usize,
    run: Option<TaskFn>,
}

struct CpuPool {
    /// Serializes top-level callers so `job` has a single active dispatch at a time.
    call_lock: Mutex<()>,
    state: Mutex<JobSlot>,
    wake: Condvar,
    next_task: AtomicUsize,
    remaining: AtomicUsize,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    panicked: AtomicUsize,
    max_threads: usize,
}

thread_local! {
    static IN_CPU_POOL: Cell<bool> = const { Cell::new(false) };
}

struct GlobalCpuPool(&'static CpuPool);

impl GlobalCpuPool {
    fn get() -> &'static CpuPool {
        static HOLDER: OnceLock<GlobalCpuPool> = OnceLock::new();
        HOLDER
            .get_or_init(|| {
                let max_workers = if cfg!(target_os = "ios") { 4 } else { 6 };
                let max_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, max_workers);
                let pool: &'static CpuPool = Box::leak(Box::new(CpuPool {
                    call_lock: Mutex::new(()),
                    state: Mutex::new(JobSlot {
                        generation: 0,
                        total_tasks: 0,
                        active_workers: 0,
                        ctx: 0,
                        run: None,
                    }),
                    wake: Condvar::new(),
                    next_task: AtomicUsize::new(0),
                    remaining: AtomicUsize::new(0),
                    done_mu: Mutex::new(()),
                    done_cv: Condvar::new(),
                    panicked: AtomicUsize::new(0),
                    max_threads,
                }));
                for worker_idx in 1..max_threads {
                    let _ = std::thread::Builder::new()
                        .name(format!("loopy-head-{worker_idx}"))
                        .spawn(move || pool.worker_loop(worker_idx));
                }
                GlobalCpuPool(pool)
            })
            .0
    }
}

impl CpuPool {
    fn worker_loop(&'static self, worker_idx: usize) {
        IN_CPU_POOL.with(|f| f.set(true));
        let mut seen_gen = 0u64;
        loop {
            let (total, ctx, run_fn) = {
                let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                while g.generation == seen_gen || worker_idx >= g.active_workers {
                    g = self.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                seen_gen = g.generation;
                (g.total_tasks, g.ctx, g.run)
            };
            if let Some(f) = run_fn {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                    let i = self.next_task.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    // Safety: `ctx` stays alive on the caller's stack until `remaining` reaches 0.
                    unsafe { f(ctx as *const (), i) };
                }));
                if res.is_err() {
                    self.panicked.fetch_add(1, Ordering::Relaxed);
                }
            }
            if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                self.done_cv.notify_one();
            }
        }
    }

    fn execute<F: Fn(usize) + Sync>(&'static self, n_tasks: usize, max_threads: usize, f: &F) -> Result<()> {
        if n_tasks <= 1 || max_threads <= 1 || self.max_threads <= 1 || IN_CPU_POOL.with(Cell::get) {
            for i in 0..n_tasks {
                f(i);
            }
            return Ok(());
        }
        let n_threads = max_threads.min(self.max_threads).min(n_tasks);
        let bg_workers = n_threads - 1;
        if bg_workers == 0 {
            for i in 0..n_tasks {
                f(i);
            }
            return Ok(());
        }

        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            let func = &*(ctx as *const F);
            func(idx);
        }

        let _call_guard = self.call_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.next_task.store(0, Ordering::Relaxed);
        self.panicked.store(0, Ordering::Relaxed);
        self.remaining.store(bg_workers, Ordering::Release);
        {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.total_tasks = n_tasks;
            g.active_workers = n_threads;
            g.ctx = (f as *const F) as usize;
            g.run = Some(trampoline::<F>);
            g.generation = g.generation.wrapping_add(1);
            self.wake.notify_all();
        }

        struct InPoolGuard;
        impl Drop for InPoolGuard {
            fn drop(&mut self) {
                IN_CPU_POOL.with(|f| f.set(false));
            }
        }
        IN_CPU_POOL.with(|f| f.set(true));
        let _in_pool = InPoolGuard;

        // Main thread participates as worker 0.
        let main_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let i = self.next_task.fetch_add(1, Ordering::Relaxed);
            if i >= n_tasks {
                break;
            }
            f(i);
        }));

        // Wait for all background workers to finish before returning (keeps `f` alive on stack).
        if self.remaining.load(Ordering::Acquire) > 0 {
            let mut dg = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            while self.remaining.load(Ordering::Acquire) > 0 {
                dg = self.done_cv.wait(dg).unwrap_or_else(|e| e.into_inner());
            }
        }
        if main_res.is_err() || self.panicked.load(Ordering::Relaxed) > 0 {
            return Err(EngineError::Unsupported("CPU head worker panicked".into()));
        }
        Ok(())
    }
}

/// Runs `f(0..n_tasks)` across the persistent CPU worker pool (zero per-call thread spawning).
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, max_threads: usize, f: F) -> Result<()> {
    GlobalCpuPool::get().execute(n_tasks, max_threads, &f)
}

#[inline]
pub(crate) fn cpu_pool_max_threads() -> usize {
    GlobalCpuPool::get().max_threads
}

#[cfg(target_arch = "aarch64")]
fn iq3xxs_grid_f32() -> &'static [[f32; 4]; 256] {
    static TABLE: OnceLock<[[f32; 4]; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0.0f32; 4]; 256];
        for (i, &word) in IQ3XXS_GRID.iter().enumerate() {
            let b = word.to_le_bytes();
            t[i] = [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32];
        }
        t
    })
}

#[cfg(target_arch = "aarch64")]
const SIGN_MASKS_4: [[u32; 4]; 16] = {
    let mut table = [[0u32; 4]; 16];
    let mut i = 0usize;
    while i < 16 {
        table[i] = [
            if (i & 1) != 0 { 0x8000_0000 } else { 0 },
            if (i & 2) != 0 { 0x8000_0000 } else { 0 },
            if (i & 4) != 0 { 0x8000_0000 } else { 0 },
            if (i & 8) != 0 { 0x8000_0000 } else { 0 },
        ];
        i += 1;
    }
    table
};

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_iq3_xxs_neon(weight_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let nb = x.len() / 256;
    let grid = iq3xxs_grid_f32();
    let mut total = 0.0f32;

    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 98);
        let xb = x.as_ptr().add(b * 256);
        let d = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
        let qs = blk.add(2);
        let ss = blk.add(66);
        let mut block_acc = 0.0f32;

        for ib32 in 0..8usize {
            let sp = ss.add(4 * ib32);
            let aux = u32::from_le_bytes([*sp, *sp.add(1), *sp.add(2), *sp.add(3)]);
            let db = d * (0.5f32 + (aux >> 28) as f32) * 0.5f32;
            let x32 = xb.add(ib32 * 32);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let q32 = qs.add(8 * ib32);

            for l in 0..4usize {
                let signs = *KSIGNS_IQ2XS.get_unchecked(((aux >> (7 * l)) & 127) as usize);
                let g1 = vld1q_f32(grid.get_unchecked(*q32.add(2 * l) as usize).as_ptr());
                let g2 = vld1q_f32(grid.get_unchecked(*q32.add(2 * l + 1) as usize).as_ptr());
                let m1 = vld1q_u32(SIGN_MASKS_4.get_unchecked((signs & 0x0F) as usize).as_ptr());
                let m2 = vld1q_u32(SIGN_MASKS_4.get_unchecked((signs >> 4) as usize).as_ptr());
                let w1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(g1), m1));
                let w2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(g2), m2));
                let xl = x32.add(l * 8);
                acc0 = vfmaq_f32(acc0, w1, vld1q_f32(xl));
                acc1 = vfmaq_f32(acc1, w2, vld1q_f32(xl.add(4)));
            }
            let sum_v = vaddq_f32(acc0, acc1);
            block_acc += db * vaddvq_f32(sum_v);
        }
        total += block_acc;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q8_0_neon(weight_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let nb = x.len() / 32;
    let mut total = 0.0f32;

    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 34);
        let d = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
        let qp = blk.add(2) as *const i8;
        let xp = x.as_ptr().add(b * 32);

        let q0 = vld1q_s8(qp);
        let q1 = vld1q_s8(qp.add(16));

        let q0_lo = vmovl_s8(vget_low_s8(q0));
        let q0_hi = vmovl_s8(vget_high_s8(q0));
        let q1_lo = vmovl_s8(vget_low_s8(q1));
        let q1_hi = vmovl_s8(vget_high_s8(q1));

        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo)));
        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo)));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi)));
        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi)));
        let f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo)));
        let f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo)));
        let f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi)));
        let f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi)));

        let mut acc0 = vmulq_f32(f0, vld1q_f32(xp));
        let mut acc1 = vmulq_f32(f1, vld1q_f32(xp.add(4)));
        let mut acc2 = vmulq_f32(f2, vld1q_f32(xp.add(8)));
        let mut acc3 = vmulq_f32(f3, vld1q_f32(xp.add(12)));
        acc0 = vfmaq_f32(acc0, f4, vld1q_f32(xp.add(16)));
        acc1 = vfmaq_f32(acc1, f5, vld1q_f32(xp.add(20)));
        acc2 = vfmaq_f32(acc2, f6, vld1q_f32(xp.add(24)));
        acc3 = vfmaq_f32(acc3, f7, vld1q_f32(xp.add(28)));

        let sum_v = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        total += d * vaddvq_f32(sum_v);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q5_0_neon(weight_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(16);
    let bias16 = vdupq_n_s16(16);

    let nb = x.len() / 32;
    let mut total = 0.0f32;

    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 22);
        let d = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
        let qh0 = *blk.add(2);
        let qh1 = *blk.add(3);
        let qh2 = *blk.add(4);
        let qh3 = *blk.add(5);
        let qs = vld1q_u8(blk.add(6));
        let xp = x.as_ptr().add(b * 32);

        let qh_lo_v = vcombine_u8(vdup_n_u8(qh0), vdup_n_u8(qh1));
        let qh_hi_v = vcombine_u8(vdup_n_u8(qh2), vdup_n_u8(qh3));
        let hi_bit_lo = vandq_u8(vtstq_u8(qh_lo_v, bit_mask), bit16);
        let hi_bit_hi = vandq_u8(vtstq_u8(qh_hi_v, bit_mask), bit16);

        let q0 = vorrq_u8(vandq_u8(qs, mask_lo), hi_bit_lo);
        let q1 = vorrq_u8(vshrq_n_u8::<4>(qs), hi_bit_hi);

        let s0_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q0))), bias16);
        let s0_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q0))), bias16);
        let s1_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q1))), bias16);
        let s1_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q1))), bias16);

        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_lo)));
        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_lo)));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_hi)));
        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_hi)));
        let f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_lo)));
        let f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_lo)));
        let f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_hi)));
        let f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_hi)));

        let mut acc0 = vmulq_f32(f0, vld1q_f32(xp));
        let mut acc1 = vmulq_f32(f1, vld1q_f32(xp.add(4)));
        let mut acc2 = vmulq_f32(f2, vld1q_f32(xp.add(8)));
        let mut acc3 = vmulq_f32(f3, vld1q_f32(xp.add(12)));
        acc0 = vfmaq_f32(acc0, f4, vld1q_f32(xp.add(16)));
        acc1 = vfmaq_f32(acc1, f5, vld1q_f32(xp.add(20)));
        acc2 = vfmaq_f32(acc2, f6, vld1q_f32(xp.add(24)));
        acc3 = vfmaq_f32(acc3, f7, vld1q_f32(xp.add(28)));

        let sum_v = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        total += d * vaddvq_f32(sum_v);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q5_k_neon(weight_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let nb = x.len() / 256;
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(16);
    let mut total = 0.0f32;

    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 176);
        let d = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
        let dmin = f16::from_le_bytes([*blk.add(2), *blk.add(3)]).to_f32();
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh0 = vld1q_u8(blk.add(16));
        let qh1 = vld1q_u8(blk.add(32));
        let qs_base = blk.add(48);
        let xb = x.as_ptr().add(b * 256);

        let mut blk_sum = 0.0f32;
        for g in 0..4usize {
            let (sc1, m1) = loopy_gguf::get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = loopy_gguf::get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            let u1 = vdupq_n_u8(1u8 << (2 * g));
            let u2 = vdupq_n_u8(2u8 << (2 * g));
            let h1_0 = vandq_u8(vtstq_u8(qh0, u1), bit16);
            let h1_1 = vandq_u8(vtstq_u8(qh1, u1), bit16);
            let h2_0 = vandq_u8(vtstq_u8(qh0, u2), bit16);
            let h2_1 = vandq_u8(vtstq_u8(qh1, u2), bit16);

            let ql0 = vld1q_u8(qs_base.add(g * 32));
            let ql1 = vld1q_u8(qs_base.add(g * 32 + 16));

            let lo0 = vorrq_u8(vandq_u8(ql0, mask_lo), h1_0);
            let lo1 = vorrq_u8(vandq_u8(ql1, mask_lo), h1_1);
            let hi0 = vorrq_u8(vshrq_n_u8::<4>(ql0), h2_0);
            let hi1 = vorrq_u8(vshrq_n_u8::<4>(ql1), h2_1);

            let x1 = xb.add(g * 64);
            let x2 = x1.add(32);

            // Dot 32 unsigned 5-bit values with x, and accumulate sum(x) for `-min * sum(x)`.
            macro_rules! dot32_u8 {
                ($v0:expr, $v1:expr, $xp:expr) => {{
                    let w0_lo = vmovl_u8(vget_low_u8($v0));
                    let w0_hi = vmovl_u8(vget_high_u8($v0));
                    let w1_lo = vmovl_u8(vget_low_u8($v1));
                    let w1_hi = vmovl_u8(vget_high_u8($v1));

                    let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0_lo)));
                    let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0_lo)));
                    let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0_hi)));
                    let f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0_hi)));
                    let f4 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1_lo)));
                    let f5 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1_lo)));
                    let f6 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1_hi)));
                    let f7 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1_hi)));

                    let xv0 = vld1q_f32($xp);
                    let xv1 = vld1q_f32($xp.add(4));
                    let xv2 = vld1q_f32($xp.add(8));
                    let xv3 = vld1q_f32($xp.add(12));
                    let xv4 = vld1q_f32($xp.add(16));
                    let xv5 = vld1q_f32($xp.add(20));
                    let xv6 = vld1q_f32($xp.add(24));
                    let xv7 = vld1q_f32($xp.add(28));

                    let mut a0 = vmulq_f32(f0, xv0);
                    let mut a1 = vmulq_f32(f1, xv1);
                    let mut a2 = vmulq_f32(f2, xv2);
                    let mut a3 = vmulq_f32(f3, xv3);
                    a0 = vfmaq_f32(a0, f4, xv4);
                    a1 = vfmaq_f32(a1, f5, xv5);
                    a2 = vfmaq_f32(a2, f6, xv6);
                    a3 = vfmaq_f32(a3, f7, xv7);

                    let sx = vaddq_f32(
                        vaddq_f32(vaddq_f32(xv0, xv4), vaddq_f32(xv1, xv5)),
                        vaddq_f32(vaddq_f32(xv2, xv6), vaddq_f32(xv3, xv7)),
                    );
                    (vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))), vaddvq_f32(sx))
                }};
            }

            let (dot1, sx1) = dot32_u8!(lo0, lo1, x1);
            let (dot2, sx2) = dot32_u8!(hi0, hi1, x2);
            blk_sum += d1 * dot1 - min1 * sx1 + d2 * dot2 - min2 * sx2;
        }
        total += blk_sum;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dequant_mul_q5_0_neon(weight_row: &[u8], gate: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;

    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(16);
    let bias16 = vdupq_n_s16(16);

    let nb = gate.len() / 32;
    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 22);
        let dv = vdupq_n_f32(f16::from_le_bytes([*blk, *blk.add(1)]).to_f32());
        let qh_lo_v = vcombine_u8(vdup_n_u8(*blk.add(2)), vdup_n_u8(*blk.add(3)));
        let qh_hi_v = vcombine_u8(vdup_n_u8(*blk.add(4)), vdup_n_u8(*blk.add(5)));
        let qs = vld1q_u8(blk.add(6));

        let q0 = vorrq_u8(vandq_u8(qs, mask_lo), vandq_u8(vtstq_u8(qh_lo_v, bit_mask), bit16));
        let q1 = vorrq_u8(vshrq_n_u8::<4>(qs), vandq_u8(vtstq_u8(qh_hi_v, bit_mask), bit16));

        let s0_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q0))), bias16);
        let s0_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q0))), bias16);
        let s1_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q1))), bias16);
        let s1_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q1))), bias16);

        let gp = gate.as_ptr().add(b * 32);
        let dp = dst.as_mut_ptr().add(b * 32);

        vst1q_f32(dp, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_lo))), dv), vld1q_f32(gp)));
        vst1q_f32(dp.add(4), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_lo))), dv), vld1q_f32(gp.add(4))));
        vst1q_f32(dp.add(8), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_hi))), dv), vld1q_f32(gp.add(8))));
        vst1q_f32(dp.add(12), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_hi))), dv), vld1q_f32(gp.add(12))));
        vst1q_f32(dp.add(16), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_lo))), dv), vld1q_f32(gp.add(16))));
        vst1q_f32(dp.add(20), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_lo))), dv), vld1q_f32(gp.add(20))));
        vst1q_f32(dp.add(24), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_hi))), dv), vld1q_f32(gp.add(24))));
        vst1q_f32(dp.add(28), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_hi))), dv), vld1q_f32(gp.add(28))));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dequant_mul_q8_0_neon(weight_row: &[u8], gate: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;

    let nb = gate.len() / 32;
    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 34);
        let dv = vdupq_n_f32(f16::from_le_bytes([*blk, *blk.add(1)]).to_f32());
        let qp = blk.add(2) as *const i8;
        let q0 = vld1q_s8(qp);
        let q1 = vld1q_s8(qp.add(16));
        let q0_lo = vmovl_s8(vget_low_s8(q0));
        let q0_hi = vmovl_s8(vget_high_s8(q0));
        let q1_lo = vmovl_s8(vget_low_s8(q1));
        let q1_hi = vmovl_s8(vget_high_s8(q1));

        let gp = gate.as_ptr().add(b * 32);
        let dp = dst.as_mut_ptr().add(b * 32);

        vst1q_f32(dp, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo))), dv), vld1q_f32(gp)));
        vst1q_f32(dp.add(4), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo))), dv), vld1q_f32(gp.add(4))));
        vst1q_f32(dp.add(8), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi))), dv), vld1q_f32(gp.add(8))));
        vst1q_f32(dp.add(12), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi))), dv), vld1q_f32(gp.add(12))));
        vst1q_f32(dp.add(16), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo))), dv), vld1q_f32(gp.add(16))));
        vst1q_f32(dp.add(20), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo))), dv), vld1q_f32(gp.add(20))));
        vst1q_f32(dp.add(24), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi))), dv), vld1q_f32(gp.add(24))));
        vst1q_f32(dp.add(28), vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi))), dv), vld1q_f32(gp.add(28))));
    }
}

/// Computes the FP32 dot product between one quantized weight row and `x`, using branchless
/// NEON SIMD on Apple Silicon for hot disk-head & selector formats (`IQ3_XXS`, `Q5_K`, `Q5_0`,
/// `Q8_0`) and delegating other formats to `loopy_gguf::dot_row_f32`.
#[inline]
pub(crate) fn dot_row_f32_fast(ty: GgmlType, weight_row: &[u8], x: &[f32]) -> Result<f32> {
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() {
        match ty {
            GgmlType::IQ3_XXS
                if x.len().is_multiple_of(256) && weight_row.len() == (x.len() / 256) * 98 =>
            {
                // Safety: lengths are checked against exact block sizes (98 B per 256 elems).
                return Ok(unsafe { dot_row_iq3_xxs_neon(weight_row, x) });
            }
            GgmlType::Q5_K
                if x.len().is_multiple_of(256) && weight_row.len() == (x.len() / 256) * 176 =>
            {
                // Safety: lengths are checked against exact block sizes (176 B per 256 elems).
                return Ok(unsafe { dot_row_q5_k_neon(weight_row, x) });
            }
            GgmlType::Q5_0
                if x.len().is_multiple_of(32) && weight_row.len() == (x.len() / 32) * 22 =>
            {
                // Safety: lengths are checked against exact block sizes (22 B per 32 elems).
                return Ok(unsafe { dot_row_q5_0_neon(weight_row, x) });
            }
            GgmlType::Q8_0
                if x.len().is_multiple_of(32) && weight_row.len() == (x.len() / 32) * 34 =>
            {
                // Safety: lengths are checked against exact block sizes (34 B per 32 elems).
                return Ok(unsafe { dot_row_q8_0_neon(weight_row, x) });
            }
            _ => {}
        }
    }
    dot_row_f32(ty, weight_row, x).map_err(EngineError::from)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dequant_row_q5_0_neon(weight_row: &[u8], dst: &mut [f32]) {
    use std::arch::aarch64::*;

    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(16);
    let bias16 = vdupq_n_s16(16);

    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 22);
        let dv = vdupq_n_f32(f16::from_le_bytes([*blk, *blk.add(1)]).to_f32());
        let qh_lo_v = vcombine_u8(vdup_n_u8(*blk.add(2)), vdup_n_u8(*blk.add(3)));
        let qh_hi_v = vcombine_u8(vdup_n_u8(*blk.add(4)), vdup_n_u8(*blk.add(5)));
        let qs = vld1q_u8(blk.add(6));

        let q0 = vorrq_u8(vandq_u8(qs, mask_lo), vandq_u8(vtstq_u8(qh_lo_v, bit_mask), bit16));
        let q1 = vorrq_u8(vshrq_n_u8::<4>(qs), vandq_u8(vtstq_u8(qh_hi_v, bit_mask), bit16));

        let s0_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q0))), bias16);
        let s0_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q0))), bias16);
        let s1_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q1))), bias16);
        let s1_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q1))), bias16);

        let dp = dst.as_mut_ptr().add(b * 32);
        vst1q_f32(dp, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_lo))), dv));
        vst1q_f32(dp.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_lo))), dv));
        vst1q_f32(dp.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_hi))), dv));
        vst1q_f32(dp.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_hi))), dv));
        vst1q_f32(dp.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_lo))), dv));
        vst1q_f32(dp.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_lo))), dv));
        vst1q_f32(dp.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_hi))), dv));
        vst1q_f32(dp.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_hi))), dv));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dequant_row_q8_0_neon(weight_row: &[u8], dst: &mut [f32]) {
    use std::arch::aarch64::*;

    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 34);
        let dv = vdupq_n_f32(f16::from_le_bytes([*blk, *blk.add(1)]).to_f32());
        let qp = blk.add(2) as *const i8;
        let q0 = vld1q_s8(qp);
        let q1 = vld1q_s8(qp.add(16));
        let q0_lo = vmovl_s8(vget_low_s8(q0));
        let q0_hi = vmovl_s8(vget_high_s8(q0));
        let q1_lo = vmovl_s8(vget_low_s8(q1));
        let q1_hi = vmovl_s8(vget_high_s8(q1));

        let dp = dst.as_mut_ptr().add(b * 32);
        vst1q_f32(dp, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo))), dv));
        vst1q_f32(dp.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo))), dv));
        vst1q_f32(dp.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi))), dv));
        vst1q_f32(dp.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi))), dv));
        vst1q_f32(dp.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo))), dv));
        vst1q_f32(dp.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo))), dv));
        vst1q_f32(dp.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi))), dv));
        vst1q_f32(dp.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi))), dv));
    }
}

/// Fast NEON dequantization for DFlash-2 successor selector rows (`Q5_0`, `Q8_0`),
/// delegating other formats to `loopy_gguf::dequantize_row`.
#[inline]
pub(crate) fn dequant_row_fast(ty: GgmlType, weight_row: &[u8], dst: &mut [f32]) -> Result<()> {
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() {
        match ty {
            GgmlType::Q5_0
                if dst.len().is_multiple_of(32) && weight_row.len() == (dst.len() / 32) * 22 =>
            {
                // Safety: lengths are checked against exact block sizes (22 B per 32 elems).
                unsafe { dequant_row_q5_0_neon(weight_row, dst) };
                return Ok(());
            }
            GgmlType::Q8_0
                if dst.len().is_multiple_of(32) && weight_row.len() == (dst.len() / 32) * 34 =>
            {
                // Safety: lengths are checked against exact block sizes (34 B per 32 elems).
                unsafe { dequant_row_q8_0_neon(weight_row, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    dequantize_row(ty, weight_row, dst).map_err(EngineError::from)
}

/// Fused dequantization + elementwise gate multiplication `dst[i] = dequant(weight_row)[i] * gate[i]`
/// for DFlash-2 predecessor selector rows (`Q5_0` slim, `Q8_0` legacy, or fallback).
#[inline]
pub(crate) fn dequant_mul_row_fast(
    ty: GgmlType,
    weight_row: &[u8],
    gate: &[f32],
    dst: &mut [f32],
) -> Result<()> {
    debug_assert_eq!(gate.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() {
        match ty {
            GgmlType::Q5_0
                if gate.len().is_multiple_of(32) && weight_row.len() == (gate.len() / 32) * 22 =>
            {
                // Safety: lengths are checked against exact block sizes (22 B per 32 elems).
                unsafe { dequant_mul_q5_0_neon(weight_row, gate, dst) };
                return Ok(());
            }
            GgmlType::Q8_0
                if gate.len().is_multiple_of(32) && weight_row.len() == (gate.len() / 32) * 34 =>
            {
                // Safety: lengths are checked against exact block sizes (34 B per 32 elems).
                unsafe { dequant_mul_q8_0_neon(weight_row, gate, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    dequantize_row(ty, weight_row, dst)?;
    mul_f32_in_place_fast(dst, gate);
    Ok(())
}

/// Fast in-place elementwise product `dst[i] *= gate[i]`.
#[inline]
pub(crate) fn mul_f32_in_place_fast(dst: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(dst.len(), gate.len());
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() && dst.len() >= 16 {
        use std::arch::aarch64::*;
        unsafe {
            let n = dst.len();
            let pd = dst.as_mut_ptr();
            let pg = gate.as_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), vld1q_f32(pg.add(i))));
                vst1q_f32(pd.add(i + 4), vmulq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(pg.add(i + 4))));
                vst1q_f32(pd.add(i + 8), vmulq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(pg.add(i + 8))));
                vst1q_f32(pd.add(i + 12), vmulq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(pg.add(i + 12))));
                i += 16;
            }
            while i < n {
                *pd.add(i) *= *pg.add(i);
                i += 1;
            }
            return;
        }
    }
    for i in 0..dst.len() {
        dst[i] *= gate[i];
    }
}

/// Fast FP32 dot product for selector scoring (`rank = 256` on Muse Glimmer DFlash-2).
#[inline]
pub(crate) fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() && a.len() >= 16 {
        use std::arch::aarch64::*;
        unsafe {
            let n = a.len();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
                acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
                acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
                i += 16;
            }
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
            while i < n {
                sum += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            return sum;
        }
    }
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(test)]
#[inline]
pub(crate) fn mul_f32_fast(src: &[f32], gate: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), gate.len());
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() && src.len() >= 16 {
        use std::arch::aarch64::*;
        unsafe {
            let n = src.len();
            let ps = src.as_ptr();
            let pg = gate.as_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(ps.add(i)), vld1q_f32(pg.add(i))));
                vst1q_f32(
                    pd.add(i + 4),
                    vmulq_f32(vld1q_f32(ps.add(i + 4)), vld1q_f32(pg.add(i + 4))),
                );
                vst1q_f32(
                    pd.add(i + 8),
                    vmulq_f32(vld1q_f32(ps.add(i + 8)), vld1q_f32(pg.add(i + 8))),
                );
                vst1q_f32(
                    pd.add(i + 12),
                    vmulq_f32(vld1q_f32(ps.add(i + 12)), vld1q_f32(pg.add(i + 12))),
                );
                i += 16;
            }
            while i < n {
                *pd.add(i) = *ps.add(i) * *pg.add(i);
                i += 1;
            }
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] = src[i] * gate[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{quantize_row_q5_0, quantize_row_q8_0};

    fn pseudo_rand_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((s >> 33) as i32) as f32 / (i32::MAX as f32);
                v * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn dot_row_iq3_xxs_fast_matches_scalar() {
        let d = 6656usize;
        let nb = d / 256;
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut raw = vec![0u8; nb * 98];
        for b in 0..nb {
            let blk = &mut raw[b * 98..(b + 1) * 98];
            let scale = f16::from_f32(0.015 + (b as f32) * 0.001).to_le_bytes();
            blk[0] = scale[0];
            blk[1] = scale[1];
            for byte in &mut blk[2..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (s >> 56) as u8;
            }
        }
        let x = pseudo_rand_f32(d, 0xfeed_face);
        let expected = dot_row_f32(GgmlType::IQ3_XXS, &raw, &x).unwrap();
        let got = dot_row_f32_fast(GgmlType::IQ3_XXS, &raw, &x).unwrap();
        let diff = (got - expected).abs();
        assert!(
            diff <= 1e-4 * expected.abs().max(1.0),
            "IQ3_XXS dot mismatch: got={got} expected={expected} diff={diff}"
        );
    }

    #[test]
    fn dot_row_q5_k_fast_matches_scalar() {
        let d = 6656usize;
        let nb = d / 256;
        let mut s = 0x55aa_1337_9001_4242u64;
        let mut raw = vec![0u8; nb * 176];
        for b in 0..nb {
            let blk = &mut raw[b * 176..(b + 1) * 176];
            let d_b = f16::from_f32(0.012 + (b as f32) * 0.0007).to_le_bytes();
            let dmin_b = f16::from_f32(0.008 + (b as f32) * 0.0003).to_le_bytes();
            blk[0] = d_b[0];
            blk[1] = d_b[1];
            blk[2] = dmin_b[0];
            blk[3] = dmin_b[1];
            for byte in &mut blk[4..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (s >> 56) as u8;
            }
        }
        let x = pseudo_rand_f32(d, 0x1122_3344);
        let expected = dot_row_f32(GgmlType::Q5_K, &raw, &x).unwrap();
        let got = dot_row_f32_fast(GgmlType::Q5_K, &raw, &x).unwrap();
        let diff = (got - expected).abs();
        assert!(
            diff <= 1e-4 * expected.abs().max(1.0),
            "Q5_K dot mismatch: got={got} expected={expected} diff={diff}"
        );
    }

    #[test]
    fn dot_and_dequant_mul_q5_0_and_q8_0_match_scalar() {
        let d = 256usize;
        let w = pseudo_rand_f32(d, 0xdead_beef);
        let x = pseudo_rand_f32(d, 0xcafe_babe);
        let gate = pseudo_rand_f32(d, 0x0bad_f00d);

        for (ty, raw) in [
            (GgmlType::Q5_0, quantize_row_q5_0(&w).unwrap()),
            (GgmlType::Q8_0, quantize_row_q8_0(&w).unwrap()),
        ] {
            let expected = dot_row_f32(ty, &raw, &x).unwrap();
            let got = dot_row_f32_fast(ty, &raw, &x).unwrap();
            let diff = (got - expected).abs();
            assert!(
                diff <= 1e-4 * expected.abs().max(1.0),
                "{ty:?} dot mismatch: got={got} expected={expected} diff={diff}"
            );

            let mut ref_deq = vec![0.0f32; d];
            dequantize_row(ty, &raw, &mut ref_deq).unwrap();
            let mut got_mul = vec![0.0f32; d];
            dequant_mul_row_fast(ty, &raw, &gate, &mut got_mul).unwrap();
            for i in 0..d {
                let want = ref_deq[i] * gate[i];
                assert!(
                    (got_mul[i] - want).abs() <= 1e-6 * want.abs().max(1.0),
                    "{ty:?} dequant_mul[{i}]: got={} want={want}",
                    got_mul[i]
                );
            }
        }
    }

    #[test]
    fn persistent_cpu_pool_executes_and_handles_nesting() {
        let out: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(64, 4, |i| {
            // Nested call must fall back inline without deadlocking.
            let _ = parallel_for(2, 2, |j| {
                out[i].fetch_add(i + j + 1, Ordering::Relaxed);
            });
        })
        .unwrap();
        for (i, slot) in out.iter().enumerate() {
            assert_eq!(slot.load(Ordering::Relaxed), 2 * i + 3);
        }
    }

    #[test]
    fn dot_and_mul_f32_fast_match_scalar() {
        for n in [15usize, 16, 256, 263] {
            let a = pseudo_rand_f32(n, 11 + n as u64);
            let b = pseudo_rand_f32(n, 29 + n as u64);
            let exp_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got_dot = dot_f32_fast(&a, &b);
            assert!((got_dot - exp_dot).abs() <= 1e-4 * exp_dot.abs().max(1.0));
            let mut got_mul = vec![0.0f32; n];
            mul_f32_fast(&a, &b, &mut got_mul);
            for i in 0..n {
                assert_eq!(got_mul[i], a[i] * b[i]);
            }
        }
    }
}
