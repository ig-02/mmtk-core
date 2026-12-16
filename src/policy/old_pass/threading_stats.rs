#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("oldpass_threading_stats is only supported on Linux x86_64");

use crate::util::statistics::counter::Diffable;
use crate::util::statistics::stats::SharedStats;
use std::cell::RefCell;
use std::ptr;
use std::sync::atomic::{fence, AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// -----------------------------------------------------------------------------
// Environment configuration
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ThreadingStatsConfig {
    sample_stride: u64,
    exclude_kernel: bool,
    per_gc: bool,
}

static CONFIG: OnceLock<ThreadingStatsConfig> = OnceLock::new();

fn get_config() -> ThreadingStatsConfig {
    *CONFIG.get_or_init(|| {
        let sample_stride = std::env::var("MMTK_THREADING_SAMPLE_STRIDE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(1);

        let exclude_kernel = std::env::var("MMTK_THREADING_EXCLUDE_KERNEL")
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "false" | "0" | "off" | "no"
                )
            })
            .unwrap_or(true);

        let per_gc = std::env::var("MMTK_THREADING_PER_GC")
            .ok()
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "true" | "1" | "on" | "yes"
                )
            })
            .unwrap_or(false);

        ThreadingStatsConfig {
            sample_stride,
            exclude_kernel,
            per_gc,
        }
    })
}

pub fn sample_stride() -> u64 {
    get_config().sample_stride
}

pub fn exclude_kernel() -> bool {
    get_config().exclude_kernel
}

pub fn per_gc_enabled() -> bool {
    get_config().per_gc
}

// -----------------------------------------------------------------------------
// Linux perf_event ABI definitions (x86_64)
// -----------------------------------------------------------------------------

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;

const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1;
const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 2;
const PERF_FORMAT_GROUP: u64 = 8;

const PERF_EVENT_IOC_ENABLE: libc::c_ulong = 0x2400;
const PERF_EVENT_IOC_DISABLE: libc::c_ulong = 0x2401;
const PERF_EVENT_IOC_RESET: libc::c_ulong = 0x2403;
const PERF_IOC_FLAG_GROUP: libc::c_ulong = 1;

const PERF_ATTR_DISABLED: u64 = 1 << 0;
const PERF_ATTR_INHERIT: u64 = 1 << 1;
const PERF_ATTR_EXCLUDE_KERNEL: u64 = 1 << 5;
const PERF_ATTR_EXCLUDE_HV: u64 = 1 << 6;

const CAP_USER_RDPMC: u64 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period_or_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    _rest: [u64; 10],
}

const _: () = assert!(std::mem::size_of::<PerfEventAttr>() == 128);

impl Default for PerfEventAttr {
    fn default() -> Self {
        Self {
            type_: 0,
            size: std::mem::size_of::<Self>() as u32,
            config: 0,
            sample_period_or_freq: 0,
            sample_type: 0,
            read_format: 0,
            flags: 0,
            _rest: [0; 10],
        }
    }
}

#[repr(C)]
struct PerfEventMmapPage {
    version: u32,
    compat_version: u32,
    lock: u32,
    index: u32,
    offset: i64,
    time_enabled: u64,
    time_running: u64,
    capabilities: u64,
    pmc_width: u16,
    time_shift: u16,
    time_mult: u32,
    time_offset: u64,
}

unsafe fn perf_event_open(
    attr: *const PerfEventAttr,
    pid: libc::pid_t,
    cpu: libc::c_int,
    group_fd: libc::c_int,
    flags: libc::c_ulong,
) -> libc::c_int {
    libc::syscall(libc::SYS_perf_event_open, attr, pid, cpu, group_fd, flags) as libc::c_int
}

// -----------------------------------------------------------------------------
// Macro layer: GcPerfDiffable (for Stats LongCounter)
// -----------------------------------------------------------------------------

/// Macro-level [`Diffable`] for total GC / mutator instructions and CPU cycles.
/// Uses `perf_event_open` directly with `inherit = 1` so it works independently
/// of the `perf_counter` feature (`pfm` / `libpfm4`).
pub struct GcPerfDiffable {
    fd: libc::c_int,
    config: u64,
}

unsafe impl Send for GcPerfDiffable {}

impl Drop for GcPerfDiffable {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

impl GcPerfDiffable {
    pub fn new_instructions() -> Self {
        Self::open(PERF_COUNT_HW_INSTRUCTIONS, "instructions")
    }

    pub fn new_cycles() -> Self {
        Self::open(PERF_COUNT_HW_CPU_CYCLES, "cpu-cycles")
    }

    fn open(config: u64, label: &str) -> Self {
        let mut flags = PERF_ATTR_DISABLED | PERF_ATTR_INHERIT | PERF_ATTR_EXCLUDE_HV;
        if exclude_kernel() {
            flags |= PERF_ATTR_EXCLUDE_KERNEL;
        }
        let attr = PerfEventAttr {
            type_: PERF_TYPE_HARDWARE,
            size: std::mem::size_of::<PerfEventAttr>() as u32,
            config,
            read_format: PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
            flags,
            ..Default::default()
        };
        let fd = unsafe { perf_event_open(&attr, 0, -1, -1, 0) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            eprintln!(
                "[OldPassThreadingStats] Warning: perf_event_open({}) failed ({}); macro counter will report 0.",
                label, err
            );
        }
        Self { fd, config }
    }
}

impl Diffable for GcPerfDiffable {
    type Val = u64;

    fn start(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::ioctl(self.fd, PERF_EVENT_IOC_RESET, 0 as libc::c_ulong);
                libc::ioctl(self.fd, PERF_EVENT_IOC_ENABLE, 0 as libc::c_ulong);
            }
        }
    }

    fn stop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::ioctl(self.fd, PERF_EVENT_IOC_DISABLE, 0 as libc::c_ulong);
            }
        }
    }

    fn current_value(&mut self) -> Self::Val {
        if self.fd < 0 {
            return 0;
        }
        let mut buf = [0u64; 3];
        let n = unsafe {
            libc::read(
                self.fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                std::mem::size_of::<[u64; 3]>(),
            )
        };
        if n != std::mem::size_of::<[u64; 3]>() as isize {
            let _ = self.config;
            return 0;
        }
        let value = buf[0];
        let enabled = buf[1];
        let running = buf[2];
        if running > 0 && enabled != running {
            ((value as u128 * enabled as u128) / running as u128) as u64
        } else {
            value
        }
    }

    fn diff(current: &Self::Val, earlier: &Self::Val) -> u64 {
        current.saturating_sub(*earlier)
    }

    fn print_diff(val: u64) {
        print!("{}", val);
    }
}

// -----------------------------------------------------------------------------
// Micro layer: Thread-local rdpmc / rdtscp probe + calibration
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug)]
pub struct HwSample {
    pub tsc: u64,
    pub insn: u64,
    pub cyc: u64,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Calibration {
    pub in_tsc: u64,
    pub in_insn: u64,
    pub in_cyc: u64,
    pub all_tsc: u64,
    pub all_insn: u64,
    pub all_cyc: u64,
}

#[derive(Clone, Copy)]
pub struct ProbeHandle {
    cyc_fd: libc::c_int,
    cyc_page: *const PerfEventMmapPage,
    insn_page: *const PerfEventMmapPage,
    use_rdpmc: bool,
}

static WARNED_NO_RDPMC: AtomicBool = AtomicBool::new(false);

struct MicroPerfProbe {
    cyc_fd: libc::c_int,
    insn_fd: libc::c_int,
    cyc_page: *mut PerfEventMmapPage,
    insn_page: *mut PerfEventMmapPage,
    page_size: usize,
    use_rdpmc: bool,
    calibration: Calibration,
}

impl Drop for MicroPerfProbe {
    fn drop(&mut self) {
        unsafe {
            if !self.insn_page.is_null() {
                libc::munmap(self.insn_page as *mut libc::c_void, self.page_size);
                self.insn_page = ptr::null_mut();
            }
            if !self.cyc_page.is_null() {
                libc::munmap(self.cyc_page as *mut libc::c_void, self.page_size);
                self.cyc_page = ptr::null_mut();
            }
            if self.insn_fd >= 0 {
                libc::close(self.insn_fd);
                self.insn_fd = -1;
            }
            if self.cyc_fd >= 0 {
                libc::close(self.cyc_fd);
                self.cyc_fd = -1;
            }
        }
    }
}

impl MicroPerfProbe {
    fn new() -> Self {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
        let mut base_flags = PERF_ATTR_EXCLUDE_HV;
        if exclude_kernel() {
            base_flags |= PERF_ATTR_EXCLUDE_KERNEL;
        }

        let cyc_attr = PerfEventAttr {
            type_: PERF_TYPE_HARDWARE,
            size: std::mem::size_of::<PerfEventAttr>() as u32,
            config: PERF_COUNT_HW_CPU_CYCLES,
            read_format: PERF_FORMAT_GROUP,
            flags: base_flags | PERF_ATTR_DISABLED,
            ..Default::default()
        };
        let cyc_fd = unsafe { perf_event_open(&cyc_attr, 0, -1, -1, 0) };
        if cyc_fd < 0 {
            let err = std::io::Error::last_os_error();
            eprintln!(
                "[OldPassThreadingStats] Warning: thread-local perf_event_open(cycles) failed ({}).",
                err
            );
            return Self {
                cyc_fd: -1,
                insn_fd: -1,
                cyc_page: ptr::null_mut(),
                insn_page: ptr::null_mut(),
                page_size,
                use_rdpmc: false,
                calibration: Calibration::default(),
            };
        }

        let insn_attr = PerfEventAttr {
            type_: PERF_TYPE_HARDWARE,
            size: std::mem::size_of::<PerfEventAttr>() as u32,
            config: PERF_COUNT_HW_INSTRUCTIONS,
            read_format: 0,
            flags: base_flags,
            ..Default::default()
        };
        let insn_fd = unsafe { perf_event_open(&insn_attr, 0, -1, cyc_fd, 0) };
        if insn_fd < 0 {
            let err = std::io::Error::last_os_error();
            eprintln!(
                "[OldPassThreadingStats] Warning: thread-local perf_event_open(instructions) failed ({}).",
                err
            );
            unsafe { libc::close(cyc_fd) };
            return Self {
                cyc_fd: -1,
                insn_fd: -1,
                cyc_page: ptr::null_mut(),
                insn_page: ptr::null_mut(),
                page_size,
                use_rdpmc: false,
                calibration: Calibration::default(),
            };
        }

        unsafe {
            libc::ioctl(cyc_fd, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
            libc::ioctl(cyc_fd, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
        }

        let cyc_map = unsafe {
            libc::mmap(
                ptr::null_mut(),
                page_size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                cyc_fd,
                0,
            )
        };
        let insn_map = unsafe {
            libc::mmap(
                ptr::null_mut(),
                page_size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                insn_fd,
                0,
            )
        };

        let cyc_page = if cyc_map == libc::MAP_FAILED {
            ptr::null_mut()
        } else {
            cyc_map as *mut PerfEventMmapPage
        };
        let insn_page = if insn_map == libc::MAP_FAILED {
            ptr::null_mut()
        } else {
            insn_map as *mut PerfEventMmapPage
        };

        let use_rdpmc = if !cyc_page.is_null() && !insn_page.is_null() {
            unsafe {
                let cp = &*cyc_page;
                let ip = &*insn_page;
                let cap_ok = (cp.capabilities & CAP_USER_RDPMC) != 0
                    && (ip.capabilities & CAP_USER_RDPMC) != 0;
                let idx_ok = cp.index != 0 && ip.index != 0;
                cap_ok && idx_ok
            }
        } else {
            false
        };

        if !use_rdpmc && !WARNED_NO_RDPMC.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[OldPassThreadingStats] Warning: cap_user_rdpmc unavailable; falling back to read() (higher overhead / lower accuracy)."
            );
        }

        let mut probe = Self {
            cyc_fd,
            insn_fd,
            cyc_page,
            insn_page,
            page_size,
            use_rdpmc,
            calibration: Calibration::default(),
        };
        probe.calibration = Self::calibrate(&probe.handle());
        probe
    }

    fn handle(&self) -> ProbeHandle {
        ProbeHandle {
            cyc_fd: self.cyc_fd,
            cyc_page: self.cyc_page as *const PerfEventMmapPage,
            insn_page: self.insn_page as *const PerfEventMmapPage,
            use_rdpmc: self.use_rdpmc,
        }
    }

    fn calibrate(handle: &ProbeHandle) -> Calibration {
        if handle.cyc_fd < 0 {
            return Calibration::default();
        }
        const WARMUP: usize = 100;
        const SAMPLES: usize = 1000;

        for _ in 0..WARMUP {
            let t0 = handle.read_hw();
            std::hint::black_box(t0);
            let t1 = handle.read_hw();
            std::hint::black_box(t1);
            let t2 = handle.read_hw();
            std::hint::black_box(t2);
        }

        let mut in_tsc = Vec::with_capacity(SAMPLES);
        let mut in_insn = Vec::with_capacity(SAMPLES);
        let mut in_cyc = Vec::with_capacity(SAMPLES);
        let mut all_tsc = Vec::with_capacity(SAMPLES);
        let mut all_insn = Vec::with_capacity(SAMPLES);
        let mut all_cyc = Vec::with_capacity(SAMPLES);

        for _ in 0..SAMPLES {
            let t0 = handle.read_hw();
            std::hint::black_box(t0);
            let t1 = handle.read_hw();
            std::hint::black_box(t1);
            let t2 = handle.read_hw();
            std::hint::black_box(t2);

            in_tsc.push(t1.tsc.saturating_sub(t0.tsc));
            in_insn.push(t1.insn.saturating_sub(t0.insn));
            in_cyc.push(t1.cyc.saturating_sub(t0.cyc));

            all_tsc.push(t2.tsc.saturating_sub(t0.tsc));
            all_insn.push(t2.insn.saturating_sub(t0.insn));
            all_cyc.push(t2.cyc.saturating_sub(t0.cyc));
        }

        in_tsc.sort_unstable();
        in_insn.sort_unstable();
        in_cyc.sort_unstable();
        all_tsc.sort_unstable();
        all_insn.sort_unstable();
        all_cyc.sort_unstable();

        let mid = SAMPLES / 2;
        Calibration {
            in_tsc: in_tsc[mid],
            in_insn: in_insn[mid],
            in_cyc: in_cyc[mid],
            all_tsc: all_tsc[mid],
            all_insn: all_insn[mid],
            all_cyc: all_cyc[mid],
        }
    }
}

#[inline(always)]
unsafe fn rdtscp() -> u64 {
    let lo: u32;
    let hi: u32;
    core::arch::asm!(
        "lfence",
        "rdtscp",
        out("eax") lo,
        out("edx") hi,
        out("ecx") _,
        options(nostack, nomem, preserves_flags)
    );
    ((hi as u64) << 32) | (lo as u64)
}

#[inline(always)]
unsafe fn rdpmc(ecx: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    core::arch::asm!(
        "lfence",
        "rdpmc",
        in("ecx") ecx,
        out("eax") lo,
        out("edx") hi,
        options(nostack, nomem, preserves_flags)
    );
    ((hi as u64) << 32) | (lo as u64)
}

#[inline(always)]
unsafe fn read_rdpmc_page(page: *const PerfEventMmapPage) -> u64 {
    loop {
        let seq = ptr::read_volatile(&(*page).lock);
        if (seq & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        fence(Ordering::Acquire);
        let idx = ptr::read_volatile(&(*page).index);
        let offset = ptr::read_volatile(&(*page).offset);
        let mut count = offset;
        if idx != 0 {
            let pmc_width = ptr::read_volatile(&(*page).pmc_width) as u32;
            let raw = rdpmc(idx - 1);
            let shift = 64u32.saturating_sub(pmc_width);
            let signed_pmc = ((raw << shift) as i64) >> shift;
            count = count.wrapping_add(signed_pmc);
        }
        fence(Ordering::Acquire);
        if ptr::read_volatile(&(*page).lock) == seq {
            return count as u64;
        }
    }
}

impl ProbeHandle {
    #[inline(always)]
    pub fn read_hw(&self) -> HwSample {
        if self.cyc_fd < 0 {
            return HwSample::default();
        }
        if self.use_rdpmc {
            unsafe {
                let tsc = rdtscp();
                let insn = read_rdpmc_page(self.insn_page);
                let cyc = read_rdpmc_page(self.cyc_page);
                HwSample { tsc, insn, cyc }
            }
        } else {
            let mut buf = [0u64; 3];
            let n = unsafe {
                libc::read(
                    self.cyc_fd,
                    buf.as_mut_ptr() as *mut libc::c_void,
                    std::mem::size_of::<[u64; 3]>(),
                )
            };
            let tsc = unsafe { rdtscp() };
            if n == std::mem::size_of::<[u64; 3]>() as isize && buf[0] >= 2 {
                HwSample {
                    tsc,
                    cyc: buf[1],
                    insn: buf[2],
                }
            } else {
                HwSample {
                    tsc,
                    insn: 0,
                    cyc: 0,
                }
            }
        }
    }

    pub fn is_rdpmc(&self) -> bool {
        self.use_rdpmc
    }
}

thread_local! {
    static MICRO_PROBE: RefCell<Option<MicroPerfProbe>> = const { RefCell::new(None) };
}

pub fn acquire_probe_handle() -> (ProbeHandle, Calibration) {
    MICRO_PROBE.with(|cell| {
        let mut opt = cell.borrow_mut();
        let probe = opt.get_or_insert_with(MicroPerfProbe::new);
        (probe.handle(), probe.calibration)
    })
}

// -----------------------------------------------------------------------------
// Aggregation and reporting
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug)]
pub struct CompactSnapshot {
    pub compact_time_ns: u64,
    pub compact_tsc: u64,
    pub compact_insn: u64,
    pub compact_cyc: u64,

    pub push_calls: u64,
    pub push_samples: u64,
    pub push_tsc: u64,
    pub push_insn: u64,
    pub push_cyc: u64,
    pub push_time_ns: u64,

    pub walk_calls: u64,
    pub walk_non_empty: u64,
    pub walk_samples: u64,
    pub walk_tsc: u64,
    pub walk_insn: u64,
    pub walk_cyc: u64,
    pub walk_time_ns: u64,

    pub rdpmc: bool,
    pub stride: u64,
    pub calibration: Calibration,
    pub ns_per_tsc: f64,
}

#[derive(Default)]
struct ThreadingStatsState {
    gc_count: u64,
    compact_time_ns: u64,
    compact_tsc: u64,
    compact_insn: u64,
    compact_cyc: u64,

    push_calls: u64,
    push_samples: u64,
    push_tsc: u64,
    push_insn: u64,
    push_cyc: u64,
    push_time_ns: u64,

    walk_calls: u64,
    walk_non_empty: u64,
    walk_samples: u64,
    walk_tsc: u64,
    walk_insn: u64,
    walk_cyc: u64,
    walk_time_ns: u64,

    rdpmc: bool,
    stride: u64,
    calibration: Calibration,
    ns_per_tsc: f64,

    last_gc: Option<CompactSnapshot>,
}

pub struct ThreadingStatsCounters {
    stats_shared: Arc<SharedStats>,
    inner: Mutex<ThreadingStatsState>,
}

impl ThreadingStatsCounters {
    pub fn new(stats_shared: Arc<SharedStats>) -> Self {
        Self {
            stats_shared,
            inner: Mutex::new(ThreadingStatsState::default()),
        }
    }

    pub fn is_gathering_stats(&self) -> bool {
        self.stats_shared.get_gathering_stats()
    }

    pub fn record_compact(&self, snap: CompactSnapshot, accumulate_for_harness: bool) {
        let mut state = self.inner.lock().unwrap();
        if per_gc_enabled() {
            state.last_gc = Some(snap);
        }
        if accumulate_for_harness {
            state.gc_count += 1;
            state.compact_time_ns += snap.compact_time_ns;
            state.compact_tsc += snap.compact_tsc;
            state.compact_insn += snap.compact_insn;
            state.compact_cyc += snap.compact_cyc;

            state.push_calls += snap.push_calls;
            state.push_samples += snap.push_samples;
            state.push_tsc += snap.push_tsc;
            state.push_insn += snap.push_insn;
            state.push_cyc += snap.push_cyc;
            state.push_time_ns += snap.push_time_ns;

            state.walk_calls += snap.walk_calls;
            state.walk_non_empty += snap.walk_non_empty;
            state.walk_samples += snap.walk_samples;
            state.walk_tsc += snap.walk_tsc;
            state.walk_insn += snap.walk_insn;
            state.walk_cyc += snap.walk_cyc;
            state.walk_time_ns += snap.walk_time_ns;

            state.rdpmc = snap.rdpmc;
            state.stride = snap.stride;
            state.calibration = snap.calibration;
            state.ns_per_tsc = if state.compact_tsc > 0 {
                state.compact_time_ns as f64 / state.compact_tsc as f64
            } else {
                snap.ns_per_tsc
            };
        }
    }

    pub fn report_per_gc(&self) {
        let snap = {
            let mut state = self.inner.lock().unwrap();
            state.last_gc.take()
        };
        let Some(s) = snap else {
            return;
        };

        let ns_per_tsc = s.ns_per_tsc;
        let cal_in_ns = s.calibration.in_tsc as f64 * ns_per_tsc;
        let cal_all_ns = s.calibration.all_tsc as f64 * ns_per_tsc;

        let push_raw_ns = scale_raw(s.push_time_ns, s.push_samples, s.push_calls);
        let push_raw_insn = scale_raw(s.push_insn, s.push_samples, s.push_calls);
        let push_raw_cyc = scale_raw(s.push_cyc, s.push_samples, s.push_calls);

        let walk_raw_ns = scale_raw(s.walk_time_ns, s.walk_samples, s.walk_calls);
        let walk_raw_insn = scale_raw(s.walk_insn, s.walk_samples, s.walk_calls);
        let walk_raw_cyc = scale_raw(s.walk_cyc, s.walk_samples, s.walk_calls);

        let tot_raw_ns = push_raw_ns + walk_raw_ns;
        let tot_raw_insn = push_raw_insn + walk_raw_insn;
        let tot_raw_cyc = push_raw_cyc + walk_raw_cyc;

        let push_cal_ns = scale_calibrated(
            s.push_time_ns,
            s.push_samples,
            s.push_calls,
            cal_in_ns.round() as u64,
        );
        let push_cal_insn =
            scale_calibrated(s.push_insn, s.push_samples, s.push_calls, s.calibration.in_insn);
        let push_cal_cyc =
            scale_calibrated(s.push_cyc, s.push_samples, s.push_calls, s.calibration.in_cyc);

        let walk_cal_ns = scale_calibrated(
            s.walk_time_ns,
            s.walk_samples,
            s.walk_calls,
            cal_in_ns.round() as u64,
        );
        let walk_cal_insn =
            scale_calibrated(s.walk_insn, s.walk_samples, s.walk_calls, s.calibration.in_insn);
        let walk_cal_cyc =
            scale_calibrated(s.walk_cyc, s.walk_samples, s.walk_calls, s.calibration.in_cyc);

        let tot_cal_ns = push_cal_ns + walk_cal_ns;
        let tot_cal_insn = push_cal_insn + walk_cal_insn;
        let tot_cal_cyc = push_cal_cyc + walk_cal_cyc;

        let total_samples = s.push_samples + s.walk_samples;
        let compact_cal_ns = s
            .compact_time_ns
            .saturating_sub((total_samples as f64 * cal_all_ns).round() as u64);
        let compact_cal_insn = s
            .compact_insn
            .saturating_sub(total_samples.saturating_mul(s.calibration.all_insn));
        let compact_cal_cyc = s
            .compact_cyc
            .saturating_sub(total_samples.saturating_mul(s.calibration.all_cyc));

        eprintln!(
            "[OldPassThreadingStats (per-GC)] stride={} rdpmc={} push={} walk={} (non-empty={})",
            s.stride,
            s.rdpmc,
            fmt_commas(s.push_calls),
            fmt_commas(s.walk_calls),
            fmt_commas(s.walk_non_empty)
        );
        eprintln!(
            "  Raw       : Threading time={:.3} ms ({:.1}% Compact) | insn={} ({:.1}% Compact) | cyc={} ({:.1}% Compact)",
            tot_raw_ns as f64 / 1e6,
            pct(tot_raw_ns, s.compact_time_ns),
            fmt_commas(tot_raw_insn),
            pct(tot_raw_insn, s.compact_insn),
            fmt_commas(tot_raw_cyc),
            pct(tot_raw_cyc, s.compact_cyc),
        );
        eprintln!(
            "  Calibrated: Threading time={:.3} ms ({:.1}% Compact) | insn={} ({:.1}% Compact) | cyc={} ({:.1}% Compact)",
            tot_cal_ns as f64 / 1e6,
            pct(tot_cal_ns, compact_cal_ns),
            fmt_commas(tot_cal_insn),
            pct(tot_cal_insn, compact_cal_insn),
            fmt_commas(tot_cal_cyc),
            pct(tot_cal_cyc, compact_cal_cyc),
        );
    }

    pub fn report_summary(
        &self,
        stats_gc_count: usize,
        gc_time_ns: u64,
        gc_insn: u64,
        gc_cyc: u64,
    ) {
        let state = {
            let mut guard = self.inner.lock().unwrap();
            std::mem::take(&mut *guard)
        };

        if state.gc_count == 0 {
            eprintln!(
                "[OldPassThreadingStats] No OldPass compaction occurred in the measured interval (stats GC count = {}). Nothing to report; try a smaller heap (`make heap 64M`) or more measured iterations.",
                stats_gc_count
            );
            return;
        }
        let gc_count = state.gc_count;

        let ns_per_tsc = state.ns_per_tsc;
        let cal_in_ns_f = state.calibration.in_tsc as f64 * ns_per_tsc;
        let cal_all_ns_f = state.calibration.all_tsc as f64 * ns_per_tsc;
        let cal_in_ns = cal_in_ns_f.round() as u64;

        let push_raw_ns = scale_raw(state.push_time_ns, state.push_samples, state.push_calls);
        let push_raw_insn = scale_raw(state.push_insn, state.push_samples, state.push_calls);
        let push_raw_cyc = scale_raw(state.push_cyc, state.push_samples, state.push_calls);

        let walk_raw_ns = scale_raw(state.walk_time_ns, state.walk_samples, state.walk_calls);
        let walk_raw_insn = scale_raw(state.walk_insn, state.walk_samples, state.walk_calls);
        let walk_raw_cyc = scale_raw(state.walk_cyc, state.walk_samples, state.walk_calls);

        let tot_raw_ns = push_raw_ns + walk_raw_ns;
        let tot_raw_insn = push_raw_insn + walk_raw_insn;
        let tot_raw_cyc = push_raw_cyc + walk_raw_cyc;

        let push_cal_ns = scale_calibrated(
            state.push_time_ns,
            state.push_samples,
            state.push_calls,
            cal_in_ns,
        );
        let push_cal_insn = scale_calibrated(
            state.push_insn,
            state.push_samples,
            state.push_calls,
            state.calibration.in_insn,
        );
        let push_cal_cyc = scale_calibrated(
            state.push_cyc,
            state.push_samples,
            state.push_calls,
            state.calibration.in_cyc,
        );

        let walk_cal_ns = scale_calibrated(
            state.walk_time_ns,
            state.walk_samples,
            state.walk_calls,
            cal_in_ns,
        );
        let walk_cal_insn = scale_calibrated(
            state.walk_insn,
            state.walk_samples,
            state.walk_calls,
            state.calibration.in_insn,
        );
        let walk_cal_cyc = scale_calibrated(
            state.walk_cyc,
            state.walk_samples,
            state.walk_calls,
            state.calibration.in_cyc,
        );

        let tot_cal_ns = push_cal_ns + walk_cal_ns;
        let tot_cal_insn = push_cal_insn + walk_cal_insn;
        let tot_cal_cyc = push_cal_cyc + walk_cal_cyc;

        let total_samples = state.push_samples + state.walk_samples;
        let probe_overhead_ns = (total_samples as f64 * cal_all_ns_f).round() as u64;
        let probe_overhead_insn = total_samples.saturating_mul(state.calibration.all_insn);
        let probe_overhead_cyc = total_samples.saturating_mul(state.calibration.all_cyc);

        let compact_cal_ns = state.compact_time_ns.saturating_sub(probe_overhead_ns);
        let compact_cal_insn = state.compact_insn.saturating_sub(probe_overhead_insn);
        let compact_cal_cyc = state.compact_cyc.saturating_sub(probe_overhead_cyc);

        let gc_cal_ns = gc_time_ns.saturating_sub(probe_overhead_ns);
        let gc_cal_insn = gc_insn.saturating_sub(probe_overhead_insn);
        let gc_cal_cyc = gc_cyc.saturating_sub(probe_overhead_cyc);

        let stride_disp = if state.stride > 0 {
            state.stride
        } else {
            sample_stride()
        };

        eprintln!(
            "[OldPassThreadingStats] stride={} rdpmc={} cal_in=(time_ns={:.1}, insn={}, cyc={}) cal_all=(time_ns={:.1}, insn={}, cyc={})",
            stride_disp,
            state.rdpmc,
            cal_in_ns_f,
            state.calibration.in_insn,
            state.calibration.in_cyc,
            cal_all_ns_f,
            state.calibration.all_insn,
            state.calibration.all_cyc,
        );
        eprintln!("  GC Count              : {}", fmt_commas(gc_count));
        eprintln!(
            "  Push calls            : {}",
            fmt_commas(state.push_calls)
        );
        eprintln!(
            "  Walk+Reset calls      : {} (non-empty: {})",
            fmt_commas(state.walk_calls),
            fmt_commas(state.walk_non_empty)
        );
        eprintln!("  --- Raw ---");
        print_row_with_both(
            "Push",
            push_raw_ns,
            push_raw_insn,
            push_raw_cyc,
            gc_time_ns,
            gc_insn,
            gc_cyc,
            state.compact_time_ns,
            state.compact_insn,
            state.compact_cyc,
        );
        print_row_with_both(
            "Walk+Reset",
            walk_raw_ns,
            walk_raw_insn,
            walk_raw_cyc,
            gc_time_ns,
            gc_insn,
            gc_cyc,
            state.compact_time_ns,
            state.compact_insn,
            state.compact_cyc,
        );
        print_row_with_both(
            "Threading Total",
            tot_raw_ns,
            tot_raw_insn,
            tot_raw_cyc,
            gc_time_ns,
            gc_insn,
            gc_cyc,
            state.compact_time_ns,
            state.compact_insn,
            state.compact_cyc,
        );
        print_compact_row(
            state.compact_time_ns,
            state.compact_insn,
            state.compact_cyc,
            gc_time_ns,
            gc_insn,
            gc_cyc,
        );
        print_gc_row(gc_time_ns, gc_insn, gc_cyc);
        eprintln!("  --- Calibrated ---");
        print_row_with_both(
            "Push",
            push_cal_ns,
            push_cal_insn,
            push_cal_cyc,
            gc_cal_ns,
            gc_cal_insn,
            gc_cal_cyc,
            compact_cal_ns,
            compact_cal_insn,
            compact_cal_cyc,
        );
        print_row_with_both(
            "Walk+Reset",
            walk_cal_ns,
            walk_cal_insn,
            walk_cal_cyc,
            gc_cal_ns,
            gc_cal_insn,
            gc_cal_cyc,
            compact_cal_ns,
            compact_cal_insn,
            compact_cal_cyc,
        );
        print_row_with_both(
            "Threading Total",
            tot_cal_ns,
            tot_cal_insn,
            tot_cal_cyc,
            gc_cal_ns,
            gc_cal_insn,
            gc_cal_cyc,
            compact_cal_ns,
            compact_cal_insn,
            compact_cal_cyc,
        );
        print_compact_row(
            compact_cal_ns,
            compact_cal_insn,
            compact_cal_cyc,
            gc_cal_ns,
            gc_cal_insn,
            gc_cal_cyc,
        );
        print_gc_row(gc_cal_ns, gc_cal_insn, gc_cal_cyc);
    }
}

#[inline]
fn scale_raw(sum: u64, samples: u64, calls: u64) -> u64 {
    if samples == 0 || calls == 0 {
        return 0;
    }
    if samples == calls {
        sum
    } else {
        (sum as f64 * (calls as f64 / samples as f64)).round() as u64
    }
}

#[inline]
fn scale_calibrated(sum: u64, samples: u64, calls: u64, cal_in: u64) -> u64 {
    if samples == 0 || calls == 0 {
        return 0;
    }
    let subtracted = sum.saturating_sub(samples.saturating_mul(cal_in));
    if samples == calls {
        subtracted
    } else {
        (subtracted as f64 * (calls as f64 / samples as f64)).round() as u64
    }
}

#[inline]
fn pct(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64 / den as f64) * 100.0
    }
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + len / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn print_row_with_both(
    label: &str,
    time_ns: u64,
    insn: u64,
    cyc: u64,
    gc_time_ns: u64,
    gc_insn: u64,
    gc_cyc: u64,
    compact_time_ns: u64,
    compact_insn: u64,
    compact_cyc: u64,
) {
    eprintln!(
        "  {:<22}: time={:>8.2} ms (GC:{:>5.1}%, Compact:{:>5.1}%) | insn={:>15} (GC:{:>5.1}%, Compact:{:>5.1}%) | cyc={:>15} (GC:{:>5.1}%, Compact:{:>5.1}%)",
        label,
        time_ns as f64 / 1e6,
        pct(time_ns, gc_time_ns),
        pct(time_ns, compact_time_ns),
        fmt_commas(insn),
        pct(insn, gc_insn),
        pct(insn, compact_insn),
        fmt_commas(cyc),
        pct(cyc, gc_cyc),
        pct(cyc, compact_cyc),
    );
}

fn print_compact_row(
    compact_time_ns: u64,
    compact_insn: u64,
    compact_cyc: u64,
    gc_time_ns: u64,
    gc_insn: u64,
    gc_cyc: u64,
) {
    eprintln!(
        "  {:<22}: time={:>8.2} ms (GC:{:>5.1}%)                | insn={:>15} (GC:{:>5.1}%)                | cyc={:>15} (GC:{:>5.1}%)",
        "Compact Total",
        compact_time_ns as f64 / 1e6,
        pct(compact_time_ns, gc_time_ns),
        fmt_commas(compact_insn),
        pct(compact_insn, gc_insn),
        fmt_commas(compact_cyc),
        pct(compact_cyc, gc_cyc),
    );
}

fn print_gc_row(gc_time_ns: u64, gc_insn: u64, gc_cyc: u64) {
    eprintln!(
        "  {:<22}: time={:>8.2} ms                            | insn={:>15}                            | cyc={:>15}",
        "GC Total (STW)",
        gc_time_ns as f64 / 1e6,
        fmt_commas(gc_insn),
        fmt_commas(gc_cyc),
    );
}

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fmt_commas_and_scaling() {
        assert_eq!(fmt_commas(0), "0");
        assert_eq!(fmt_commas(999), "999");
        assert_eq!(fmt_commas(1000), "1,000");
        assert_eq!(fmt_commas(1_234_567), "1,234,567");

        assert_eq!(scale_raw(0, 0, 100), 0);
        assert_eq!(scale_raw(500, 10, 100), 5000);
        assert_eq!(scale_calibrated(500, 10, 100, 20), 3000);
        assert_eq!(scale_calibrated(100, 10, 100, 20), 0);
    }

    #[test]
    fn test_micro_probe_rdpmc_and_calibration() {
        let (handle, cal) = acquire_probe_handle();
        assert!(handle.cyc_fd >= 0, "perf_event_open should succeed");
        assert!(handle.is_rdpmc(), "rdpmc should be enabled on this host");

        let s0 = handle.read_hw();
        let mut acc: u64 = 0;
        for i in 0..10_000u64 {
            acc = acc.wrapping_add(i.wrapping_mul(3));
        }
        std::hint::black_box(acc);
        let s1 = handle.read_hw();

        assert!(s1.tsc > s0.tsc, "tsc should advance");
        assert!(s1.insn > s0.insn, "instructions should advance");
        assert!(s1.cyc > s0.cyc, "cycles should advance");
        assert!(cal.all_tsc >= cal.in_tsc);
        assert!(cal.all_insn >= cal.in_insn);
    }

    #[test]
    fn test_gc_perf_diffable() {
        let mut insn = GcPerfDiffable::new_instructions();
        let mut cyc = GcPerfDiffable::new_cycles();

        insn.start();
        cyc.start();
        let i0 = insn.current_value();
        let c0 = cyc.current_value();

        let mut acc: u64 = 1;
        for i in 1..20_000u64 {
            acc = acc.wrapping_add(i);
        }
        std::hint::black_box(acc);

        let i1 = insn.current_value();
        let c1 = cyc.current_value();
        insn.stop();
        cyc.stop();

        assert!(GcPerfDiffable::diff(&i1, &i0) > 0);
        assert!(GcPerfDiffable::diff(&c1, &c0) > 0);
    }
}
