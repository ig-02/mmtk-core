#[cfg(not(target_os = "linux"))]
compile_error!("compaction_phase_stats is only supported on Linux");

use crate::util::statistics::counter::Diffable;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

// -----------------------------------------------------------------------------
// Linux perf_event ABI definitions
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
// Macro layer: PhaseGcPerfDiffable (for Stats LongCounter)
// -----------------------------------------------------------------------------

/// Process-wide inherited [`Diffable`] for total GC CPU cycles and instructions.
/// Uses `perf_event_open` directly with `inherit = 1` so it works without `libpfm4`.
pub struct PhaseGcPerfDiffable {
    fd: libc::c_int,
}

unsafe impl Send for PhaseGcPerfDiffable {}

impl Drop for PhaseGcPerfDiffable {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

impl PhaseGcPerfDiffable {
    pub fn new_cycles() -> Self {
        Self::open(PERF_COUNT_HW_CPU_CYCLES, "cpu-cycles")
    }

    pub fn new_instructions() -> Self {
        Self::open(PERF_COUNT_HW_INSTRUCTIONS, "instructions")
    }

    fn open(config: u64, label: &str) -> Self {
        let flags = PERF_ATTR_DISABLED
            | PERF_ATTR_INHERIT
            | PERF_ATTR_EXCLUDE_KERNEL
            | PERF_ATTR_EXCLUDE_HV;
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
                "[CompactionPhaseStats] Warning: perf_event_open({}) failed ({}); counter will report 0.",
                label, err
            );
        }
        Self { fd }
    }
}

impl Diffable for PhaseGcPerfDiffable {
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
// Coarse phase layer: thread-local perf group (cycles + instructions)
// -----------------------------------------------------------------------------

struct ThreadPhasePerf {
    cyc_fd: libc::c_int,
    insn_fd: libc::c_int,
}

impl Drop for ThreadPhasePerf {
    fn drop(&mut self) {
        unsafe {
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

impl ThreadPhasePerf {
    fn new() -> Self {
        let base_flags = PERF_ATTR_EXCLUDE_KERNEL | PERF_ATTR_EXCLUDE_HV;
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
                "[CompactionPhaseStats] Warning: thread-local perf_event_open(cycles) failed ({}); phase PMC will report 0.",
                err
            );
            return Self {
                cyc_fd: -1,
                insn_fd: -1,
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
                "[CompactionPhaseStats] Warning: thread-local perf_event_open(instructions) failed ({}); phase PMC will report 0.",
                err
            );
            unsafe {
                libc::close(cyc_fd);
            }
            return Self {
                cyc_fd: -1,
                insn_fd: -1,
            };
        }

        unsafe {
            libc::ioctl(cyc_fd, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
            libc::ioctl(cyc_fd, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
        }

        Self { cyc_fd, insn_fd }
    }

    #[inline]
    fn read_pair(&self) -> (u64, u64) {
        if self.cyc_fd < 0 {
            return (0, 0);
        }
        let mut buf = [0u64; 3];
        let n = unsafe {
            libc::read(
                self.cyc_fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                std::mem::size_of::<[u64; 3]>(),
            )
        };
        if n == std::mem::size_of::<[u64; 3]>() as isize && buf[0] >= 2 {
            (buf[1], buf[2])
        } else {
            (0, 0)
        }
    }
}

thread_local! {
    static THREAD_PERF: RefCell<Option<ThreadPhasePerf>> = const { RefCell::new(None) };
}

#[inline]
fn read_thread_perf() -> (u64, u64) {
    THREAD_PERF.with(|cell| {
        let mut opt = cell.borrow_mut();
        let perf = opt.get_or_insert_with(ThreadPhasePerf::new);
        perf.read_pair()
    })
}

// -----------------------------------------------------------------------------
// Global aggregation and public API
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct PhaseRecord {
    pub calls: u64,
    pub time_ns: u64,
    pub cycles: u64,
    pub instructions: u64,
}

static GATHERING: AtomicBool = AtomicBool::new(false);
static RECORDS: OnceLock<Mutex<BTreeMap<&'static str, PhaseRecord>>> = OnceLock::new();

fn records() -> &'static Mutex<BTreeMap<&'static str, PhaseRecord>> {
    RECORDS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub fn start_gathering() {
    records().lock().unwrap().clear();
    GATHERING.store(true, Ordering::Release);
}

pub fn stop_gathering() {
    GATHERING.store(false, Ordering::Release);
}

pub struct PhaseGuard {
    name: &'static str,
    active: bool,
    start_instant: Instant,
    start_cyc: u64,
    start_insn: u64,
}

impl PhaseGuard {
    #[inline]
    pub fn enter(name: &'static str) -> Self {
        if !GATHERING.load(Ordering::Acquire) {
            return Self {
                name,
                active: false,
                start_instant: Instant::now(),
                start_cyc: 0,
                start_insn: 0,
            };
        }
        let (start_cyc, start_insn) = read_thread_perf();
        let start_instant = Instant::now();
        Self {
            name,
            active: true,
            start_instant,
            start_cyc,
            start_insn,
        }
    }
}

impl Drop for PhaseGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let elapsed_ns = self.start_instant.elapsed().as_nanos() as u64;
        let (end_cyc, end_insn) = read_thread_perf();
        let d_cyc = end_cyc.saturating_sub(self.start_cyc);
        let d_insn = end_insn.saturating_sub(self.start_insn);

        let mut map = records().lock().unwrap();
        let entry = map.entry(self.name).or_default();
        entry.calls += 1;
        entry.time_ns += elapsed_ns;
        entry.cycles += d_cyc;
        entry.instructions += d_insn;
    }
}

pub fn snapshot() -> BTreeMap<&'static str, PhaseRecord> {
    records().lock().unwrap().clone()
}

pub fn report_summary(gc_count: usize, gc_time_ns: u64, gc_cycles: u64, gc_instructions: u64) {
    let map = records().lock().unwrap();
    println!(
        "[CompactionPhaseStats] TOTAL gc_count={} time_ns={} cycles={} instructions={}",
        gc_count, gc_time_ns, gc_cycles, gc_instructions
    );
    for (name, rec) in map.iter() {
        println!(
            "[CompactionPhaseStats] PHASE name={} calls={} time_ns={} cycles={} instructions={}",
            name, rec.calls, rec.time_ns, rec.cycles, rec.instructions
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as TestMutex;

    // Serialize tests touching global GATHERING/RECORDS state.
    static TEST_LOCK: TestMutex<()> = TestMutex::new(());

    #[test]
    fn test_inactive_outside_gathering() {
        let _g = TEST_LOCK.lock().unwrap();
        stop_gathering();
        records().lock().unwrap().clear();

        {
            let _p = PhaseGuard::enter("inactive_phase");
            std::hint::black_box(42u64);
        }

        assert!(snapshot().is_empty());
    }

    #[test]
    fn test_start_accumulate_stop_gathering() {
        let _g = TEST_LOCK.lock().unwrap();
        start_gathering();

        {
            let _p = PhaseGuard::enter("test_phase");
            let mut sum = 0u64;
            for i in 0..10_000u64 {
                sum = sum.wrapping_add(i);
            }
            std::hint::black_box(sum);
        }
        {
            let _p = PhaseGuard::enter("test_phase");
            let mut sum = 0u64;
            for i in 0..5_000u64 {
                sum = sum.wrapping_add(i);
            }
            std::hint::black_box(sum);
        }

        stop_gathering();
        {
            let _p = PhaseGuard::enter("test_phase");
            std::hint::black_box(1u64);
        }

        let snap = snapshot();
        let rec = snap
            .get("test_phase")
            .expect("test_phase should be recorded");
        assert_eq!(rec.calls, 2);
        assert!(rec.time_ns > 0);
    }
}
