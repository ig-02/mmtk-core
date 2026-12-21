use crate::mmtk::MMTK;
use crate::util::options::Options;
use crate::util::statistics::counter::*;
use crate::util::statistics::Timer;
use crate::vm::VMBinding;

#[cfg(feature = "perf_counter")]
use pfm::Perfmon;
#[cfg(feature = "oldpass_threading_stats")]
use crate::policy::old_pass::threading_stats::GcPerfDiffable;
#[cfg(feature = "compaction_phase_stats")]
use crate::util::statistics::phase_profiler::{self, PhaseGcPerfDiffable};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::Mutex;

/// The default number of phases for statistics.
pub const DEFAULT_NUM_PHASES: usize = 1 << 12;
pub const MAX_COUNTERS: usize = 100;

/// GC stats shared among counters
pub struct SharedStats {
    phase: AtomicUsize,
    gathering_stats: AtomicBool,
}

impl SharedStats {
    fn increment_phase(&self) {
        self.phase.fetch_add(1, Ordering::SeqCst);
    }

    pub fn get_phase(&self) -> usize {
        self.phase.load(Ordering::SeqCst)
    }

    pub fn get_gathering_stats(&self) -> bool {
        self.gathering_stats.load(Ordering::SeqCst)
    }

    fn set_gathering_stats(&self, val: bool) {
        self.gathering_stats.store(val, Ordering::SeqCst);
    }
}

/// GC statistics
///
/// The struct holds basic GC statistics, like the GC count,
/// and an array of counters.
pub struct Stats {
    gc_count: AtomicUsize,
    total_time: Arc<Mutex<Timer>>,
    // crate `pfm` uses libpfm4 under the hood for parsing perf event names
    // Initialization of libpfm4 is required before we can use `PerfEvent` types
    #[cfg(feature = "perf_counter")]
    perfmon: Perfmon,
    #[cfg(feature = "oldpass_threading_stats")]
    gc_instructions: Arc<Mutex<LongCounter<GcPerfDiffable>>>,
    #[cfg(feature = "oldpass_threading_stats")]
    gc_cycles: Arc<Mutex<LongCounter<GcPerfDiffable>>>,
    #[cfg(feature = "compaction_phase_stats")]
    phase_gc_cycles: Arc<Mutex<LongCounter<PhaseGcPerfDiffable>>>,
    #[cfg(feature = "compaction_phase_stats")]
    phase_gc_instructions: Arc<Mutex<LongCounter<PhaseGcPerfDiffable>>>,
    pub shared: Arc<SharedStats>,
    counters: Mutex<Vec<Arc<Mutex<dyn Counter + Send>>>>,
}

impl Stats {
    #[allow(unused)]
    pub fn new(options: &Options) -> Self {
        // Create a perfmon instance and initialize it
        // we use perfmon to parse perf event names
        #[cfg(feature = "perf_counter")]
        let perfmon = {
            let mut perfmon: Perfmon = Default::default();
            perfmon.initialize().expect("Perfmon failed to initialize");
            perfmon
        };
        let shared = Arc::new(SharedStats {
            phase: AtomicUsize::new(0),
            gathering_stats: AtomicBool::new(false),
        });
        let mut counters: Vec<Arc<Mutex<dyn Counter + Send>>> = vec![];
        // We always have a time counter enabled
        let t = Arc::new(Mutex::new(LongCounter::new(
            "time".to_string(),
            shared.clone(),
            true,
            false,
            MonotoneNanoTime {},
        )));
        counters.push(t.clone());
        // Read from the MMTK option for a list of perf events we want to
        // measure, and create corresponding counters
        #[cfg(feature = "perf_counter")]
        for e in &options.phase_perf_events.events {
            counters.push(Arc::new(Mutex::new(LongCounter::new(
                e.0.clone(),
                shared.clone(),
                true,
                false,
                PerfEventDiffable::new(&e.0, *options.perf_exclude_kernel),
            ))));
        }
        #[cfg(feature = "oldpass_threading_stats")]
        let gc_instructions = Arc::new(Mutex::new(LongCounter::new(
            "gc_instructions".to_string(),
            shared.clone(),
            true,
            false,
            GcPerfDiffable::new_instructions(),
        )));
        #[cfg(feature = "oldpass_threading_stats")]
        counters.push(gc_instructions.clone());
        #[cfg(feature = "oldpass_threading_stats")]
        let gc_cycles = Arc::new(Mutex::new(LongCounter::new(
            "gc_cycles".to_string(),
            shared.clone(),
            true,
            false,
            GcPerfDiffable::new_cycles(),
        )));
        #[cfg(feature = "oldpass_threading_stats")]
        counters.push(gc_cycles.clone());
        #[cfg(feature = "compaction_phase_stats")]
        let phase_gc_cycles = Arc::new(Mutex::new(LongCounter::new(
            "phase_gc_cycles".to_string(),
            shared.clone(),
            true,
            false,
            PhaseGcPerfDiffable::new_cycles(),
        )));
        #[cfg(feature = "compaction_phase_stats")]
        counters.push(phase_gc_cycles.clone());
        #[cfg(feature = "compaction_phase_stats")]
        let phase_gc_instructions = Arc::new(Mutex::new(LongCounter::new(
            "phase_gc_instructions".to_string(),
            shared.clone(),
            true,
            false,
            PhaseGcPerfDiffable::new_instructions(),
        )));
        #[cfg(feature = "compaction_phase_stats")]
        counters.push(phase_gc_instructions.clone());
        Stats {
            gc_count: AtomicUsize::new(0),
            total_time: t,
            #[cfg(feature = "perf_counter")]
            perfmon,
            #[cfg(feature = "oldpass_threading_stats")]
            gc_instructions,
            #[cfg(feature = "oldpass_threading_stats")]
            gc_cycles,
            #[cfg(feature = "compaction_phase_stats")]
            phase_gc_cycles,
            #[cfg(feature = "compaction_phase_stats")]
            phase_gc_instructions,
            shared,
            counters: Mutex::new(counters),
        }
    }

    pub fn new_event_counter(
        &self,
        name: &str,
        implicit_start: bool,
        merge_phases: bool,
    ) -> Arc<Mutex<EventCounter>> {
        let mut guard = self.counters.lock().unwrap();
        let mut event_counter = EventCounter::new(
            name.to_string(),
            self.shared.clone(),
            implicit_start,
            merge_phases,
        );
        if implicit_start && self.get_gathering_stats() {
            event_counter.backfill_and_start(self.get_phase());
        }
        let counter = Arc::new(Mutex::new(event_counter));
        guard.push(counter.clone());
        counter
    }

    pub fn new_size_counter(
        &self,
        name: &str,
        implicit_start: bool,
        merge_phases: bool,
    ) -> Mutex<SizeCounter> {
        let u = self.new_event_counter(name, implicit_start, merge_phases);
        let v = self.new_event_counter(&format!("{}.volume", name), implicit_start, merge_phases);
        Mutex::new(SizeCounter::new(u, v))
    }

    pub fn new_timer(
        &self,
        name: &str,
        implicit_start: bool,
        merge_phases: bool,
    ) -> Arc<Mutex<Timer>> {
        let mut guard = self.counters.lock().unwrap();
        let counter = Arc::new(Mutex::new(Timer::new(
            name.to_string(),
            self.shared.clone(),
            implicit_start,
            merge_phases,
            MonotoneNanoTime {},
        )));
        guard.push(counter.clone());
        counter
    }

    pub fn start_gc(&self) {
        self.gc_count.fetch_add(1, Ordering::SeqCst);
        if !self.get_gathering_stats() {
            return;
        }
        let counters = self.counters.lock().unwrap();
        for counter in &(*counters) {
            counter.lock().unwrap().phase_change(self.get_phase());
        }
        self.shared.increment_phase();
    }

    pub fn end_gc(&self) {
        if !self.get_gathering_stats() {
            return;
        }
        let counters = self.counters.lock().unwrap();
        for counter in &(*counters) {
            counter.lock().unwrap().phase_change(self.get_phase());
        }
        self.shared.increment_phase();
    }

    pub fn print_stats<VM: VMBinding>(&self, mmtk: &'static MMTK<VM>) {
        println!(
            "============================ MMTk Statistics Totals ============================"
        );
        let scheduler_stat = mmtk.scheduler.statistics();
        self.print_column_names(&scheduler_stat);
        print!("{}\t", self.get_phase() / 2);
        let counter = self.counters.lock().unwrap();
        for iter in &(*counter) {
            let c = iter.lock().unwrap();
            if c.merge_phases() {
                c.print_total(None);
            } else {
                c.print_total(Some(true));
                print!("\t");
                c.print_total(Some(false));
            }
            print!("\t");
        }
        for value in scheduler_stat.values() {
            print!("{}\t", value);
        }
        println!();
        print!("Total time: ");
        self.total_time.lock().unwrap().print_total(None);
        println!(" ms");
        self.print_pause_stats();
        #[cfg(feature = "oldpass_threading_stats")]
        if let Some(old_pass) = mmtk.get_plan().downcast_ref::<crate::plan::OldPass<VM>>() {
            old_pass.counters.threading_stats.report_summary(
                self.get_phase() / 2,
                self.total_time.lock().unwrap().get_total(Some(false)),
                self.gc_instructions.lock().unwrap().get_total(Some(false)),
                self.gc_cycles.lock().unwrap().get_total(Some(false)),
            );
        }
        #[cfg(feature = "compaction_phase_stats")]
        phase_profiler::report_summary(
            self.get_phase() / 2,
            self.total_time.lock().unwrap().get_total(Some(false)),
            self.phase_gc_cycles.lock().unwrap().get_total(Some(false)),
            self.phase_gc_instructions
                .lock()
                .unwrap()
                .get_total(Some(false)),
        );
        println!("------------------------------ End MMTk Statistics -----------------------------")
    }

    fn print_pause_stats(&self) {
        let pauses_ns = self.total_time.lock().unwrap().get_phase_values(false);
        if pauses_ns.is_empty() {
            println!("GC pause summary (ms): count=0");
            return;
        }

        let pauses_ms: Vec<f64> = pauses_ns.iter().map(|&ns| ns as f64 / 1e6).collect();
        let mut sorted = pauses_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let min = sorted[0];
        let max = sorted[sorted.len() - 1];
        let p50 = percentile(&sorted, 50.0);
        let p95 = percentile(&sorted, 95.0);
        let p99 = percentile(&sorted, 99.0);

        println!(
            "GC pause summary (ms): count={}, min={:.3}, p50={:.3}, p95={:.3}, p99={:.3}, max={:.3}",
            pauses_ms.len(),
            min,
            p50,
            p95,
            p99,
            max
        );
        let formatted: Vec<String> = pauses_ms.iter().map(|ms| format!("{:.3}", ms)).collect();
        println!("GC pauses (ms): {}", formatted.join(", "));
    }

    pub fn print_column_names(&self, scheduler_stat: &HashMap<String, String>) {
        print!("GC\t");
        let counter = self.counters.lock().unwrap();
        for iter in &(*counter) {
            let c = iter.lock().unwrap();
            if c.merge_phases() {
                print!("{}\t", c.name());
            } else {
                print!("{}.other\t{}.stw\t", c.name(), c.name());
            }
        }
        for name in scheduler_stat.keys() {
            print!("{}\t", name);
        }
        println!();
    }

    pub fn start_all(&self) {
        let counters = self.counters.lock().unwrap();
        if self.get_gathering_stats() {
            panic!("calling Stats.startAll() while stats running");
        }
        self.shared.set_gathering_stats(true);
        #[cfg(feature = "compaction_phase_stats")]
        phase_profiler::start_gathering();

        for c in &(*counters) {
            let mut ctr = c.lock().unwrap();
            if ctr.implicitly_start() {
                ctr.start();
            }
        }
    }

    pub fn stop_all<VM: VMBinding>(&self, mmtk: &'static MMTK<VM>) {
        self.stop_all_counters();
        self.print_stats(mmtk);
    }

    fn stop_all_counters(&self) {
        #[cfg(feature = "compaction_phase_stats")]
        phase_profiler::stop_gathering();
        let counters = self.counters.lock().unwrap();
        for c in &(*counters) {
            c.lock().unwrap().stop();
        }
        self.shared.set_gathering_stats(false);
    }

    fn get_phase(&self) -> usize {
        self.shared.get_phase()
    }

    pub fn get_gathering_stats(&self) -> bool {
        self.shared.get_gathering_stats()
    }
}

/// Compute a linearly interpolated percentile from a non-empty ascending slice.
fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn test_per_gc_pauses_empty_when_no_gc() {
        let options = Options::default();
        let stats = Stats::new(&options);
        stats.start_all();
        stats.stop_all_counters();

        let pauses = stats.total_time.lock().unwrap().get_phase_values(false);
        assert!(pauses.is_empty());
        let other = stats.total_time.lock().unwrap().get_phase_values(true);
        assert_eq!(other.len(), 1);
    }

    #[test]
    fn test_per_gc_pauses_match_total_stw_time() {
        let options = Options::default();
        let stats = Stats::new(&options);
        stats.start_all();

        for _ in 0..3 {
            stats.start_gc();
            thread::sleep(Duration::from_millis(1));
            stats.end_gc();
        }
        stats.stop_all_counters();

        let timer = stats.total_time.lock().unwrap();
        let pauses = timer.get_phase_values(false);
        assert_eq!(pauses.len(), 3);
        let sum: u64 = pauses.iter().sum();
        assert_eq!(sum, timer.get_total(Some(false)));
    }

    #[test]
    fn test_percentile_calculation() {
        assert_eq!(percentile(&[], 50.0), 0.0);
        assert_eq!(percentile(&[4.2], 95.0), 4.2);

        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile(&data, 0.0) - 1.0).abs() < 1e-9);
        assert!((percentile(&data, 50.0) - 3.0).abs() < 1e-9);
        assert!((percentile(&data, 95.0) - 4.8).abs() < 1e-9);
        assert!((percentile(&data, 100.0) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_event_counter_created_during_gathering_stats() {
        let options = Options::default();
        let stats = Stats::new(&options);
        stats.start_all();

        for _ in 0..2 {
            stats.start_gc();
            stats.end_gc();
        }

        let ctr = stats.new_event_counter("size8388608", true, true);
        ctr.lock().unwrap().inc();

        stats.start_gc();
        stats.end_gc();
        ctr.lock().unwrap().inc_by(2);

        stats.stop_all_counters();
        assert_eq!(ctr.lock().unwrap().get_total(None), 3);
    }
}
