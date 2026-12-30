use super::forwarding;
use crate::plan::VectorObjectQueue;
use crate::policy::gc_work::{TraceKind, TRACE_KIND_TRANSITIVE_PIN};
use crate::policy::sft::{GCWorkerMutRef, SFT};
use crate::policy::space::{CommonSpace, Space};
use crate::scheduler::{GCWork, GCWorkScheduler, GCWorker, WorkBucketStage};
use crate::util::alloc::allocator::align_allocation_no_fill;
use crate::util::copy::CopySemantics;
use crate::util::heap::{MonotonePageResource, PageResource};
use crate::util::metadata::extract_side_metadata;
#[cfg(feature = "vo_bit")]
use crate::util::metadata::vo_bit;
use crate::util::metadata::MetadataSpec;
use crate::util::object_enum::{self, ObjectEnumerator};
use crate::util::statistics::counter::EventCounter;
use crate::util::statistics::stats::Stats;
use crate::util::{Address, ObjectReference};
use crate::vm::slot::Slot;
use crate::MMTK;
use crate::{vm::*, ObjectQueue};
use std::sync::{Arc, Mutex};

pub(crate) const TRACE_KIND_MARK: TraceKind = 0;
pub(crate) const TRACE_KIND_FORWARD: TraceKind = 1;

/// Default forward-reference distance threshold (`8 MiB`) beyond which references are
/// deferred into the side buffer instead of being pointer-threaded.
pub const DEFAULT_FAR_DIST_BYTES: usize = 8 * 1024 * 1024;

/// Environment variable to override the far-reference distance threshold (supports `K`/`M`/`G` suffixes).
pub const FAR_DIST_BYTES_ENV: &str = "MMTK_NEXTPASS_FAR_DIST_BYTES";

/// Default side-buffer capacity as a percentage of the maximum heap size (`1%`).
pub const DEFAULT_BUFFER_PERCENT: f64 = 1.0;

/// Environment variable to override the side-buffer capacity percentage of max heap size.
pub const BUFFER_PERCENT_ENV: &str = "MMTK_NEXTPASS_BUFFER_PERCENT";

/// Parse a byte size string with optional case-insensitive `K`/`KiB`, `M`/`MiB`, or `G`/`GiB` suffix.
fn parse_size_bytes(val: &str) -> Option<usize> {
    let s = val.trim();
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    let (num_str, mult): (&str, usize) = if let Some(n) = lower.strip_suffix("kib") {
        (n, 1024)
    } else if let Some(n) = lower.strip_suffix("mib") {
        (n, 1024 * 1024)
    } else if let Some(n) = lower.strip_suffix("gib") {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = lower.strip_suffix('k') {
        (n, 1024)
    } else if let Some(n) = lower.strip_suffix('m') {
        (n, 1024 * 1024)
    } else if let Some(n) = lower.strip_suffix('g') {
        (n, 1024 * 1024 * 1024)
    } else {
        (lower.as_str(), 1)
    };
    let num = num_str.trim().parse::<usize>().ok()?;
    num.checked_mul(mult)
}

/// Compute the maximum number of entries in the side buffer from `max_heap_bytes * (buffer_percent / 100)`.
fn compute_buffer_capacity(
    max_heap_bytes: usize,
    buffer_percent: f64,
    entry_size: usize,
) -> usize {
    if !buffer_percent.is_finite() || buffer_percent <= 0.0 || entry_size == 0 {
        return 0;
    }
    let budget_bytes = ((max_heap_bytes as f64) * (buffer_percent / 100.0)).floor() as usize;
    budget_bytes / entry_size
}

/// Bounded flat side buffer storing post-copy slot addresses of far forward references
/// for batch resolution at the end of the compaction pass.
struct FarRefSideBuffer<S> {
    slots: Vec<S>,
    capacity: usize,
}

impl<S> FarRefSideBuffer<S> {
    fn new(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            capacity,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.slots.clear();
    }

    #[inline(always)]
    fn try_push(&mut self, slot: S) -> bool {
        let len = self.slots.len();
        if len < self.capacity {
            debug_assert!(len < self.slots.capacity());
            // SAFETY: `new()` allocates at least `capacity` elements and nothing shrinks `slots`,
            // so `len < self.capacity <= self.slots.capacity()`.
            unsafe {
                self.slots.as_mut_ptr().add(len).write(slot);
                self.slots.set_len(len + 1);
            }
            true
        } else {
            false
        }
    }

    #[inline]
    fn as_slice(&self) -> &[S] {
        &self.slots
    }
}

/// [`NextPassSpace`] is a stop-the-world, single-threaded one-pass compactor
/// extending [`NewPassSpace`](crate::policy::new_pass::NewPassSpace) by deferring far
/// forward references (`addr_dist >= far_dist_bytes`) into a bounded flat side buffer
/// (reused across GCs) and batch-resolving them at the end of the compaction pass.
/// When the side buffer reaches capacity, subsequent far forward references fall back to
/// pointer threading.
pub struct NextPassSpace<VM: VMBinding> {
    common: CommonSpace<VM>,
    pr: MonotonePageResource<VM>,
    forwarding: forwarding::ForwardingMetadata<VM>,
    scheduler: Arc<GCWorkScheduler<VM>>,
    far_dist_bytes: usize,
    side_buffer: Mutex<FarRefSideBuffer<VM::VMSlot>>,
}

#[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
const NUM_DIST_BUCKETS: usize = 33;

#[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
#[inline]
fn dist_bucket(dist_bytes: usize) -> usize {
    let b = if dist_bytes == 0 {
        0
    } else {
        dist_bytes.ilog2() as usize
    };
    b.min(NUM_DIST_BUCKETS - 1)
}

pub struct Counters {
    threaded: Arc<Mutex<EventCounter>>,
    deferred: Arc<Mutex<EventCounter>>,
    deferred_overflow: Arc<Mutex<EventCounter>>,
    seen: Arc<Mutex<EventCounter>>,
    #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
    addr_dist: Vec<Arc<Mutex<EventCounter>>>,
    #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
    live_dist: Vec<Arc<Mutex<EventCounter>>>,
}

impl Counters {
    pub fn new(stats: &Stats) -> Self {
        Self {
            threaded: stats.new_event_counter("threaded", true, true),
            deferred: stats.new_event_counter("deferred", true, true),
            deferred_overflow: stats.new_event_counter("deferred_overflow", true, true),
            seen: stats.new_event_counter("seen", true, true),
            #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
            addr_dist: (0..NUM_DIST_BUCKETS)
                .map(|v| stats.new_event_counter(&format!("addr_dist.{v}"), true, true))
                .collect(),
            #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
            live_dist: (0..NUM_DIST_BUCKETS)
                .map(|v| stats.new_event_counter(&format!("live_dist.{v}"), true, true))
                .collect(),
        }
    }
}

impl<VM: VMBinding> SFT for NextPassSpace<VM> {
    fn name(&self) -> &'static str {
        self.get_name()
    }

    fn get_forwarded_object(&self, object: ObjectReference) -> Option<ObjectReference> {
        if self.forwarding.has_calculated_forwarding_addresses() {
            Some(self.forward::<false>(object, false))
        } else {
            None
        }
    }

    fn is_live(&self, object: ObjectReference) -> bool {
        Self::is_marked(object)
    }

    #[cfg(feature = "object_pinning")]
    fn pin_object(&self, _object: ObjectReference) -> bool {
        panic!("Cannot pin/unpin objects of NextPassSpace.")
    }

    #[cfg(feature = "object_pinning")]
    fn unpin_object(&self, _object: ObjectReference) -> bool {
        panic!("Cannot pin/unpin objects of NextPassSpace.")
    }

    #[cfg(feature = "object_pinning")]
    fn is_object_pinned(&self, _object: ObjectReference) -> bool {
        false
    }

    fn is_movable(&self) -> bool {
        true
    }

    fn initialize_object_metadata(&self, _object: ObjectReference) {
        #[cfg(feature = "vo_bit")]
        crate::util::metadata::vo_bit::set_vo_bit(_object);
    }

    #[cfg(feature = "sanity")]
    fn is_sane(&self) -> bool {
        true
    }

    #[cfg(feature = "is_mmtk_object")]
    fn is_mmtk_object(&self, addr: Address) -> Option<ObjectReference> {
        crate::util::metadata::vo_bit::is_vo_bit_set_for_addr(addr)
    }

    #[cfg(feature = "is_mmtk_object")]
    fn find_object_from_internal_pointer(
        &self,
        ptr: Address,
        max_search_bytes: usize,
    ) -> Option<ObjectReference> {
        crate::util::metadata::vo_bit::find_object_from_internal_pointer::<VM>(
            ptr,
            max_search_bytes,
        )
    }

    fn sft_trace_object(
        &self,
        _queue: &mut VectorObjectQueue,
        _object: ObjectReference,
        _worker: GCWorkerMutRef,
    ) -> ObjectReference {
        panic!("sft_trace_object() cannot be used with NextPassSpace")
    }

    fn debug_print_object_info(&self, object: ObjectReference) {
        println!("marked = {}", NextPassSpace::<VM>::is_marked(object));
        println!("forwarding = {:?}", self.get_forwarded_object(object));
        self.common.debug_print_object_global_info(object);
    }
}

impl<VM: VMBinding> Space<VM> for NextPassSpace<VM> {
    fn as_space(&self) -> &dyn Space<VM> {
        self
    }

    fn as_sft(&self) -> &(dyn SFT + Sync + 'static) {
        self
    }

    fn get_page_resource(&self) -> &dyn PageResource<VM> {
        &self.pr
    }

    fn maybe_get_page_resource_mut(&mut self) -> Option<&mut dyn PageResource<VM>> {
        Some(&mut self.pr)
    }

    fn common(&self) -> &CommonSpace<VM> {
        &self.common
    }

    fn initialize_sft(&self, sft_map: &mut dyn crate::policy::sft_map::SFTMap) {
        self.common().initialize_sft(self.as_sft(), sft_map)
    }

    fn release_multiple_pages(&mut self, _start: Address) {
        panic!("nextpassspace only releases pages enmasse")
    }

    fn enumerate_objects(&self, enumerator: &mut dyn ObjectEnumerator) {
        object_enum::enumerate_blocks_from_monotonic_page_resource(enumerator, &self.pr);
    }

    fn clear_side_log_bits(&self) {
        unimplemented!()
    }

    fn set_side_log_bits(&self) {
        unimplemented!()
    }
}

impl<VM: VMBinding> crate::policy::gc_work::PolicyTraceObject<VM> for NextPassSpace<VM> {
    fn trace_object<Q: ObjectQueue, const KIND: crate::policy::gc_work::TraceKind>(
        &self,
        queue: &mut Q,
        object: ObjectReference,
        _copy: Option<CopySemantics>,
        _worker: &mut GCWorker<VM>,
    ) -> ObjectReference {
        debug_assert!(
            KIND != TRACE_KIND_TRANSITIVE_PIN,
            "NextPassSpace does not support transitive pin trace."
        );
        if KIND == TRACE_KIND_MARK {
            self.trace_mark_object(queue, object)
        } else if KIND == TRACE_KIND_FORWARD {
            self.forward::<false>(object, true)
        } else {
            unreachable!()
        }
    }

    fn may_move_objects<const KIND: crate::policy::gc_work::TraceKind>() -> bool {
        if KIND == TRACE_KIND_MARK {
            false
        } else if KIND == TRACE_KIND_FORWARD {
            true
        } else {
            unreachable!()
        }
    }
}

impl<VM: VMBinding> NextPassSpace<VM> {
    pub fn new(args: crate::policy::space::PlanCreateSpaceArgs<VM>) -> Self {
        let vm_map = args.vm_map;
        assert!(
            !args.vmrequest.is_discontiguous(),
            "NextPassSpace requires a contiguous heap"
        );
        assert!(
            VM::VMObjectModel::UNIFIED_OBJECT_REFERENCE_ADDRESS,
            "NextPassSpace requires a unified object reference address model"
        );
        let gc_trigger = *args.options.gc_trigger;
        let far_dist_bytes = match std::env::var(FAR_DIST_BYTES_ENV) {
            Ok(val) => match parse_size_bytes(&val) {
                Some(v) => v,
                None => {
                    warn!(
                        "Invalid {}='{}', falling back to {}",
                        FAR_DIST_BYTES_ENV, val, DEFAULT_FAR_DIST_BYTES
                    );
                    DEFAULT_FAR_DIST_BYTES
                }
            },
            Err(_) => DEFAULT_FAR_DIST_BYTES,
        };
        let buffer_percent = match std::env::var(BUFFER_PERCENT_ENV) {
            Ok(val) => match val.trim().parse::<f64>() {
                Ok(v) if v.is_finite() && v >= 0.0 => v,
                _ => {
                    warn!(
                        "Invalid {}='{}', falling back to {}",
                        BUFFER_PERCENT_ENV, val, DEFAULT_BUFFER_PERCENT
                    );
                    DEFAULT_BUFFER_PERCENT
                }
            },
            Err(_) => DEFAULT_BUFFER_PERCENT,
        };
        let local_specs = extract_side_metadata(&[
            MetadataSpec::OnSide(forwarding::MARK_SPEC),
            MetadataSpec::OnSide(forwarding::ALLOC_SPEC),
            MetadataSpec::OnSide(forwarding::OFFSET_VECTOR_SPEC),
        ]);
        let scheduler = args.scheduler.clone();
        let common = CommonSpace::new(args.into_policy_args(true, false, local_specs));
        let max_heap_bytes = match gc_trigger {
            crate::util::options::GCTriggerSelector::FixedHeapSize(s) => s,
            crate::util::options::GCTriggerSelector::DynamicHeapSize(_, s) => s,
            crate::util::options::GCTriggerSelector::Delegated => common.extent,
        };
        let capacity = compute_buffer_capacity(
            max_heap_bytes,
            buffer_percent,
            std::mem::size_of::<VM::VMSlot>(),
        );
        NextPassSpace {
            pr: MonotonePageResource::new_contiguous(common.start, common.extent, vm_map),
            forwarding: forwarding::ForwardingMetadata::new(common.start),
            common,
            scheduler,
            far_dist_bytes,
            side_buffer: Mutex::new(FarRefSideBuffer::new(capacity)),
        }
    }

    pub fn prepare(&self) {
        let start = self.forwarding.first_address;
        let end = self.pr.cursor();
        if end > start {
            forwarding::MARK_SPEC.bzero_metadata(start, end - start);
            #[cfg(any(not(target_pointer_width = "64"), feature = "extreme_assertions"))]
            forwarding::ALLOC_SPEC.bzero_metadata(start, end - start);
        }
    }

    pub fn release(&self) {
        self.forwarding.release();
    }

    pub fn trace_mark_object<Q: ObjectQueue>(
        &self,
        queue: &mut Q,
        object: ObjectReference,
    ) -> ObjectReference {
        #[cfg(feature = "vo_bit")]
        debug_assert!(
            crate::util::metadata::vo_bit::is_vo_bit_set(object),
            "{:x}: VO bit not set",
            object
        );
        if NextPassSpace::<VM>::test_and_mark(object) {
            queue.enqueue(object);
        }
        object
    }

    #[inline(always)]
    pub(crate) fn fast_address_in_space(&self, addr: Address) -> bool {
        addr.as_usize().wrapping_sub(self.common.start.as_usize()) < self.common.extent
    }

    #[inline(always)]
    pub(crate) fn fast_in_space(&self, object: ObjectReference) -> bool {
        self.fast_address_in_space(object.to_raw_address())
    }

    #[inline(always)]
    pub fn test_and_mark(object: ObjectReference) -> bool {
        let addr = object.to_raw_address();
        // Single-threaded STW GC: non-atomic mark check and set avoid lock-prefixed RMW.
        #[cfg(all(target_pointer_width = "64", not(feature = "extreme_assertions")))]
        unsafe {
            let meta_addr =
                forwarding::MARK_SPEC.get_absolute_offset() + (addr.as_usize() >> 6);
            let mask = 1u8 << ((addr.as_usize() >> 3) & 7);
            let byte = meta_addr.load::<u8>();
            if (byte & mask) != 0 {
                return false;
            }
            meta_addr.store::<u8>(byte | mask);
            true
        }
        #[cfg(any(not(target_pointer_width = "64"), feature = "extreme_assertions"))]
        unsafe {
            if forwarding::MARK_SPEC.load::<u8>(addr) != 0 {
                return false;
            }
            forwarding::MARK_SPEC.store::<u8>(addr, 1);
            true
        }
    }

    #[inline(always)]
    pub fn is_marked(object: ObjectReference) -> bool {
        let addr = object.to_raw_address();
        #[cfg(all(target_pointer_width = "64", not(feature = "extreme_assertions")))]
        unsafe {
            let meta_addr =
                forwarding::MARK_SPEC.get_absolute_offset() + (addr.as_usize() >> 6);
            let mask = 1u8 << ((addr.as_usize() >> 3) & 7);
            (meta_addr.load::<u8>() & mask) != 0
        }
        #[cfg(any(not(target_pointer_width = "64"), feature = "extreme_assertions"))]
        unsafe {
            forwarding::MARK_SPEC.load::<u8>(addr) == 1
        }
    }

    #[inline(always)]
    pub fn forward<const CAN_BMI2: bool>(
        &self,
        object: ObjectReference,
        _vo_bit_valid: bool,
    ) -> ObjectReference {
        if !self.in_space(object) {
            return object;
        }
        let addr = self
            .forwarding
            .forward::<CAN_BMI2>(object.to_raw_address());
        let ret = ObjectReference::from_raw_address(addr).unwrap();
        #[cfg(feature = "vo_bit")]
        if _vo_bit_valid {
            debug_assert!(
                crate::util::metadata::vo_bit::is_vo_bit_set(ret),
                "{:x}: VO bit not set",
                ret
            );
        }
        ret
    }

    pub fn add_remset_tasks(
        &'static self,
        remset: &crate::util::remset::RemSet<VM>,
        stage: WorkBucketStage,
    ) {
        fn inner<VM: VMBinding, const CAN_BMI2: bool>(
            this: &'static NextPassSpace<VM>,
            remset: &crate::util::remset::RemSet<VM>,
            stage: WorkBucketStage,
        ) {
            let mut packets = vec![];
            remset.flush_all(&mut |entries| {
                let slots = entries.iter().map(|e| e.decode().0).collect();
                packets.push(Box::new(UpdateSlots::<VM, CAN_BMI2>::new(this, slots))
                    as Box<dyn GCWork<VM>>);
            });
            this.scheduler.work_buckets[stage].bulk_add(packets);
        }
        if self.forwarding.supports_bmi2() {
            inner::<VM, true>(self, remset, stage);
        } else {
            inner::<VM, false>(self, remset, stage);
        }
    }

    pub fn compact_task(
        &'static self,
        counters: &'static Counters,
    ) -> Box<dyn GCWork<VM>> {
        if self.forwarding.supports_bmi2() {
            Box::new(Compact::<VM, true>::new(self, counters))
        } else {
            Box::new(Compact::<VM, false>::new(self, counters))
        }
    }

    /// Single-pass compaction with far-reference side-buffer deferral:
    /// 1. Compute destination `new_obj` from the bump cursor `to`.
    /// 2. Walk and reset the threading list on `obj` (updating threaded forward references
    ///    to `new_obj` and restoring `obj`'s original header/Klass* before reading its size).
    /// 3. Copy `obj` to `new_obj` if `new_obj != obj`, and record `OFFSET_VECTOR` + `ALLOC_SPEC`.
    /// 4. Scan `new_obj`'s slots:
    ///    - Far forward references (`o_addr - old_addr >= far_dist_bytes`) are pushed into
    ///      `side_buffer` without threading if capacity remains; on overflow, they fall back
    ///      to `push_threading_list`.
    ///    - Short forward references (`o_addr - old_addr < far_dist_bytes`) are threaded via
    ///      `push_threading_list` (same as `NewPass`).
    ///    - Self-references (`o == old`) are updated directly to `new_obj`.
    ///    - Backward references (`o < old`) are resolved via `forward()`.
    /// 5. At the end of the compaction pass, all slots in `side_buffer` are batch-resolved via `forward()`.
    pub fn compact<const CAN_BMI2: bool>(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
        #[cfg(target_arch = "x86_64")]
        if CAN_BMI2 {
            unsafe {
                self.compact_bmi2(worker, counters);
            }
            return;
        }
        self.compact_impl::<CAN_BMI2>(worker, counters);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,popcnt")]
    unsafe fn compact_bmi2(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
        self.compact_impl::<true>(worker, counters);
    }

    #[inline(always)]
    fn compact_impl<const CAN_BMI2: bool>(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
        #[cfg(feature = "vo_bit")]
        {
            let start = self.forwarding.first_address;
            let end = self.pr.cursor();
            if end > start {
                #[cfg(debug_assertions)]
                self.forwarding
                    .scan_marked_objects(start, end, &mut |object: ObjectReference| {
                        debug_assert!(
                            crate::util::metadata::vo_bit::is_vo_bit_set(object),
                            "{:x}: VO bit not set",
                            object
                        );
                    });
                for (region_start, size) in self.pr.iterate_allocated_regions() {
                    crate::util::metadata::vo_bit::bzero_vo_bit(region_start, size);
                }
            }
        }

        let mut seen: u64 = 0;
        let mut threaded: u64 = 0;
        let mut deferred: u64 = 0;
        let mut deferred_overflow: u64 = 0;
        let mut side_buf = self.side_buffer.lock().unwrap();
        side_buf.clear();
        #[cfg(feature = "gc_cache_snapshot")]
        {
            let start = self.forwarding.first_address;
            let end = self.pr.cursor();
            let side_buf_base = side_buf.slots.as_ptr() as usize;
            let side_buf_cap = side_buf.capacity;
            let far_dist_bytes = self.far_dist_bytes;
            crate::util::statistics::cache_snapshot::maybe_capture_snapshot(
                crate::util::statistics::cache_snapshot::SnapshotMeta {
                    plan_id: crate::util::statistics::cache_snapshot::PLAN_NEXT_PASS,
                    space_start: start,
                    space_end: end,
                    side_buf_base,
                    far_dist_bytes,
                    side_buf_cap,
                },
                || {
                    let mut objs = Vec::new();
                    if end > start {
                        crate::util::statistics::cache_snapshot::scan_marked_addrs(
                            start,
                            end,
                            |addr| {
                                let obj = ObjectReference::from_raw_address(addr).unwrap();
                                let size = VM::VMObjectModel::get_size_when_copied(obj) as u32;
                                let align = VM::VMObjectModel::get_align_when_copied(obj) as u16;
                                let align_offset =
                                    VM::VMObjectModel::get_align_offset_when_copied(obj) as i16;
                                let mut edges = Vec::new();
                                VM::VMScanning::scan_object(worker.tls, obj, &mut |s: VM::VMSlot| {
                                    if let Some(o) = s.load() {
                                        if self.in_space(o) {
                                            let off = s.as_address().as_usize().wrapping_sub(addr.as_usize()) as u32;
                                            edges.push((off, o.to_raw_address().as_usize() as u64));
                                        }
                                    }
                                });
                                objs.push(crate::util::statistics::cache_snapshot::SnapshotObject {
                                    old_addr: addr.as_usize() as u64,
                                    size,
                                    align,
                                    align_offset,
                                    edges,
                                });
                            },
                        );
                    }
                    objs
                },
            );
        }
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut local_addr_dist = [0u64; NUM_DIST_BUCKETS];
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut local_live_dist = [0u64; NUM_DIST_BUCKETS];

        let space_start = self.common.start.as_usize();
        let space_extent = self.common.extent;
        let far_dist_bytes = self.far_dist_bytes;
        let mut to = self.forwarding.first_address;
        #[cfg(feature = "compaction_phase_stats")]
        let main_phase = crate::util::statistics::phase_profiler::PhaseGuard::enter("compact_main");
        let new_top = self.forwarding.compact(
            &self.pr,
            &mut |obj: ObjectReference| {
                let align = VM::VMObjectModel::get_align_when_copied(obj);
                let offset = VM::VMObjectModel::get_align_offset_when_copied(obj);
                let new_addr = align_allocation_no_fill::<VM>(to, align, offset);
                let new_obj = VM::VMObjectModel::get_reference_when_copied_to(obj, new_addr);
                debug_assert_eq!(new_obj.to_raw_address(), new_addr);

                // Resolve any forward references pointing to `obj` and restore `obj`'s header
                // before reading its size or copying it (single-threaded, no status bit needed).
                VM::VMObjectModel::walk_and_reset_threading_list_single_threaded(obj, &mut |slot| {
                    #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
                    {
                        let dist = new_obj
                            .to_raw_address()
                            .as_usize()
                            .saturating_sub(slot.as_address().as_usize());
                        local_live_dist[dist_bucket(dist)] += 1;
                    }
                    slot.store(new_obj);
                });

                let copied_size = VM::VMObjectModel::get_size_when_copied(obj);
                debug_assert_eq!(copied_size, VM::VMObjectModel::get_current_size(obj));

                if new_obj != obj {
                    trace!("copy from {} to {}", obj, new_obj);
                    let end_of_new_object =
                        VM::VMObjectModel::copy_to_known_size(obj, new_obj, copied_size, Address::ZERO);
                    debug_assert_eq!(end_of_new_object, new_addr + copied_size);
                }

                #[cfg(feature = "vo_bit")]
                vo_bit::set_vo_bit(new_obj);

                to = new_addr + copied_size;
                (new_obj, to)
            },
            &mut |new_obj: ObjectReference, old: ObjectReference| {
                debug_assert!(
                    VM::VMScanning::support_slot_enqueuing(worker.tls, new_obj),
                    "NextPassSpace requires slot enqueuing support for pointer threading"
                );
                let old_addr = old.to_raw_address();
                VM::VMScanning::scan_object(worker.tls, new_obj, &mut |s: VM::VMSlot| {
                    if let Some(o) = s.load() {
                        let o_addr = o.to_raw_address();
                        if o_addr.as_usize().wrapping_sub(space_start) < space_extent {
                            seen += 1;
                            if o_addr > old_addr {
                                let dist = o_addr.as_usize() - old_addr.as_usize();
                                if dist >= far_dist_bytes {
                                    if side_buf.try_push(s) {
                                        deferred += 1;
                                        trace!(
                                            "far-deferred {} -> {} (dist={})",
                                            s.as_address(),
                                            o,
                                            dist
                                        );
                                        return;
                                    }
                                    deferred_overflow += 1;
                                }
                                threaded += 1;
                                #[cfg(any(
                                    feature = "newpass_distances",
                                    feature = "oldpass_distances"
                                ))]
                                {
                                    local_addr_dist[dist_bucket(dist)] += 1;
                                }
                                trace!("threading {} -> {}", s.as_address(), o);
                                let ok =
                                    VM::VMObjectModel::push_threading_list_single_threaded(
                                        o, s,
                                    );
                                debug_assert!(
                                    ok,
                                    "push_threading_list_single_threaded failed for forward ref {} -> {}",
                                    old,
                                    o
                                );
                            } else if o_addr == old_addr {
                                trace!("self-ref fixup {} -> {}", o, new_obj);
                                s.store(new_obj);
                            } else if o_addr >= self.forwarding.first_moved_addr() {
                                let new_addr = unsafe {
                                    self.forwarding.forward_unchecked::<CAN_BMI2>(o_addr)
                                };
                                let new_o = unsafe {
                                    ObjectReference::from_raw_address_unchecked(new_addr)
                                };
                                #[cfg(feature = "vo_bit")]
                                debug_assert!(
                                    crate::util::metadata::vo_bit::is_vo_bit_set(new_o),
                                    "{:x}: VO bit not set",
                                    new_o
                                );
                                trace!("backward fixup {} -> {}", o, new_o);
                                s.store(new_o);
                            }
                        }
                    }
                });
            },
        );
        #[cfg(feature = "compaction_phase_stats")]
        drop(main_phase);

        #[cfg(feature = "compaction_phase_stats")]
        let side_buf_phase =
            crate::util::statistics::phase_profiler::PhaseGuard::enter("compact_side_buf");
        self.resolve_side_buffer::<CAN_BMI2>(side_buf.as_slice());
        #[cfg(feature = "compaction_phase_stats")]
        drop(side_buf_phase);
        side_buf.clear();
        drop(side_buf);

        debug!(
            "NextPass compact end: to = {}, deferred = {}, deferred_overflow = {}, threaded = {}",
            new_top, deferred, deferred_overflow, threaded
        );
        counters.threaded.clone().lock().unwrap().inc_by(threaded);
        counters.deferred.clone().lock().unwrap().inc_by(deferred);
        counters
            .deferred_overflow
            .clone()
            .lock()
            .unwrap()
            .inc_by(deferred_overflow);
        counters.seen.clone().lock().unwrap().inc_by(seen);
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        {
            for (local, global) in local_addr_dist.iter().zip(counters.addr_dist.iter()) {
                if *local > 0 {
                    global.lock().unwrap().inc_by(*local);
                }
            }
            for (local, global) in local_live_dist.iter().zip(counters.live_dist.iter()) {
                if *local > 0 {
                    global.lock().unwrap().inc_by(*local);
                }
            }
        }
        self.pr.reset_cursor(new_top);
    }

    #[cfg_attr(feature = "compaction_phase_stats", inline(never))]
    fn resolve_side_buffer<const CAN_BMI2: bool>(&self, slots: &[VM::VMSlot]) {
        #[cfg(target_arch = "x86_64")]
        if CAN_BMI2 {
            unsafe {
                self.resolve_side_buffer_bmi2(slots);
            }
            return;
        }
        self.resolve_side_buffer_impl::<CAN_BMI2>(slots);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,popcnt")]
    unsafe fn resolve_side_buffer_bmi2(&self, slots: &[VM::VMSlot]) {
        self.resolve_side_buffer_impl::<true>(slots);
    }

    #[inline(always)]
    fn resolve_side_buffer_impl<const CAN_BMI2: bool>(&self, slots: &[VM::VMSlot]) {
        let first_moved_addr = self.forwarding.first_moved_addr();
        #[cfg(all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            not(feature = "extreme_assertions")
        ))]
        {
            const PREFETCH_META_DIST: usize = 8;
            if slots.len() > PREFETCH_META_DIST {
                use core::mem::MaybeUninit;
                let mut ring: [MaybeUninit<(VM::VMSlot, ObjectReference)>; PREFETCH_META_DIST] =
                    unsafe { MaybeUninit::uninit().assume_init() };

                // Warm up the 2-stage prefetch pipeline:
                // stage 1 prefetches the slot cache line `PREFETCH_META_DIST` ahead,
                // stage 2 loads `o` and prefetches `MARK_SPEC` + `OFFSET_VECTOR_SPEC`.
                for i in 0..PREFETCH_META_DIST {
                    let s = slots[i];
                    let pf_idx = i + PREFETCH_META_DIST;
                    if pf_idx < slots.len() {
                        unsafe {
                            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                                slots[pf_idx].as_address().to_ptr::<i8>(),
                            );
                        }
                    }
                    let loaded = s.load();
                    debug_assert!(loaded.is_some(), "deferred slot {:x} is null", s.as_address());
                    let o = unsafe { loaded.unwrap_unchecked() };
                    let o_addr = o.to_raw_address();
                    debug_assert!(
                        self.fast_in_space(o),
                        "deferred slot {:x} holds out-of-space ref {:x}",
                        s.as_address(),
                        o
                    );
                    if o_addr >= first_moved_addr {
                        unsafe { forwarding::prefetch_forward_metadata(o_addr) };
                    }
                    ring[i].write((s, o));
                }

                for i in PREFETCH_META_DIST..slots.len() {
                    let pf_idx = i + PREFETCH_META_DIST;
                    if pf_idx < slots.len() {
                        unsafe {
                            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                                slots[pf_idx].as_address().to_ptr::<i8>(),
                            );
                        }
                    }
                    let slot_idx = i & (PREFETCH_META_DIST - 1);
                    let (prev_s, prev_o) = unsafe { ring[slot_idx].assume_init() };

                    let cur_s = slots[i];
                    let loaded = cur_s.load();
                    debug_assert!(
                        loaded.is_some(),
                        "deferred slot {:x} is null",
                        cur_s.as_address()
                    );
                    let cur_o = unsafe { loaded.unwrap_unchecked() };
                    let cur_addr = cur_o.to_raw_address();
                    debug_assert!(
                        self.fast_in_space(cur_o),
                        "deferred slot {:x} holds out-of-space ref {:x}",
                        cur_s.as_address(),
                        cur_o
                    );
                    if cur_addr >= first_moved_addr {
                        unsafe { forwarding::prefetch_forward_metadata(cur_addr) };
                    }
                    ring[slot_idx].write((cur_s, cur_o));

                    let prev_addr = prev_o.to_raw_address();
                    if prev_addr >= first_moved_addr {
                        let new_addr =
                            unsafe { self.forwarding.forward_unchecked::<CAN_BMI2>(prev_addr) };
                        debug_assert!(
                            !new_addr.is_zero(),
                            "forwarded address is zero for {:x}",
                            prev_o
                        );
                        let new_o =
                            unsafe { ObjectReference::from_raw_address_unchecked(new_addr) };
                        #[cfg(feature = "vo_bit")]
                        debug_assert!(
                            crate::util::metadata::vo_bit::is_vo_bit_set(new_o),
                            "{:x}: VO bit not set",
                            new_o
                        );
                        trace!("far-deferred fixup {} : {} -> {}", prev_s.as_address(), prev_o, new_o);
                        prev_s.store(new_o);
                    }
                }

                for i in (slots.len() - PREFETCH_META_DIST)..slots.len() {
                    let (prev_s, prev_o) =
                        unsafe { ring[i & (PREFETCH_META_DIST - 1)].assume_init() };
                    let prev_addr = prev_o.to_raw_address();
                    if prev_addr >= first_moved_addr {
                        let new_addr =
                            unsafe { self.forwarding.forward_unchecked::<CAN_BMI2>(prev_addr) };
                        debug_assert!(
                            !new_addr.is_zero(),
                            "forwarded address is zero for {:x}",
                            prev_o
                        );
                        let new_o =
                            unsafe { ObjectReference::from_raw_address_unchecked(new_addr) };
                        #[cfg(feature = "vo_bit")]
                        debug_assert!(
                            crate::util::metadata::vo_bit::is_vo_bit_set(new_o),
                            "{:x}: VO bit not set",
                            new_o
                        );
                        trace!("far-deferred fixup {} : {} -> {}", prev_s.as_address(), prev_o, new_o);
                        prev_s.store(new_o);
                    }
                }
                return;
            }
        }

        for &s in slots {
            // SAFETY: Only non-null in-space forward-reference slots are pushed into `side_buffer`,
            // and because deferred slots are neither threaded nor overwritten before this pass,
            // every slot still holds a valid non-null in-space object reference whose forwarded
            // address is non-null.
            let loaded = s.load();
            debug_assert!(loaded.is_some(), "deferred slot {:x} is null", s.as_address());
            let o = unsafe { loaded.unwrap_unchecked() };
            let o_addr = o.to_raw_address();
            debug_assert!(
                self.fast_in_space(o),
                "deferred slot {:x} holds out-of-space ref {:x}",
                s.as_address(),
                o
            );
            if o_addr >= first_moved_addr {
                let new_addr = unsafe { self.forwarding.forward_unchecked::<CAN_BMI2>(o_addr) };
                debug_assert!(!new_addr.is_zero(), "forwarded address is zero for {:x}", o);
                let new_o = unsafe { ObjectReference::from_raw_address_unchecked(new_addr) };
                #[cfg(feature = "vo_bit")]
                debug_assert!(
                    crate::util::metadata::vo_bit::is_vo_bit_set(new_o),
                    "{:x}: VO bit not set",
                    new_o
                );
                trace!("far-deferred fixup {} : {} -> {}", s.as_address(), o, new_o);
                s.store(new_o);
            }
        }
    }

    fn update_slots<const CAN_BMI2: bool>(&self, slots: &[VM::VMSlot]) {
        #[cfg(target_arch = "x86_64")]
        if CAN_BMI2 {
            unsafe {
                self.update_slots_bmi2(slots);
            }
            return;
        }
        self.update_slots_impl::<CAN_BMI2>(slots);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,popcnt")]
    unsafe fn update_slots_bmi2(&self, slots: &[VM::VMSlot]) {
        self.update_slots_impl::<true>(slots);
    }

    #[inline(always)]
    fn update_slots_impl<const CAN_BMI2: bool>(&self, slots: &[VM::VMSlot]) {
        #[cfg(feature = "compaction_phase_stats")]
        let _phase = crate::util::statistics::phase_profiler::PhaseGuard::enter("update_slots");
        let space_start = self.common.start.as_usize();
        let space_extent = self.common.extent;
        let first_moved_addr = self.forwarding.first_moved_addr();
        for s in slots {
            if let Some(o) = s.load() {
                let o_addr = o.to_raw_address();
                if o_addr.as_usize().wrapping_sub(space_start) < space_extent
                    && o_addr >= first_moved_addr
                {
                    let new_addr =
                        unsafe { self.forwarding.forward_unchecked::<CAN_BMI2>(o_addr) };
                    let new_o =
                        unsafe { ObjectReference::from_raw_address_unchecked(new_addr) };
                    #[cfg(feature = "vo_bit")]
                    debug_assert!(
                        crate::util::metadata::vo_bit::is_vo_bit_set(new_o),
                        "{:x}: VO bit not set",
                        new_o
                    );
                    trace!("forwarding remset {} -> {}", o, new_o);
                    s.store(new_o);
                }
            }
        }
    }
}

/// One-pass compaction work packet for [`NextPassSpace`].
pub struct Compact<VM: VMBinding, const CAN_BMI2: bool> {
    next_pass_space: &'static NextPassSpace<VM>,
    counters: &'static Counters,
}

impl<VM: VMBinding, const CAN_BMI2: bool> GCWork<VM> for Compact<VM, CAN_BMI2> {
    fn do_work(&mut self, worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.next_pass_space
            .compact::<CAN_BMI2>(worker, self.counters);
    }
}

impl<VM: VMBinding, const CAN_BMI2: bool> Compact<VM, CAN_BMI2> {
    pub fn new(next_pass_space: &'static NextPassSpace<VM>, counters: &'static Counters) -> Self {
        Self {
            next_pass_space,
            counters,
        }
    }
}

/// Update references in a vector of remembered external/root slots.
pub struct UpdateSlots<VM: VMBinding, const CAN_BMI2: bool> {
    next_pass_space: &'static NextPassSpace<VM>,
    slots: Vec<VM::VMSlot>,
}

impl<VM: VMBinding, const CAN_BMI2: bool> GCWork<VM> for UpdateSlots<VM, CAN_BMI2> {
    fn do_work(&mut self, _worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.next_pass_space.update_slots::<CAN_BMI2>(&self.slots);
    }
}

impl<VM: VMBinding, const CAN_BMI2: bool> UpdateSlots<VM, CAN_BMI2> {
    pub fn new(next_pass_space: &'static NextPassSpace<VM>, slots: Vec<VM::VMSlot>) -> Self {
        Self {
            next_pass_space,
            slots,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_size_bytes() {
        assert_eq!(parse_size_bytes("0"), Some(0));
        assert_eq!(parse_size_bytes(" 1024 "), Some(1024));
        assert_eq!(parse_size_bytes("4K"), Some(4 * 1024));
        assert_eq!(parse_size_bytes("4kib"), Some(4 * 1024));
        assert_eq!(parse_size_bytes("8M"), Some(8 * 1024 * 1024));
        assert_eq!(parse_size_bytes("8MiB"), Some(8 * 1024 * 1024));
        assert_eq!(parse_size_bytes("1G"), Some(1024 * 1024 * 1024));
        assert_eq!(parse_size_bytes("2gib"), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(parse_size_bytes(""), None);
        assert_eq!(parse_size_bytes("abc"), None);
        assert_eq!(parse_size_bytes("8T"), None);
        assert_eq!(parse_size_bytes("-1M"), None);
    }

    #[test]
    fn test_compute_buffer_capacity() {
        // 512 MiB * 1% / 8 bytes = 671,088 entries
        let cap = compute_buffer_capacity(512 * 1024 * 1024, 1.0, 8);
        assert_eq!(cap, (512 * 1024 * 1024 / 100) / 8);
        assert_eq!(compute_buffer_capacity(512 * 1024 * 1024, 0.0, 8), 0);
        assert_eq!(compute_buffer_capacity(512 * 1024 * 1024, -1.0, 8), 0);
        assert_eq!(compute_buffer_capacity(512 * 1024 * 1024, f64::NAN, 8), 0);
        assert_eq!(compute_buffer_capacity(512 * 1024 * 1024, 1.0, 0), 0);
    }

    #[test]
    fn test_far_ref_side_buffer_push_overflow_clear_and_zero_cap() {
        let mut buf = FarRefSideBuffer::new(3);
        assert!(buf.as_slice().is_empty());

        assert!(buf.try_push(10usize));
        assert!(buf.try_push(20usize));
        assert!(buf.try_push(30usize));
        assert!(!buf.try_push(40usize));
        assert_eq!(buf.as_slice(), &[10, 20, 30]);

        buf.clear();
        assert!(buf.as_slice().is_empty());
        assert!(buf.try_push(99usize));
        assert_eq!(buf.as_slice(), &[99]);

        let mut zero_buf = FarRefSideBuffer::<usize>::new(0);
        assert!(!zero_buf.try_push(1));
        assert!(zero_buf.as_slice().is_empty());
    }
}
