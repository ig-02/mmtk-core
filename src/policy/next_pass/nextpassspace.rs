use super::forwarding;
use crate::plan::VectorObjectQueue;
use crate::policy::gc_work::{TraceKind, TRACE_KIND_TRANSITIVE_PIN};
use crate::policy::sft::{GCWorkerMutRef, SFT};
use crate::policy::space::{CommonSpace, Space};
use crate::scheduler::{GCWork, GCWorkScheduler, GCWorker, WorkBucketStage};
use crate::util::alloc::allocator::align_allocation_no_fill;
use crate::util::constants::{BYTES_IN_WORD, LOG_BYTES_IN_WORD};
use crate::util::copy::CopySemantics;
use crate::util::heap::{MonotonePageResource, PageResource};
use crate::util::linear_scan::Region;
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
use atomic::Ordering;
use std::sync::{Arc, Mutex};

pub(crate) const TRACE_KIND_MARK: TraceKind = 0;
pub(crate) const TRACE_KIND_FORWARD: TraceKind = 1;

/// Default number of 256B blocks per window `W` (`16` blocks = 4 KiB window / 64 B slot bitvector).
pub const DEFAULT_WINDOW_BLOCKS: usize = 16;

/// Environment variable to override the window size `B` (in 256B blocks) at runtime.
pub const WINDOW_BLOCKS_ENV: &str = "MMTK_NEXTPASS_WINDOW_BLOCKS";

/// Per-window slot bitvector recording word-aligned slot addresses inside `W` that hold
/// intra-window forward references, deferring their update until `W` finishes compaction.
struct WindowSlotBitvec {
    words: Vec<u64>,
    has_entries: bool,
    max_dirty_word: usize,
}

impl WindowSlotBitvec {
    fn new(window_blocks: usize) -> Self {
        let window_bytes = window_blocks.saturating_mul(forwarding::Block::BYTES);
        let num_slots = window_bytes >> (LOG_BYTES_IN_WORD as usize);
        let num_words = num_slots.div_ceil(64);
        Self {
            words: vec![0u64; num_words],
            has_entries: false,
            max_dirty_word: 0,
        }
    }

    #[inline(always)]
    fn try_record(&mut self, w_new_start: Address, slot_addr: Address) -> bool {
        if slot_addr < w_new_start {
            return false;
        }
        let byte_off = slot_addr - w_new_start;
        if (byte_off & (BYTES_IN_WORD - 1)) != 0 {
            return false;
        }
        let bit_idx = byte_off >> (LOG_BYTES_IN_WORD as usize);
        let word_idx = bit_idx >> 6;
        if word_idx >= self.words.len() {
            return false;
        }
        self.words[word_idx] |= 1u64 << (bit_idx & 63);
        if word_idx > self.max_dirty_word {
            self.max_dirty_word = word_idx;
        }
        self.has_entries = true;
        true
    }

    #[inline]
    fn flush(&mut self, w_new_start: Address, mut f: impl FnMut(Address)) {
        if !self.has_entries {
            return;
        }
        for word_idx in 0..=self.max_dirty_word {
            let mut word = self.words[word_idx];
            if word != 0 {
                self.words[word_idx] = 0;
                let base_bit = word_idx << 6;
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let slot_addr =
                        w_new_start + ((base_bit + bit) << (LOG_BYTES_IN_WORD as usize));
                    f(slot_addr);
                    word &= word - 1;
                }
            }
        }
        self.has_entries = false;
        self.max_dirty_word = 0;
    }
}

/// [`NextPassSpace`] is a stop-the-world, single-threaded one-pass compactor
/// extending [`NewPassSpace`](crate::policy::new_pass::NewPassSpace) by partitioning
/// the heap into `B`-block windows `W` and deferring intra-window forward references
/// in a `W`-dedicated slot bitvector (pseudo 2-pass per window) to avoid pointer threading.
pub struct NextPassSpace<VM: VMBinding> {
    common: CommonSpace<VM>,
    pr: MonotonePageResource<VM>,
    forwarding: forwarding::ForwardingMetadata<VM>,
    scheduler: Arc<GCWorkScheduler<VM>>,
    window_blocks: usize,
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
        let window_blocks = match std::env::var(WINDOW_BLOCKS_ENV) {
            Ok(val) => match val.trim().parse::<usize>() {
                Ok(v) => v,
                Err(_) => {
                    warn!(
                        "Invalid {}='{}', falling back to {}",
                        WINDOW_BLOCKS_ENV, val, DEFAULT_WINDOW_BLOCKS
                    );
                    DEFAULT_WINDOW_BLOCKS
                }
            },
            Err(_) => DEFAULT_WINDOW_BLOCKS,
        };
        let local_specs = extract_side_metadata(&[
            MetadataSpec::OnSide(forwarding::MARK_SPEC),
            MetadataSpec::OnSide(forwarding::ALLOC_SPEC),
            MetadataSpec::OnSide(forwarding::OFFSET_VECTOR_SPEC),
        ]);
        let scheduler = args.scheduler.clone();
        let common = CommonSpace::new(args.into_policy_args(true, false, local_specs));
        NextPassSpace {
            pr: MonotonePageResource::new_contiguous(common.start, common.extent, vm_map),
            forwarding: forwarding::ForwardingMetadata::new(common.start),
            common,
            scheduler,
            window_blocks,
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
    pub fn test_and_mark(object: ObjectReference) -> bool {
        let addr = object.to_raw_address();
        // Fast TTAS check avoids write invalidation on already-marked objects.
        if forwarding::MARK_SPEC.load_atomic::<u8>(addr, Ordering::Relaxed) != 0 {
            return false;
        }
        forwarding::MARK_SPEC.fetch_or_atomic::<u8>(addr, 1, Ordering::Relaxed) == 0
    }

    pub fn is_marked(object: ObjectReference) -> bool {
        forwarding::MARK_SPEC.load_atomic::<u8>(object.to_raw_address(), Ordering::SeqCst) == 1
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

    /// Single-pass compaction with `B`-block window deferral:
    /// 1. Compute destination `new_obj` from the bump cursor `to`.
    /// 2. Walk and reset the threading list on `obj` (updating cross-window forward references
    ///    to `new_obj` and restoring `obj`'s original header/Klass* before reading its size).
    /// 3. Copy `obj` to `new_obj` if `new_obj != obj`, and record `OFFSET_VECTOR` + `ALLOC_SPEC`.
    /// 4. Scan `new_obj`'s slots:
    ///    - Forward references inside the current window `W` (`o_addr < w_old_end`) are recorded
    ///      in `window_bitvec` without threading.
    ///    - Cross-window forward references are threaded via `push_threading_list`.
    ///    - Self-references (`o == old`) are updated directly to `new_obj`.
    ///    - Backward references (`o < old`) are resolved via `forward()`.
    /// 5. When `W` finishes, `window_bitvec` is flushed and every deferred slot is updated via `forward()`.
    pub fn compact<const CAN_BMI2: bool>(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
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
        let window_bitvec = std::cell::RefCell::new(WindowSlotBitvec::new(self.window_blocks));
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut local_addr_dist = [0u64; NUM_DIST_BUCKETS];
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut local_live_dist = [0u64; NUM_DIST_BUCKETS];

        let mut to = self.forwarding.first_address;
        let new_top = self.forwarding.compact(
            &self.pr,
            self.window_blocks,
            &mut |obj: ObjectReference| {
                let align = VM::VMObjectModel::get_align_when_copied(obj);
                let offset = VM::VMObjectModel::get_align_offset_when_copied(obj);
                let new_addr = align_allocation_no_fill::<VM>(to, align, offset);
                let new_obj = VM::VMObjectModel::get_reference_when_copied_to(obj, new_addr);
                debug_assert_eq!(new_obj.to_raw_address(), new_addr);

                // Resolve any forward references pointing to `obj` and restore `obj`'s header
                // before reading its size or copying it.
                VM::VMObjectModel::walk_threading_list(obj, &mut |slot| {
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
                VM::VMObjectModel::reset_threading_list(obj);

                let copied_size = VM::VMObjectModel::get_size_when_copied(obj);
                debug_assert_eq!(copied_size, VM::VMObjectModel::get_current_size(obj));

                if new_obj != obj {
                    trace!("copy from {} to {}", obj, new_obj);
                    let end_of_new_object =
                        VM::VMObjectModel::copy_to(obj, new_obj, Address::ZERO);
                    debug_assert_eq!(end_of_new_object, new_addr + copied_size);
                }

                #[cfg(feature = "vo_bit")]
                vo_bit::set_vo_bit(new_obj);

                to = new_addr + copied_size;
                (new_obj, to)
            },
            &mut |new_obj: ObjectReference,
                  old: ObjectReference,
                  w_old_end: Address,
                  w_new_start: Address| {
                assert!(
                    VM::VMScanning::support_slot_enqueuing(worker.tls, new_obj),
                    "NextPassSpace requires slot enqueuing support for pointer threading"
                );
                VM::VMScanning::scan_object(worker.tls, new_obj, &mut |s: VM::VMSlot| {
                    if let Some(o) = s.load() {
                        if self.in_space(o) {
                            seen += 1;
                            let o_addr = o.to_raw_address();
                            let old_addr = old.to_raw_address();
                            if o_addr > old_addr {
                                if o_addr < w_old_end
                                    && window_bitvec
                                        .borrow_mut()
                                        .try_record(w_new_start, s.as_address())
                                {
                                    deferred += 1;
                                    trace!(
                                        "window-deferred {} -> {} (w_old_end={})",
                                        s.as_address(),
                                        o,
                                        w_old_end
                                    );
                                } else {
                                    threaded += 1;
                                    #[cfg(any(
                                        feature = "newpass_distances",
                                        feature = "oldpass_distances"
                                    ))]
                                    {
                                        let dist = o_addr
                                            .as_usize()
                                            .saturating_sub(old_addr.as_usize());
                                        local_addr_dist[dist_bucket(dist)] += 1;
                                    }
                                    trace!("threading {} -> {}", s.as_address(), o);
                                    let ok = VM::VMObjectModel::push_threading_list(o, s);
                                    debug_assert!(
                                        ok,
                                        "push_threading_list failed for forward ref {} -> {}",
                                        old,
                                        o
                                    );
                                }
                            } else if o_addr == old_addr {
                                trace!("self-ref fixup {} -> {}", o, new_obj);
                                s.store(new_obj);
                            } else {
                                let new_o = self.forward::<CAN_BMI2>(o, true);
                                trace!("backward fixup {} -> {}", o, new_o);
                                s.store(new_o);
                            }
                        }
                    }
                });
            },
            &mut |w_new_start: Address| {
                window_bitvec.borrow_mut().flush(w_new_start, |slot_addr| {
                    let raw = unsafe { slot_addr.load::<Address>() };
                    let o = unsafe { ObjectReference::from_raw_address_unchecked(raw) };
                    let new_o = self.forward::<CAN_BMI2>(o, true);
                    trace!("window-deferred fixup {} : {} -> {}", slot_addr, o, new_o);
                    unsafe { slot_addr.store(new_o) };
                });
            },
        );

        debug!(
            "NextPass compact end: to = {}, deferred = {}, threaded = {}",
            new_top, deferred, threaded
        );
        counters.threaded.clone().lock().unwrap().inc_by(threaded);
        counters.deferred.clone().lock().unwrap().inc_by(deferred);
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

    fn update_slots<const CAN_BMI2: bool>(&self, slots: &[VM::VMSlot]) {
        for s in slots {
            if let Some(o) = s.load() {
                if self.in_space(o) {
                    let new_o = self.forward::<CAN_BMI2>(o, true);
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
    fn test_window_slot_bitvec_record_flush_and_reset() {
        let mut bv = WindowSlotBitvec::new(16); // 4 KiB -> 512 slots -> 8 u64 words
        assert_eq!(bv.words.len(), 8);

        let w_new_start = unsafe { Address::from_usize(0x10_0000) };

        // Out-of-range and unaligned slots should be rejected cleanly.
        assert!(!bv.try_record(w_new_start, w_new_start - BYTES_IN_WORD));
        assert!(!bv.try_record(w_new_start, w_new_start + 4usize));
        assert!(!bv.try_record(w_new_start, w_new_start + (16usize * 256)));

        // Record slots spanning multiple u64 words (word 0, word 2, word 7).
        let expected = vec![
            w_new_start + 0usize,
            w_new_start + BYTES_IN_WORD * 3,
            w_new_start + BYTES_IN_WORD * 130,
            w_new_start + BYTES_IN_WORD * 511,
        ];
        for &addr in &expected {
            assert!(bv.try_record(w_new_start, addr));
        }

        let mut flushed = Vec::new();
        bv.flush(w_new_start, |addr| flushed.push(addr));
        assert_eq!(flushed, expected);

        // Second flush after auto-reset should yield nothing.
        let mut flushed_again = Vec::new();
        bv.flush(w_new_start, |addr| flushed_again.push(addr));
        assert!(flushed_again.is_empty());

        // Zero-sized window bitvec rejects everything and flushes nothing.
        let mut zero_bv = WindowSlotBitvec::new(0);
        assert!(!zero_bv.try_record(w_new_start, w_new_start));
        zero_bv.flush(w_new_start, |_| unreachable!("no entries"));
    }
}
