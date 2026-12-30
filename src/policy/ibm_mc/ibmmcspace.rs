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
    forward: Arc<Mutex<EventCounter>>,
    seen: Arc<Mutex<EventCounter>>,
    #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
    addr_dist: Vec<Arc<Mutex<EventCounter>>>,
    #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
    live_dist: Vec<Arc<Mutex<EventCounter>>>,
}

impl Counters {
    pub fn new(stats: &Stats) -> Self {
        Self {
            forward: stats.new_event_counter("forward", true, true),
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

/// [`IBMMCSpace`] is a stop-the-world, single-threaded implementation of the
/// IBM Mark-Compact algorithm described in Abuaiadh et al.,
/// [An Efficient Parallel Heap Compaction Algorithm](https://dl.acm.org/doi/10.1145/1028976.1028995).
pub struct IBMMCSpace<VM: VMBinding> {
    common: CommonSpace<VM>,
    pr: MonotonePageResource<VM>,
    forwarding: forwarding::ForwardingMetadata<VM>,
    scheduler: Arc<GCWorkScheduler<VM>>,
    #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
    old_addrs: Mutex<Vec<Address>>,
}

impl<VM: VMBinding> SFT for IBMMCSpace<VM> {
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
        panic!("Cannot pin/unpin objects of IBMMCSpace.")
    }

    #[cfg(feature = "object_pinning")]
    fn unpin_object(&self, _object: ObjectReference) -> bool {
        panic!("Cannot pin/unpin objects of IBMMCSpace.")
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
        panic!("sft_trace_object() cannot be used with IBMMCSpace")
    }

    fn debug_print_object_info(&self, object: ObjectReference) {
        println!("marked = {}", IBMMCSpace::<VM>::is_marked(object));
        println!("forwarding = {:?}", self.get_forwarded_object(object));
        self.common.debug_print_object_global_info(object);
    }
}

impl<VM: VMBinding> Space<VM> for IBMMCSpace<VM> {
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
        panic!("ibmmcspace only releases pages enmasse")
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

impl<VM: VMBinding> crate::policy::gc_work::PolicyTraceObject<VM> for IBMMCSpace<VM> {
    fn trace_object<Q: ObjectQueue, const KIND: crate::policy::gc_work::TraceKind>(
        &self,
        queue: &mut Q,
        object: ObjectReference,
        _copy: Option<CopySemantics>,
        _worker: &mut GCWorker<VM>,
    ) -> ObjectReference {
        debug_assert!(
            KIND != TRACE_KIND_TRANSITIVE_PIN,
            "IBMMCSpace does not support transitive pin trace."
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

impl<VM: VMBinding> IBMMCSpace<VM> {
    pub fn new(args: crate::policy::space::PlanCreateSpaceArgs<VM>) -> Self {
        let vm_map = args.vm_map;
        assert!(
            !args.vmrequest.is_discontiguous(),
            "IBMMCSpace requires a contiguous heap"
        );
        assert!(
            VM::VMObjectModel::UNIFIED_OBJECT_REFERENCE_ADDRESS,
            "IBMMCSpace requires a unified object reference address model"
        );
        let local_specs = extract_side_metadata(&[
            MetadataSpec::OnSide(forwarding::MARK_SPEC),
            MetadataSpec::OnSide(forwarding::ALLOC_SPEC),
            MetadataSpec::OnSide(forwarding::OFFSET_VECTOR_SPEC),
        ]);
        let scheduler = args.scheduler.clone();
        let common = CommonSpace::new(args.into_policy_args(true, false, local_specs));
        IBMMCSpace {
            pr: MonotonePageResource::new_contiguous(common.start, common.extent, vm_map),
            forwarding: forwarding::ForwardingMetadata::new(common.start),
            common,
            scheduler,
            #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
            old_addrs: Mutex::new(Vec::new()),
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
        if IBMMCSpace::<VM>::test_and_mark(object) {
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
            this: &'static IBMMCSpace<VM>,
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

    pub fn move_objects_task(&'static self) -> Box<dyn GCWork<VM>> {
        Box::new(MoveObjects::<VM>::new(self))
    }

    pub fn fixup_task(&'static self, counters: &'static Counters) -> Box<dyn GCWork<VM>> {
        if self.forwarding.supports_bmi2() {
            Box::new(FixUp::<VM, true>::new(self, counters))
        } else {
            Box::new(FixUp::<VM, false>::new(self, counters))
        }
    }

    /// Phase 1 (Moving Phase): slide all marked objects to lower addresses and record
    /// the offset vector + alloc bitmap.
    pub fn move_objects(&self) {
        #[cfg(feature = "compaction_phase_stats")]
        let _phase = crate::util::statistics::phase_profiler::PhaseGuard::enter("move_objects");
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

        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut old_addrs = self.old_addrs.lock().unwrap();
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        old_addrs.clear();

        let mut to = self.forwarding.first_address;
        let new_top = self
            .forwarding
            .move_objects(&self.pr, &mut |obj: ObjectReference| {
                #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
                old_addrs.push(obj.to_raw_address());
                let align = VM::VMObjectModel::get_align_when_copied(obj);
                let offset = VM::VMObjectModel::get_align_offset_when_copied(obj);
                let new_addr = align_allocation_no_fill::<VM>(to, align, offset);
                let new_obj = VM::VMObjectModel::get_reference_when_copied_to(obj, new_addr);
                debug_assert_eq!(new_obj.to_raw_address(), new_addr);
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
            });

        debug!("IBM MC move phase end: to = {}", new_top);
        self.pr.reset_cursor(new_top);
    }

    /// Phase 2 (Fixup Phase): scan all live relocated objects via `ALLOC_SPEC` and update
    /// every in-space reference using the mark bitmap, offset vector, and alloc bitmap.
    pub fn fixup<const CAN_BMI2: bool>(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
        #[cfg(target_arch = "x86_64")]
        if CAN_BMI2 {
            unsafe {
                self.fixup_bmi2(worker, counters);
            }
            return;
        }
        self.fixup_impl::<CAN_BMI2>(worker, counters);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,popcnt")]
    unsafe fn fixup_bmi2(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
        self.fixup_impl::<true>(worker, counters);
    }

    #[inline(always)]
    fn fixup_impl<const CAN_BMI2: bool>(&self, worker: &mut GCWorker<VM>, counters: &Counters) {
        #[cfg(feature = "compaction_phase_stats")]
        let _phase = crate::util::statistics::phase_profiler::PhaseGuard::enter("fixup");
        let start = self.forwarding.first_address;
        let end = self.forwarding.new_top();
        if end <= start {
            return;
        }
        let space_start = self.common.start.as_usize();
        let space_extent = self.common.extent;
        let first_moved_addr = self.forwarding.first_moved_addr();
        let mut seen: u64 = 0;
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut forward: u64 = 0;
        #[cfg(not(any(feature = "newpass_distances", feature = "oldpass_distances")))]
        let forward: u64 = 0;
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut local_addr_dist = [0u64; NUM_DIST_BUCKETS];
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut local_live_dist = [0u64; NUM_DIST_BUCKETS];
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut old_addrs = self.old_addrs.lock().unwrap();
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        let mut obj_idx: usize = 0;

        self.forwarding.scan_alloc_objects(start, end, &mut |object| {
            #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
            let old_addr = {
                let a = old_addrs[obj_idx];
                obj_idx += 1;
                a
            };
            if VM::VMScanning::support_slot_enqueuing(worker.tls, object) {
                VM::VMScanning::scan_object(worker.tls, object, &mut |s: VM::VMSlot| {
                    if let Some(o) = s.load() {
                        let o_addr = o.to_raw_address();
                        if o_addr.as_usize().wrapping_sub(space_start) < space_extent {
                            seen += 1;
                            if o_addr < first_moved_addr {
                                #[cfg(any(
                                    feature = "newpass_distances",
                                    feature = "oldpass_distances"
                                ))]
                                if o_addr > old_addr {
                                    forward += 1;
                                    let addr_d =
                                        o_addr.as_usize().saturating_sub(old_addr.as_usize());
                                    local_addr_dist[dist_bucket(addr_d)] += 1;
                                    let live_d = o_addr
                                        .as_usize()
                                        .saturating_sub(s.as_address().as_usize());
                                    local_live_dist[dist_bucket(live_d)] += 1;
                                }
                                return;
                            }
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
                            #[cfg(any(
                                feature = "newpass_distances",
                                feature = "oldpass_distances"
                            ))]
                            if o_addr > old_addr {
                                forward += 1;
                                let addr_d =
                                    o_addr.as_usize().saturating_sub(old_addr.as_usize());
                                local_addr_dist[dist_bucket(addr_d)] += 1;
                                let live_d = new_o
                                    .to_raw_address()
                                    .as_usize()
                                    .saturating_sub(s.as_address().as_usize());
                                local_live_dist[dist_bucket(live_d)] += 1;
                            }
                            trace!("fixup slot: {} -> {}", o, new_o);
                            s.store(new_o);
                        }
                    }
                });
            } else {
                VM::VMScanning::scan_object_and_trace_edges(
                    worker.tls,
                    object,
                    &mut |o: ObjectReference| {
                    let o_addr = o.to_raw_address();
                    if o_addr.as_usize().wrapping_sub(space_start) < space_extent {
                        seen += 1;
                        if o_addr < first_moved_addr {
                            #[cfg(any(
                                feature = "newpass_distances",
                                feature = "oldpass_distances"
                            ))]
                            if o_addr > old_addr {
                                forward += 1;
                                let addr_d =
                                    o_addr.as_usize().saturating_sub(old_addr.as_usize());
                                local_addr_dist[dist_bucket(addr_d)] += 1;
                                let live_d = o_addr
                                    .as_usize()
                                    .saturating_sub(object.to_raw_address().as_usize());
                                local_live_dist[dist_bucket(live_d)] += 1;
                            }
                            return o;
                        }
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
                        #[cfg(any(
                            feature = "newpass_distances",
                            feature = "oldpass_distances"
                        ))]
                        if o_addr > old_addr {
                            forward += 1;
                            let addr_d = o_addr.as_usize().saturating_sub(old_addr.as_usize());
                            local_addr_dist[dist_bucket(addr_d)] += 1;
                            let live_d = new_o
                                .to_raw_address()
                                .as_usize()
                                .saturating_sub(object.to_raw_address().as_usize());
                            local_live_dist[dist_bucket(live_d)] += 1;
                        }
                        new_o
                    } else {
                        o
                    }
                });
            }
        });
        #[cfg(any(feature = "newpass_distances", feature = "oldpass_distances"))]
        {
            debug_assert_eq!(
                obj_idx,
                old_addrs.len(),
                "IBMMC fixup object count mismatch with move_objects"
            );
            old_addrs.clear();
            drop(old_addrs);
        }
        counters.forward.clone().lock().unwrap().inc_by(forward);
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

/// Phase 1 work packet: compact live objects in [`IBMMCSpace`] and populate offset/alloc metadata.
pub struct MoveObjects<VM: VMBinding> {
    ibm_mc_space: &'static IBMMCSpace<VM>,
}

impl<VM: VMBinding> GCWork<VM> for MoveObjects<VM> {
    fn do_work(&mut self, _worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.ibm_mc_space.move_objects();
    }
}

impl<VM: VMBinding> MoveObjects<VM> {
    pub fn new(ibm_mc_space: &'static IBMMCSpace<VM>) -> Self {
        Self { ibm_mc_space }
    }
}

/// Phase 2 work packet: fix up all references inside compacted live objects.
pub struct FixUp<VM: VMBinding, const CAN_BMI2: bool> {
    ibm_mc_space: &'static IBMMCSpace<VM>,
    counters: &'static Counters,
}

impl<VM: VMBinding, const CAN_BMI2: bool> GCWork<VM> for FixUp<VM, CAN_BMI2> {
    fn do_work(&mut self, worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.ibm_mc_space.fixup::<CAN_BMI2>(worker, self.counters);
    }
}

impl<VM: VMBinding, const CAN_BMI2: bool> FixUp<VM, CAN_BMI2> {
    pub fn new(ibm_mc_space: &'static IBMMCSpace<VM>, counters: &'static Counters) -> Self {
        Self {
            ibm_mc_space,
            counters,
        }
    }
}

/// Update references in a vector of remembered external/root slots.
pub struct UpdateSlots<VM: VMBinding, const CAN_BMI2: bool> {
    ibm_mc_space: &'static IBMMCSpace<VM>,
    slots: Vec<VM::VMSlot>,
}

impl<VM: VMBinding, const CAN_BMI2: bool> GCWork<VM> for UpdateSlots<VM, CAN_BMI2> {
    fn do_work(&mut self, _worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.ibm_mc_space.update_slots::<CAN_BMI2>(&self.slots);
    }
}

impl<VM: VMBinding, const CAN_BMI2: bool> UpdateSlots<VM, CAN_BMI2> {
    pub fn new(ibm_mc_space: &'static IBMMCSpace<VM>, slots: Vec<VM::VMSlot>) -> Self {
        Self {
            ibm_mc_space,
            slots,
        }
    }
}
