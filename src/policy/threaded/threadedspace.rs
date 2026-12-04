use crate::plan::VectorObjectQueue;
use crate::policy::gc_work::{TraceKind, TRACE_KIND_TRANSITIVE_PIN};
use crate::policy::sft::GCWorkerMutRef;
use crate::policy::sft::SFT;
use crate::policy::space::{CommonSpace, Space};
use crate::scheduler::{GCWork, GCWorker};
use crate::util::copy::CopySemantics;
use crate::util::heap::{MonotonePageResource, PageResource};
use crate::util::metadata::extract_side_metadata;
#[cfg(feature = "vo_bit")]
use crate::util::metadata::vo_bit;
use crate::util::metadata::side_metadata::{spec_defs::COMPRESSOR_MARK, SideMetadataSpec};
use crate::util::metadata::MetadataSpec;
use crate::util::object_enum::{self, ObjectEnumerator};
use crate::util::remset::{RemSet, RemSetEntry};
use crate::util::statistics::counter::EventCounter;
use crate::util::statistics::stats::Stats;
use crate::util::{Address, ObjectReference};
use crate::vm::slot::Slot;
use crate::vm::{ObjectModel, Scanning, VMBinding};
use crate::{ObjectQueue, MMTK};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

pub(crate) const TRACE_KIND_MARK: TraceKind = 0;
pub(crate) const TRACE_KIND_FORWARD: TraceKind = 1;

pub const MARK_SPEC: SideMetadataSpec = COMPRESSOR_MARK;

/// ThreadedSpace implements Jonkers' two-pass threaded compaction algorithm
/// without offset vectors or per-object forwarding headers.
pub struct ThreadedSpace<VM: VMBinding> {
    common: CommonSpace<VM>,
    pr: MonotonePageResource<VM>,
}

impl<VM: VMBinding> SFT for ThreadedSpace<VM> {
    fn name(&self) -> &'static str {
        self.get_name()
    }

    fn get_forwarded_object(&self, _object: ObjectReference) -> Option<ObjectReference> {
        None
    }

    fn is_live(&self, object: ObjectReference) -> bool {
        Self::is_marked(object)
    }

    #[cfg(feature = "object_pinning")]
    fn pin_object(&self, _object: ObjectReference) -> bool {
        panic!("Cannot pin/unpin objects of ThreadedSpace.")
    }

    #[cfg(feature = "object_pinning")]
    fn unpin_object(&self, _object: ObjectReference) -> bool {
        panic!("Cannot pin/unpin objects of ThreadedSpace.")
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
        vo_bit::set_vo_bit(_object);
    }

    #[cfg(feature = "sanity")]
    fn is_sane(&self) -> bool {
        true
    }

    #[cfg(feature = "is_mmtk_object")]
    fn is_mmtk_object(&self, addr: Address) -> Option<ObjectReference> {
        vo_bit::is_vo_bit_set_for_addr(addr)
    }

    #[cfg(feature = "is_mmtk_object")]
    fn find_object_from_internal_pointer(
        &self,
        ptr: Address,
        max_search_bytes: usize,
    ) -> Option<ObjectReference> {
        vo_bit::find_object_from_internal_pointer::<VM>(ptr, max_search_bytes)
    }

    fn sft_trace_object(
        &self,
        _queue: &mut VectorObjectQueue,
        _object: ObjectReference,
        _worker: GCWorkerMutRef,
    ) -> ObjectReference {
        panic!("sft_trace_object() cannot be used with threaded space")
    }

    fn debug_print_object_info(&self, object: ObjectReference) {
        println!("marked = {}", Self::is_marked(object));
        self.common.debug_print_object_global_info(object);
    }
}

impl<VM: VMBinding> Space<VM> for ThreadedSpace<VM> {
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
        panic!("threadedspace only releases pages enmasse")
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

impl<VM: VMBinding> crate::policy::gc_work::PolicyTraceObject<VM> for ThreadedSpace<VM> {
    fn trace_object<Q: ObjectQueue, const KIND: TraceKind>(
        &self,
        queue: &mut Q,
        object: ObjectReference,
        _copy: Option<CopySemantics>,
        _worker: &mut GCWorker<VM>,
    ) -> ObjectReference {
        debug_assert!(
            KIND != TRACE_KIND_TRANSITIVE_PIN,
            "ThreadedSpace does not support transitive pin trace."
        );
        if KIND == TRACE_KIND_MARK {
            self.trace_mark_object(queue, object)
        } else if KIND == TRACE_KIND_FORWARD {
            unreachable!("ThreadedSpace does not support TRACE_KIND_FORWARD")
        } else {
            unreachable!()
        }
    }

    fn may_move_objects<const KIND: TraceKind>() -> bool {
        if KIND == TRACE_KIND_MARK {
            false
        } else if KIND == TRACE_KIND_FORWARD {
            true
        } else {
            unreachable!()
        }
    }
}

pub struct Counters {
    pub threaded: Arc<Mutex<EventCounter>>,
    pub seen: Arc<Mutex<EventCounter>>,
}

impl Counters {
    pub fn new(stats: &Stats) -> Self {
        Self {
            threaded: stats.new_event_counter("threaded", true, true),
            seen: stats.new_event_counter("seen", true, true),
        }
    }
}

impl<VM: VMBinding> ThreadedSpace<VM> {
    pub fn new(args: crate::policy::space::PlanCreateSpaceArgs<VM>) -> Self {
        let vm_map = args.vm_map;
        assert!(
            !args.vmrequest.is_discontiguous(),
            "ThreadedSpace requires a contiguous heap"
        );
        assert!(
            VM::VMObjectModel::UNIFIED_OBJECT_REFERENCE_ADDRESS,
            "ThreadedSpace requires a unified object reference address model"
        );
        let local_specs = extract_side_metadata(&[MetadataSpec::OnSide(MARK_SPEC)]);
        let common = CommonSpace::new(args.into_policy_args(true, false, local_specs));
        assert!(
            *common.options.no_finalizer,
            "Finalizers should be disabled with MMTK_NO_FINALIZER=true"
        );
        assert!(
            *common.options.no_reference_types,
            "Reference types should be disabled with MMTK_NO_REFERENCE_TYPES=true"
        );
        ThreadedSpace {
            pr: MonotonePageResource::new_contiguous(common.start, common.extent, vm_map),
            common,
        }
    }

    pub fn prepare(&self) {
        let start = self.common.start;
        let end = self.pr.cursor();
        if end > start {
            MARK_SPEC.bzero_metadata(start, end - start);
        }
    }

    pub fn release(&self) {}

    pub fn trace_mark_object<Q: ObjectQueue>(
        &self,
        queue: &mut Q,
        object: ObjectReference,
    ) -> ObjectReference {
        #[cfg(feature = "vo_bit")]
        debug_assert!(
            vo_bit::is_vo_bit_set(object),
            "{:x}: VO bit not set",
            object
        );
        if Self::test_and_mark(object) {
            queue.enqueue(object);
        }
        object
    }

    #[inline(always)]
    pub fn test_and_mark(object: ObjectReference) -> bool {
        let addr = object.to_raw_address();
        // Fast TTAS check avoids write invalidation on already-marked objects.
        if MARK_SPEC.load_atomic::<u8>(addr, Ordering::Relaxed) != 0 {
            return false;
        }
        MARK_SPEC.fetch_or_atomic::<u8>(addr, 1, Ordering::Relaxed) == 0
    }

    pub fn is_marked(object: ObjectReference) -> bool {
        MARK_SPEC.load_atomic::<u8>(object.to_raw_address(), Ordering::SeqCst) == 1
    }

    pub fn thread_and_update_forward(
        &self,
        worker: &mut GCWorker<VM>,
        remset: &RemSet<VM>,
        counters: &Counters,
    ) {
        // 1. Collect all RemSet entries and sort in-place by target raw address ascending.
        let mut remset_entries: Vec<RemSetEntry<VM>> = Vec::new();
        remset.flush_all(&mut |chunk| {
            if remset_entries.is_empty() {
                remset_entries = chunk;
            } else {
                remset_entries.extend(chunk);
            }
        });
        remset_entries.sort_unstable_by_key(|e| e.decode().1.to_raw_address());

        let start = self.common.start;
        let end = self.pr.cursor();
        if end <= start {
            debug_assert!(remset_entries.is_empty());
            return;
        }

        let mut remset_cursor: usize = 0;
        let mut new_addr = start;
        let mut seen: u64 = 0;
        let mut threaded: u64 = 0;

        // 2. Linearly scan MARK_SPEC (1-bit object start mark) from low to high address.
        MARK_SPEC.scan_non_zero_values::<u8>(start, end, &mut |addr: Address| {
            let v = ObjectReference::from_raw_address(addr).unwrap();
            let new_v = VM::VMObjectModel::get_reference_when_copied_to(v, new_addr);

            // (a) Linear merge update of external/root references from sorted RemSet.
            while remset_cursor < remset_entries.len() {
                let (slot, target) = remset_entries[remset_cursor].decode();
                let target_addr = target.to_raw_address();
                debug_assert!(
                    target_addr >= addr,
                    "RemSet target {target_addr} is dead or missed (current live {addr})"
                );
                if target_addr > addr {
                    break;
                }
                slot.store(new_v);
                remset_cursor += 1;
            }

            // (b) Resolve forward references to v and immediately restore v.klass (clear status bit).
            VM::VMObjectModel::walk_threading_list(v, &mut |slot| {
                slot.store(new_v);
            });
            VM::VMObjectModel::reset_threading_list(v);

            // (c) Obtain v's size strictly BEFORE scan_object(v), because self-references (v -> v)
            // during scan_object(v) will overwrite v.klass via push_threading_list.
            debug_assert!(new_addr.is_aligned_to(VM::VMObjectModel::get_align_when_copied(v)));
            let size = VM::VMObjectModel::get_current_size(v);

            // (d) Thread all internal ThreadedSpace reference slots of v (forward, backward, self).
            // References targeting external spaces (LOS, Immortal, NonMoving, CodeSpace, etc.)
            // fail `self.in_space(o)` and are intentionally skipped without touching their klass.
            if VM::VMScanning::support_slot_enqueuing(worker.tls, v) {
                VM::VMScanning::scan_object(worker.tls, v, &mut |slot: VM::VMSlot| {
                    if let Some(o) = slot.load() {
                        if self.in_space(o) {
                            debug_assert!(
                                Self::is_marked(o),
                                "Unmarked target {o} in ThreadedSpace"
                            );
                            seen += 1;
                            threaded += 1;
                            let ok = VM::VMObjectModel::push_threading_list(o, slot);
                            debug_assert!(ok, "push_threading_list failed for {o}");
                        }
                    }
                });
            } else {
                panic!("ThreadedSpace requires VMScanning::support_slot_enqueuing() == true");
            }

            new_addr += size;
        });

        debug_assert_eq!(
            remset_cursor,
            remset_entries.len(),
            "Some RemSet entries were not matched against marked objects"
        );

        counters.threaded.lock().unwrap().inc_by(threaded);
        counters.seen.lock().unwrap().inc_by(seen);
    }

    pub fn update_backward_and_move(&self) {
        let start = self.common.start;
        let end = self.pr.cursor();
        if end <= start {
            return;
        }

        #[cfg(feature = "vo_bit")]
        {
            #[cfg(debug_assertions)]
            MARK_SPEC.scan_non_zero_values::<u8>(start, end, &mut |addr: Address| {
                let obj = ObjectReference::from_raw_address(addr).unwrap();
                debug_assert!(vo_bit::is_vo_bit_set(obj), "{obj:x}: VO bit not set");
            });
            for (region_start, size) in self.pr.iterate_allocated_regions() {
                vo_bit::bzero_vo_bit(region_start, size);
            }
        }

        // Initialize to `start` (not Address::ZERO) so 0 live objects resets cursor to `start`
        // without underflowing `top - space_start` in `MonotonePageResource::reset_cursor`.
        let mut new_addr = start;

        MARK_SPEC.scan_non_zero_values::<u8>(start, end, &mut |addr: Address| {
            let v = ObjectReference::from_raw_address(addr).unwrap();
            let new_v = VM::VMObjectModel::get_reference_when_copied_to(v, new_addr);

            // (a) Resolve backward/self references to v and immediately restore v.klass (clear status bit).
            VM::VMObjectModel::walk_threading_list(v, &mut |slot| {
                slot.store(new_v);
            });
            VM::VMObjectModel::reset_threading_list(v);

            // (b) Check monotonic compaction invariant, obtain size from restored klass, and slide if moved.
            debug_assert!(new_addr <= addr);
            let copied_size = VM::VMObjectModel::get_size_when_copied(v);
            debug_assert_eq!(copied_size, VM::VMObjectModel::get_current_size(v));

            if v != new_v {
                let end_of_new_obj = VM::VMObjectModel::copy_to(v, new_v, Address::ZERO);
                debug_assert_eq!(end_of_new_obj, new_addr + copied_size);
            }

            // (c) Re-set VO bit at destination and advance cursor.
            #[cfg(feature = "vo_bit")]
            vo_bit::set_vo_bit(new_v);

            new_addr += copied_size;
        });

        debug!("Threaded compact end: new_top = {}", new_addr);
        self.pr.reset_cursor(new_addr);
    }
}

/// Pass 1: resolve forward references, update external/root slots from RemSet,
/// and thread all internal references.
pub struct ThreadAndUpdateForward<VM: VMBinding> {
    threaded_space: &'static ThreadedSpace<VM>,
    remset: &'static RemSet<VM>,
    counters: &'static Counters,
}

impl<VM: VMBinding> ThreadAndUpdateForward<VM> {
    pub fn new(
        threaded_space: &'static ThreadedSpace<VM>,
        remset: &'static RemSet<VM>,
        counters: &'static Counters,
    ) -> Self {
        Self {
            threaded_space,
            remset,
            counters,
        }
    }
}

impl<VM: VMBinding> GCWork<VM> for ThreadAndUpdateForward<VM> {
    fn do_work(&mut self, worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.threaded_space
            .thread_and_update_forward(worker, self.remset, self.counters);
    }
}

/// Pass 2: resolve backward/self references and slide live objects.
pub struct UpdateBackwardAndMove<VM: VMBinding> {
    threaded_space: &'static ThreadedSpace<VM>,
}

impl<VM: VMBinding> UpdateBackwardAndMove<VM> {
    pub fn new(threaded_space: &'static ThreadedSpace<VM>) -> Self {
        Self { threaded_space }
    }
}

impl<VM: VMBinding> GCWork<VM> for UpdateBackwardAndMove<VM> {
    fn do_work(&mut self, _worker: &mut GCWorker<VM>, _mmtk: &'static MMTK<VM>) {
        self.threaded_space.update_backward_and_move();
    }
}
