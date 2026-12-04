use super::gc_work::{ForwardingProcessEdges, MarkingProcessEdges, ThreadedWorkContext};
use super::mutator::ALLOCATOR_MAPPING;
use crate::plan::compressor::process_edges::{report_and_reset_forward_ref_stats, PlanRemember};
use crate::plan::global::{BasePlan, CommonPlan, CreateGeneralPlanArgs, CreateSpecificPlanArgs};
use crate::plan::plan_constraints::MAX_NON_LOS_ALLOC_BYTES_COPYING_PLAN;
use crate::plan::{AllocationSemantics, Plan, PlanConstraints};
use crate::policy::space::Space;
use crate::policy::threaded::{
    Counters, ThreadAndUpdateForward, ThreadedSpace, UpdateBackwardAndMove,
};
use crate::scheduler::gc_work::*;
use crate::scheduler::{GCWorkScheduler, GCWorker, WorkBucketStage};
use crate::util::alloc::allocators::AllocatorSelector;
use crate::util::heap::gc_trigger::SpaceStats;
use crate::util::heap::VMRequest;
use crate::util::metadata::side_metadata::SideMetadataContext;
use crate::util::opaque_pointer::*;
use crate::util::remset::RemSet;
use crate::util::ObjectReference;
use crate::vm::VMBinding;
use enum_map::EnumMap;
use mmtk_macros::{HasSpaces, PlanTraceObject};

/// Threaded implements Jonkers' two-pass threaded compaction algorithm
/// without offset vectors or per-object forwarding headers.
#[derive(HasSpaces, PlanTraceObject)]
pub struct Threaded<VM: VMBinding> {
    #[parent]
    pub common: CommonPlan<VM>,
    #[space]
    pub threaded_space: ThreadedSpace<VM>,
    pub counters: Counters,
    remset: RemSet<VM>,
}

/// The plan constraints for the Threaded plan.
pub const THREADED_CONSTRAINTS: PlanConstraints = PlanConstraints {
    max_non_los_default_alloc_bytes: MAX_NON_LOS_ALLOC_BYTES_COPYING_PLAN,
    moves_objects: true,
    needs_forward_after_liveness: true,
    ..PlanConstraints::default()
};

impl<VM: VMBinding> Plan for Threaded<VM> {
    fn constraints(&self) -> &'static PlanConstraints {
        &THREADED_CONSTRAINTS
    }

    fn collection_required(&self, space_full: bool, _space: Option<SpaceStats<Self::VM>>) -> bool {
        self.base().collection_required(self, space_full)
    }

    fn common(&self) -> &CommonPlan<VM> {
        &self.common
    }

    fn base(&self) -> &BasePlan<VM> {
        &self.common.base
    }

    fn base_mut(&mut self) -> &mut BasePlan<Self::VM> {
        &mut self.common.base
    }

    fn prepare(&mut self, tls: VMWorkerThread) {
        self.common.prepare(tls, true);
        self.threaded_space.prepare();
    }

    fn release(&mut self, tls: VMWorkerThread) {
        self.common.release(tls, true);
        self.threaded_space.release();
    }

    fn end_of_gc(&mut self, tls: VMWorkerThread) {
        self.common.end_of_gc(tls);
        report_and_reset_forward_ref_stats();
    }

    fn get_allocator_mapping(&self) -> &'static EnumMap<AllocationSemantics, AllocatorSelector> {
        &ALLOCATOR_MAPPING
    }

    fn schedule_collection(&'static self, scheduler: &GCWorkScheduler<VM>) {
        debug_assert!(
            *self.base().options.no_reference_types,
            "Threaded requires MMTK_NO_REFERENCE_TYPES=true"
        );
        debug_assert!(
            *self.base().options.no_finalizer,
            "Threaded requires MMTK_NO_FINALIZER=true"
        );

        // Stop & scan mutators (mutator scanning can happen before STW)
        scheduler.work_buckets[WorkBucketStage::Unconstrained]
            .add(StopMutators::<ThreadedWorkContext<VM>>::new());

        // Prepare global/collectors/mutators
        scheduler.work_buckets[WorkBucketStage::Prepare]
            .add(Prepare::<ThreadedWorkContext<VM>>::new(self));

        // VM-specific weak ref processing (sentinel)
        scheduler.work_buckets[WorkBucketStage::VMRefClosure]
            .set_sentinel(Box::new(VMProcessWeakRefs::<MarkingProcessEdges<VM>>::new()));

        // Pass 1: resolve forward references, update external/root slots from RemSet,
        // and thread all internal references.
        // SecondRoots is intentionally left empty because RemSet slots are updated in Pass 1.
        // RefForwarding is left for OpenJDK's FixRelocations (registered during ScanCodeCacheRoots).
        scheduler.work_buckets[WorkBucketStage::CalculateForwarding].add(
            ThreadAndUpdateForward::<VM>::new(&self.threaded_space, &self.remset, &self.counters),
        );

        // VM-specific weak ref forwarding
        scheduler.work_buckets[WorkBucketStage::VMRefForwarding]
            .add(VMForwardWeakRefs::<ForwardingProcessEdges<VM>>::new());

        // Pass 2: resolve backward/self references and slide live objects.
        scheduler.work_buckets[WorkBucketStage::Compact]
            .add(UpdateBackwardAndMove::<VM>::new(&self.threaded_space));

        // Release global/collectors/mutators and VM post-forwarding
        scheduler.work_buckets[WorkBucketStage::Release]
            .add(Release::<ThreadedWorkContext<VM>>::new(self));
        scheduler.work_buckets[WorkBucketStage::Release].add(VMPostForwarding::<VM>::default());

        // Analysis GC work
        #[cfg(feature = "analysis")]
        {
            use crate::util::analysis::GcHookWork;
            scheduler.work_buckets[WorkBucketStage::Unconstrained].add(GcHookWork);
        }
        #[cfg(feature = "sanity")]
        scheduler.work_buckets[WorkBucketStage::Final]
            .add(crate::util::sanity::sanity_checker::ScheduleSanityGC::<Self>::new(self));
    }

    fn current_gc_may_move_object(&self) -> bool {
        true
    }

    fn get_used_pages(&self) -> usize {
        self.threaded_space.reserved_pages() + self.common.get_used_pages()
    }
}

impl<VM: VMBinding> Threaded<VM> {
    pub fn new(args: CreateGeneralPlanArgs<VM>) -> Self {
        let stats = args.stats;
        let scheduler = args.scheduler.clone();

        let mut plan_args = CreateSpecificPlanArgs {
            global_args: args,
            constraints: &THREADED_CONSTRAINTS,
            global_side_metadata_specs: SideMetadataContext::new_global_specs(&[]),
        };

        let res = Threaded {
            threaded_space: ThreadedSpace::new(plan_args.get_normal_space_args(
                "threaded_space",
                true,
                false,
                VMRequest::discontiguous(),
            )),
            common: CommonPlan::new(plan_args),
            counters: Counters::new(stats),
            remset: RemSet::new(scheduler.num_workers()),
        };

        res.verify_side_metadata_sanity();

        res
    }
}

impl<VM: VMBinding> PlanRemember<VM> for Threaded<VM> {
    fn record(&self, source: VM::VMSlot, target: ObjectReference, worker: &GCWorker<VM>) {
        self.remset.record(source, target, worker);
    }
}
