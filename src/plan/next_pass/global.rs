use super::gc_work::NextPassWorkContext;
use super::gc_work::{ForwardingProcessEdges, MarkingProcessEdges};
use crate::plan::compressor::gc_work::GenerateWork;
use crate::plan::compressor::process_edges::{report_and_reset_forward_ref_stats, PlanRemember};
use crate::plan::global::CreateGeneralPlanArgs;
use crate::plan::global::CreateSpecificPlanArgs;
use crate::plan::global::{BasePlan, CommonPlan};
use crate::plan::next_pass::mutator::ALLOCATOR_MAPPING;
use crate::plan::plan_constraints::MAX_NON_LOS_ALLOC_BYTES_COPYING_PLAN;
use crate::plan::{AllocationSemantics, Plan, PlanConstraints};
use crate::policy::next_pass::{Counters, NextPassSpace};
use crate::policy::space::Space;
use crate::scheduler::gc_work::*;
use crate::scheduler::{GCWorkScheduler, GCWorker, WorkBucketStage};
use crate::util::alloc::allocators::AllocatorSelector;
use crate::util::heap::gc_trigger::SpaceStats;
#[allow(unused_imports)]
use crate::util::heap::VMRequest;
use crate::util::metadata::side_metadata::SideMetadataContext;
use crate::util::opaque_pointer::*;
use crate::util::remset::RemSet;
use crate::util::ObjectReference;
use crate::vm::VMBinding;
use enum_map::EnumMap;
use mmtk_macros::{HasSpaces, PlanTraceObject};

/// [`NextPass`] implements a stop-the-world, single-threaded one-pass compactor
/// extending [`NewPass`](crate::plan::new_pass::NewPass) with bounded side-buffer
/// deferral for far forward references.
#[derive(HasSpaces, PlanTraceObject)]
pub struct NextPass<VM: VMBinding> {
    #[parent]
    pub common: CommonPlan<VM>,
    #[space]
    pub next_pass_space: NextPassSpace<VM>,
    pub counters: Counters,
    remset: RemSet<VM>,
}

/// The plan constraints for the NextPass plan.
pub const NEXT_PASS_CONSTRAINTS: PlanConstraints = PlanConstraints {
    max_non_los_default_alloc_bytes: MAX_NON_LOS_ALLOC_BYTES_COPYING_PLAN,
    moves_objects: true,
    needs_forward_after_liveness: true,
    ..PlanConstraints::default()
};

impl<VM: VMBinding> Plan for NextPass<VM> {
    fn constraints(&self) -> &'static PlanConstraints {
        &NEXT_PASS_CONSTRAINTS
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
        self.next_pass_space.prepare();
    }

    fn release(&mut self, tls: VMWorkerThread) {
        self.common.release(tls, true);
        self.next_pass_space.release();
    }

    fn end_of_gc(&mut self, tls: VMWorkerThread) {
        self.common.end_of_gc(tls);
        report_and_reset_forward_ref_stats();
    }

    fn get_allocator_mapping(&self) -> &'static EnumMap<AllocationSemantics, AllocatorSelector> {
        &ALLOCATOR_MAPPING
    }

    fn schedule_collection(&'static self, scheduler: &GCWorkScheduler<VM>) {
        // Stop & scan mutators (mutator scanning can happen before STW)
        scheduler.work_buckets[WorkBucketStage::Unconstrained]
            .add(StopMutators::<NextPassWorkContext<VM>>::new());

        // Prepare global/collectors/mutators
        scheduler.work_buckets[WorkBucketStage::Prepare]
            .add(Prepare::<NextPassWorkContext<VM>>::new(self));

        // Single-pass compaction with far-reference deferral: move objects, populate offset
        // vector + alloc bitmap, resolve backward references via forward(), thread short forward
        // references, defer far forward references into the bounded side buffer (falling back
        // to threading on overflow), and batch-resolve deferred slots at the end of the pass.
        scheduler.work_buckets[WorkBucketStage::CalculateForwarding]
            .add_boxed(self.next_pass_space.compact_task(&self.counters));

        // Update remembered external/root slots after compaction has populated forwarding metadata.
        scheduler.work_buckets[WorkBucketStage::SecondRoots].add(GenerateWork::new(|| {
            self.next_pass_space
                .add_remset_tasks(&self.remset, WorkBucketStage::SecondRoots)
        }));

        // Release global/collectors/mutators
        scheduler.work_buckets[WorkBucketStage::Release]
            .add(Release::<NextPassWorkContext<VM>>::new(self));

        // Reference processing
        if !*self.base().options.no_reference_types {
            use crate::util::reference_processor::{
                PhantomRefProcessing, SoftRefProcessing, WeakRefProcessing,
            };
            scheduler.work_buckets[WorkBucketStage::SoftRefClosure]
                .add(SoftRefProcessing::<MarkingProcessEdges<VM>>::new());
            scheduler.work_buckets[WorkBucketStage::WeakRefClosure]
                .add(WeakRefProcessing::<VM>::new());
            scheduler.work_buckets[WorkBucketStage::PhantomRefClosure]
                .add(PhantomRefProcessing::<VM>::new());

            use crate::util::reference_processor::RefForwarding;
            scheduler.work_buckets[WorkBucketStage::RefForwarding]
                .add(RefForwarding::<ForwardingProcessEdges<VM>>::new());

            use crate::util::reference_processor::RefEnqueue;
            scheduler.work_buckets[WorkBucketStage::Release].add(RefEnqueue::<VM>::new());
        }

        // Finalization
        if !*self.base().options.no_finalizer {
            use crate::util::finalizable_processor::{Finalization, ForwardFinalization};
            scheduler.work_buckets[WorkBucketStage::FinalRefClosure]
                .add(Finalization::<MarkingProcessEdges<VM>>::new());
            scheduler.work_buckets[WorkBucketStage::FinalizableForwarding]
                .add(ForwardFinalization::<ForwardingProcessEdges<VM>>::new());
        }

        // VM-specific weak ref processing
        scheduler.work_buckets[WorkBucketStage::VMRefClosure]
            .set_sentinel(Box::new(VMProcessWeakRefs::<MarkingProcessEdges<VM>>::new()));

        // VM-specific weak ref forwarding
        scheduler.work_buckets[WorkBucketStage::VMRefForwarding]
            .add(VMForwardWeakRefs::<ForwardingProcessEdges<VM>>::new());

        // VM-specific work after forwarding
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
        self.next_pass_space.reserved_pages() + self.common.get_used_pages()
    }
}

impl<VM: VMBinding> NextPass<VM> {
    pub fn new(args: CreateGeneralPlanArgs<VM>) -> Self {
        let stats = args.stats;
        let scheduler = args.scheduler.clone();

        let mut plan_args = CreateSpecificPlanArgs {
            global_args: args,
            constraints: &NEXT_PASS_CONSTRAINTS,
            global_side_metadata_specs: SideMetadataContext::new_global_specs(&[]),
        };

        let res = NextPass {
            next_pass_space: NextPassSpace::new(plan_args.get_normal_space_args(
                "next_pass_space",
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

impl<VM: VMBinding> PlanRemember<VM> for NextPass<VM> {
    fn record(&self, source: VM::VMSlot, target: ObjectReference, worker: &GCWorker<VM>) {
        self.remset.record(source, target, worker);
    }
}
