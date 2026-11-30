use crate::mmtk::MMTK;
use crate::plan::{Plan, PlanTraceObject, VectorObjectQueue};
use crate::policy::gc_work::TraceKind;
use crate::scheduler::gc_work::{PlanScanObjects, ProcessEdgesBase, SlotOf};
use crate::scheduler::{GCWorker, ProcessEdgesWork, WorkBucketStage};
use crate::util::ObjectReference;
use crate::vm::slot::Slot;
use crate::vm::VMBinding;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};

static GC_TOTAL_REFS: AtomicU64 = AtomicU64::new(0);
static GC_FORWARD_REFS: AtomicU64 = AtomicU64::new(0);
static CUMULATIVE_TOTAL_REFS: AtomicU64 = AtomicU64::new(0);
static CUMULATIVE_FORWARD_REFS: AtomicU64 = AtomicU64::new(0);
static GC_COUNT: AtomicU64 = AtomicU64::new(0);

/// Forward-reference statistics are compiled in only when the `forward_ref_stats`
/// Cargo feature is enabled. Otherwise this is a constant `false`, so all the
/// measurement code is removed by the compiler.
const FORWARD_REF_STATS: bool = cfg!(feature = "forward_ref_stats");

fn forward_ref_stats_enabled() -> bool {
    FORWARD_REF_STATS
}

fn record_forward_ref_counts(total: u64, forward: u64) {
    GC_TOTAL_REFS.fetch_add(total, Ordering::Relaxed);
    GC_FORWARD_REFS.fetch_add(forward, Ordering::Relaxed);
}

pub fn report_and_reset_forward_ref_stats() {
    if !forward_ref_stats_enabled() {
        return;
    }
    let gc_total = GC_TOTAL_REFS.swap(0, Ordering::AcqRel);
    let gc_forward = GC_FORWARD_REFS.swap(0, Ordering::AcqRel);
    let gc_id = GC_COUNT.fetch_add(1, Ordering::AcqRel) + 1;
    let cum_total = CUMULATIVE_TOTAL_REFS.fetch_add(gc_total, Ordering::AcqRel) + gc_total;
    let cum_forward = CUMULATIVE_FORWARD_REFS.fetch_add(gc_forward, Ordering::AcqRel) + gc_forward;

    let gc_ratio = if gc_total > 0 {
        (gc_forward as f64 / gc_total as f64) * 100.0
    } else {
        0.0
    };
    let cum_ratio = if cum_total > 0 {
        (cum_forward as f64 / cum_total as f64) * 100.0
    } else {
        0.0
    };

    eprintln!(
        "[ForwardRefStats] GC #{}: forward={}/{} ({:.4}%), cumulative={}/{} ({:.4}%)",
        gc_id, gc_forward, gc_total, gc_ratio, cum_forward, cum_total, cum_ratio
    );
}

pub trait RemsetCondition<P: Plan<VM = VM>, VM: VMBinding>: Send {
    fn relevant(plan: &P, source: VM::VMSlot, target: ObjectReference) -> bool;
    fn in_gc_space(plan: &P, source: VM::VMSlot, target: ObjectReference) -> bool;
}

pub trait PlanRemember<VM: VMBinding> {
    fn record(&self, source: VM::VMSlot, target: ObjectReference, worker: &GCWorker<VM>);
}

/// This provides an implementation of [`crate::scheduler::gc_work::ProcessEdgesWork`]. A plan that implements
/// `PlanTraceObject` can use this work packet for tracing objects.
pub struct PlanProcessEdgesRemset<
    VM: VMBinding,
    P: Plan<VM = VM> + PlanTraceObject<VM> + PlanRemember<VM>,
    C: RemsetCondition<P, VM>,
    const KIND: TraceKind,
> {
    plan: &'static P,
    base: ProcessEdgesBase<VM>,
    stats_enabled: bool,
    local_total_refs: u64,
    local_forward_refs: u64,
    _c: PhantomData<C>,
}

impl<
        VM: VMBinding,
        P: PlanTraceObject<VM> + Plan<VM = VM> + PlanRemember<VM>,
        C: RemsetCondition<P, VM> + 'static,
        const KIND: TraceKind,
    > ProcessEdgesWork for PlanProcessEdgesRemset<VM, P, C, KIND>
{
    type VM = VM;
    type ScanObjectsWorkType = PlanScanObjects<Self, P>;

    fn new(
        slots: Vec<SlotOf<Self>>,
        roots: bool,
        mmtk: &'static MMTK<VM>,
        bucket: WorkBucketStage,
    ) -> Self {
        let base = ProcessEdgesBase::new(slots, roots, mmtk, bucket);
        let plan = base.plan().downcast_ref::<P>().unwrap();
        Self {
            plan,
            base,
            stats_enabled: forward_ref_stats_enabled(),
            local_total_refs: 0,
            local_forward_refs: 0,
            _c: PhantomData,
        }
    }

    fn create_scan_work(&self, nodes: Vec<ObjectReference>) -> Self::ScanObjectsWorkType {
        PlanScanObjects::<Self, P>::new(self.plan, nodes, false, self.bucket)
    }

    fn trace_object(&mut self, object: ObjectReference) -> ObjectReference {
        // We cannot borrow `self` twice in a call, so we extract `worker` as a local variable.
        let worker = self.worker();
        self.plan
            .trace_object::<VectorObjectQueue, KIND>(&mut self.base.nodes, object, worker)
    }

    fn process_slot(&mut self, slot: SlotOf<Self>) {
        let Some(object) = slot.load() else {
            // Skip slots that are not holding an object reference.
            return;
        };
        if C::relevant(self.plan, slot, object) {
            trace!("Recording {:x} -> {:x}", slot.as_address(), object);
            let worker = self.worker();
            self.plan.record(slot, object, worker);
        } else if self.stats_enabled && !self.base.roots && C::in_gc_space(self.plan, slot, object)
        {
            self.local_total_refs += 1;
            if object.to_raw_address() > slot.as_address() {
                self.local_forward_refs += 1;
            }
        }
        let new_object = self.trace_object(object);
        if P::may_move_objects::<KIND>() && new_object != object {
            slot.store(new_object);
        }
    }

    fn process_slots(&mut self) {
        probe!(mmtk, process_slots, self.slots.len(), self.is_roots());
        for i in 0..self.slots.len() {
            self.process_slot(self.slots[i]);
        }
        if self.stats_enabled && self.local_total_refs > 0 {
            record_forward_ref_counts(self.local_total_refs, self.local_forward_refs);
            self.local_total_refs = 0;
            self.local_forward_refs = 0;
        }
    }
}

// Impl Deref/DerefMut to ProcessEdgesBase for PlanProcessEdgesRemset
impl<
        VM: VMBinding,
        P: PlanTraceObject<VM> + Plan<VM = VM> + PlanRemember<VM>,
        C: RemsetCondition<P, VM>,
        const KIND: TraceKind,
    > Deref for PlanProcessEdgesRemset<VM, P, C, KIND>
{
    type Target = ProcessEdgesBase<VM>;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

impl<
        VM: VMBinding,
        P: PlanTraceObject<VM> + Plan<VM = VM> + PlanRemember<VM>,
        C: RemsetCondition<P, VM>,
        const KIND: TraceKind,
    > DerefMut for PlanProcessEdgesRemset<VM, P, C, KIND>
{
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.base
    }
}
