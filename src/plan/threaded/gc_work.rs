use super::global::Threaded;
use crate::plan::compressor::process_edges::{PlanProcessEdgesRemset, RemsetCondition};
use crate::policy::space::Space;
use crate::policy::threaded::{TRACE_KIND_FORWARD, TRACE_KIND_MARK};
use crate::scheduler::gc_work::*;
use crate::util::ObjectReference;
use crate::vm::slot::Slot;
use crate::vm::VMBinding;
use std::marker::PhantomData;

/// Marking trace condition for ThreadedSpace RemSet recording.
pub struct ThreadedCondition<VM: VMBinding> {
    _p: PhantomData<VM>,
}

impl<VM: VMBinding> RemsetCondition<Threaded<VM>, VM> for ThreadedCondition<VM> {
    fn relevant(plan: &Threaded<VM>, source: VM::VMSlot, target: ObjectReference) -> bool {
        !plan.threaded_space.address_in_space(source.as_address())
            && plan.threaded_space.in_space(target)
    }

    fn in_gc_space(plan: &Threaded<VM>, source: VM::VMSlot, target: ObjectReference) -> bool {
        plan.threaded_space.address_in_space(source.as_address())
            && plan.threaded_space.in_space(target)
    }
}

pub type MarkingProcessEdges<VM> =
    PlanProcessEdgesRemset<VM, Threaded<VM>, ThreadedCondition<VM>, TRACE_KIND_MARK>;

pub struct ThreadedWorkContext<VM: VMBinding>(PhantomData<VM>);
impl<VM: VMBinding> crate::scheduler::GCWorkContext for ThreadedWorkContext<VM> {
    type VM = VM;
    type PlanType = Threaded<VM>;
    type DefaultProcessEdges = MarkingProcessEdges<VM>;
    type PinningProcessEdges = UnsupportedProcessEdges<VM>;
}

/// Forwarding trace
pub type ForwardingProcessEdges<VM> = PlanProcessEdges<VM, Threaded<VM>, TRACE_KIND_FORWARD>;
