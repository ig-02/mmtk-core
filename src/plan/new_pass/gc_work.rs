use super::global::NewPass;
use crate::plan::compressor::process_edges::{PlanProcessEdgesRemset, RemsetCondition};
use crate::policy::new_pass::{TRACE_KIND_FORWARD, TRACE_KIND_MARK};
use crate::policy::space::Space;
use crate::scheduler::gc_work::*;
use crate::util::ObjectReference;
use crate::vm::slot::Slot;
use crate::vm::VMBinding;
use std::marker::PhantomData;

/// Condition for recording slots pointing into `NewPassSpace` from outside `NewPassSpace`.
pub struct NewPassCondition<VM: VMBinding> {
    _p: PhantomData<VM>,
}

impl<VM: VMBinding> RemsetCondition<NewPass<VM>, VM> for NewPassCondition<VM> {
    fn relevant(plan: &NewPass<VM>, source: VM::VMSlot, target: ObjectReference) -> bool {
        !plan.new_pass_space.address_in_space(source.as_address())
            && plan.new_pass_space.in_space(target)
    }

    fn in_gc_space(plan: &NewPass<VM>, source: VM::VMSlot, target: ObjectReference) -> bool {
        plan.new_pass_space.address_in_space(source.as_address())
            && plan.new_pass_space.in_space(target)
    }
}

/// Marking trace
pub type MarkingProcessEdges<VM> =
    PlanProcessEdgesRemset<VM, NewPass<VM>, NewPassCondition<VM>, TRACE_KIND_MARK>;

pub struct NewPassWorkContext<VM: VMBinding>(std::marker::PhantomData<VM>);
impl<VM: VMBinding> crate::scheduler::GCWorkContext for NewPassWorkContext<VM> {
    type VM = VM;
    type PlanType = NewPass<VM>;
    type DefaultProcessEdges = MarkingProcessEdges<VM>;
    type PinningProcessEdges = UnsupportedProcessEdges<VM>;
}

/// Forwarding trace (used for weak references / finalizers after compaction)
pub type ForwardingProcessEdges<VM> = PlanProcessEdges<VM, NewPass<VM>, TRACE_KIND_FORWARD>;
