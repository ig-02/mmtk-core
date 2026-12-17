use super::global::NextPass;
use crate::plan::compressor::process_edges::{PlanProcessEdgesRemset, RemsetCondition};
use crate::policy::next_pass::{TRACE_KIND_FORWARD, TRACE_KIND_MARK};
use crate::policy::space::Space;
use crate::scheduler::gc_work::*;
use crate::util::ObjectReference;
use crate::vm::slot::Slot;
use crate::vm::VMBinding;
use std::marker::PhantomData;

/// Condition for recording slots pointing into `NextPassSpace` from outside `NextPassSpace`.
pub struct NextPassCondition<VM: VMBinding> {
    _p: PhantomData<VM>,
}

impl<VM: VMBinding> RemsetCondition<NextPass<VM>, VM> for NextPassCondition<VM> {
    fn relevant(plan: &NextPass<VM>, source: VM::VMSlot, target: ObjectReference) -> bool {
        !plan.next_pass_space.address_in_space(source.as_address())
            && plan.next_pass_space.in_space(target)
    }

    fn in_gc_space(plan: &NextPass<VM>, source: VM::VMSlot, target: ObjectReference) -> bool {
        plan.next_pass_space.address_in_space(source.as_address())
            && plan.next_pass_space.in_space(target)
    }
}

/// Marking trace
pub type MarkingProcessEdges<VM> =
    PlanProcessEdgesRemset<VM, NextPass<VM>, NextPassCondition<VM>, TRACE_KIND_MARK>;

pub struct NextPassWorkContext<VM: VMBinding>(std::marker::PhantomData<VM>);
impl<VM: VMBinding> crate::scheduler::GCWorkContext for NextPassWorkContext<VM> {
    type VM = VM;
    type PlanType = NextPass<VM>;
    type DefaultProcessEdges = MarkingProcessEdges<VM>;
    type PinningProcessEdges = UnsupportedProcessEdges<VM>;
}

/// Forwarding trace (used for weak references / finalizers after compaction)
pub type ForwardingProcessEdges<VM> = PlanProcessEdges<VM, NextPass<VM>, TRACE_KIND_FORWARD>;
