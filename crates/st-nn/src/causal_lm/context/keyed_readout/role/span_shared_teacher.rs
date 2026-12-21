//! A single gold-history traversal for two compatible source-routing policies.
use super::*;
use crate::causal_lm::span_response_route::{
    CausalLmSharedTeacherAnswer as Shared, CausalLmTeacherArm as Arm,
    CausalLmTeacherBranch as Branch,
};

#[derive(Clone, Copy)]
pub(super) enum View<'a> {
    Reader(&'a NativeCausalLmSpanFieldReader),
    Route(&'a Route),
}

impl<'a> View<'a> {
    fn parts(
        self,
    ) -> (
        &'a NativeCausalLmBoundRoleArtifact,
        &'a NativeCausalLmSpanCommandGate,
        &'a Response,
        CausalLmSpanQueryPolicy,
    ) {
        match self {
            Self::Reader(r) => (&r.head, &r.gate, &r.response, r.recipe.policy),
            Self::Route(r) => r.components(),
        }
    }
    fn reader_id(self) -> Option<&'a str> {
        match self {
            Self::Reader(r) => Some(r.artifact_id()),
            Self::Route(r) => r.field_tie().map(|s| s.reader_id.as_str()),
        }
    }
    fn compatible(self, other: Self) -> CausalLmResult<()> {
        let (h, g, r, p) = self.parts();
        let (oh, og, or, op) = other.parts();
        // Compare sealed semantic owners, not addresses or this prompt's incidental offset.
        if h.artifact_id() != oh.artifact_id()
            || g.gate_id() != og.gate_id()
            || r.artifact_id() != or.artifact_id()
            || p != op
            || self.reader_id() != other.reader_id()
        {
            return Err("shared teacher needs the same head, effective gate, response, policy and source field".into());
        }
        Ok(())
    }
    fn score<'s>(
        self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &'s [usize],
        targets: &[usize],
    ) -> CausalLmResult<(CausalLmSpanResponseRouteAnswer, Option<DeclaredValues<'s>>)> {
        let (h, g, r, p) = self.parts();
        let start = match self {
            Self::Reader(r) => r.field_start(pre),
            Self::Route(r) => r.field_start(pre),
        };
        h.score_frozen_answer(g, p, Some(r), pre, wire, targets, start)
    }
    fn adjust(
        self,
        pre: &NativeCausalLmBoundRolePrefix,
        values: Option<DeclaredValues<'_>>,
        command: &mut SpanCommandDecision,
    ) -> CausalLmResult<()> {
        if let Self::Route(r) = self {
            if let Some(shift) = r.instruction_adjustment() {
                shift.apply(&pre.cache.model, r.components().1, command, values)?;
            }
        }
        Ok(())
    }
    pub(super) fn single(
        self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<CausalLmSpanResponseRouteAnswer> {
        let (mut a, values) = self.score(pre, wire, targets)?;
        self.adjust(pre, values, &mut a.branches.command)?;
        Ok(a)
    }
    fn arm(
        self,
        pre: &NativeCausalLmBoundRolePrefix,
        values: Option<DeclaredValues<'_>>,
        mut command: SpanCommandDecision,
    ) -> CausalLmResult<Arm> {
        self.adjust(pre, values, &mut command)?;
        let selected = if command.allow_role {
            Branch::Source
        } else if command.confirmed_delegate() {
            Branch::Response
        } else {
            Branch::Ordinary
        };
        let id = match self {
            Self::Reader(r) => r.artifact_id(),
            Self::Route(r) => r.artifact_id(),
        };
        Ok(Arm {
            artifact_id: id.to_owned(),
            command,
            selected,
        })
    }
    fn counts(
        self,
        other: Self,
        pre: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        self.compatible(other)?;
        let (h, _, _, p) = self.parts();
        learning::admit_counts(h, pre, p, n, k, 0, 0)
    }
    fn pair(
        self,
        other: Self,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<Shared> {
        self.compatible(other)?;
        let (a, values) = self.score(pre, wire, targets)?;
        let d = a.branches.command;
        let arms = [
            self.arm(pre, values, d.clone())?,
            other.arm(pre, values, d)?,
        ];
        Ok(Shared {
            schema: "spiraltorch.shared_route_teacher.v1",
            arms,
            base_nll: a.branches.base_nll,
            role_nll: a.branches.role_nll,
            response_nll: a.response_nll,
        })
    }
}

impl Route {
    /// Shape and ownership admission for clients, before copying any token IDs.
    pub fn shared_teacher_counts(
        &self,
        other: &Route,
        pre: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        View::Route(self).counts(View::Route(other), pre, n, k)
    }
    /// Score both deployed policies on the same gold tokens; this never free-generates.
    pub fn shared_teacher_answer(
        &self,
        other: &Route,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<Shared> {
        View::Route(self).pair(View::Route(other), pre, wire, targets)
    }
}
impl NativeCausalLmSpanFieldReader {
    pub fn shared_teacher_counts(
        &self,
        other: &Route,
        pre: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        View::Reader(self).counts(View::Route(other), pre, n, k)
    }
    /// Compare the frozen reader with an instruction route pinned to that reader.
    pub fn shared_teacher_answer(
        &self,
        other: &Route,
        pre: &NativeCausalLmBoundRolePrefix,
        wire: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<Shared> {
        View::Reader(self).pair(View::Route(other), pre, wire, targets)
    }
}
