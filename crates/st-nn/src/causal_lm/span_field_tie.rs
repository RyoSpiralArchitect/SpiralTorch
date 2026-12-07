//! A declaration-only condition. Grade IDs in a class are aliases, not an ordering.
use super::*;
use crate::causal_lm::span_command::value::{readable_items, DeclaredValues};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GradeClasses {
    pub(crate) tag_index: usize,
    classes: Vec<Vec<usize>>,
}
impl GradeClasses {
    pub(crate) const MAX_BYTES: usize = 1024;
    pub(crate) fn canonical(
        mut self,
        skipped: usize,
        vocab: usize,
        forbidden: [usize; 3],
    ) -> CausalLmResult<Self> {
        if self.tag_index >= skipped || !(2..=8).contains(&self.classes.len()) {
            return Err("grade field must precede the item and declare 2..8 classes".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for class in &mut self.classes {
            if !(1..=8).contains(&class.len())
                || class
                    .iter()
                    .any(|id| *id >= vocab || forbidden.contains(id) || !seen.insert(*id))
            {
                return Err(
                    "grade classes require distinct in-vocabulary non-structural ids".into(),
                );
            }
            class.sort_unstable();
        }
        if seen.len() > 32 {
            return Err("grade schema exceeds 32 ids".into());
        }
        self.classes.sort_unstable();
        Ok(self)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FieldTieScope {
    pub(crate) reader_id: String,
    pub(crate) marker: Vec<usize>,
    pub(crate) skip_tokens: usize,
    pub(crate) grade: GradeClasses,
}
impl FieldTieScope {
    pub(crate) fn matches(&self, declaration: Option<DeclaredValues<'_>>) -> bool {
        let Some(values) = declaration else {
            return false;
        };
        if readable_items(values.values, self.skip_tokens).is_none() {
            return false;
        }
        let [a, b] = values.values.map(|v| v.get(self.grade.tag_index));
        let (Some(a), Some(b)) = (a, b) else {
            return false;
        };
        self.grade
            .classes
            .iter()
            .any(|c| c.contains(a) && c.contains(b))
    }
}
