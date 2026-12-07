//! One observed feature: where the requested key occurs among the two unique declarations.
//! No answer, payload token, absolute offset or training command ID enters this sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeclarationSlot {
    First,
    Second,
}

impl DeclarationSlot {
    pub(crate) fn locate(key: usize, ordered: [usize; 2]) -> Option<Self> {
        match ordered.map(|id| id == key) {
            [true, false] => Some(Self::First),
            [false, true] => Some(Self::Second),
            _ => None,
        }
    }

    pub(crate) fn sign(self) -> f64 {
        match self {
            Self::First => 1.,
            Self::Second => -1.,
        }
    }

    pub(crate) fn index(self) -> u8 {
        match self {
            Self::First => 0,
            Self::Second => 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Conditioning {
    Command,
    ByDeclaration,
    ByValue,
}
