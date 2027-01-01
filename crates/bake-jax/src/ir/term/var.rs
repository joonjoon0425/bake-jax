//! `Var` term
//! - variable term
use crate::tensor::{DType, aval::ShapedArray};
use std::{cell::Cell, fmt::Display};

/// `Var` term
/// - variable term
#[derive(Debug, Clone)]
pub struct Var {
    id: VarId,
    aval: ShapedArray
}

impl Var {
    /// create new `Var`
    /// - do not manualy create `Var`
    /// - instead, use this function
    pub fn new(aval: ShapedArray) -> Var {
        let id = get_var_id();
        Self {
            id,
            aval,
        }
    }

    /// get the id
    pub fn id(&self) -> VarId {
        self.id
    }

    /// get the aval
    pub fn aval(&self) -> ShapedArray { self.aval.clone() }

    /// get the dtype
    pub fn dtype(&self) -> DType { self.aval.dtype }

    /// get the shape
    pub fn shape(&self) -> &[usize] { &self.aval.shape }
}

impl Display for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "var{}:{:?}{:?}", self.id.0, self.dtype(), self.shape())
    }
}

/// id for `Var`
/// - managed with global id manager
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VarId(pub usize);

thread_local! {
    pub(crate) static VAR_ID_MANAGER: Cell<usize> = Cell::new(0);
}

pub(crate) fn get_var_id() -> VarId {
    let id = VAR_ID_MANAGER.get();
    VAR_ID_MANAGER.set(id + 1);
    VarId(id)
}