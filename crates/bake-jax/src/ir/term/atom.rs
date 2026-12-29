//! `Atom` term
//! - two variants: `Var` for variables and `Lit` for fixed literals
use super::var::{Var, VarId};
use crate::array::scalar::ScalarValue;
use crate::tensor::aval::ShapedArray;
use std::collections::BTreeSet;
/// `Atom` term
/// - two variants: `Var` for variables and `Lit` for fixed literals
pub enum Atom {
    /// variable
    Var(Var),
    /// literal
    Lit(ScalarValue)
}

impl Atom {
    /// return the type of `Atom` within the context
    /// # Panics
    /// - when `self` is `Var` and the id does not exists in `env`
    ///     - this means that `Var` is unbound variable (free variable) which is not allowed
    pub fn ty(&self, env: &BTreeSet<VarId>) -> ShapedArray {
        match self {
            Atom::Var(var) => {
                assert!(env.contains(&var.id()), "Atom::ty: the variable is unbounded: id: {}", var.id().0);
                var.aval()
            },
            Atom::Lit(lit) => ShapedArray { shape: vec![], dtype: lit.dtype() }
        }
    }

    /// return the aval
    /// - the difference is that is does not checks if it is unbounded
    pub fn aval(&self) -> ShapedArray {
        match self {
            Atom::Var(var) => {
                var.aval()
            },
            Atom::Lit(lit) => {
                ShapedArray { shape: vec![], dtype: lit.dtype() }
            }
        }
    }
}