//! `Atom` term
//! - two variants: `Var` for variables and `Lit` for fixed literals
use super::var::{Var, VarId};
use crate::array::scalar::ScalarValue;
use crate::tensor::aval::ShapedArray;
use std::collections::BTreeSet;
use std::fmt::Display;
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

impl Display for Atom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Atom::Lit(val) => {
                match val {
                    ScalarValue::Bool(val) => { write!(f, "{val}:Bool[]") },
                    ScalarValue::I64(val) => { write!(f, "{val}:I64[]") },
                    ScalarValue::F64(val) => { write!(f, "{val}:F64[]") },
                }
            },
            Atom::Var(var) => { 
                write!(f, "var{}", var.id().0)
            }
        }
    }
}