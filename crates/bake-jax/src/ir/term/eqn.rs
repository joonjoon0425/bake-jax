//! `Eqn` term
//! - equals `JaxprEqn` from Autodidax1
//! - the operations and variables are recorded here

use std::fmt::Display;

use super::atom::Atom;
use super::var::Var;
use crate::primitive::Primitive;

/// `Eqn` term
/// - equals `JaxprEqn` from Autodidax1
/// - the operations and variables are recorded here
pub struct Eqn {
    pub(crate) primitive: Primitive<Atom>,
    pub(crate) out_binders: Vec<Var>,
}

impl Eqn {
    /// create new `Eqn`
    pub fn new(primitive: Primitive<Atom>, out_binders: Vec<Var>) -> Self {
        Self { primitive, out_binders }
    }

    /// return reference of `primitive`
    pub fn primitive(&self) -> &Primitive<Atom> { &self.primitive }

    /// return reference of `out_binders`
    pub fn out_binders(&self) -> &[Var] { &self.out_binders }
}

impl Display for Eqn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let out_binders = self.out_binders.iter().map(|var| {
            format!("{var}")
        })
        .collect::<Vec<_>>()
        .join(", ");

        write!(f, "{out_binders} = {}", self.primitive)
    }
}

impl std::fmt::Debug for Eqn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        <Self as Display>::fmt(self, f)
    }
}