//! `Eqn` term
//! - equals `JaxprEqn` from Autodidax1
//! - the operations and variables are recorded here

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