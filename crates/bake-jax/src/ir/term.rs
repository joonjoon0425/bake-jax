//! terms for ir

use crate::array::scalar::ScalarValue;
use crate::tensor::aval::ShapedArray;

/// `Atom` type
/// - two variants: `Var` for variables and `Lit` for fixed literals
pub enum Atom {
    /// variable
    Var(Var),
    /// literal
    Lit(ScalarValue)
}

/// `Var` type
/// - variable type
pub struct Var {
    aval: ShapedArray
}

/// `IrEqn` type
/// - the operations and variables are recorded here
pub struct IrEqn {

}