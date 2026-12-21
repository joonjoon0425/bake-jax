//! primitive operation enum
//! - custom operation implementation is possible via the `CustomOp` enum

/// primitive operation
pub enum Primitive<T> {
    /// elementwise add
    Add(T, T),
    /// elementwise sub
    Sub(T, T),
    /// elementwise multiplication
    Mul(T, T),
    /// elementwise negation
    Neg(T),
}

pub(crate) fn map_primitive<X, Y>(op: &Primitive<X>, f: impl Fn(&X) -> Y) -> Primitive<Y> {
    match op {
        Primitive::Add(a, b) => Primitive::Add(f(a), f(b)),
        Primitive::Sub(a, b) => Primitive::Sub(f(a), f(b)),
        Primitive::Mul(a, b) => Primitive::Mul(f(a), f(b)),
        Primitive::Neg(a) => Primitive::Neg(f(a)),
    }
}