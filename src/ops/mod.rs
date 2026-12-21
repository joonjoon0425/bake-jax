//! primitive operation enum
//! - custom operation implementation is possible via the `CustomOp` enum

/// primitive operation
pub enum Op<T> {
    /// elementwise add
    Add(T, T),
    /// elementwise multiplication
    Mul(T, T),
}

pub(crate) fn map_op<X, Y>(op: &Op<X>, f: impl Fn(&X) -> Y) -> Op<Y> {
    match op {
        Op::Add(a, b) => Op::Add(f(a), f(b)),
        Op::Mul(a, b) => Op::Mul(f(a), f(b)),
    }
}