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
    /// general broadcast
    /// - follows semantics of `stablehlo.broadcast_in_dim`
    BroadcastInDim {
        /// tensor to broadcast
        operand: T,
        /// target shape
        shape: Vec<usize>,
        /// dimension specifications
        broadcast_dimensions: Vec<usize>
    }
}

#[allow(unused)]
pub(crate) fn map_primitive_to<X, Y>(op: &Primitive<X>, f: impl Fn(&X) -> Y) -> Primitive<Y> {
    match op {
        Primitive::Add(a, b) => Primitive::Add(f(a), f(b)),
        Primitive::Sub(a, b) => Primitive::Sub(f(a), f(b)),
        Primitive::Mul(a, b) => Primitive::Mul(f(a), f(b)),
        Primitive::Neg(a) => Primitive::Neg(f(a)),
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            Primitive::BroadcastInDim { operand: f(operand), shape: shape.clone(), broadcast_dimensions: broadcast_dimensions.clone() }
        }
    }
}

#[allow(unused)]
pub(crate) fn map_primitive_into<X, Y>(op: Primitive<X>, f: impl Fn(X) -> Y) -> Primitive<Y> {
    match op {
        Primitive::Add(a, b) => Primitive::Add(f(a), f(b)),
        Primitive::Sub(a, b) => Primitive::Sub(f(a), f(b)),
        Primitive::Mul(a, b) => Primitive::Mul(f(a), f(b)),
        Primitive::Neg(a) => Primitive::Neg(f(a)),
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            Primitive::BroadcastInDim { operand: f(operand), shape, broadcast_dimensions }
        }
    }
}