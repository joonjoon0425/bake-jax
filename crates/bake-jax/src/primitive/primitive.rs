//! primitive operation enum
//! - custom operation implementation is possible via the `CustomOp` enum

use std::fmt::Display;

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
    },
    /// reduction with summation
    ReduceSum {
        /// tensor to reduce
        operand: T,
        /// axes to reduce along
        axes: Vec<usize>,
    }
}

/// maps the generic part of primitive using the closure
pub fn map_primitive_to<X, Y>(op: &Primitive<X>, f: impl Fn(&X) -> Y) -> Primitive<Y> {
    match op {
        Primitive::Add(a, b) => Primitive::Add(f(a), f(b)),
        Primitive::Sub(a, b) => Primitive::Sub(f(a), f(b)),
        Primitive::Mul(a, b) => Primitive::Mul(f(a), f(b)),
        Primitive::Neg(a) => Primitive::Neg(f(a)),
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            Primitive::BroadcastInDim { operand: f(operand), shape: shape.clone(), broadcast_dimensions: broadcast_dimensions.clone() }
        },
        Primitive::ReduceSum { operand, axes } => {
            Primitive::ReduceSum { operand: f(operand), axes: axes.clone() }
        }
    }
}

/// maps the generic part of primitive using the closure
pub fn map_primitive_into<X, Y>(op: Primitive<X>, f: impl Fn(X) -> Y) -> Primitive<Y> {
    match op {
        Primitive::Add(a, b) => Primitive::Add(f(a), f(b)),
        Primitive::Sub(a, b) => Primitive::Sub(f(a), f(b)),
        Primitive::Mul(a, b) => Primitive::Mul(f(a), f(b)),
        Primitive::Neg(a) => Primitive::Neg(f(a)),
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            Primitive::BroadcastInDim { operand: f(operand), shape, broadcast_dimensions }
        },
        Primitive::ReduceSum { operand, axes } => {
            Primitive::ReduceSum { operand: f(operand), axes }
        }
    }
}

impl<T: Display> Display for Primitive<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let prim_str = match self {
            Primitive::Add(lhs, rhs) => {
                format!("add {lhs} {rhs}")
            },
            Primitive::Mul(lhs, rhs) => {
                format!("mul {lhs} {rhs}")
            },
            Primitive::Sub(lhs, rhs) => {
                format!("sub {lhs} {rhs}")
            },
            Primitive::Neg(operand) => {
                format!("neg {operand}")
            },
            Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
                format!("broadcast_in_dim[shape={:?}, broadcast_dimensions={:?}] {operand}", shape, broadcast_dimensions)
            },
            Primitive::ReduceSum { operand, axes } => {
                format!("reduce_sum[axes={:?}] {operand}", axes)
            }
        };
        write!(f, "{prim_str}")
    }
}