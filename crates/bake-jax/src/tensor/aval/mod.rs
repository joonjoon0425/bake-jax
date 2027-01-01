//! array without specific value

use crate::tensor::dtype::DType;
use crate::primitive::Primitive;
use crate::primitive::rule::*;

/// abstract value (shape and dtype)
pub trait AbstractValue {
    /// return shape
    fn shape(&self) -> &[usize];
    /// return dtype
    fn dtype(&self) -> DType;
}

/// array without concrete values
#[derive(Debug, Clone)]
pub struct ShapedArray {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}

impl AbstractValue for ShapedArray {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> DType {
        self.dtype
    }
}

pub fn aval_eval<Aval: AbstractValue>(primitive: &Primitive<Aval>) -> Vec<ShapedArray> {
    match primitive {
        Primitive::Add(lhs, rhs) => {
            assert_add_dtype(lhs.dtype(), rhs.dtype());
            assert_shape_eq(lhs.shape(), rhs.shape(), "add");
            vec![ShapedArray { shape: lhs.shape().to_vec(), dtype: lhs.dtype() }]
        },
        Primitive::Mul(lhs, rhs) => {
            assert_mul_dtype(lhs.dtype(), rhs.dtype());
            assert_shape_eq(lhs.shape(), rhs.shape(), "mul");
            vec![ShapedArray { shape: lhs.shape().to_vec(), dtype: lhs.dtype() }]
        },
        Primitive::Sub(lhs, rhs) => {
            assert_sub_dtype(lhs.dtype(), rhs.dtype());
            assert_shape_eq(lhs.shape(), rhs.shape(), "sub");
            vec![ShapedArray { shape: lhs.shape().to_vec(), dtype: lhs.dtype() }]
        },
        Primitive::Neg(operand) => {
            assert_neg_dtype(operand.dtype());
            vec![ShapedArray { shape: operand.shape().to_vec(), dtype: operand.dtype() }]
        },
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            assert_broadcast_in_dim(operand.shape(), shape, broadcast_dimensions);
            vec![ShapedArray { shape: shape.clone(), dtype: operand.dtype() }]
        },
        Primitive::ReduceSum { operand, axes } => {
            assert_reduce_sum_dtype(operand.dtype());
            let shape = assert_reduction(operand.shape(), axes);
            vec![ShapedArray { shape, dtype: operand.dtype() }]
        }
    }
}