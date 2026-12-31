//! array without specific value

use crate::tensor::dtype::DType;
use crate::primitive::Primitive;
use crate::primitive::rule::*;

/// array without concrete values
#[derive(Debug, Clone)]
pub struct ShapedArray {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}

pub(crate) fn aval_eval(primitive: &Primitive<ShapedArray>) -> Vec<ShapedArray> {
    match primitive {
        Primitive::Add(lhs, rhs) => {
            assert_add_dtype(lhs.dtype, rhs.dtype);
            assert_shape_eq(&lhs.shape, &rhs.shape, "add");
            vec![ShapedArray { shape: lhs.shape.clone(), dtype: lhs.dtype }]
        },
        Primitive::Mul(lhs, rhs) => {
            assert_mul_dtype(lhs.dtype, rhs.dtype);
            assert_shape_eq(&lhs.shape, &rhs.shape, "mul");
            vec![ShapedArray { shape: lhs.shape.clone(), dtype: lhs.dtype }]
        },
        Primitive::Sub(lhs, rhs) => {
            assert_sub_dtype(lhs.dtype, rhs.dtype);
            assert_shape_eq(&lhs.shape, &rhs.shape, "sub");
            vec![ShapedArray { shape: lhs.shape.clone(), dtype: lhs.dtype }]
        },
        Primitive::Neg(operand) => {
            assert_neg_dtype(operand.dtype);
            vec![operand.clone()]
        },
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            assert_broadcast_in_dim(&operand.shape, shape, broadcast_dimensions);
            vec![ShapedArray { shape: shape.clone(), dtype: operand.dtype }]
        },
        Primitive::ReduceSum { operand, axes } => {
            assert_reduce_sum_dtype(operand.dtype);
            let (shape, _) = assert_reduction(&operand.shape, axes);
            vec![ShapedArray { shape, dtype: operand.dtype }]
        }
    }
}