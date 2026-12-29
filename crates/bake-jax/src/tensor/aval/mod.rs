//! array without specific value

use crate::tensor::dtype::DType;
use crate::primitive::Primitive;

/// array without concrete values
#[derive(Debug, Clone)]
pub struct ShapedArray {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}

pub(crate) fn aval_eval(primitive: &Primitive<ShapedArray>) -> Vec<ShapedArray> {
    match primitive {
        Primitive::Add(lhs, rhs) => {
            assert_binop_aval("add", lhs, rhs);
            vec![ShapedArray { shape: lhs.shape.clone(), dtype: lhs.dtype }]
        },
        Primitive::Mul(lhs, rhs) => {
            assert_binop_aval("mul", lhs, rhs);
            vec![ShapedArray { shape: lhs.shape.clone(), dtype: lhs.dtype }]
        },
        Primitive::Sub(lhs, rhs) => {
            assert_binop_aval("sub", lhs, rhs);
            vec![ShapedArray { shape: lhs.shape.clone(), dtype: lhs.dtype }]
        },
        Primitive::Neg(operand) => {
            vec![operand.clone()]
        },
        Primitive::BroadcastInDim { operand, shape, .. } => {
            vec![ShapedArray { shape: shape.clone(), dtype: operand.dtype }]
        },
        Primitive::ReduceSum { operand, axes } => {
            let mut reduced = vec![false; operand.shape.len()];
            for &axis in axes {
                reduced[axis] = true;
            }
            let shape = (0..operand.shape.len()).filter(|&dim| !reduced[dim]).map(|dim| operand.shape[dim]).collect();
            vec![ShapedArray { shape, dtype: operand.dtype }]
        }
    }
}

pub(crate) fn assert_binop_aval(op_name: &'static str, lhs: &ShapedArray, rhs: &ShapedArray) {
    assert_eq!(lhs.dtype, rhs.dtype, "aval_eval: dtype mismatch in `{op_name}`: lhs: {:?}, rhs: {:?}", lhs.dtype, rhs.dtype);
    assert_eq!(lhs.shape, rhs.shape, "aval_eval: shape mismatch in `{op_name}`: lhs: {:?}, rhs: {:?}", lhs.shape, rhs.shape);
}