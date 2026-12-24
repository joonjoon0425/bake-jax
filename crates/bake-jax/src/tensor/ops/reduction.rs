//! reduction operations
use crate::tensor::bind;
use crate::tensor::Tensor;
use crate::primitive::Primitive;

pub(crate) fn reduce_sum(operand: Tensor, axes: Vec<usize>) -> Tensor { bind(Primitive::ReduceSum { operand, axes }) }

/// trait for reduction operations of `Tensor`
/// - reduced axes are removed after reduction
pub trait TensorReductionOps: Into<Tensor> + Sized {
    /// reduce along given axes
    fn reduce_sum(self, axes: Vec<usize>) -> Tensor {
        reduce_sum(self.into(), axes)
    }
}

impl<IntoTensor: Into<Tensor> + Sized> TensorReductionOps for IntoTensor {}