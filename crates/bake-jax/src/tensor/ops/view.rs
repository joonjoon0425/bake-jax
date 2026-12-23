//! view operations
use crate::tensor::bind;
use crate::tensor::Tensor;
use crate::primitive::Primitive;

pub(crate) fn broadcast_in_dim(operand: Tensor, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Tensor { bind(Primitive::BroadcastInDim { operand, shape, broadcast_dimensions }) }

/// trait for view operations of `Tensor`
pub trait TensorViewOps: Into<Tensor> + Sized {
    /// broadcast along given shape and dimensions
    /// - for specific semantics, see https://openxla.org/stablehlo/spec#broadcast_in_dim
    fn broadcast_in_dim(self, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Tensor {
        broadcast_in_dim(self.into(), shape, broadcast_dimensions)
    }
}

impl<IntoTensor: Into<Tensor> + Sized> TensorViewOps for IntoTensor {}