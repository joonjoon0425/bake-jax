use crate::tensor::Tensor;
use super::bind;
use crate::primitive::Primitive;

pub(crate) fn add(lhs: &Tensor, rhs: &Tensor) -> Tensor { bind(Primitive::Add(lhs.clone(), rhs.clone())) }
pub(crate) fn sub(lhs: &Tensor, rhs: &Tensor) -> Tensor { bind(Primitive::Sub(lhs.clone(), rhs.clone())) }
pub(crate) fn mul(lhs: &Tensor, rhs: &Tensor) -> Tensor { bind(Primitive::Mul(lhs.clone(), rhs.clone())) }

pub(crate) fn neg(operand: &Tensor) -> Tensor { bind(Primitive::Neg(operand.clone())) }
pub(crate) fn broadcast_in_dim(operand: &Tensor, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Tensor { bind(Primitive::BroadcastInDim { operand: operand.clone(), shape, broadcast_dimensions }) }

macro_rules! std_ops_impl {
    ($trait:ident, $trait_func:ident, $func:path) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: &Tensor) -> Self::Output {
                $func(self, rhs)
            }
        }

        impl std::ops::$trait<Tensor> for &Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: Tensor) -> Self::Output {
                $func(self, &rhs)
            }
        }

        impl std::ops::$trait<&Tensor> for Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: &Tensor) -> Self::Output {
                $func(&self, rhs)
            }
        }

        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: Tensor) -> Self::Output {
                $func(&self, &rhs)
            }
        }
    };
}

std_ops_impl!(Add, add, add);
std_ops_impl!(Sub, sub, sub);
std_ops_impl!(Mul, mul, mul);

impl std::ops::Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Self::Output {
        neg(&self)
    }
}

impl std::ops::Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Self::Output {
        neg(self)
    }
}

impl Tensor {
    /// broadcast along given shape and dimensions
    /// - for specific semantics, see https://openxla.org/stablehlo/spec#broadcast_in_dim
    pub fn broadcast_in_dim(&self, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Tensor { broadcast_in_dim(self, shape, broadcast_dimensions) }
}