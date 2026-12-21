use crate::tensor::Tensor;
use super::bind;
use crate::ops::Op;

pub(crate) fn add(lhs: &Tensor, rhs: &Tensor) -> Tensor { bind(Op::Add(lhs.clone(), rhs.clone())) }
pub(crate) fn mul(lhs: &Tensor, rhs: &Tensor) -> Tensor { bind(Op::Mul(lhs.clone(), rhs.clone())) }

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
std_ops_impl!(Mul, mul, mul);