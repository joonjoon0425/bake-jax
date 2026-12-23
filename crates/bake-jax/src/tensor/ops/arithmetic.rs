//! arithmetic operations
use crate::tensor::bind;
use crate::tensor::Tensor;
use crate::primitive::Primitive;

pub(crate) fn add(lhs: Tensor, rhs: Tensor) -> Tensor { bind(Primitive::Add(lhs, rhs)) }
pub(crate) fn sub(lhs: Tensor, rhs: Tensor) -> Tensor { bind(Primitive::Sub(lhs, rhs)) }
pub(crate) fn mul(lhs: Tensor, rhs: Tensor) -> Tensor { bind(Primitive::Mul(lhs, rhs)) }

pub(crate) fn neg(operand: Tensor) -> Tensor { bind(Primitive::Neg(operand)) }

macro_rules! std_ops_impl {
    ($trait:ident, $trait_func:ident, $func:path) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: &Tensor) -> Self::Output {
                $func(self.clone(), rhs.clone())
            }
        }

        impl std::ops::$trait<Tensor> for &Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: Tensor) -> Self::Output {
                $func(self.clone(), rhs)
            }
        }

        impl std::ops::$trait<&Tensor> for Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: &Tensor) -> Self::Output {
                $func(self, rhs.clone())
            }
        }

        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;

            fn $trait_func(self, rhs: Tensor) -> Self::Output {
                $func(self, rhs)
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
        neg(self)
    }
}

impl std::ops::Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Self::Output {
        neg(self.clone())
    }
}