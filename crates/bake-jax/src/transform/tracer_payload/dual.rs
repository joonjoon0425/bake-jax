use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub struct Dual {
    pub(crate) primal: Tensor,
    pub(crate) tangent: Option<Tensor>,
}