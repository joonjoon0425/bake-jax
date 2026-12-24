//! tensors for `bake-jax`

mod tensor;
mod ops;
pub(crate) mod dtype;
pub(crate) mod tracer;
pub(crate) mod aval;

pub use tensor::Tensor;
pub use dtype::DType;
pub use ops::{TensorReductionOps, TensorViewOps};

pub(crate) use tensor::*;