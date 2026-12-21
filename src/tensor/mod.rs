//! tensors for `bake-jax`

mod tensor;
pub(crate) mod ops;
pub(crate) mod dtype;
pub(crate) mod tracer;
pub(crate) mod r#abstract;
pub(crate) mod concrete;

pub use tensor::Tensor;
pub use dtype::DType;

pub(crate) use tensor::*;