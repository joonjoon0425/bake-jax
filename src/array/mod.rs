//! array module

mod array;
mod dtype;
mod storage;
mod scalar;
mod ops;

pub(crate) mod utils;

pub use array::Array;
pub use dtype::DType;