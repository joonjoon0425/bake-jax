//! array module

mod array;
pub(crate) mod storage;
mod scalar;
mod kernel;

pub(crate) mod utils;
pub(crate) use array::Array;
pub(crate) use scalar::Scalar;