//! array module

mod array;
mod storage;
mod scalar;
mod ops;

pub(crate) mod utils;
pub(crate) use array::Array;
pub(crate) use scalar::Scalar;