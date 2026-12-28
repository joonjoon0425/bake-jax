//! array module

pub(crate) mod array;
pub(crate) mod layout;
pub(crate) mod storage;
pub(crate) mod scalar;
mod kernel;
mod primitive_impl;
pub(crate) mod odometer;
pub(crate) mod utils;

pub(crate) use array::Array;
pub(crate) use scalar::Scalar;