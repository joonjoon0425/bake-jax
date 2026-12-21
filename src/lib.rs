//! `bake-jax`: jax-like, minimal deep learning library
//! - without `compile`, works eagerly
//! - the network layer will be styled as `julia`'s `Lux`
#![warn(missing_docs)]

pub mod array;
pub mod dtype;
pub mod ops;
pub mod shaped_array;
pub mod tracer;
pub mod tensor;
pub mod transform;

pub extern crate self as bake_jax;