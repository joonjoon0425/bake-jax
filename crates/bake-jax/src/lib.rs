//! # `bake-jax`: jax-like, minimal deep learning library
//! - without `compile`, works eagerly
//! - the network layer will be styled as `julia`'s `Lux`
#![warn(missing_docs)]
pub mod array;
pub mod ir;
pub mod primitive;
pub mod tensor;
pub mod transform;
pub mod tree;

pub extern crate self as bake_jax;
/// prelude module for easy use of `bake-jax`
pub mod prelude {
    pub use bake_jax::tensor::{Tensor, DType, TensorReductionOps, TensorViewOps};
    pub use bake_jax::transform::{jvp, vmap, record};
    pub use bake_jax::ir::term::program::program_into_fn;
    pub use bake_jax::tree::{Tree, tree_flatten, tree_unflatten, tree_flatten_axes, Axes};
}