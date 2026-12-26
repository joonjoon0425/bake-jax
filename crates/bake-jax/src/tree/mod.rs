//! `Tree` structure trait
//! - equals the pytree structure of jax

mod tree;
mod in_axes;

pub use bake_jax_macros::Tree;
pub use tree::{Tree, tree_flatten, tree_unflatten, tree_flatten_axes};
pub use in_axes::InAxes;