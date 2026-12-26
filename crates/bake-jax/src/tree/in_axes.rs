//! axes enum

use super::Tree;

/// convenient axes enum for `vmap`
pub enum InAxes<T: Tree> {
    /// apply same batch dimension to all elements in tree
    All(Option<usize>),
    /// apply batch dimension each
    Each(T::Axes),
}