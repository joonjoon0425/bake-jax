//! `Tree` structure trait
//! - equals the pytree structure of jax
pub use bake_jax_macros::Tree;

use crate::tensor::Tensor;
/// tree structure
pub trait Tree {
    /// the structure of `Tree`
    type Structure: PartialEq + std::fmt::Debug;
    /// flatten itself and turn it into vector of `Tensor`, writing it in given `&mut Vec`, and returns structure
    /// - this function can be called alone, but has wrapper function `tree_flatten` which allocates `Vec` automatically
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure;
    /// take the vector of `Tensor` and restucture it like `self`
    /// - this function can be called alone, but has wrapper function `tree_unflatten` which checks the leftover length
    fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self;
}

/// flatten the given tree into `Vec<Tensor>`
/// # Return
/// - returns a tuple of flattened `tree` and the structure of `tree`
pub fn tree_flatten<T: Tree>(tree: T) -> (Vec<Tensor>, T::Structure) {
    let mut leaves = vec![];
    let structure = tree.flatten(&mut leaves);
    (leaves, structure)
}

/// unflatten the given `Vec<Tensor>`
/// # Return
/// - returns an unflattened `leaves`
/// # Panics
/// - when the given `leaves` does not matches the `structure`
pub fn tree_unflatten<T: Tree>(structure: &T::Structure, leaves: Vec<Tensor>) -> T {
    let mut leaves_iter = leaves.into_iter();
    let unflattened = T::unflatten(structure, &mut leaves_iter);
    assert!(leaves_iter.len() == 0, "tree_unflatten::<{}>: the number of Tensor is more than required", std::any::type_name::<T>());
    unflattened
}

fn flatten_msg<T: Tree>() -> String {
    format!("<{} as Tree>::unflatten: the number of Tensor is less than required", std::any::type_name::<T>())
}

// implementations
impl Tree for Tensor {
    type Structure = ();
    
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
        leaves.push(self);
    }
    
    fn unflatten(_structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
        flattened.next().expect(&flatten_msg::<Self>())
    }
}

impl<T: Tree> Tree for Vec<T> {
    type Structure = Vec<T::Structure>;

    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
        self.into_iter().map(|tree| { tree.flatten(leaves) }).collect()
    }

    fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
        structure.iter().map(|st| T::unflatten(st, flattened)).collect()
    }
}

impl<T: Tree> Tree for Option<T> {
    type Structure = Option<T::Structure>;

    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
        match self {
            Some(tree) => Some(tree.flatten(leaves)),
            None => None,
        }
    }

    fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
        match structure {
            Some(structure) => Some(<T as Tree>::unflatten(structure, flattened)),
            None => None,
        }
    }
}

macro_rules! impl_tree_tuple {
    ($($T:ident),+) => {
        impl<$($T: Tree,)+> Tree for ($($T,)+) {
            type Structure = ($($T::Structure,)+);

            fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
                #[allow(non_snake_case)]
                let ($($T,)+) = self;
                ($($T.flatten(leaves),)+)
            }

            fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
                #[allow(non_snake_case)]
                let ($($T,)+) = structure;
                ($($T::unflatten($T, flattened),)+)
            }
        }
    };
}

impl_tree_tuple!(A, B);
impl_tree_tuple!(A, B, C);
impl_tree_tuple!(A, B, C, D);
impl_tree_tuple!(A, B, C, D, E);
impl_tree_tuple!(A, B, C, D, E, F);
impl_tree_tuple!(A, B, C, D, E, F, G);
impl_tree_tuple!(A, B, C, D, E, F, G, H);
impl_tree_tuple!(A, B, C, D, E, F, G, H, I);
impl_tree_tuple!(A, B, C, D, E, F, G, H, I, J);
impl_tree_tuple!(A, B, C, D, E, F, G, H, I, J, K);