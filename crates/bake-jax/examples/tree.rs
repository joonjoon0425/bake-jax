use std::fmt::Debug;

use bake_jax::prelude::*;

fn main() {
    let tst = TestStruct {
        w: Tensor::from_vec(vec![1, 2, 3], vec![3]),
        b: Tensor::from_vec(vec![1], vec![]),
    };
    let (flat, st) = tree_flatten(tst);
    println!("flattened: {flat:?}, structure: {st:?}");
    let unflat = tree_unflatten::<TestStruct<Tensor>>(&st, flat);

    println!("unflattened: {unflat:?}");
}

#[derive(Debug, Clone, Tree)]
pub struct TestStruct<T: Tree>  {
    w: T,
    b: T,
}

pub struct A;

impl Debug for A {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&format!("A"))
    }
}