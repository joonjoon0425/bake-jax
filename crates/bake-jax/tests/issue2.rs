//! # issue 2
use bake_jax::prelude::*;

#[derive(Debug, Clone, Tree)]
struct Node { value: Tensor, children: Vec<Node> }

#[derive(Tree)]
struct Generic<T: Tree> { t: T }

#[allow(unused)]
#[derive(Tree)]
struct Generic2<T: TestTrait>
where T::A: Tree
{
    t: T::A,
}

#[test]
fn issue_2() {
    let leaf = Node { value: Tensor::from_vec(vec!(1.0), vec!()), children: vec!() };
    let root = Node { value: Tensor::from_vec(vec!(2.0), vec!()), children: vec!(leaf) };
    let (leaves, _) = tree_flatten(root);
    println!("{}", leaves.len());

    let generic = Generic { t: Node { value: Tensor::from_vec(vec!(1.0), vec!()), children: vec!() } };
    let (leaves, _) = tree_flatten(generic);
    println!("{}", leaves.len());
}

trait TestTrait {
    type A;
}