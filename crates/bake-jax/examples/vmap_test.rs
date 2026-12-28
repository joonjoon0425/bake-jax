use bake_jax::prelude::*;

fn main() {
    let t = Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], vec![3, 2]);
    let add_1_vmap = vmap(add_1, Axes::Each(Some(0)));
    let t = add_1_vmap(t);
    println!("{t:?}")
}

fn add_1(operand: Tensor) -> Tensor {
    operand + Tensor::from_vec(vec![1], vec![]).broadcast_in_dim(vec![2], vec![])
}