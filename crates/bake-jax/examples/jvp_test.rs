use bake_jax::prelude::*;

// x^2 + y
pub fn multi_var(args: (Tensor, Tensor)) -> Tensor {
    let (x, y) = args;
    &x * &x + y
}

pub fn main() {
    let x = Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]);
    let y = Tensor::from_vec(vec![-1., -2., 3., 4.], vec![2, 2]);

    let dx = Tensor::from_vec(vec![1., 1., 1., 1.], vec![2, 2]);
    let dy = Tensor::from_vec(vec![1., 1., 1., 1.], vec![2, 2]);

    let (val, grad) = jvp(multi_var, (x, y), (dx, dy));
    
    let t1 = Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]);
    let t2 = Tensor::from_vec(vec![-1., 3., -4., 3.], vec![2, 2]);

    let sum = t1 + t2;

    println!("val: {val:?}");
    println!("grad: {grad:?}");
    println!("sum: {sum:?}");
}