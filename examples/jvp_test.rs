use bake_jax::tensor::Tensor;
use bake_jax::transform::jvp;

pub fn derivative(f: impl Fn(Tensor) -> Tensor, x: Tensor) -> Tensor {
    let tangent = Some(Tensor::ones_like(&x));
    let (_, tangent) = jvp(f, x, tangent);
    tangent
}

pub fn n_derivative(n: usize, f: impl Fn(Tensor) -> Tensor + Clone, x: Tensor) -> Tensor {
    if n == 0 {
        f(x)
    } else {
        derivative(|x| n_derivative(n - 1, f.clone(), x), x)
    }
}

pub fn polynomial(t: Tensor) -> Tensor {
    derivative(|x| &x * &t, t.clone())
}

pub fn main() {
    let primal = Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]);
    
    let grad = n_derivative(1, polynomial, primal);
    
    let t1 = Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]);
    let t2 = Tensor::from_vec(vec![-1., 3., -4., 3.], vec![2, 2]);

    let sum = t1 + t2;

    println!("grad: {grad:?}");
    println!("sum: {sum:?}");
}