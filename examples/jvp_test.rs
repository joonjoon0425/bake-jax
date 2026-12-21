use bake_jax::tensor::Tensor;
use bake_jax::transform::jvp;

pub fn polynomial_double(t: Tensor) -> Tensor {
    polynomial(t.clone()) * polynomial(t)
}

pub fn polynomial(t: Tensor) -> Tensor {
    &t * &t * &t + &t + &t
}

pub fn main() {
    let primal = Tensor::from_vec(vec![1.], vec![]);
    let tangent = Some(Tensor::from_vec(vec![1.], vec![]));
    let slope = jvp(polynomial_double, primal, tangent);

    println!("slope: {slope:?}");
}