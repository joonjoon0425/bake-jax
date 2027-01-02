use bake_jax::prelude::*;

fn mul_const(x: Tensor) -> Tensor {
    let c = Tensor::from_vec(vec![2.], vec![]);
    c * x
}

fn main() {
    let input = Tensor::from_vec(vec![1.], vec![]);
    let (program, consts, st) = record(mul_const, input);
    println!("recorded program:\n{program}");
    let program_fn = program_into_fn(program, consts);
    let other_input = Tensor::from_vec(vec![2.], vec![]);
    let output = program_fn(vec![other_input.clone()]);
    let output = tree_unflatten::<Tensor>(&st, output);
    println!("\ninput: {:?}\noutput: {:?}", other_input, output);
}