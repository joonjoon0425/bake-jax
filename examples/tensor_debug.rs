use bake_jax::tensor::Tensor;

pub fn main() {
    let tensor1 = Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]);
    let tensor2 = Tensor::from_vec(vec![4., 2., 1., 3.], vec![2, 2]);
    let tensor3 = Tensor::zeros_like(&tensor2);
    let tensor4 = Tensor::full_like(&tensor3, 3);

    let array_sum = &tensor1 + &tensor2;
    let array_mul = &tensor1 * &tensor2;

    println!("{tensor1:?}");
    println!("{tensor2:?}");
    println!("{tensor3:?}");
    println!("{tensor4:?}");
    println!("array1 + array2 = {array_sum:?}");
    println!("array1 * array2 = {array_mul:?}");
}