use bake_jax::array::Array;


pub fn main() {
    let array1 = Array::from_vec(vec![1., 2., 3., 4.], vec![2, 2]);
    let array2 = Array::from_vec(vec![4., 2., 1., 3.], vec![2, 2]);
    let array3 = Array::zeros_like(&array2);
    let array4 = Array::full_like(&array3, 3);

    let array_sum = array1.add(&array2);
    let array_mul = array1.mul(&array2);
    let array_lt = array1.lt(&array2);
    let array_eq = array1.eq(&array2);

    println!("{array1:?}");
    println!("{array2:?}");
    println!("{array3:?}");
    println!("{array4:?}");
    println!("array1 + array2 = {array_sum:?}");
    println!("array1 * array2 = {array_mul:?}");
    println!("array1 < array2 = {array_lt:?}");
    println!("array1 == array2 = {array_eq:?}");
}