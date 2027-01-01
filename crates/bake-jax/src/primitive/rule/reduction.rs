//! primitive constraints and rules for reduction operations

use crate::tensor::DType;

/// check dtype for `reduce_sum`
pub fn assert_reduce_sum_dtype(operand: DType) {
    match operand {
        DType::Bool => panic!("assert_reduce_sum_dtype: operand has dtype {:?} which is not allowed", operand),
        _ => {}
    }
}
/// check dtype for `reduce_prod`
pub fn assert_reduce_prod_dtype(operand: DType) {
    match operand {
        DType::Bool => panic!("assert_reduce_prod_dtype: operand has dtype {:?} which is not allowed", operand),
        _ => {}
    }
}
/// check constraints for reduction operations
/// # Returns
/// - shape after reduction
pub fn assert_reduction(operand_shape: &[usize], axes: &[usize]) -> Vec<usize> {
    let rank = operand_shape.len();
    let mut reduced = vec![false; rank];
    for &dim in axes {
        assert!(dim < rank, "assert_reduction: dimensions given as axes should be smaller than rank of the shape");
        if reduced[dim] {
            panic!("assert_reduction: dimensions given as axes must be all unique");
        } else {
            reduced[dim] = true
        }
    }
    let shape = (0..operand_shape.len()).filter(|&dim| !reduced[dim]).map(|dim| operand_shape[dim]).collect();
    shape
}