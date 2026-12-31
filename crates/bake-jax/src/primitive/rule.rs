//! shape and dtype rules for primitives

use crate::tensor::DType;

/// check if two shapes equals
pub fn assert_shape_eq(lhs: &[usize], rhs: &[usize], op_name: &'static str) {
    assert_eq!(lhs, rhs, "assert_shape_eq: shape mismatch in {op_name}: lhs: {:?}, rhs: {:?}", lhs, rhs);
}
/// check if dtype is floating type
pub fn assert_float_dtype(operand: DType) {
    match operand {
        DType::F64 => {},
        _ => panic!()
    }
}
/// check dtype for `add`
pub fn assert_add_dtype(lhs: DType, rhs: DType) { assert_eq!(lhs, rhs, "assert_add_dtype: dtype mismatch: lhs: {:?}, rhs {:?}", lhs, rhs) }
/// check dtype for `mul`
pub fn assert_mul_dtype(lhs: DType, rhs: DType) { assert_eq!(lhs, rhs, "assert_mul_dtype: dtype mismatch: lhs: {:?}, rhs {:?}", lhs, rhs) }
/// check dtype for `sub`
pub fn assert_sub_dtype(lhs: DType, rhs: DType) {
    match (lhs, rhs) {
        (DType::Bool, _) => panic!("assert_sub_dtype: lhs has dtype {:?} which is not allowed", lhs),
        (_, DType::Bool) => panic!("assert_sub_dtype: rhs has dtype {:?} which is not allowed", rhs),
        _ => {},
    }
    assert_eq!(lhs, rhs, "assert_sub_dtype: dtype mismatch: lhs: {:?}, rhs {:?}", lhs, rhs)
}
/// check dtype for `neg`
pub fn assert_neg_dtype(operand: DType) { 
    match operand {
        DType::Bool => panic!("assert_neg_dtype: operand has dtype {:?} which is not allowed", operand),
        _ => {}
    }
}
/// check dtype for ord operations
pub fn assert_ord_dtype(lhs: DType, rhs: DType) {
    match (lhs, rhs) {
        (DType::Bool, _) => panic!("assert_ord_dtype: lhs has dtype {:?} which is not allowed", lhs),
        (_, DType::Bool) => panic!("assert_ord_dtype: rhs has dtype {:?} which is not allowed", rhs),
        _ => {},
    }
    assert_eq!(lhs, rhs, "assert_ord_dtype: dtype mismatch: lhs: {:?}, rhs {:?}", lhs, rhs)
}
/// check dtype for equal operations
pub fn assert_eq_dtype(lhs: DType, rhs: DType) {
    assert_eq!(lhs, rhs, "assert_eq_dtype: dtype mismatch: lhs: {:?}, rhs {:?}", lhs, rhs)
}
/// check dtype for binary logical operations
pub fn assert_bin_logical_dtype(lhs: DType, rhs: DType) {
    match (lhs, rhs) {
        (DType::Bool, DType::Bool) => {},
        _ => panic!("assert_bin_logical_dtype: lhs dtype {:?}, rhs dtype {:?} which is not allowed", lhs, rhs),
    }
}
/// check dtype for unary logical operations
pub fn assert_unary_logical_dtype(operand: DType) { 
    match operand {
        DType::Bool => {},
        _ => panic!("assert_unary_logical_dtype: operand has dtype {:?} which is not allowed", operand),
    }
}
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
/// - tuple of reduced shape and boolean vector for reduced dimensions
/// - the boolean vector has length equal to `operand_shape`, and satisfies following conditions
///     - `b[i] = true`, then `i`-th dimension of `operand_shape` is reduced
///     - `b[i] = false`, then `i`-th dimension of `operand_shape` is not reduced
pub fn assert_reduction(operand_shape: &[usize], axes: &[usize]) -> (Vec<usize>, Vec<bool>) {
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
    (shape, reduced)
}
/// check constraints for `broadcast_in_dim`
pub fn assert_broadcast_in_dim(operand_shape: &[usize], shape: &[usize], broadcast_dimensions: &[usize]) {
    // C2
    assert_eq!(operand_shape.len(), broadcast_dimensions.len(), "broadcast_in_dim: operand rank and broadcast_dimensions length mismatch");
    let mut seen = vec![false; shape.len()];
    for (&n, &d) in operand_shape.iter().zip(broadcast_dimensions) {
        // C3, C4, C5
        assert!(d < shape.len(), "broadcast_in_dim: dimension {d} out of range for rank {}", shape.len());
        assert!(!seen[d], "broadcast_in_dim: dimension {d} is not unique");
        assert!(n == 1 || n == shape[d], "broadcast_in_dim: cannot broadcast size {n} to size {}", shape[d]);
        seen[d] = true;
    }
}