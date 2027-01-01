//! primitive constraints and rules for view operations

/// check if the shape equals
pub fn assert_shape_eq(lhs: &[usize], rhs: &[usize], op_name: &'static str) {
    assert_eq!(lhs, rhs, "{}: shape mismatch: lhs: {:?}, rhs: {:?}", op_name, lhs, rhs);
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