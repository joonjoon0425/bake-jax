//! layout operations

use crate::array::{layout::Layout, utils::contiguous_stride};

/// panics if the arguments violate the constraints of `stablehlo.broadcast_in_dim`
pub(crate) fn assert_broadcast_in_dim(operand_shape: &[usize], shape: &[usize], broadcast_dimensions: &[usize]) {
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

impl Layout {
    pub fn broadcast_in_dim(&self, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Layout {
        assert_broadcast_in_dim(self.shape(), &shape, &broadcast_dimensions);
        let original_stride = self.stride();
        let mut result_stride = vec![0; shape.len()];
        for (i, (&src_shape, target_dim)) in self.shape().iter().zip(broadcast_dimensions.into_iter()).enumerate() {
            if src_shape == shape[target_dim] {
                // shape equals
                result_stride[target_dim] = original_stride[i];
            } else {
                // src_shape == 1
                result_stride[target_dim] = 0;
            }
        }
        Layout::new(shape, result_stride, self.offset())
    }
    /// check if tensor is contiguous
    pub fn is_contiguous(&self) -> bool {
        if self.offset() != 0 {
            false
        } else {
            let contig_stride = contiguous_stride(self.shape());
            contig_stride == self.stride()
        }
    }
}