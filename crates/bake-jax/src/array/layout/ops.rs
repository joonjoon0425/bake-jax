//! layout operations

use crate::array::layout::Layout;
use crate::array::utils::contiguous_stride;
use crate::primitive::rule::assert_broadcast_in_dim;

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