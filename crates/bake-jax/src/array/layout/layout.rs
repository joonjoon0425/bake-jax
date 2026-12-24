//! array layout struct

use crate::array::utils::contiguous_stride;

#[derive(Debug, Clone)]
pub struct Layout {
    shape: Vec<usize>,
    stride: Vec<usize>,
    offset: usize,
}

impl Layout {
    pub fn new_contiguous(shape: Vec<usize>) -> Self {
        let stride = contiguous_stride(&shape);
        let offset = 0;
        Self { shape, stride, offset }
    }
    
    pub fn new(shape: Vec<usize>, stride: Vec<usize>, offset: usize) -> Self {
        assert_eq!(shape.len(), stride.len(), "Layout::new: shape and stride length mismatch");
        Self { shape, stride, offset }
    }
    pub fn shape(&self) -> &[usize] { &self.shape }
    pub fn stride(&self) -> &[usize] { &self.stride }
    pub fn offset(&self) -> usize { self.offset }
}