//! array without specific value

use crate::tensor::dtype::DType;

/// array without concrete values
#[derive(Debug, Clone)]
pub struct ShapedArray {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}