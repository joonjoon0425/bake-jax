use crate::tensor::aval::ShapedArray;
use crate::tensor::dtype::DType;
use super::layout::Layout;
use super::storage::Storage;
use super::scalar::{Scalar, ScalarValue};
use super::utils::*;

/// concrete array type
/// - users won't use this
#[derive(Debug, Clone)]
pub struct Array {
    pub(crate) storage: Storage,
    pub(crate) layout: Layout,
}

/// construction
impl Array {
    /// create `Array` from vector
    pub fn from_vec<S: Scalar>(data: Vec<S>, shape: Vec<usize>) -> Self {
        assert_eq!(data.len(), numel(&shape), "data length and shape mismatch");
        let layout = Layout::new_contiguous(shape);
        let storage = S::as_storage(data);
        Self {
            storage,
            layout,
        }
    }

    pub(crate) fn from_storage(storage: Storage, shape: Vec<usize>, stride: Vec<usize>, offset: usize) -> Self {
        assert_eq!(shape.len(), stride.len(), "Array::from_storage: shape and stride length mismatch");
        assert!(
            numel(&shape) == 0
            ||
            offset + stride.iter().zip(shape.iter()).map(|(&st, &sh)| (sh - 1) * st).sum::<usize>() < storage.len(),
            "Array::from_storage: offset out of range"
        );

        let layout = Layout::new(shape, stride, offset);
        Self {
            storage,
            layout,
        }
    }

    /// create `Array` filled with zero
    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        let numel = numel(&shape);
        match dtype {
            DType::Bool => Array::from_vec(vec![false; numel], shape),
            DType::I64 => Array::from_vec(vec![0; numel], shape),
            DType::F64 => Array::from_vec(vec![0.; numel], shape),
        }
    }

    /// create array filled with one
    pub fn ones(shape: Vec<usize>, dtype: DType) -> Self {
        let numel = numel(&shape);
        match dtype {
            DType::Bool => Array::from_vec(vec![true; numel], shape),
            DType::I64 => Array::from_vec(vec![1; numel], shape),
            DType::F64 => Array::from_vec(vec![1.; numel], shape),
        }
    }

    /// create array filled with given value
    pub fn full<S: Scalar>(shape: Vec<usize>, value: S) -> Self {
        let numel = numel(&shape);
        let data = vec![value; numel];
        Array::from_vec(data, shape)
    }

    /// create array filled with zeros
    /// - same shape and device as given array
    pub fn zeros_like(array: &Array) -> Self {
        Array::zeros(array.shape().to_vec(), array.dtype())
    }

    /// create array filled with ones
    /// - same shape and device as given array
    pub fn ones_like(array: &Array) -> Self {
        Array::ones(array.shape().to_vec(), array.dtype())
    }

    /// create array filled with given value
    /// - same shape and device as given array
    /// - promotes the value to given array dtype
    pub fn full_like<S: Scalar>(array: &Array, value: S) -> Self {
        let shape = array.shape().to_vec();
        let value = value.into_scalar_value();
        let value = value.cast(array.dtype());
        match value {
            ScalarValue::Bool(value) => Array::full(shape, value),
            ScalarValue::I64(value) => Array::full(shape, value),
            ScalarValue::F64(value) => Array::full(shape, value)
        }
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

impl Array {
    /// return the shape array
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }
    /// return the dtype of array
    pub fn dtype(&self) -> DType {
        match &self.storage {
            Storage::Bool(_) => DType::Bool,
            Storage::I64(_) => DType::I64,
            Storage::F64(_) => DType::F64,
        }
    }

    pub(crate) fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn stride(&self) -> &[usize] {
        self.layout.stride()
    }

    pub fn offset(&self) -> usize {
        self.layout.offset()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(crate) fn aval(&self) -> ShapedArray {
        ShapedArray { shape: self.shape().to_vec(), dtype: self.dtype() }
    }
}

#[cfg(test)]
mod tests {
    use crate::array::Array;

    #[test]
    #[should_panic]
    fn shape_data_mismatch() {
        let _ = Array::from_vec::<i64>(vec![], vec![1, 2]);
    }
}