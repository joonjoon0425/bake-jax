use std::rc::Rc;

use crate::tensor::aval::{AbstractValue, ShapedArray};
use crate::tensor::dtype::DType;
use super::layout::Layout;
use super::storage::Storage;
use super::scalar::{Scalar, ScalarValue};
use super::utils::*;

/// concrete array type
/// - users won't use this
#[derive(Debug, Clone)]
pub struct Array {
    pub(crate) storage: Rc<Storage>,
    pub(crate) layout: Layout,
}

/// construction
impl Array {
    /// create `Array` from vector
    pub fn from_vec<S: Scalar>(data: Vec<S>, shape: Vec<usize>) -> Self {
        assert_eq!(data.len(), numel(&shape), "data length and shape mismatch");
        let layout = Layout::new_contiguous(shape);
        let storage = Rc::new(S::into_storage(data));
        Self {
            storage,
            layout,
        }
    }

    pub(crate) fn from_storage(storage: Rc<Storage>, layout: Layout) -> Self {
        assert_eq!(layout.shape().len(), layout.stride().len(), "Array::from_storage: shape and stride length mismatch");
        assert!(
            numel(layout.shape()) == 0
            ||
            layout.offset() + layout.stride().iter().zip(layout.shape().iter()).map(|(&st, &sh)| (sh - 1) * st).sum::<usize>() < storage.len(),
            "Array::from_storage: offset out of range"
        );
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
    /// - same shape and device as given `ShapedArray`
    pub fn zeros_like(aval: ShapedArray) -> Self {
        Array::zeros(aval.shape, aval.dtype)
    }

    /// create array filled with ones
    /// - same shape and device as given `ShapedArray`
    pub fn ones_like(aval: ShapedArray) -> Self {
        Array::ones(aval.shape, aval.dtype)
    }

    /// create array filled with given value
    /// - same shape and device as given `ShapedArray`
    /// - promotes the value to given array dtype
    pub fn full_like<S: Scalar>(aval: ShapedArray, value: S) -> Self {
        let shape = aval.shape;
        let value = value.into_scalar_value();
        let value = value.cast(aval.dtype);
        match value {
            ScalarValue::Bool(value) => Array::full(shape, value),
            ScalarValue::I64(value) => Array::full(shape, value),
            ScalarValue::F64(value) => Array::full(shape, value)
        }
    }

    /// check if tensor is contiguous
    pub fn is_contiguous(&self) -> bool {
        self.layout().is_contiguous()
    }
}

impl Array {
    /// return the shape array
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }
    /// return the dtype of array
    pub fn dtype(&self) -> DType {
        match &*self.storage {
            Storage::Bool(_) => DType::Bool,
            Storage::I64(_) => DType::I64,
            Storage::F64(_) => DType::F64,
        }
    }

    pub(crate) fn storage(&self) -> &Rc<Storage> {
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

impl AbstractValue for Array {
    fn shape(&self) -> &[usize] {
        self.shape()
    }

    fn dtype(&self) -> DType {
        self.dtype()
    }
}

impl AbstractValue for &Array {
    fn shape(&self) -> &[usize] {
        (*self).shape()
    }

    fn dtype(&self) -> DType {
        (*self).dtype()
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