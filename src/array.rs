#[derive(Debug, Clone)]
pub struct Array {
    pub(crate) storage: Storage,
    pub(crate) shape: Vec<usize>,
    pub(crate) stride: Vec<usize>,
}

/// construction
impl Array {
    pub fn from_vec<S: Scalar>(data: Vec<S>, shape: Vec<usize>) -> Self {
        assert_eq!(data.len(), numel(&shape), "data length and shape mismatch");
        let stride = contiguous_stride(&shape);
        let storage = S::as_storage(data);
        Self {
            shape,
            storage,
            stride,
        }
    }

    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        let numel = numel(&shape);
        match dtype {
            DType::Bool => Array::from_vec(vec![false; numel], shape),
            DType::I64 => Array::from_vec(vec![0; numel], shape),
            DType::F64 => Array::from_vec(vec![0.; numel], shape),
        }
    }

    pub fn ones(shape: Vec<usize>, dtype: DType) -> Self {
        let numel = numel(&shape);
        match dtype {
            DType::Bool => Array::from_vec(vec![true; numel], shape),
            DType::I64 => Array::from_vec(vec![1; numel], shape),
            DType::F64 => Array::from_vec(vec![1.; numel], shape),
        }
    }

    pub fn full<S: Scalar>(shape: Vec<usize>, value: S) -> Self {
        let numel = numel(&shape);
        let data = vec![value; numel];
        Array::from_vec(data, shape)
    }

    pub fn zeros_like(array: &Array) -> Self {
        Array::zeros(array.shape(), array.dtype())
    }

    pub fn ones_like(array: &Array) -> Self {
        Array::ones(array.shape(), array.dtype())
    }

    pub fn full_like<S: Scalar>(array: &Array, value: S) -> Self {
        let shape = array.shape();
        let value = value.into_scalar_value();
        let value = value.cast(array.dtype());
        match value {
            ScalarValue::Bool(value) => Array::full(shape, value),
            ScalarValue::I64(value) => Array::full(shape, value),
            ScalarValue::F64(value) => Array::full(shape, value)
        }
    }
}

impl Array {
    pub fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    pub fn dtype(&self) -> DType {
        match &self.storage {
            Storage::Bool(_) => DType::Bool,
            Storage::I64(_) => DType::I64,
            Storage::F64(_) => DType::F64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bool,
    I64,
    F64
}

#[derive(Debug, Clone)]
pub enum Storage {
    Bool(Vec<bool>),
    I64(Vec<i64>),
    F64(Vec<f64>)
}

fn contiguous_stride(shape: &[usize]) -> Vec<usize> {
    let mut d = 1;
    let mut stride = shape.to_vec();
    for s in stride.iter_mut().rev() {
        let tmp = *s;
        *s = d;
        d *= tmp;
    }
    stride
}

fn numel(shape: &[usize]) -> usize {
    if shape.len() == 0 {
        1
    } else {
        shape.iter().product()
    }
}

pub trait Scalar: Sized + Clone + Copy + PartialEq {
    fn dtype() -> DType;
    fn as_storage(data: Vec<Self>) -> Storage;
    fn into_scalar_value(self) -> ScalarValue;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarValue {
    Bool(bool),
    I64(i64),
    F64(f64),
}

impl ScalarValue {
    pub fn cast(self, dtype: DType) -> ScalarValue {
        match (self, dtype) {
            (ScalarValue::Bool(v), DType::Bool) => ScalarValue::Bool(v),
            (ScalarValue::Bool(v), DType::I64) => ScalarValue::I64(if v { 1 } else { 0 }),
            (ScalarValue::Bool(v), DType::F64) => ScalarValue::F64(if v { 1f64 } else { 0f64 }),
            (ScalarValue::I64(v), DType::Bool) => ScalarValue::Bool(if v == 0 { false } else { true }),
            (ScalarValue::I64(v), DType::I64) => ScalarValue::I64(v),
            (ScalarValue::I64(v), DType::F64) => ScalarValue::F64(v as f64),
            (ScalarValue::F64(v), DType::Bool) => ScalarValue::Bool(if v == 0f64 { false } else { true }),
            (ScalarValue::F64(v), DType::I64) => ScalarValue::I64(v as i64),
            (ScalarValue::F64(v), DType::F64) => ScalarValue::F64(v),
        }
    }
}

macro_rules! primitive_scalar {
    ($type:ty, $dtype:tt) => {
        impl Scalar for $type {
            fn dtype() -> DType {
                DType::$dtype
            }

            fn as_storage(data: Vec<Self>) -> Storage {
                Storage::$dtype(data)
            }

            fn into_scalar_value(self) -> ScalarValue {
                ScalarValue::$dtype(self)
            }
        }
    };
}

primitive_scalar!(bool, Bool);
primitive_scalar!(i64, I64);
primitive_scalar!(f64, F64);

#[cfg(test)]
mod test {
    use crate::array::{contiguous_stride, numel};

    fn shape_stride() -> Vec<(Vec<usize>, Vec<usize>)> {
        vec![
            (vec![1, 2, 3, 4], vec![24, 12, 4, 1]),
            (vec![3, 1, 2, 4], vec![8, 8, 4, 1]),
            (vec![2, 5], vec![5, 1]),
            (vec![1, 1, 1], vec![1, 1, 1])
        ]
    }

    fn shape_numel() -> Vec<(Vec<usize>, usize)> {
        vec![
            (vec![1, 2, 3, 4], 24),
            (vec![3, 1, 2, 4], 24),
            (vec![2, 5], 10),
            (vec![1, 1, 1], 1),
            (vec![], 1),
            (vec![2], 2),
            (vec![1], 1)
        ]
    }

    #[test]
    fn stride_test() {
        for (shape, stride) in shape_stride() {
            let output = contiguous_stride(&shape);
            assert_eq!(stride, output);
        }
    }

    #[test]
    fn numel_test() {
        for (shape, n) in shape_numel() {
            let output = numel(&shape);
            assert_eq!(n, output)
        }
    }
}