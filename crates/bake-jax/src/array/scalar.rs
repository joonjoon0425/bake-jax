//! scalar enumeration and trait

use crate::tensor::dtype::DType;
use super::storage::Storage;

pub trait Scalar: Sized + Clone + Copy + PartialEq {
    fn dtype() -> DType;
    fn into_storage(data: Vec<Self>) -> Storage;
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

    pub fn dtype(&self) -> DType {
        match self {
            ScalarValue::Bool(_) => DType::Bool,
            ScalarValue::I64(_) => DType::I64,
            ScalarValue::F64(_) => DType::F64
        }
    }
}

macro_rules! primitive_scalar {
    ($type:ty, $dtype:tt) => {
        impl Scalar for $type {
            fn dtype() -> DType {
                DType::$dtype
            }

            fn into_storage(data: Vec<Self>) -> Storage {
                Storage::$dtype(std::rc::Rc::new(data))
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