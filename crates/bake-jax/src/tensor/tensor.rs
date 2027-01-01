//! tensor

use std::rc::Rc;

use crate::array::{Array, Scalar};
use crate::tensor::aval::{AbstractValue, ShapedArray};
use crate::tensor::dtype::DType;
use crate::tensor::tracer::Tracer;
use crate::primitive::Primitive;
use crate::transform::context::current_interpreter;

/// tensor type
#[derive(Debug, Clone)]
pub enum Tensor {
    /// concrete tensor
    Concrete(Rc<Array>),
    /// tracer tensor
    Traced(Rc<Tracer>),
}

/// constructions
impl Tensor {
    /// create `Array` from vector
    pub fn from_vec<S: Scalar>(data: Vec<S>, shape: Vec<usize>) -> Self {
        Tensor::Concrete(Rc::new(Array::from_vec(data, shape)))
    }

    /// create `Array` filled with zero
    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        Tensor::Concrete(Rc::new(Array::zeros(shape, dtype)))
    }

    /// create array filled with one
    pub fn ones(shape: Vec<usize>, dtype: DType) -> Self {
        Tensor::Concrete(Rc::new(Array::ones(shape, dtype)))
    }

    /// create array filled with given value
    pub fn full<S: Scalar>(shape: Vec<usize>, value: S) -> Self {
        Tensor::Concrete(Rc::new(Array::full(shape, value)))
    }

    /// create array filled with zeros
    /// - same shape and device as given array
    pub fn zeros_like(tensor: &Tensor) -> Self {
        match tensor {
            Tensor::Concrete(array) => Tensor::Concrete(Rc::new(Array::zeros_like(array.aval()))),
            Tensor::Traced(tracer) => Tensor::Concrete(Rc::new(Array::zeros(tracer.aval().shape, tracer.aval().dtype)))
        }
    }

    /// create array filled with ones
    /// - same shape and device as given array
    pub fn ones_like(tensor: &Tensor) -> Self {
        match tensor {
            Tensor::Concrete(array) => Tensor::Concrete(Rc::new(Array::ones_like(array.aval()))),
            Tensor::Traced(tracer) => Tensor::Concrete(Rc::new(Array::ones(tracer.aval().shape, tracer.aval().dtype)))
        }
    }

    /// create array filled with given value
    /// - same shape and device as given array
    /// - promotes the value to given array dtype
    pub fn full_like<S: Scalar>(tensor: &Tensor, value: S) -> Self {
        match tensor {
            Tensor::Concrete(array) => Tensor::Concrete(Rc::new(Array::full_like(array.aval(), value))),
            Tensor::Traced(tracer) => Tensor::Concrete(Rc::new(Array::full_like(tracer.aval(), value)))
        }
    }
}

impl Tensor {
    /// get the shape of tensor
    pub fn shape(&self) -> &[usize] {
        match self {
            Tensor::Concrete(a) => a.shape(),
            Tensor::Traced(t) => t.shape(),
        }
    }
    /// get the dtype of tensor
    pub fn dtype(&self) -> DType {
        match self {
            Tensor::Concrete(a) => a.dtype(),
            Tensor::Traced(t) => t.dtype(),
        }
    }

    pub(crate) fn aval(&self) -> ShapedArray {
        match self {
            Tensor::Concrete(a) => a.aval(),
            Tensor::Traced(a) => a.aval()
        }
    }
}

impl AbstractValue for Tensor {
    fn dtype(&self) -> DType {
        self.dtype()
    }

    fn shape(&self) -> &[usize] {
        self.shape()
    }
}

impl Into<Tensor> for &Tensor { fn into(self) -> Tensor { self.clone() } }

/// binding operation
/// - all primitive operations goes through this function
pub fn bind(op: Primitive<Tensor>) -> Tensor {
    let top_interpreter = current_interpreter();
    let out = top_interpreter.process_op(op);
    out
}