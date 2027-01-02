use std::rc::Rc;

use crate::tensor::tracer::Dual;
use crate::tensor::DType;
use crate::tensor::aval::ShapedArray;
use crate::transform::linearize::LinearizeInterpreter;

/// linearization tracer
#[derive(Debug, Clone)]
pub struct LinearizeTracer {
    /// linearization interpreter
    pub interpreter: Rc<LinearizeInterpreter>,
    /// primal and tangent
    pub dual: Dual,
    /// abstract value
    aval: ShapedArray,
}

impl LinearizeTracer {
    pub fn new(interpreter: Rc<LinearizeInterpreter>, dual: Dual, aval: ShapedArray) -> Self {
        Self { interpreter, dual, aval }
    }

    pub fn aval(&self) -> ShapedArray { self.aval.clone() }

    pub fn dtype(&self) -> DType { self.aval.dtype }

    pub fn shape(&self) -> &[usize] { &self.aval.shape }
}