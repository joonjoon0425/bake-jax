use std::rc::Rc;

use crate::tensor::{DType, Tensor};
use crate::tensor::aval::ShapedArray;
use crate::transform::jvp::JvpInterpreter;

/// jacobian-vector product tracer
#[derive(Debug, Clone)]
pub struct JvpTracer {
    /// jacobian-vector product interpreter
    pub interpreter: Rc<JvpInterpreter>,
    /// dual (primal, tangent) number
    pub dual: Dual,
    /// abstract value
    aval: ShapedArray
}

impl JvpTracer {
    pub fn new(interpreter: Rc<JvpInterpreter>, dual: Dual, aval: ShapedArray) -> Self {
        Self { interpreter, dual, aval }
    }

    pub fn aval(&self) -> ShapedArray { self.aval.clone() }

    pub fn shape(&self) -> &[usize] { &self.aval.shape }

    pub fn dtype(&self) -> DType { self.aval.dtype }
}

#[derive(Debug, Clone)]
pub struct Dual {
    pub primal: Tensor,
    pub tangent: Option<Tensor>,
}