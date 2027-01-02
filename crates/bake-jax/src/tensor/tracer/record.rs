use std::rc::Rc;

use crate::ir::term::var::Var;
use crate::tensor::DType;
use crate::tensor::aval::ShapedArray;
use crate::transform::record::RecordInterpreter;

/// record tracer
#[derive(Debug, Clone)]
pub struct RecordTracer {
    /// record interpreter
    pub interpreter: Rc<RecordInterpreter>,
    /// corresponding `Var` in the intermediate representation
    pub var: Var,
}

impl RecordTracer {
    pub fn new(interpreter: Rc<RecordInterpreter>, var: Var) -> Self {
        Self { interpreter, var }
    }

    pub fn aval(&self) -> ShapedArray { self.var.aval() }

    pub fn shape(&self) -> &[usize] { self.var.shape() }

    pub fn dtype(&self) -> DType { self.var.dtype() }
}