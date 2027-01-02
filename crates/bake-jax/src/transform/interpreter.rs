//! interpreter for transformations

use std::rc::Rc;

use crate::primitive::Primitive;
use crate::tensor::Tensor;
use crate::transform::jvp::JvpInterpreter;
use crate::transform::linearize::LinearizeInterpreter;
use crate::transform::record::RecordInterpreter;
use crate::transform::vmap::VmapInterpreter;

use crate::transform::{eval, jvp, vmap, record, linearize};

/// interpreter enum
#[derive(Debug, Clone)]
pub enum Interpreter {
    /// evaluation interpreter
    Eval,
    /// jacobian-vector product interpreter
    Jvp(Rc<JvpInterpreter>),
    /// vmap interpreter
    Vmap(Rc<VmapInterpreter>),
    /// record interpreter
    Record(Rc<RecordInterpreter>),
    /// linearize interpreter
    Linearize(Rc<LinearizeInterpreter>),
}

impl Interpreter {
    /// process operation
    pub fn process_op(&self, op: Primitive<Tensor>) -> Tensor {
        match self {
            Interpreter::Eval => eval::process(op),
            Interpreter::Jvp(interpreter) => jvp::process(op, interpreter.clone()),
            Interpreter::Vmap(interpreter) => vmap::process(op, interpreter.clone()),
            Interpreter::Record(interpreter) => record::process(op, interpreter.clone()),
            Interpreter::Linearize(interpreter) => linearize::process(op, interpreter.clone())
        }
    }
}
