//! interpreter for transformations

use std::cell::RefCell;
use std::rc::Rc;

use crate::ops::Op;
use crate::tensor::Tensor;
use crate::transform::interpreter::InterpreterType::Eval;

thread_local! {
    /// global interpreter
    pub(crate) static GLOBAL_INTERPRETER: RefCell<Rc<Interpreter>> = RefCell::new(Rc::new(Interpreter { ty: InterpreterType::Eval }));
}

/// interpreter struct
#[derive(Debug)]
pub struct Interpreter {
    pub(crate) ty: InterpreterType
}

impl Interpreter {
    /// process operation
    pub fn process_op(&self, op: &Op<Tensor>) -> Tensor {
        match self.ty {
            Eval => {
                // all tensors must be `Concrete`
                let op = op.tensor_to_array();
                match op {
                    Op::Add(a, b) => Tensor::Concrete(Rc::new(a.add(&b))),
                    Op::Mul(a, b) => Tensor::Concrete(Rc::new(a.mul(&b))),
                }
            }
        }
    }
}

/// types for interpreter
#[derive(Debug, Clone)]
pub enum InterpreterType {
    /// evaluation
    Eval,
    // forward mode autodiff
}