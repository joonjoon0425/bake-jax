use std::rc::Rc;
use std::cell::RefCell;

use crate::ir::term::eqn::Eqn;
use crate::ir::term::var::Var;
use crate::primitive::Primitive;
use crate::tensor::Tensor;
use crate::tensor::aval::ShapedArray;
use crate::tensor::tracer::RecordTracer;

#[derive(Debug)]
pub struct RecordInterpreter { pub(crate) builder: RefCell<IrBuilder> }

impl RecordInterpreter {
    
}

#[derive(Debug)]
pub struct IrBuilder {
    eqns: Vec<Eqn>,
    consts: Vec<(Var, Tensor)>,
}

impl IrBuilder {
    pub fn new() -> Self {
        Self { eqns: Vec::new(), consts: Vec::new() }
    }

    pub fn add_eqn(&mut self, eqn: Eqn) {
        self.eqns.push(eqn)
    }

    pub fn add_const(&mut self, var: Var, value: Tensor) {
        self.consts.push((var, value))
    }

}

pub(crate) fn process(op: Primitive<Tensor>, interpreter: Rc<RecordInterpreter>) -> Tensor {

}