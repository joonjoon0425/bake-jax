use std::rc::Rc;
use std::cell::RefCell;

use crate::ir::term::eqn::Eqn;
use crate::ir::term::var::Var;
use crate::tensor::Tensor;
use crate::tensor::aval::ShapedArray;
use crate::tensor::tracer::RecordTracer;

#[derive(Debug)]
pub struct RecordInterpreter { builder: RefCell<IrBuilder> }

impl RecordInterpreter {
    pub fn new_arg(self, aval: ShapedArray) {
        let mut builder = self.builder.borrow_mut();
        builder.new_arg(aval);
    }

}

#[derive(Debug)]
pub struct IrBuilder {
    args: Vec<Var>,
    eqns: Vec<Eqn>,
    consts: Vec<(Var, Tensor)>,
}

impl IrBuilder {
    pub fn new() -> Self {
        Self { eqns: Vec::new(), args: Vec::new(), consts: Vec::new() }
    }

    pub fn new_arg(&mut self, aval: ShapedArray) {
        let var = Var::new(aval);
        self.args.push(var);
    }

    pub fn add_eqn(&mut self, eqn: Eqn) {
        self.eqns.push(eqn)
    }

    pub fn add_const(&mut self, var: Var, value: Tensor) {
        self.consts.push((var, value))
    }

}

pub(crate) fn process() {

}