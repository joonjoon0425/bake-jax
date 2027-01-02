use std::rc::Rc;
use std::cell::RefCell;

use crate::ir::term::atom::Atom;
use crate::ir::term::eqn::Eqn;
use crate::ir::term::var::Var;
use crate::primitive::{Primitive, map_primitive_into};
use crate::tensor::Tensor;
use crate::tensor::aval::aval_eval;
use crate::tensor::tracer::{RecordTracer, Tracer};

#[derive(Debug)]
pub struct RecordInterpreter { pub(crate) builder: RefCell<IrBuilder> }

impl RecordInterpreter {
    pub fn to_atom(interpreter: Rc<RecordInterpreter>, tensor: Tensor) -> Atom {
        match tensor {
            Tensor::Concrete(a) => {
                let const_var = Var::new(a.aval());
                let mut builder = interpreter.builder.borrow_mut();
                builder.add_const(const_var.clone(), Tensor::Concrete(a.clone()));
                Atom::Var(const_var)
            },
            Tensor::Traced(tracer) => {
                match &*tracer {
                    Tracer::Record(record_t) => {
                        if Rc::ptr_eq(&interpreter, &record_t.interpreter) {
                            Atom::Var(record_t.var.clone())
                        } else {
                            let const_var = Var::new(tracer.aval());
                            let mut builder = interpreter.builder.borrow_mut();
                            builder.add_const(const_var.clone(), Tensor::Traced(tracer.clone()));
                            Atom::Var(const_var)
                        }
                    },
                    _ => {
                        let const_var = Var::new(tracer.aval());
                        let mut builder = interpreter.builder.borrow_mut();
                        builder.add_const(const_var.clone(), Tensor::Traced(tracer.clone()));
                        Atom::Var(const_var)
                    }
                }
            }
        }
    }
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

    pub fn take_eqns(&mut self) -> Vec<Eqn> {
        std::mem::take(&mut self.eqns)
    }

    pub fn take_consts(&mut self) -> Vec<(Var, Tensor)> {
        std::mem::take(&mut self.consts)
    }
}

pub(crate) fn process(op: Primitive<Tensor>, interpreter: Rc<RecordInterpreter>) -> Tensor {
    let output_aval = aval_eval(&op).remove(0);
    let op = map_primitive_into(op, |tensor| { RecordInterpreter::to_atom(interpreter.clone(), tensor) });
    let out_var = Var::new(output_aval);
    let eqn = Eqn::new(op, vec![out_var.clone()]);
    let mut builder = interpreter.builder.borrow_mut();
    builder.add_eqn(eqn);

    Tensor::Traced(Rc::new(Tracer::Record(RecordTracer::new(interpreter.clone(), out_var))))
}