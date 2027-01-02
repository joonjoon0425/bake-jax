use std::cell::RefCell;
use std::rc::Rc;

use crate::ir::term::var::Var;
use crate::tensor::Tensor;
use crate::tensor::tracer::{RecordTracer, Tracer};
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::record::RecordInterpreter;
use crate::transform::record::interpreter::IrBuilder;
use crate::tree::{Tree, tree_flatten, tree_unflatten};
use crate::ir::term::program::Program;

/// intermeditate representation record transformation
pub fn record<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, input: Input) -> (Program, Vec<Tensor>, Output::Structure) {
    // create new builder and interpreter
    let builder = RefCell::new(IrBuilder::new());
    let record_interpreter = Rc::new(RecordInterpreter { builder });
    let guard = InterpreterGuard::new(Rc::new(Interpreter::Record(record_interpreter.clone())));

    let (flattened_input, input_structure) = tree_flatten(input);
    let mut flattened_tracer = Vec::with_capacity(flattened_input.len());
    // create new `Var`s for inputs and wrap them with `RecordTracer`
    let input_binders: Vec<_> = flattened_input.into_iter().map(|input_tensor| Var::new(input_tensor.aval())).collect();
    for var in input_binders.iter() {
        let tracer = Tensor::Traced(Rc::new(Tracer::Record(RecordTracer::new(record_interpreter.clone(), var.clone()))));
        flattened_tracer.push(tracer);
    }

    // run the function with fake inputs (tracers) and get out
    // the equations are recorded in interpreter's builder.eqns
    let tracer = tree_unflatten(&input_structure, flattened_tracer);
    let output = f(tracer);
    drop(guard);

    let (output_flattened, output_structure) = tree_flatten(output);
    let mut output_atom_flattened = Vec::with_capacity(output_flattened.len());
    for output in output_flattened {
        let output = RecordInterpreter::to_atom(record_interpreter.clone(), output);
        output_atom_flattened.push(output);
    }

    let mut builder = record_interpreter.builder.borrow_mut();
    let eqns = builder.take_eqns();
    let (consts_binders, consts_value): (Vec<Var>, Vec<Tensor>) = builder.take_consts().into_iter().collect();
    
    let program = Program::new(consts_binders, input_binders, eqns, output_atom_flattened);
    // check if the created program is correct...
    program.ty();
    (program, consts_value, output_structure)
}