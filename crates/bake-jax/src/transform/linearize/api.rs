use std::cell::RefCell;
use std::rc::Rc;

use crate::array::Array;
use crate::ir::term::program::{Program, eval_program};
use crate::ir::term::var::Var;
use crate::tensor::Tensor;
use crate::tensor::tracer::{Dual, LinearizeTracer, RecordTracer, Tracer};
use crate::transform::context::{InterpreterGuard, current_interpreter};
use crate::transform::interpreter::Interpreter;
use crate::transform::linearize::LinearizeInterpreter;
use crate::transform::record::{IrBuilder, RecordInterpreter};
use crate::tree::{Tree, tree_flatten, tree_unflatten};

/// linearization transformation
/// - similar to jvp, but instead of getting input as tangent, returns the function that computes the tangent at `primal`
/// # Arguments
/// - f: function to differentiate
/// - primal: x of df(x) v
/// # Returns
/// - tuple of f(primal) and linearized f (taylor expansion with degree 1) at point primal
pub fn linearize<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, primal: Input) -> (Output, impl Fn(Input) -> Output) {
    // get current interpreter
    let current = current_interpreter();
    let builder = RefCell::new(IrBuilder::new());
    let record_interpreter = Rc::new(RecordInterpreter { builder });
    let linearize_interpreter = Rc::new(LinearizeInterpreter { prev: current.clone(), record: record_interpreter });

    // change global interpreter
    let guard = InterpreterGuard::new(Rc::new(Interpreter::Linearize(linearize_interpreter.clone())));

    // flatten input tree
    let (flattened_primal, primal_structure) = tree_flatten(primal);
    // prepare flattened tangent record tracers
    let mut in_binders = Vec::with_capacity(flattened_primal.len());
    // prepare flattened tracers
    let mut flattened_tracer = Vec::with_capacity(flattened_primal.len());

    for primal in flattened_primal.into_iter() {
        let aval = primal.aval();
        let var = Var::new(aval.clone());
        let tangent = Some(
            Tensor::Traced(
                Rc::new(
                    Tracer::Record(
                        RecordTracer { interpreter: linearize_interpreter.record.clone(), var: var.clone() }
                    )
                )
            )
        );
        let dual = Dual { primal, tangent };
        let tracer = Tensor::Traced(
            Rc::new(
                Tracer::Linearize(
                    LinearizeTracer::new(linearize_interpreter.clone(), dual, aval)
                )
            )
        );
        in_binders.push(var);
        flattened_tracer.push(tracer);
    }

    let tracer = tree_unflatten(&primal_structure, flattened_tracer);
    let output = f(tracer);
    drop(guard);

    let (flattened_output, output_structure) = tree_flatten(output);

    let mut primal_output = Vec::with_capacity(flattened_output.len());
    let mut tangent_output_atom = Vec::with_capacity(flattened_output.len());

    for output in flattened_output {
        let (pri, tan) = match output {
            Tensor::Concrete(a) => {
                let zeros = Tensor::Concrete(Rc::new(Array::zeros_like(a.aval())));
                let tangent = RecordInterpreter::to_atom(linearize_interpreter.record.clone(), zeros);
                (Tensor::Concrete(a), tangent)
            },
            Tensor::Traced(t) => {
                match &*t {
                    Tracer::Linearize(linear_t) if Rc::ptr_eq(&linearize_interpreter, &linear_t.interpreter) => {
                        let tangent = linear_t.dual.tangent.clone().unwrap_or_else(|| Tensor::Concrete(Rc::new(Array::zeros_like(linear_t.aval()))));
                        let tangent = RecordInterpreter::to_atom(linearize_interpreter.record.clone(), tangent);
                        (linear_t.dual.primal.clone(), tangent)
                    },
                    _ => {
                        let zeros = Tensor::Concrete(Rc::new(Array::zeros_like(t.aval())));
                        let tangent = RecordInterpreter::to_atom(linearize_interpreter.record.clone(), zeros);
                        (Tensor::Traced(t), tangent)
                    }
                }
            }
        };
        primal_output.push(pri);
        tangent_output_atom.push(tan);
    }

    let primal = tree_unflatten(&output_structure, primal_output);

    let mut builder = linearize_interpreter.record.builder.borrow_mut();
    let eqns = builder.take_eqns();
    let (consts_binders, consts_value): (Vec<Var>, Vec<Tensor>) = builder.take_consts().into_iter().collect();

    let program = Program::new(consts_binders, in_binders, eqns, tangent_output_atom);
    // check if the created program is correct...
    program.ty();

    let linearized = move |input: Input| {
        let (input_flattened, _) = tree_flatten(input);
        let output_flattened = eval_program(&program, consts_value.clone(), input_flattened);
        tree_unflatten(&output_structure, output_flattened)
    };

    (primal, linearized)
}