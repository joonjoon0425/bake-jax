use std::rc::Rc;

use crate::{tensor::{Tensor, tracer::Tracer}, transform::{guard::InterpreterGuard, interpreter::{GLOBAL_INTERPRETER, Interpreter, TracerPayload}, jvp::JvpInterpreter}};


/// jacobian-vector product transformation
pub fn jvp<F: Fn(Tensor) -> Tensor>(f: F, primal: Tensor, tangent: Option<Tensor>) -> (Tensor, Tensor) {
    let current = GLOBAL_INTERPRETER.with(|i| i.clone().into_inner());
    let jvp_interpreter = Rc::new(JvpInterpreter { prev: current });
    let interpreter = Rc::new(Interpreter::Jvp(jvp_interpreter.clone()));
    let _guard = InterpreterGuard::new(interpreter);
    let aval = primal.aval();
    let tracer = Tensor::Traced(
        Rc::new(
            Tracer::new(
                TracerPayload::Jvp { interpreter: jvp_interpreter, primal, tangent },
                aval
            )
        )
    );
    let output = f(tracer);
    let (primal, tangent) = match output {
        Tensor::Traced(t) => {
            match t.payload() {
                TracerPayload::Jvp { primal, tangent, .. } => (primal.clone(), tangent.clone()),
                _ => unreachable!("jvp interpreter produced payload other than jvp"),
            }
        },
        _ => unreachable!("jvp interpreter produced concrete array")
    };
    let tangent = match tangent { Some(t) => t, None => Tensor::zeros_like(&primal) };
    (primal, tangent)
}