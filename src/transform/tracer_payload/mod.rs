use std::rc::Rc;

use crate::transform::jvp::JvpInterpreter;

/// payloads of tracers for corresponding interpreter
#[derive(Debug, Clone)]
pub enum TracerPayload {
    /// jacobian-vector product interpreter payload
    Jvp {
        /// jacobian-vector product interpreter
        interpreter: Rc<JvpInterpreter>,
        /// dual (primal, tangent) number
        dual: Dual,
    }
}

mod dual;
pub use dual::Dual;