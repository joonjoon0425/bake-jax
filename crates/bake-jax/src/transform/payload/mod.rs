use std::rc::Rc;

use crate::tensor::Tensor;
use crate::transform::jvp::JvpInterpreter;
use crate::transform::vmap::VmapInterpreter;

/// payloads of tracers for corresponding interpreter
#[derive(Debug, Clone)]
pub enum TracerPayload {
    /// jacobian-vector product interpreter payload
    Jvp {
        /// jacobian-vector product interpreter
        interpreter: Rc<JvpInterpreter>,
        /// dual (primal, tangent) number
        dual: Dual,
    },
    /// vmap interpreter payload
    Vmap {
        /// vmap interpreter
        interpreter: Rc<VmapInterpreter>,
        /// batched value
        batched: Tensor,
        /// batch dimension
        batch_dim: Option<usize>,
    }
}

mod dual;
pub use dual::Dual;