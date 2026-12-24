use crate::transform::tracer_payload::Dual;
use crate::tensor::{TensorReductionOps, TensorViewOps};

pub(crate) fn add_jvp(lhs: Dual, rhs: Dual) -> Dual {
    let primal = lhs.primal + rhs.primal;
    let tangent = match (lhs.tangent, rhs.tangent) {
        (Some(lhs_t), Some(rhs_t)) => Some(lhs_t + rhs_t),
        (None, Some(rhs_t)) => Some(rhs_t),
        (Some(lhs_t), None) => Some(lhs_t),
        (None, None) => None,
    };
    Dual { primal, tangent }
}

pub(crate) fn mul_jvp(lhs: Dual, rhs: Dual) -> Dual {
    let primal = &lhs.primal * &rhs.primal;
    let tangent = match (&lhs.tangent, &rhs.tangent) {
        (Some(lhs_t), Some(rhs_t)) => Some(lhs_t * rhs.primal + rhs_t * lhs.primal),
        (None, Some(rhs_t)) => Some(rhs_t * lhs.primal),
        (Some(lhs_t), None) => Some(lhs_t * rhs.primal),
        (None, None) => None,
    };
    Dual { primal, tangent }
}

pub(crate) fn sub_jvp(lhs: Dual, rhs: Dual) -> Dual {
    let primal = lhs.primal - rhs.primal;
    let tangent = match (lhs.tangent, rhs.tangent) {
        (Some(a_t), Some(b_t)) => Some(a_t - b_t),
        (None, Some(b_t)) => Some(-b_t),
        (Some(a_t), None) => Some(a_t),
        (None, None) => None,
    };
    Dual { primal, tangent }
}

pub(crate) fn neg_jvp(opr: Dual) -> Dual {
    let primal = -opr.primal;
    let tangent = opr.tangent.map(|t| -t);
    Dual { primal, tangent }
}

pub(crate) fn broadcast_in_dim_jvp(operand: Dual, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Dual {
    let primal = operand.primal.broadcast_in_dim(shape.clone(), broadcast_dimensions.clone());
    let tangent = operand.tangent.map(|t| t.broadcast_in_dim(shape.clone(), broadcast_dimensions.clone()));
    Dual { primal, tangent }
}

pub(crate) fn reduce_sum_jvp(operand: Dual, axes: Vec<usize>) -> Dual {
    let primal = operand.primal.reduce_sum(axes.clone());
    let tangent = operand.tangent.map(|t| t.reduce_sum(axes));
    Dual { primal, tangent }
}