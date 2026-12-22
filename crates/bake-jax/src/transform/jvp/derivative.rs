use crate::transform::tracer_payload::Dual;

pub(crate) fn add_deriv(lhs: Dual, rhs: Dual) -> Dual {
    let primal = lhs.primal + rhs.primal;
    let tangent = match (lhs.tangent, rhs.tangent) {
        (Some(lhs_t), Some(rhs_t)) => Some(lhs_t + rhs_t),
        (None, Some(rhs_t)) => Some(rhs_t),
        (Some(lhs_t), None) => Some(lhs_t),
        (None, None) => None,
    };
    Dual { primal, tangent }
}

pub(crate) fn mul_deriv(lhs: Dual, rhs: Dual) -> Dual {
    let primal = &lhs.primal * &rhs.primal;
    let tangent = match (&lhs.tangent, &rhs.tangent) {
        (Some(lhs_t), Some(rhs_t)) => Some(lhs_t * rhs.primal + rhs_t * lhs.primal),
        (None, Some(rhs_t)) => Some(rhs_t * lhs.primal),
        (Some(lhs_t), None) => Some(lhs_t * rhs.primal),
        (None, None) => None,
    };
    Dual { primal, tangent }
}

pub(crate) fn sub_deriv(lhs: Dual, rhs: Dual) -> Dual {
    let primal = lhs.primal - rhs.primal;
    let tangent = match (lhs.tangent, rhs.tangent) {
        (Some(a_t), Some(b_t)) => Some(a_t - b_t),
        (None, Some(b_t)) => Some(-b_t),
        (Some(a_t), None) => Some(a_t),
        (None, None) => None,
    };
    Dual { primal, tangent }
}

pub(crate) fn neg_deriv(opr: Dual) -> Dual {
    let primal = -opr.primal;
    let tangent = opr.tangent.map(|t| -t);
    Dual { primal, tangent }
}

pub(crate) fn broadcast_in_dim_deriv(operand: Dual, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Dual {
    let primal = operand.primal.broadcast_in_dim(shape.clone(), broadcast_dimensions.clone());
    let tangent = operand.tangent.map(|t| t.broadcast_in_dim(shape.clone(), broadcast_dimensions.clone()));
    Dual { primal, tangent }
}