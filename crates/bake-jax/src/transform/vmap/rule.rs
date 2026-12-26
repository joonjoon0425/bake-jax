use crate::tensor::{Tensor, TensorReductionOps, TensorViewOps};

pub(crate) fn add_vmap(batch_size: usize, lhs: (Tensor, Option<usize>), rhs: (Tensor, Option<usize>)) -> (Tensor, Option<usize>) {
    // consider four cases
    // 1. lhs and rhs's batch dim exists and matches
    // 2. they exist but does not matches
    // 3. one of them does not exists
    // 4. both of them does not exists
    // !! currently, I assume that the batch_dim does not exists or is of dim 0
    let (lhs, lhs_bd) = lhs;
    let (rhs, rhs_bd) = rhs;
    
    match (lhs_bd, rhs_bd) {
        (Some(lhs_bd), Some(rhs_bd)) => {
            // 1. they exists and matches (!! I assume that the batch_dim is 0)
            // 2. later when `transpose` is implemented
            assert_eq!(lhs_bd, rhs_bd, "add_vmap: the batch dimension must be 0 or `None` currently: lhs: {}, rhs: {}", lhs_bd, rhs_bd);
            (lhs + rhs, Some(lhs_bd))
        },
        (Some(lhs_bd), None) => {
            // 3. one of them does not exists
            // - I'd like to have `broadcast_to` here
            // !! note that batch dim is 0 here
            let broadcast_dimensions = (0..rhs.shape().len()).map(|s| s + 1).collect();
            let broadcast_shape = [vec![batch_size], rhs.shape().to_vec()].concat();
            let rhs = rhs.broadcast_in_dim(broadcast_shape, broadcast_dimensions);
            (lhs + rhs, Some(lhs_bd))
        },
        (None, Some(rhs_bd)) => {
            let broadcast_dimensions = (0..lhs.shape().len()).map(|s| s + 1).collect();
            let broadcast_shape = [vec![batch_size], lhs.shape().to_vec()].concat();
            let lhs = lhs.broadcast_in_dim(broadcast_shape, broadcast_dimensions);
            (lhs + rhs, Some(rhs_bd))
        },
        (None, None) => {
            (lhs + rhs, None)
        }
    }
}

macro_rules! impl_vmap_bin_op {
    ($name:ident, $op:tt) => {
        pub(crate) fn $name(batch_size: usize, lhs: (Tensor, Option<usize>), rhs: (Tensor, Option<usize>)) -> (Tensor, Option<usize>) {
            // consider four cases
            // 1. lhs and rhs's batch dim exists and matches
            // 2. they exist but does not matches
            // 3. one of them does not exists
            // 4. both of them does not exists
            // !! currently, I assume that the batch_dim does not exists or is of dim 0
            let (lhs, lhs_bd) = lhs;
            let (rhs, rhs_bd) = rhs;
            
            match (lhs_bd, rhs_bd) {
                (Some(lhs_bd), Some(rhs_bd)) => {
                    // 1. they exists and matches (!! I assume that the batch_dim is 0)
                    // 2. later when `transpose` is implemented
                    assert_eq!(lhs_bd, rhs_bd, "{}: the batch dimension must be 0 or `None` currently: lhs: {}, rhs: {}", stringify!($name), lhs_bd, rhs_bd);
                    (lhs $op rhs, Some(lhs_bd))
                },
                (Some(lhs_bd), None) => {
                    // 3. one of them does not exists
                    // - I'd like to have `broadcast_to` here
                    // !! note that batch dim is 0 here
                    let broadcast_dimensions = (0..rhs.shape().len()).map(|s| s + 1).collect();
                    let broadcast_shape = [vec![batch_size], rhs.shape().to_vec()].concat();
                    let rhs = rhs.broadcast_in_dim(broadcast_shape, broadcast_dimensions);
                    (lhs $op rhs, Some(lhs_bd))
                },
                (None, Some(rhs_bd)) => {
                    let broadcast_dimensions = (0..lhs.shape().len()).map(|s| s + 1).collect();
                    let broadcast_shape = [vec![batch_size], lhs.shape().to_vec()].concat();
                    let lhs = lhs.broadcast_in_dim(broadcast_shape, broadcast_dimensions);
                    (lhs $op rhs, Some(rhs_bd))
                },
                (None, None) => {
                    (lhs $op rhs, None)
                }
            }
        }
    };
}

macro_rules! impl_vmap_unary_op {
    ($name:ident, $op:expr) => {
        pub(crate) fn $name(_batch_size: usize, operand: (Tensor, Option<usize>)) -> (Tensor, Option<usize>) {
            let (operand, operand_bd) = operand;
            ($op(operand), operand_bd)
        }
    };
}

impl_vmap_bin_op!(mul_vmap, *);
impl_vmap_bin_op!(sub_vmap, -);

impl_vmap_unary_op!(neg_vmap, |x: Tensor| -x);

pub(crate) fn broadcast_in_dim_vmap(batch_size: usize, operand: (Tensor, Option<usize>), shape: Vec<usize>, mut broadcast_dimensions: Vec<usize>) -> (Tensor, Option<usize>) {
    let (operand, bd) = operand;
    match bd {
        Some(bd) => {
            assert_eq!(bd, 0, "broadcast_in_dim_vmap: currently batch dimension with 0 or None is supported: got {}", bd);
            for dim in &mut broadcast_dimensions { *dim += 1; }
            let broadcast_dimensions = [vec![0], broadcast_dimensions].concat();
            let shape = [vec![batch_size], shape].concat();
            (operand.broadcast_in_dim(shape, broadcast_dimensions), Some(bd))
        },
        None => {
            (operand.broadcast_in_dim(shape, broadcast_dimensions), None)
        }
    }
}

pub(crate) fn reduce_sum_vmap(_batch_size: usize, operand: (Tensor, Option<usize>), mut axes: Vec<usize>) -> (Tensor, Option<usize>) {
    let (operand, bd) = operand;
    match bd {
        Some(bd) => {
            assert_eq!(bd, 0, "reduce_sum_vmap: currently batch dimension with 0 or None is supported: got {}", bd);
            for axis in &mut axes { *axis += 1; }
            (operand.reduce_sum(axes), Some(bd))
        },
        None => {
            (operand.reduce_sum(axes), None)
        }
    }
}