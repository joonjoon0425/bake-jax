//! tensor operations

pub mod arithmetic;
pub mod reduction;
pub mod view;

pub use reduction::TensorReductionOps;
pub use view::TensorViewOps;