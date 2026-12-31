//! primitive operation enum
//! - custom operation implementation is possible via the `CustomOp` enum

mod primitive;
pub mod rule;

pub use primitive::{Primitive, map_primitive_into, map_primitive_to};