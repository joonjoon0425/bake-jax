//! data type enumeration

/// data type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// boolean
    Bool,
    /// i64
    I64,
    /// f64
    F64
}