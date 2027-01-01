//! primitive constraints and rules for arithmetic operations

use crate::tensor::DType;

macro_rules! assert_bin_op_dtype {
    ($name:ident, $doc:literal, $($T:ident),+) => {
        #[doc = $doc]
        pub fn $name(lhs: DType, rhs: DType) {
            match (lhs, rhs) {
                $((DType::$T, DType::$T) => {},)+
                _ => panic!("{}: unsupported dtype or dtype mismatch: lhs: {:?}, rhs {:?}\nallowed dtypes are: {:?}", stringify!($name), lhs, rhs, [$(stringify!($T),)*]),
            }
        }
    };
}

macro_rules! assert_unary_op_dtype {
    ($name:ident, $doc:literal, $($T:ident),+) => {
        #[doc = $doc]
        pub fn $name(operand: DType) {
            match operand {
                $(DType::$T => {},)+
                _ => panic!("{}: unsupported dtype: got {:?}\nallowed dtypes are: {:?}", stringify!($name), operand, [$(stringify!($T),)*]),
            }
        }
    };
}

assert_bin_op_dtype!(
    assert_add_dtype,
    "check dtype for `add`",
    Bool, I64, F64
);

assert_bin_op_dtype!(
    assert_mul_dtype,
    "check dtype for `mul`",
    Bool, I64, F64
);

assert_bin_op_dtype!(
    assert_sub_dtype,
    "check dtype for `sub`",
    I64, F64
);

assert_bin_op_dtype!(
    assert_lt_dtype,
    "check dtype for `lt`",
    I64, F64
);

assert_bin_op_dtype!(
    assert_le_dtype,
    "check dtype for `le`",
    I64, F64
);

assert_bin_op_dtype!(
    assert_gt_dtype,
    "check dtype for `gt`",
    I64, F64
);

assert_bin_op_dtype!(
    assert_ge_dtype,
    "check dtype for `ge`",
    I64, F64
);

assert_bin_op_dtype!(
    assert_eq_dtype,
    "check dtype for `eq`",
    Bool, I64, F64
);

assert_bin_op_dtype!(
    assert_neq_dtype,
    "check dtype for `neq`",
    Bool, I64, F64
);

assert_bin_op_dtype!(
    assert_and_dtype,
    "check dtype for `and`",
    Bool
);

assert_bin_op_dtype!(
    assert_or_dtype,
    "check dtype for `or`",
    Bool
);

assert_unary_op_dtype!(
    assert_not_dtype,
    "check dtype for `not`",
    Bool, I64
);

assert_unary_op_dtype!(
    assert_neg_dtype,
    "check dtype for `neg`",
    I64, F64
);

assert_unary_op_dtype!(
    assert_float_dtype,
    "check dtype for float-only allowed operations",
    F64
);