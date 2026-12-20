use super::array::Array;
use super::storage::Storage;

impl Array {
    pub(crate) fn check_shape(&self, other: &Array) -> bool {
        self.shape == other.shape
    }
}

macro_rules! bin_op {
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, $b:ident, [unsupported]) => {
        { let _ = ($a, $b); panic!("{} is not supported for {}", stringify!($op), stringify!($dtype))}
    };
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, $b:ident, [$f:expr]) => {
        { let data = $a.iter().zip($b.iter()).map(|(&x, &y)| $f(x, y)).collect(); Array::from_vec(data, $shape) }
    };
    ($op:ident, bool: $fb:tt, i64: $fi:tt, f64: $ff:tt, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(&self, other: &Array) -> Array {
                assert!(self.check_shape(other), "shape mismatch in {}: self: {:?}, other: {:?}", stringify!($op), self.shape(), other.shape());
                let shape = self.shape().to_vec();
                match (&self.storage, &other.storage) {
                    (Storage::Bool(a), Storage::Bool(b)) => {
                        bin_op!(@arm $op, "bool", shape, a, b, $fb)
                    },
                    (Storage::I64(a), Storage::I64(b)) => {
                        bin_op!(@arm $op, "i64", shape, a, b, $fi)
                    },
                    (Storage::F64(a), Storage::F64(b)) => {
                        bin_op!(@arm $op, "f64", shape, a, b, $ff)
                    },
                    _ => { unreachable!() }
                }
                
            }
        }
    }
}

macro_rules! unary_op_float {
    ($op_name:tt, $func:expr) => {
        impl Array {
            pub fn $op_name(&self) -> Array {
                match &self.storage {
                    Storage::Bool(_) => panic!("cannot {} `Bool` typed array", stringify!($op_name)),
                    Storage::I64(_) => panic!("cannot {} `Integer` typed array", stringify!($op_name)),
                    Storage::F64(s) => {
                        let data = s.iter().map($func).collect();
                        Array::from_vec(data, self.shape().to_vec())
                    },
                }
            }
        }
    };
}

bin_op!(
    add,
    bool: [unsupported],
    i64: [|x, y| x + y],
    f64: [|x, y| x + y],
    "elementwise add"
);

bin_op!(
    mul,
    bool: [unsupported],
    i64: [|x, y| x * y],
    f64: [|x, y| x * y],
    "elementwise multiplication"
);

bin_op!(
    lt,
    bool: [unsupported],
    i64: [|x, y| x < y],
    f64: [|x, y| x < y],
    "elementwise less than"
);

bin_op!(
    le,
    bool: [unsupported],
    i64: [|x, y| x <= y],
    f64: [|x, y| x <= y],
    "elementwise less than or equal"
);

bin_op!(
    gt,
    bool: [unsupported],
    i64: [|x, y| x > y],
    f64: [|x, y| x > y],
    "elementwise greater than"
);

bin_op!(
    ge,
    bool: [unsupported],
    i64: [|x, y| x >= y],
    f64: [|x, y| x >= y],
    "elementwise greater than or equal"
);

bin_op!(
    eq,
    bool: [|x, y| x == y],
    i64: [|x, y| x == y],
    f64: [|x, y| x == y],
    "elementwise equality"
);

bin_op!(
    neq,
    bool: [|x, y| x != y],
    i64: [|x, y| x != y],
    f64: [|x, y| x != y],
    "elementwise non-equality"
);

bin_op!(
    and,
    bool: [|x, y| x && y],
    i64: [unsupported],
    f64: [unsupported],
    "elementwise and"
);

bin_op!(
    or,
    bool: [|x, y| x || y],
    i64: [unsupported],
    f64: [unsupported],
    "elementwise or"
);

unary_op_float!(sin, |&a| a.sin());
unary_op_float!(cos, |&a| a.sin());