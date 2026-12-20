use crate::array::{Array, Storage};

impl Array {
    pub fn check_shape(&self, other: &Array) -> bool {
        self.shape == other.shape
    }
}

macro_rules! bin_op {
    ($op_name:tt, $func:expr) => {
        impl Array {
            pub fn $op_name(&self, other: &Array) -> Array {
                assert!(self.check_shape(other), "self and other shape mismatch in {}", stringify!($op_name));
                match (&self.storage, &other.storage) {
                    (Storage::Bool(_), _) => panic!("cannot {} `Bool` typed array", stringify!($op_name)),
                    (_, Storage::Bool(_)) => panic!("cannot {} `Bool` typed array", stringify!($op_name)),
                    (Storage::I64(s), Storage::I64(o)) => {
                        let data = s.iter().zip(o.iter()).map($func).collect();
                        Array::from_vec(data, self.shape())
                    },
                    (Storage::F64(s), Storage::F64(o)) => {
                        let data = s.iter().zip(o.iter()).map($func).collect();
                        Array::from_vec(data, self.shape())
                    },
                    _ => panic!("type promotion not implemented yet")
                }
            }
        }
    };
}

bin_op!(add, |(&a, &b)| a + b);
bin_op!(mul, |(&a, &b)| a * b);