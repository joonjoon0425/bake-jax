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

#[cfg(test)]
mod tests {
    use crate::array::{Array, storage::Storage};

    #[test]
    fn add() {
        let arr1_arr2_ans = vec![
            // 2x2 i64 (원래 예시)
            (Array::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]), Array::from_vec(vec![3i64, -2, -1, 0], vec![2, 2]), Array::from_vec(vec![4i64, 0, 2, 4], vec![2, 2])),
            // 스칼라 (shape [])
            (Array::from_vec(vec![7i64], vec![]), Array::from_vec(vec![-10i64], vec![]), Array::from_vec(vec![-3i64], vec![])),
            // 1-D, 0과 음수
            (Array::from_vec(vec![0i64, -5, 100], vec![3]), Array::from_vec(vec![0i64, 5, -1], vec![3]), Array::from_vec(vec![0i64, 0, 99], vec![3])),
            // 3-D [2, 1, 3], 크기 1 축 포함
            (Array::from_vec(vec![1i64, 2, 3, 4, 5, 6], vec![2, 1, 3]), Array::from_vec(vec![10i64, 20, 30, 40, 50, 60], vec![2, 1, 3]), Array::from_vec(vec![11i64, 22, 33, 44, 55, 66], vec![2, 1, 3])),
            // 빈 배열 (shape [0])
            (Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0])),
            // f64: 2진수로 정확히 표현되는 값만 사용
            (Array::from_vec(vec![0.5f64, -1.25, 2.0, 0.0], vec![2, 2]), Array::from_vec(vec![0.25f64, 1.25, -3.5, -0.0], vec![2, 2]), Array::from_vec(vec![0.75f64, 0.0, -1.5, 0.0], vec![2, 2])),
            // f64 1-D, 큰 값과 작은 값
            (Array::from_vec(vec![1e10f64, -0.125, 3.0], vec![3]), Array::from_vec(vec![1e10f64, 0.125, -3.0], vec![3]), Array::from_vec(vec![2e10f64, 0.0, 0.0], vec![3])),
        ];

        for (arr1, arr2, ans) in arr1_arr2_ans {
            let output = arr1.add(&arr2);
            match (output.storage, ans.storage) {
                (Storage::I64(output), Storage::I64(ans)) => assert_eq!(output, ans),
                (Storage::F64(output), Storage::F64(ans)) => assert_eq!(output, ans),
                _ => unreachable!()
            }
        }
    }

    #[test]
    fn mul() {
        let arr1_arr2_ans = vec![
            // 2x2 i64
            (Array::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]), Array::from_vec(vec![3i64, -2, -1, 0], vec![2, 2]), Array::from_vec(vec![3i64, -4, -3, 0], vec![2, 2])),
            // 스칼라
            (Array::from_vec(vec![-6i64], vec![]), Array::from_vec(vec![7i64], vec![]), Array::from_vec(vec![-42i64], vec![])),
            // 1-D, 0 / 1 / -1 곱
            (Array::from_vec(vec![5i64, 5, 5], vec![3]), Array::from_vec(vec![0i64, 1, -1], vec![3]), Array::from_vec(vec![0i64, 5, -5], vec![3])),
            // 3-D [2, 1, 3]
            (Array::from_vec(vec![1i64, 2, 3, 4, 5, 6], vec![2, 1, 3]), Array::from_vec(vec![2i64, 2, 2, -1, -1, -1], vec![2, 1, 3]), Array::from_vec(vec![2i64, 4, 6, -4, -5, -6], vec![2, 1, 3])),
            // 빈 배열
            (Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0])),
            // f64 2x2
            (Array::from_vec(vec![0.5f64, -1.25, 2.0, 3.0], vec![2, 2]), Array::from_vec(vec![4.0f64, 2.0, -0.5, 0.0], vec![2, 2]), Array::from_vec(vec![2.0f64, -2.5, -1.0, 0.0], vec![2, 2])),
            // f64 1-D
            (Array::from_vec(vec![1e5f64, -0.125, 1.5], vec![3]), Array::from_vec(vec![1e5f64, -8.0, 1.5], vec![3]), Array::from_vec(vec![1e10f64, 1.0, 2.25], vec![3])),
        ];
        for (arr1, arr2, ans) in arr1_arr2_ans {
            let output = arr1.mul(&arr2);
            match (output.storage, ans.storage) {
                (Storage::I64(output), Storage::I64(ans)) => assert_eq!(output, ans),
                (Storage::F64(output), Storage::F64(ans)) => assert_eq!(output, ans),
                _ => unreachable!()
            }
        }
    }

    #[test]
    #[should_panic]
    fn bool_add() {
        let arr = Array::from_vec(vec![true], vec![1]);
        arr.add(&arr);
    }

    #[test]
    #[should_panic]
    fn i64_or(){
        let arr = Array::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]);
        arr.or(&arr);
    }

    #[test]
    #[should_panic]
    fn dtype_mismatch_add() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![3]);
        arr1.add(&arr2);
    }

    #[test]
    #[should_panic]
    fn shape_mismatch_add() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![1, 3]);
        arr1.add(&arr2);
    }

    #[test]
    #[should_panic]
    fn dtype_mismatch_mul() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![3]);
        arr1.mul(&arr2);
    }

    #[test]
    #[should_panic]
    fn shape_mismatch_mul() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![3, 1]);
        arr1.mul(&arr2);
    }
}