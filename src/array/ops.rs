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

macro_rules! unary_op {
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, [unsupported]) => {
        { let _ = $a; panic!("{} is not supported for {}", stringify!($op), stringify!($dtype))}
    };
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, [$f:expr]) => {
        { let data = $a.iter().map(|&x| $f(x)).collect(); Array::from_vec(data, $shape) }
    };
    ($op:ident, bool: $fb:tt, i64: $fi:tt, f64: $ff:tt, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(&self) -> Array {
                let shape = self.shape().to_vec();
                match &self.storage {
                    Storage::Bool(a) => {
                        unary_op!(@arm $op, "bool", shape, a, $fb)
                    },
                    Storage::I64(a) => {
                        unary_op!(@arm $op, "i64", shape, a, $fi)
                    },
                    Storage::F64(a) => {
                        unary_op!(@arm $op, "f64", shape, a, $ff)
                    },
                }
                
            }
        }
    }
}

bin_op!(
    add,
    bool: [|x, y| x || y],
    i64: [|x, y| x + y],
    f64: [|x, y| x + y],
    "elementwise add"
);

bin_op!(
    mul,
    bool: [|x, y| x && y],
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

unary_op!(
    not,
    bool: [|x: bool| !x],
    i64: [|x: i64| !x],
    f64: [unsupported],
    "elementwise not"
);

unary_op!(
    tanh,
    bool: [unsupported],
    i64: [unsupported],
    f64: [|x: f64| x.tanh()],
    "elementwise tanh"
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
            // bool
            (Array::from_vec(vec![false, false, true], vec![3, 1]), Array::from_vec(vec![false, true, true], vec![3, 1]), Array::from_vec(vec![false, true, true], vec![3, 1])),
            (Array::from_vec(vec![true, false, false], vec![3, 1]), Array::from_vec(vec![false, true, false], vec![3, 1]), Array::from_vec(vec![true, true, false], vec![3, 1])),
        ];

        for (arr1, arr2, ans) in arr1_arr2_ans {
            let output = arr1.add(&arr2);
            match (output.storage, ans.storage) {
                (Storage::Bool(output), Storage::Bool(ans)) => assert_eq!(output, ans),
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
            // bool
            (Array::from_vec(vec![false, false, true], vec![3, 1]), Array::from_vec(vec![false, true, true], vec![3, 1]), Array::from_vec(vec![false, false, true], vec![3, 1])),
            (Array::from_vec(vec![true, false, false], vec![3, 1]), Array::from_vec(vec![true, true, false], vec![3, 1]), Array::from_vec(vec![true, false, false], vec![3, 1])),
        ];
        for (arr1, arr2, ans) in arr1_arr2_ans {
            let output = arr1.mul(&arr2);
            match (output.storage, ans.storage) {
                (Storage::Bool(output), Storage::Bool(ans)) => assert_eq!(output, ans),
                (Storage::I64(output), Storage::I64(ans)) => assert_eq!(output, ans),
                (Storage::F64(output), Storage::F64(ans)) => assert_eq!(output, ans),
                _ => unreachable!()
            }
        }
    }
    
    #[test]
    #[should_panic]
    fn i64_or(){
        let arr = Array::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]);
        arr.or(&arr);
    }

    #[test]
    #[should_panic]
    fn f64_and(){
        let arr = Array::from_vec(vec![1f64, 2., 3., 4.], vec![2, 2]);
        arr.and(&arr);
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

/// additional tests by cluade
#[cfg(test)]
mod claude_tests {
    use bake_jax::array::Array;

use crate::array::storage::Storage;

    fn i(v: Vec<i64>, s: Vec<usize>) -> Array { Array::from_vec(v, s) }
    fn f(v: Vec<f64>, s: Vec<usize>) -> Array { Array::from_vec(v, s) }
    fn b(v: Vec<bool>, s: Vec<usize>) -> Array { Array::from_vec(v, s) }

    #[test]
    fn lt() {
        let arr1_arr2_ans = vec![
            // i64: 작음 / 같음 / 큼, 음수 포함
            (Array::from_vec(vec![1i64, 2, 3, -4], vec![2, 2]), Array::from_vec(vec![2i64, 2, 1, -3], vec![2, 2]), Array::from_vec(vec![true, false, false, true], vec![2, 2])),
            // 스칼라
            (Array::from_vec(vec![-1i64], vec![]), Array::from_vec(vec![0i64], vec![]), Array::from_vec(vec![true], vec![])),
            // f64: -0.0과 0.0은 같음, NaN과의 비교는 전부 false
            (Array::from_vec(vec![-0.0f64, 0.5, f64::NAN, 1.0], vec![4]), Array::from_vec(vec![0.0f64, 0.25, 1.0, f64::NAN], vec![4]), Array::from_vec(vec![false, false, false, false], vec![4])),
            // f64: 무한대
            (Array::from_vec(vec![f64::NEG_INFINITY, 1e300, -1.5], vec![3]), Array::from_vec(vec![-1e300f64, f64::INFINITY, -1.25], vec![3]), Array::from_vec(vec![true, true, true], vec![3])),
            // 빈 배열
            (Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<bool>::new(), vec![0])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.lt(&b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (ans.storage, output.storage) {
                assert_eq!(ans, output);
            } else {
                unreachable!()
            }
        }
    }

    #[test]
    fn le() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![1i64, 2, 3, -4], vec![2, 2]), Array::from_vec(vec![2i64, 2, 1, -3], vec![2, 2]), Array::from_vec(vec![true, true, false, true], vec![2, 2])),
            (Array::from_vec(vec![0i64], vec![]), Array::from_vec(vec![0i64], vec![]), Array::from_vec(vec![true], vec![])),
            (Array::from_vec(vec![-0.0f64, 0.5, f64::NAN, 1.0], vec![4]), Array::from_vec(vec![0.0f64, 0.25, 1.0, f64::NAN], vec![4]), Array::from_vec(vec![true, false, false, false], vec![4])),
            (Array::from_vec(vec![f64::INFINITY, -2.0], vec![2]), Array::from_vec(vec![f64::INFINITY, -2.0], vec![2]), Array::from_vec(vec![true, true], vec![2])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.le(&b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (ans.storage, output.storage) {
                assert_eq!(ans, output);
            } else {
                unreachable!()
            }
        }
    }

    #[test]
    fn gt() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![1i64, 2, 3, -4], vec![2, 2]), Array::from_vec(vec![2i64, 2, 1, -3], vec![2, 2]), Array::from_vec(vec![false, false, true, false], vec![2, 2])),
            (Array::from_vec(vec![5i64], vec![]), Array::from_vec(vec![-5i64], vec![]), Array::from_vec(vec![true], vec![])),
            (Array::from_vec(vec![0.0f64, 0.5, f64::NAN, 1.0], vec![4]), Array::from_vec(vec![-0.0f64, 0.25, 1.0, f64::NAN], vec![4]), Array::from_vec(vec![false, true, false, false], vec![4])),
            (Array::from_vec(vec![f64::INFINITY, -1.25], vec![2]), Array::from_vec(vec![1e300f64, -1.5], vec![2]), Array::from_vec(vec![true, true], vec![2])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.gt(&b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (ans.storage, output.storage) {
                assert_eq!(ans, output);
            } else {
                unreachable!()
            }
        }
    }

    #[test]
    fn ge() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![1i64, 2, 3, -4], vec![2, 2]), Array::from_vec(vec![2i64, 2, 1, -3], vec![2, 2]), Array::from_vec(vec![false, true, true, false], vec![2, 2])),
            (Array::from_vec(vec![0i64], vec![]), Array::from_vec(vec![0i64], vec![]), Array::from_vec(vec![true], vec![])),
            (Array::from_vec(vec![0.0f64, 0.5, f64::NAN, 1.0], vec![4]), Array::from_vec(vec![-0.0f64, 0.25, 1.0, f64::NAN], vec![4]), Array::from_vec(vec![true, true, false, false], vec![4])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.ge(&b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (ans.storage, output.storage) {
                assert_eq!(ans, output);
            } else {
                unreachable!()
            }
        }
    }

    #[test]
    fn eq() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![true, true, false, false], vec![2, 2]), Array::from_vec(vec![true, false, true, false], vec![2, 2]), Array::from_vec(vec![true, false, false, true], vec![2, 2])),
            (Array::from_vec(vec![1i64, -2, 3], vec![3]), Array::from_vec(vec![1i64, 2, -3], vec![3]), Array::from_vec(vec![true, false, false], vec![3])),
            // f64: -0.0 == 0.0 은 true, NaN == NaN 은 false
            (Array::from_vec(vec![-0.0f64, f64::NAN, 0.5, f64::INFINITY], vec![2, 2]), Array::from_vec(vec![0.0f64, f64::NAN, 0.5, f64::INFINITY], vec![2, 2]), Array::from_vec(vec![true, false, true, true], vec![2, 2])),
            (Array::from_vec(Vec::<f64>::new(), vec![0]), Array::from_vec(Vec::<f64>::new(), vec![0]), Array::from_vec(Vec::<bool>::new(), vec![0])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.eq(&b);
            match (ans.storage, output.storage) {
                (Storage::Bool(ans), Storage::Bool(output)) => assert_eq!(ans, output),
                (Storage::I64(ans), Storage::I64(output)) => assert_eq!(ans, output),
                (Storage::F64(ans), Storage::F64(output)) => assert_eq!(ans, output),
                _ => unreachable!()
            }
        }
    }

    #[test]
    fn neq() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![true, true, false, false], vec![2, 2]), Array::from_vec(vec![true, false, true, false], vec![2, 2]), Array::from_vec(vec![false, true, true, false], vec![2, 2])),
            (Array::from_vec(vec![1i64, -2, 3], vec![3]), Array::from_vec(vec![1i64, 2, -3], vec![3]), Array::from_vec(vec![false, true, true], vec![3])),
            // f64: NaN != NaN 은 true
            (Array::from_vec(vec![-0.0f64, f64::NAN, 0.5, f64::INFINITY], vec![2, 2]), Array::from_vec(vec![0.0f64, f64::NAN, 0.5, f64::INFINITY], vec![2, 2]), Array::from_vec(vec![false, true, false, false], vec![2, 2])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.neq(&b);
            match (ans.storage, output.storage) {
                (Storage::Bool(ans), Storage::Bool(output)) => assert_eq!(ans, output),
                (Storage::I64(ans), Storage::I64(output)) => assert_eq!(ans, output),
                (Storage::F64(ans), Storage::F64(output)) => assert_eq!(ans, output),
                _ => unreachable!()
            }
        }
    }

    #[test]
    fn and() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![true, true, false, false], vec![2, 2]), Array::from_vec(vec![true, false, true, false], vec![2, 2]), Array::from_vec(vec![true, false, false, false], vec![2, 2])),
            (Array::from_vec(vec![true], vec![]), Array::from_vec(vec![false], vec![]), Array::from_vec(vec![false], vec![])),
            (Array::from_vec(Vec::<bool>::new(), vec![0]), Array::from_vec(Vec::<bool>::new(), vec![0]), Array::from_vec(Vec::<bool>::new(), vec![0])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.and(&b);
            match (ans.storage, output.storage) {
                (Storage::Bool(ans), Storage::Bool(output)) => assert_eq!(ans, output),
                _ => unreachable!()
            }
        }
    }

    #[test]
    fn or() {
        let arr1_arr2_ans = vec![
            (Array::from_vec(vec![true, true, false, false], vec![2, 2]), Array::from_vec(vec![true, false, true, false], vec![2, 2]), Array::from_vec(vec![true, true, true, false], vec![2, 2])),
            (Array::from_vec(vec![false], vec![]), Array::from_vec(vec![false], vec![]), Array::from_vec(vec![false], vec![])),
            (Array::from_vec(vec![false, true, false], vec![1, 3]), Array::from_vec(vec![false, false, true], vec![1, 3]), Array::from_vec(vec![false, true, true], vec![1, 3])),
        ];
        for (a, b, ans) in arr1_arr2_ans {
            let output = a.or(&b);
            match (ans.storage, output.storage) {
                (Storage::Bool(ans), Storage::Bool(output)) => assert_eq!(ans, output),
                _ => unreachable!()
            }
        }
    }

    // ---- 지원하지 않는 dtype / 잘못된 입력 ----
    #[test] #[should_panic] fn lt_bool_panics() { let x = b(vec![true], vec![1]); x.lt(&x); }
    #[test] #[should_panic] fn le_bool_panics() { let x = b(vec![true], vec![1]); x.le(&x); }
    #[test] #[should_panic] fn gt_bool_panics() { let x = b(vec![true], vec![1]); x.gt(&x); }
    #[test] #[should_panic] fn ge_bool_panics() { let x = b(vec![true], vec![1]); x.ge(&x); }
    #[test] #[should_panic] fn and_i64_panics() { let x = i(vec![1], vec![1]); x.and(&x); }
    #[test] #[should_panic] fn and_f64_panics() { let x = f(vec![1.0], vec![1]); x.and(&x); }
    #[test] #[should_panic] fn or_i64_panics() { let x = i(vec![1], vec![1]); x.or(&x); }
    #[test] #[should_panic] fn or_f64_panics() { let x = f(vec![1.0], vec![1]); x.or(&x); }
    // 빈 배열이어도 지원하지 않는 dtype이면 panic
    #[test] #[should_panic] fn lt_bool_empty_panics() { let x = b(vec![], vec![0]); x.lt(&x); }
    // dtype 불일치
    #[test] #[should_panic] fn add_dtype_mismatch_panics() { i(vec![1], vec![1]).add(&f(vec![1.0], vec![1])); }
    // shape 불일치 (원소 수가 같아도)
    #[test] #[should_panic] fn add_shape_mismatch_panics() { i(vec![1, 2, 3, 4], vec![2, 2]).add(&i(vec![1, 2, 3, 4], vec![4])); }
}