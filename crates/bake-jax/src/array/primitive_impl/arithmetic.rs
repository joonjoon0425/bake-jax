use crate::array::Array;
use crate::array::storage::Storage;
use crate::array::odometer::Odometer;
use crate::primitive::rule::*;

fn bin_op_odometer<T: Copy, U>(a: &[T], b: &[T], a_odo: Odometer, b_odo: Odometer, f: impl Fn(T, T) -> U) -> Vec<U> {
    let mut result = Vec::with_capacity(a_odo.len());
    for (a_idx, b_idx) in a_odo.iter().zip(b_odo.iter()) {
        result.push(f(a[a_idx], b[b_idx]));
    }
    result
}

fn unary_op_odometer<T: Copy, U>(a: &[T], a_odo: Odometer, f: impl Fn(T) -> U) -> Vec<U> {
    let mut result = Vec::with_capacity(a_odo.len());
    for a_idx in a_odo.iter() {
        result.push(f(a[a_idx]));
    }
    result
}

macro_rules! bin_op {
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, $b:ident, $a_odo:ident, $b_odo:ident, [unsupported]) => {
        { let _ = ($a, $b); panic!("{} is not supported for {}", stringify!($op), stringify!($dtype))}
    };
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, $b:ident, $a_odo:ident, $b_odo:ident, [$f:expr]) => {
        {
            let data = bin_op_odometer(&$a, &$b, $a_odo, $b_odo, $f);
            Array::from_vec(data, $shape)
        }
    };
    ($op:ident, bool: $fb:tt, i64: $fi:tt, f64: $ff:tt, $dtype_check:expr, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(self, other: Array) -> Array {
                $dtype_check(self.dtype(), other.dtype());
                assert_shape_eq(self.shape(), other.shape(), stringify!(op));
                let a_odo = Odometer::new(self.layout());
                let b_odo = Odometer::new(other.layout());
                
                let shape = self.shape().to_vec();
                match (&*self.storage, &*other.storage) {
                    (Storage::Bool(a), Storage::Bool(b)) => {
                        bin_op!(@arm $op, "bool", shape, a, b, a_odo, b_odo, $fb)
                    },
                    (Storage::I64(a), Storage::I64(b)) => {
                        bin_op!(@arm $op, "i64", shape, a, b, a_odo, b_odo, $fi)
                    },
                    (Storage::F64(a), Storage::F64(b)) => {
                        bin_op!(@arm $op, "f64", shape, a, b, a_odo, b_odo, $ff)
                    },
                    _ => { panic!("the arithmetic with given dtype is not implemented, or dtype is mixed (the promotion is not implemented yet)") }
                }
                
            }
        }
    }
}

macro_rules! unary_op {
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, $a_odo:ident, [unsupported]) => {
        { let _ = $a; panic!("{} is not supported for {}", stringify!($op), stringify!($dtype))}
    };
    (@arm $op:ident, $dtype:literal, $shape:ident, $a:ident, $a_odo:ident, [$f:expr]) => {
        { let data = unary_op_odometer(&$a, $a_odo, $f); Array::from_vec(data, $shape) }
    };
    ($op:ident, bool: $fb:tt, i64: $fi:tt, f64: $ff:tt, $dtype_check:expr, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(self) -> Array {
                let a_odo = Odometer::new(self.layout());
                let shape = self.shape().to_vec();
                match &*self.storage {
                    Storage::Bool(a) => {
                        unary_op!(@arm $op, "bool", shape, a, a_odo, $fb)
                    },
                    Storage::I64(a) => {
                        unary_op!(@arm $op, "i64", shape, a, a_odo, $fi)
                    },
                    Storage::F64(a) => {
                        unary_op!(@arm $op, "f64", shape, a, a_odo, $ff)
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
    assert_add_dtype,
    "elementwise add"
);

bin_op!(
    sub,
    bool: [unsupported],
    i64: [|x, y| x - y],
    f64: [|x, y| x - y],
    assert_sub_dtype,
    "elementwise sub"
);

bin_op!(
    mul,
    bool: [|x, y| x && y],
    i64: [|x, y| x * y],
    f64: [|x, y| x * y],
    assert_mul_dtype,
    "elementwise multiplication"
);

bin_op!(
    lt,
    bool: [unsupported],
    i64: [|x, y| x < y],
    f64: [|x, y| x < y],
    assert_ord_dtype,
    "elementwise less than"
);

bin_op!(
    le,
    bool: [unsupported],
    i64: [|x, y| x <= y],
    f64: [|x, y| x <= y],
    assert_ord_dtype,
    "elementwise less than or equal"
);

bin_op!(
    gt,
    bool: [unsupported],
    i64: [|x, y| x > y],
    f64: [|x, y| x > y],
    assert_ord_dtype,
    "elementwise greater than"
);

bin_op!(
    ge,
    bool: [unsupported],
    i64: [|x, y| x >= y],
    f64: [|x, y| x >= y],
    assert_ord_dtype,
    "elementwise greater than or equal"
);

bin_op!(
    eq,
    bool: [|x, y| x == y],
    i64: [|x, y| x == y],
    f64: [|x, y| x == y],
    assert_eq_dtype,
    "elementwise equality"
);

bin_op!(
    neq,
    bool: [|x, y| x != y],
    i64: [|x, y| x != y],
    f64: [|x, y| x != y],
    assert_eq_dtype,
    "elementwise non-equality"
);

bin_op!(
    and,
    bool: [|x, y| x && y],
    i64: [unsupported],
    f64: [unsupported],
    assert_bin_logical_dtype,
    "elementwise and"
);

bin_op!(
    or,
    bool: [|x, y| x || y],
    i64: [unsupported],
    f64: [unsupported],
    assert_bin_logical_dtype,
    "elementwise or"
);

unary_op!(
    not,
    bool: [|x: bool| !x],
    i64: [|x: i64| !x],
    f64: [unsupported],
    assert_unary_logical_dtype,
    "elementwise not"
);

unary_op!(
    neg,
    bool: [unsupported],
    i64: [|x: i64| -x],
    f64: [|x: f64| -x],
    assert_neg_dtype,
    "elementwise negate"
);

unary_op!(
    tanh,
    bool: [unsupported],
    i64: [unsupported],
    f64: [|x: f64| x.tanh()],
    assert_float_dtype,
    "elementwise tanh"
);

#[cfg(test)]
mod tests {
    use crate::array::Array;
    use crate::array::storage::Storage;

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
            let output = arr1.add(arr2);
            match (&*output.storage, &*ans.storage) {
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
            let output = arr1.mul(arr2);
            match (&*output.storage, &*ans.storage) {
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
        arr.clone().or(arr);
    }

    #[test]
    #[should_panic]
    fn f64_and(){
        let arr = Array::from_vec(vec![1f64, 2., 3., 4.], vec![2, 2]);
        arr.clone().and(arr);
    }

    #[test]
    #[should_panic]
    fn dtype_mismatch_add() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![3]);
        arr1.add(arr2);
    }

    #[test]
    #[should_panic]
    fn shape_mismatch_add() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![1, 3]);
        arr1.add(arr2);
    }

    #[test]
    #[should_panic]
    fn dtype_mismatch_mul() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![3]);
        arr1.mul(arr2);
    }

    #[test]
    #[should_panic]
    fn shape_mismatch_mul() {
        let arr1 = Array::from_vec(vec![1i64, 2, 3], vec![3]);
        let arr2 = Array::from_vec(vec![1., 2., 3.], vec![3, 1]);
        arr1.mul(arr2);
    }
}

/// additional tests by cluade
#[cfg(test)]
mod claude_tests {
    use crate::array::Array;
    use crate::array::storage::Storage;

    /// 값과 shape을 같이 비교 (NaN은 같은 자리에 NaN이면 같다고 봄)
    fn assert_same(output: Array, ans: Array) {
        assert_eq!(output.shape(), ans.shape(), "shape mismatch");
        match (&*output.storage, &*ans.storage) {
            (Storage::Bool(o), Storage::Bool(a)) => assert_eq!(o, a),
            (Storage::I64(o), Storage::I64(a)) => assert_eq!(o, a),
            (Storage::F64(o), Storage::F64(a)) => {
                assert_eq!(o.len(), a.len());
                for (x, y) in o.iter().zip(a.iter()) {
                    assert!(x == y || (x.is_nan() && y.is_nan()), "{x} vs {y}");
                }
            }
            (o, a) => panic!("dtype mismatch: output {o:?}, ans {a:?}"),
        }
    }

    /// f64 허용 오차 비교 (값과 shape)
    fn assert_close(output: Array, ans: Array, tol: f64) {
        assert_eq!(output.shape(), ans.shape(), "shape mismatch");
        match (&*output.storage, &*ans.storage) {
            (Storage::F64(o), Storage::F64(a)) => {
                assert_eq!(o.len(), a.len());
                for (x, y) in o.iter().zip(a.iter()) {
                    assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{x} vs {y}");
                }
            }
            (o, a) => panic!("expected f64: output {o:?}, ans {a:?}"),
        }
    }

    fn f64_values(a: &Array) -> Vec<f64> {
        match &*a.storage {
            Storage::F64(v) => v.to_vec(),
            other => panic!("expected f64, got {other:?}"),
        }
    }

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
            let output = a.lt(b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (&*ans.storage, &*output.storage) {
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
            let output = a.le(b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (&*ans.storage, &*output.storage) {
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
            let output = a.gt(b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (&*ans.storage, &*output.storage) {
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
            let output = a.ge(b);
            if let (Storage::Bool(ans), Storage::Bool(output)) = (&*ans.storage, &*output.storage) {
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
            let output = a.eq(b);
            match (&*ans.storage, &*output.storage) {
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
            let output = a.neq(b);
            match (&*ans.storage, &*output.storage) {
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
            let output = a.and(b);
            match (&*ans.storage, &*output.storage) {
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
            let output = a.or(b);
            match (&*ans.storage, &*output.storage) {
                (Storage::Bool(ans), Storage::Bool(output)) => assert_eq!(ans, output),
                _ => unreachable!()
            }
        }
    }

    #[test]
    fn neg() {
        let arr_ans = vec![
            // i64: 양수 / 음수 / 0 / 최댓값
            (Array::from_vec(vec![1i64, -2, 0, i64::MAX], vec![2, 2]), Array::from_vec(vec![-1i64, 2, 0, -i64::MAX], vec![2, 2])),
            // 스칼라
            (Array::from_vec(vec![7i64], vec![]), Array::from_vec(vec![-7i64], vec![])),
            // 3-D [2, 1, 3]
            (Array::from_vec(vec![1i64, -2, 3, -4, 5, -6], vec![2, 1, 3]), Array::from_vec(vec![-1i64, 2, -3, 4, -5, 6], vec![2, 1, 3])),
            // 빈 배열
            (Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0])),
            // f64: 무한대, NaN 포함
            (Array::from_vec(vec![0.5f64, -1.25, f64::INFINITY, f64::NAN], vec![4]), Array::from_vec(vec![-0.5f64, 1.25, f64::NEG_INFINITY, f64::NAN], vec![4])),
        ];
        for (arr, ans) in arr_ans {
            assert_same(arr.neg(), ans);
        }
    }

    /// -0.0 == 0.0 이라서 부호는 따로 확인
    #[test]
    fn neg_signed_zero() {
        let out = f64_values(&Array::from_vec(vec![0.0f64, -0.0], vec![2]).neg());
        assert!(out[0] == 0.0 && out[0].is_sign_negative(), "-(0.0) should be -0.0");
        assert!(out[1] == 0.0 && out[1].is_sign_positive(), "-(-0.0) should be 0.0");
    }

    /// 두 번 부호를 바꾸면 원래 값
    #[test]
    fn neg_involution() {
        let x = Array::from_vec(vec![3i64, -8, 0, i64::MAX], vec![4]);
        assert_same(x.clone().neg().neg(), x.clone());
        let y = Array::from_vec(vec![0.125f64, -2.5, 1e300], vec![3]);
        assert_same(y.clone().neg().neg(), y.clone());
    }

    #[test]
    fn not() {
        let arr_ans = vec![
            // bool: 논리 NOT
            (Array::from_vec(vec![true, false, false, true], vec![2, 2]), Array::from_vec(vec![false, true, true, false], vec![2, 2])),
            (Array::from_vec(vec![false], vec![]), Array::from_vec(vec![true], vec![])),
            (Array::from_vec(Vec::<bool>::new(), vec![0]), Array::from_vec(Vec::<bool>::new(), vec![0])),
            // i64: 비트 NOT (!x == -x - 1)
            (Array::from_vec(vec![0i64, -1, 5, i64::MAX], vec![4]), Array::from_vec(vec![-1i64, 0, -6, i64::MIN], vec![4])),
        ];
        for (arr, ans) in arr_ans {
            assert_same(arr.not(), ans);
        }
    }

    /// 정확히 떨어지는 값들
    #[test]
    fn tanh_exact() {
        let arr_ans = vec![
            (Array::from_vec(vec![0.0f64, f64::INFINITY, f64::NEG_INFINITY, f64::NAN], vec![2, 2]), Array::from_vec(vec![0.0f64, 1.0, -1.0, f64::NAN], vec![2, 2])),
            (Array::from_vec(vec![0.0f64], vec![]), Array::from_vec(vec![0.0f64], vec![])),
            (Array::from_vec(Vec::<f64>::new(), vec![0]), Array::from_vec(Vec::<f64>::new(), vec![0])),
        ];
        for (arr, ans) in arr_ans {
            assert_same(arr.tanh(), ans);
        }
        // tanh(-0.0) == -0.0 (부호 유지)
        let out = f64_values(&Array::from_vec(vec![-0.0f64], vec![1]).tanh());
        assert!(out[0] == 0.0 && out[0].is_sign_negative());
    }

    /// 정의식 (e^{2x} - 1) / (e^{2x} + 1) 와 비교 (작은 |x|에서만; 큰 x는 이 식이 넘침)
    #[test]
    fn tanh_matches_definition() {
        let xs = vec![-3.0f64, -1.0, -0.5, -1e-3, 1e-3, 0.5, 1.0, 3.0];
        let expected: Vec<f64> = xs.iter().map(|&x| ((2.0 * x).exp() - 1.0) / ((2.0 * x).exp() + 1.0)).collect();
        assert_close(Array::from_vec(xs, vec![2, 4]).tanh(), Array::from_vec(expected, vec![2, 4]), 1e-12);
    }

    /// 홀함수: tanh(-x) == -tanh(x), 그리고 |tanh(x)| <= 1
    #[test]
    fn tanh_odd_and_bounded() {
        let xs = vec![0.1f64, 0.7, 2.0, 10.0, 50.0];
        let pos = f64_values(&Array::from_vec(xs.clone(), vec![5]).tanh());
        let neg = f64_values(&Array::from_vec(xs.iter().map(|x| -x).collect(), vec![5]).tanh());
        for (p, n) in pos.iter().zip(neg.iter()) {
            assert_eq!(*p, -*n);
            assert!(p.abs() <= 1.0);
        }
    }

        #[test]
    fn sub() {
        let arr1_arr2_ans = vec![
            // 2x2 i64
            (Array::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]), Array::from_vec(vec![3i64, -2, -1, 0], vec![2, 2]), Array::from_vec(vec![-2i64, 4, 4, 4], vec![2, 2])),
            // 스칼라 (shape [])
            (Array::from_vec(vec![7i64], vec![]), Array::from_vec(vec![-10i64], vec![]), Array::from_vec(vec![17i64], vec![])),
            // 1-D, 0과 음수, 자기 자신 빼기
            (Array::from_vec(vec![0i64, -5, 100], vec![3]), Array::from_vec(vec![0i64, -5, 101], vec![3]), Array::from_vec(vec![0i64, 0, -1], vec![3])),
            // 3-D [2, 1, 3], 크기 1 축 포함
            (Array::from_vec(vec![10i64, 20, 30, 40, 50, 60], vec![2, 1, 3]), Array::from_vec(vec![1i64, 2, 3, 4, 5, 6], vec![2, 1, 3]), Array::from_vec(vec![9i64, 18, 27, 36, 45, 54], vec![2, 1, 3])),
            // 빈 배열 (shape [0])
            (Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0]), Array::from_vec(Vec::<i64>::new(), vec![0])),
            // f64: 2진수로 정확히 표현되는 값만 사용
            (Array::from_vec(vec![0.5f64, -1.25, 2.0, 0.0], vec![2, 2]), Array::from_vec(vec![0.25f64, 1.25, -3.5, 0.0], vec![2, 2]), Array::from_vec(vec![0.25f64, -2.5, 5.5, 0.0], vec![2, 2])),
            // f64 1-D, 큰 값과 작은 값
            (Array::from_vec(vec![2e10f64, -0.125, 3.0], vec![3]), Array::from_vec(vec![1e10f64, -0.125, -3.0], vec![3]), Array::from_vec(vec![1e10f64, 0.0, 6.0], vec![3])),
        ];
 
        for (arr1, arr2, ans) in arr1_arr2_ans {
            let output = arr1.sub(arr2);
            match (&*output.storage, &*ans.storage) {
                (Storage::Bool(output), Storage::Bool(ans)) => assert_eq!(output, ans),
                (Storage::I64(output), Storage::I64(ans)) => assert_eq!(output, ans),
                (Storage::F64(output), Storage::F64(ans)) => assert_eq!(output, ans),
                _ => unreachable!()
            }
        }
    }
 
    /// x - y == x + (-y)
    #[test]
    fn sub_is_add_neg() {
        let x = Array::from_vec(vec![1.5f64, -2.0, 0.25, 8.0], vec![2, 2]);
        let y = Array::from_vec(vec![0.5f64, 3.0, -0.75, 8.0], vec![2, 2]);
        match (&*x.clone().sub(y.clone()).storage, &*x.add(y.neg()).storage) {
            (Storage::F64(output), Storage::F64(ans)) => assert_eq!(output, ans),
            _ => unreachable!()
        }
    }
 
    /// StableHLO subtract은 bool을 지원하지 않음
    #[test] #[should_panic] fn sub_bool_panics() {
        Array::from_vec(vec![true], vec![1]).sub(Array::from_vec(vec![false], vec![1]));
    }

    // ---- 지원하지 않는 dtype ----
    #[test] #[should_panic] fn neg_bool_panics() { Array::from_vec(vec![true], vec![1]).neg(); }
    #[test] #[should_panic] fn not_f64_panics() { Array::from_vec(vec![1.0f64], vec![1]).not(); }
    #[test] #[should_panic] fn tanh_bool_panics() { Array::from_vec(vec![true], vec![1]).tanh(); }
    #[test] #[should_panic] fn tanh_i64_panics() { Array::from_vec(vec![1i64], vec![1]).tanh(); }
    // 빈 배열이어도 지원하지 않는 dtype이면 panic
    #[test] #[should_panic] fn tanh_i64_empty_panics() { Array::from_vec(Vec::<i64>::new(), vec![0]).tanh(); }


    // ---- 지원하지 않는 dtype / 잘못된 입력 ----
    #[test] #[should_panic] fn lt_bool_panics() { let x = b(vec![true], vec![1]); x.clone().lt(x); }
    #[test] #[should_panic] fn le_bool_panics() { let x = b(vec![true], vec![1]); x.clone().le(x); }
    #[test] #[should_panic] fn gt_bool_panics() { let x = b(vec![true], vec![1]); x.clone().gt(x); }
    #[test] #[should_panic] fn ge_bool_panics() { let x = b(vec![true], vec![1]); x.clone().ge(x); }
    #[test] #[should_panic] fn and_i64_panics() { let x = i(vec![1], vec![1]); x.clone().and(x); }
    #[test] #[should_panic] fn and_f64_panics() { let x = f(vec![1.0], vec![1]); x.clone().and(x); }
    #[test] #[should_panic] fn or_i64_panics() { let x = i(vec![1], vec![1]); x.clone().or(x); }
    #[test] #[should_panic] fn or_f64_panics() { let x = f(vec![1.0], vec![1]); x.clone().or(x); }
    // 빈 배열이어도 지원하지 않는 dtype이면 panic
    #[test] #[should_panic] fn lt_bool_empty_panics() { let x = b(vec![], vec![0]); x.clone().lt(x); }
    // dtype 불일치
    #[test] #[should_panic] fn add_dtype_mismatch_panics() { i(vec![1], vec![1]).add(f(vec![1.0], vec![1])); }
    // shape 불일치 (원소 수가 같아도)
    #[test] #[should_panic] fn add_shape_mismatch_panics() { i(vec![1, 2, 3, 4], vec![2, 2]).add(i(vec![1, 2, 3, 4], vec![4])); }
}