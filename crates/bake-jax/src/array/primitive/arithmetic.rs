use crate::array::Array;
use crate::array::kernel::arithmetic::{bin_op_kernel, unary_op_kernel};
use crate::array::storage::Storage;
use crate::array::odometer::Odometer;
use crate::array::utils::numel;
use crate::primitive::rule::*;

macro_rules! bin_op {
    (@arm $op:ident, $dtype:literal, $lhs:ident, $rhs:ident, $lhs_odo:ident, $rhs_odo:ident, $result_shape:ident, [unsupp]) => {
        { let _ = ($lhs, $rhs); unreachable!("This code should not be reachable, since the dtype and shape check will filter this case: dtype: {}, op: {}", $dtype, stringify!($op)); }
    };
    (@arm $op:ident, $dtype:literal, $lhs:ident, $rhs:ident, $lhs_odo:ident, $rhs_odo:ident, $result_shape:ident, [$elemwise_f:expr]) => {{
        let numel = numel(&$result_shape);

        let mut dst = vec![Default::default(); numel];
        bin_op_kernel(&mut dst, $lhs, $rhs, $lhs_odo, $rhs_odo, $elemwise_f);
        Array::from_vec(dst, $result_shape)
    }};
    ($op:ident, Bool: $elemwise_bool:tt, I64: $elemwise_i64:tt, F64: $elemwise_f64:tt, $dtype_check:ident, $shape_check:ident, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(self, other: Array) -> Array {
                $dtype_check(self.dtype(), other.dtype());
                $shape_check(self.shape(), other.shape(), stringify!($op));
                let lhs_odo = Odometer::new(self.layout());
                let rhs_odo = Odometer::new(other.layout());

                let shape = self.shape().to_vec();
                
                match (&**self.storage(), &**other.storage()) {
                    (Storage::Bool(lhs), Storage::Bool(rhs)) => {
                        bin_op!(@arm $op, "bool", lhs, rhs, lhs_odo, rhs_odo, shape, $elemwise_bool)
                    },
                    (Storage::I64(lhs), Storage::I64(rhs)) => {
                        bin_op!(@arm $op, "i64", lhs, rhs, lhs_odo, rhs_odo, shape, $elemwise_i64)
                    },
                    (Storage::F64(lhs), Storage::F64(rhs)) => {
                        bin_op!(@arm $op, "f64", lhs, rhs, lhs_odo, rhs_odo, shape, $elemwise_f64)
                    },
                    _ => { unreachable!("This code should not be reachable. Check if you haven't implemented {} operation for newly added dtypes.", stringify!($op)) }
                }
            }
        }
    }
}

macro_rules! unary_op {
    (@arm $op:ident, $dtype:literal, $src:ident, $odo:ident, $result_shape:ident, [unsupp]) => {
        { let _ = $src; unreachable!("This code should not be reachable, since the dtype and shape check will filter this case: dtype: {}, op: {}", $dtype, stringify!($op)); }
    };
    (@arm $op:ident, $dtype:literal, $src:ident, $odo:ident, $result_shape:ident, [$f:expr]) => {{
        let numel = numel(&$result_shape);

        let mut dst = vec![Default::default(); numel];
        unary_op_kernel(&mut dst, $src, $odo, $f);
        Array::from_vec(dst, $result_shape)
    }};
    ($op:ident, Bool: $elemwise_bool:tt, I64: $elemwise_i64:tt, F64: $elemwise_f64:tt, $dtype_check:ident, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(self) -> Array {
                $dtype_check(self.dtype());
                let src_odo = Odometer::new(self.layout());
                let shape = self.shape().to_vec();
                match &**self.storage() {
                    Storage::Bool(src) => {
                        unary_op!(@arm $op, "bool", src, src_odo, shape, $elemwise_bool)    
                    },
                    Storage::I64(src) => {
                        unary_op!(@arm $op, "i64", src, src_odo, shape, $elemwise_i64)
                    },
                    Storage::F64(src) => {
                        unary_op!(@arm $op, "f64", src, src_odo, shape, $elemwise_f64)
                    },
                }
            }
        }
    }
}

bin_op!(
    add,
    Bool: [|x, y| x || y],
    I64: [|x, y| x + y],
    F64: [|x, y| x + y],
    assert_add_dtype,
    assert_shape_eq,
    "elementwise `add` operation"
);

bin_op!(
    mul,
    Bool: [|x, y| x && y],
    I64: [|x, y| x * y],
    F64: [|x, y| x * y],
    assert_mul_dtype,
    assert_shape_eq,
    "elementwise `mul` operation"
);

bin_op!(
    sub,
    Bool: [unsupp],
    I64: [|x, y| x - y],
    F64: [|x, y| x - y],
    assert_sub_dtype,
    assert_shape_eq,
    "elementwise `sub` operation"
);

bin_op!(
    lt,
    Bool: [unsupp],
    I64: [|x, y| x < y],
    F64: [|x, y| x < y],
    assert_lt_dtype,
    assert_shape_eq,
    "elementwise `lt` operation" 
);

bin_op!(
    le,
    Bool: [unsupp],
    I64: [|x, y| x <= y],
    F64: [|x, y| x <= y],
    assert_le_dtype,
    assert_shape_eq,
    "elementwise `le` operation" 
);

bin_op!(
    gt,
    Bool: [unsupp],
    I64: [|x, y| x > y],
    F64: [|x, y| x > y],
    assert_gt_dtype,
    assert_shape_eq,
    "elementwise `gt` operation" 
);

bin_op!(
    ge,
    Bool: [unsupp],
    I64: [|x, y| x >= y],
    F64: [|x, y| x >= y],
    assert_ge_dtype,
    assert_shape_eq,
    "elementwise `ge` operation" 
);

bin_op!(
    eq,
    Bool: [|x, y| x == y],
    I64: [|x, y| x == y],
    F64: [|x, y| x == y],
    assert_eq_dtype,
    assert_shape_eq,
    "elementwise `eq` operation"
);

bin_op!(
    neq,
    Bool: [|x, y| x != y],
    I64: [|x, y| x != y],
    F64: [|x, y| x != y],
    assert_neq_dtype,
    assert_shape_eq,
    "elementwise `neq` operation"
);

bin_op!(
    and,
    Bool: [|x, y| x && y],
    I64: [unsupp],
    F64: [unsupp],
    assert_and_dtype,
    assert_shape_eq,
    "elementwise `and` operation"
);

bin_op!(
    or,
    Bool: [|x, y| x || y],
    I64: [unsupp],
    F64: [unsupp],
    assert_or_dtype,
    assert_shape_eq,
    "elementwise `or` operation"
);

unary_op!(
    not,
    Bool: [|x| !x],
    I64: [|x| !x],
    F64: [unsupp],
    assert_not_dtype,
    "elementwise `not` operation"
);

unary_op!(
    neg,
    Bool: [unsupp],
    I64: [|x| -x],
    F64: [|x| -x],
    assert_neg_dtype,
    "elementwise `neg` operation"
);

unary_op!(
    tanh,
    Bool: [unsupp],
    I64: [unsupp],
    F64: [|x| x.tanh()],
    assert_float_dtype,
    "elementwise `tanh` operation"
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

/// this test checks whether the direct `Array` operation call's primitive rules matches the `aval_eval`
#[cfg(test)]
mod claude_tests_rule_match {
    //! 규칙(`primitive::rule`, `aval_eval`)과 실제 계산(`Array`)이 같은 말을 하는지 확인한다.
    //! - 값이 맞는지는 보지 않는다. 그건 각 연산의 테스트가 맡는다.
    //! - 어긋난 것을 모두 모아서 한 번에 보여 준다.
    //!
    //! 새 연산을 넣을 때
    //! - `Primitive`에 있는 연산: `primitive_name`과 `primitive_cases`에 추가
    //! - 아직 없는 연산: `bin_ops`나 `unary_ops`에 추가

    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::array::Array;
    use crate::primitive::Primitive;
    use crate::primitive::rule::*;
    use crate::tensor::aval::aval_eval;
    use crate::tensor::{DType, Tensor, bind};

    const DTYPES: [DType; 3] = [DType::Bool, DType::I64, DType::F64];

    /// 비교 연산처럼 출력이 항상 `Bool`인지, 입력을 따라가는지
    #[derive(Clone, Copy)]
    enum Out { Bool, SameAsInput }

    impl Out {
        fn dtype(self, input: DType) -> DType {
            match self { Out::Bool => DType::Bool, Out::SameAsInput => input }
        }
    }

    type BinOp = (&'static str, fn(Array, Array) -> Array, fn(DType, DType), Out);
    type UnaryOp = (&'static str, fn(Array) -> Array, fn(DType), Out);

    fn bin_ops() -> Vec<BinOp> {
        vec![
            ("add", |a, b| a.add(b), assert_add_dtype, Out::SameAsInput),
            ("sub", |a, b| a.sub(b), assert_sub_dtype, Out::SameAsInput),
            ("mul", |a, b| a.mul(b), assert_mul_dtype, Out::SameAsInput),
            ("lt", |a, b| a.lt(b), assert_lt_dtype, Out::Bool),
            ("le", |a, b| a.le(b), assert_le_dtype, Out::Bool),
            ("gt", |a, b| a.gt(b), assert_gt_dtype, Out::Bool),
            ("ge", |a, b| a.ge(b), assert_ge_dtype, Out::Bool),
            ("eq", |a, b| a.eq(b), assert_eq_dtype, Out::Bool),
            ("neq", |a, b| a.neq(b), assert_neq_dtype, Out::Bool),
            ("and", |a, b| a.and(b), assert_and_dtype, Out::Bool),
            ("or", |a, b| a.or(b), assert_or_dtype, Out::Bool),
        ]
    }

    fn unary_ops() -> Vec<UnaryOp> {
        vec![
            ("not", |a| a.not(), assert_not_dtype, Out::SameAsInput),
            ("neg", |a| a.neg(), assert_neg_dtype, Out::SameAsInput),
            ("tanh", |a| a.tanh(), assert_float_dtype, Out::SameAsInput),
            ("reduce_sum", |a| a.reduce_sum(vec![1]), assert_reduce_sum_dtype, Out::SameAsInput),
            ("reduce_prod", |a| a.reduce_prod(vec![1]), assert_reduce_prod_dtype, Out::SameAsInput),
        ]
    }

    /// panic하면 `None`
    fn run<R>(f: impl FnOnce() -> R) -> Option<R> {
        catch_unwind(AssertUnwindSafe(f)).ok()
    }

    /// panic 메시지. panic하지 않으면 `None`
    fn panic_message<R>(f: impl FnOnce() -> R) -> Option<String> {
        let e = catch_unwind(AssertUnwindSafe(f)).err()?;
        let message = e.downcast_ref::<String>().cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        Some(message.unwrap_or_default())
    }

    /// 규칙이 걸렀어야 할 입력이 `unreachable!`까지 내려갔는지
    fn hits_unreachable<R>(f: impl FnOnce() -> R) -> bool {
        panic_message(f).is_some_and(|m| m.contains("entered unreachable code"))
    }

    fn report(mismatches: Vec<String>) {
        assert!(mismatches.is_empty(), "규칙과 계산이 어긋남:\n{}", mismatches.join("\n"));
    }

    /// 규칙과 계산을 비교한다. 둘 다 panic하거나, 둘 다 되고 결과가 같아야 한다.
    fn compare<T: PartialEq + std::fmt::Debug>(case: String, rule: Option<T>, real: Option<T>, mismatches: &mut Vec<String>) {
        if rule != real {
            let show = |x: Option<T>| x.map_or("panic".to_string(), |x| format!("{x:?}"));
            mismatches.push(format!("- {case}: 규칙 = {}, 계산 = {}", show(rule), show(real)));
        }
    }

    /// `assert_*_dtype`과 `Array` 메서드가 같은 dtype을 받고, 출력 dtype도 맞는지
    /// - `Array` 메서드가 규칙을 직접 부르므로, 규칙이 필요 이상으로 좁은 것은 여기서 드러나지 않는다.
    #[test]
    fn array_methods_match_dtype_rules() {
        let ones = |dtype| Array::ones(vec![2, 3], dtype);
        let mut mismatches = vec![];

        for (name, method, rule, out) in bin_ops() {
            for lhs in DTYPES {
                for rhs in DTYPES {
                    let expected = run(|| rule(lhs, rhs)).map(|_| out.dtype(lhs));
                    let real = run(|| method(ones(lhs), ones(rhs)).dtype());
                    compare(format!("{name}({lhs:?}, {rhs:?})"), expected, real, &mut mismatches);
                    if hits_unreachable(|| method(ones(lhs), ones(rhs))) {
                        mismatches.push(format!("- {name}({lhs:?}, {rhs:?}): 검사가 거르지 못하고 unreachable!에 닿음"));
                    }
                }
            }
        }
        for (name, method, rule, out) in unary_ops() {
            for operand in DTYPES {
                let expected = run(|| rule(operand)).map(|_| out.dtype(operand));
                let real = run(|| method(ones(operand)).dtype());
                compare(format!("{name}({operand:?})"), expected, real, &mut mismatches);
                if hits_unreachable(|| method(ones(operand))) {
                    mismatches.push(format!("- {name}({operand:?}): 검사가 거르지 못하고 unreachable!에 닿음"));
                }
            }
        }
        report(mismatches);
    }

    /// shape이 다르면 거부하고, 메시지에 연산 이름이 나오는지
    #[test]
    fn array_methods_reject_shape_mismatch() {
        // 원소 수가 같은 경우도 넣는다. 개수만 보면 놓친다.
        let shapes = [(vec![2, 3], vec![3, 2]), (vec![2, 2], vec![4]), (vec![2], vec![3]), (vec![3], vec![2]), (vec![1], vec![])];
        let mut problems = vec![];

        for (name, method, rule, _) in bin_ops() {
            let dtype = DTYPES.into_iter().find(|&d| run(|| rule(d, d)).is_some()).expect("허용하는 dtype이 없음");
            for (lhs, rhs) in &shapes {
                match panic_message(|| method(Array::ones(lhs.clone(), dtype), Array::ones(rhs.clone(), dtype))) {
                    None => problems.push(format!("- {name}({lhs:?}, {rhs:?}): panic하지 않음")),
                    Some(m) if !m.contains(&format!("{name}:")) => problems.push(format!("- {name}({lhs:?}, {rhs:?}): 연산 이름이 없음: {m}")),
                    Some(_) => {}
                }
            }
        }
        report(problems);
    }

    /// `Primitive`에 variant를 추가하면 여기서 컴파일이 멈춘다. `primitive_cases`에도 추가할 것.
    fn primitive_name<T>(op: &Primitive<T>) -> &'static str {
        match op {
            Primitive::Add(..) => "Add",
            Primitive::Sub(..) => "Sub",
            Primitive::Mul(..) => "Mul",
            Primitive::Neg(..) => "Neg",
            Primitive::BroadcastInDim { .. } => "BroadcastInDim",
            Primitive::ReduceSum { .. } => "ReduceSum",
        }
    }

    /// (입력 설명, 연산). 올바른 입력과 잘못된 입력을 함께 넣는다.
    fn primitive_cases() -> Vec<(String, Primitive<Tensor>)> {
        let mut cases = vec![];
        // 일반, 스칼라, 빈 배열
        for shape in [vec![2, 3], vec![], vec![0], vec![2, 0, 3]] {
            for lhs in DTYPES {
                let x = || Tensor::ones(shape.clone(), lhs);
                let rank = shape.len();

                for rhs in DTYPES {
                    let y = || Tensor::ones(shape.clone(), rhs);
                    for op in [Primitive::Add(x(), y()), Primitive::Sub(x(), y()), Primitive::Mul(x(), y())] {
                        cases.push((format!("{shape:?} {lhs:?}, {rhs:?}"), op));
                    }
                }
                // shape이 다름
                let other = || Tensor::ones([vec![1], shape.clone()].concat(), lhs);
                for op in [Primitive::Add(x(), other()), Primitive::Sub(x(), other()), Primitive::Mul(x(), other())] {
                    cases.push((format!("{shape:?} {lhs:?}, 앞에 1이 붙은 shape"), op));
                }

                cases.push((format!("{shape:?} {lhs:?}"), Primitive::Neg(x())));

                // 줄이지 않기, 전부 줄이기, 첫 축, 범위 밖, 중복
                for axes in [vec![], (0..rank).collect(), vec![0], vec![rank], vec![0, 0]] {
                    cases.push((format!("{shape:?} {lhs:?}, axes={axes:?}"), Primitive::ReduceSum { operand: x(), axes }));
                }

                // 앞에 축 추가, 길이가 안 맞는 dimensions, 범위 밖, 크기가 안 맞음
                let bigger = [vec![4], shape.clone()].concat();
                for (target, dims) in [
                    (bigger.clone(), (1..=rank).collect::<Vec<_>>()),
                    (bigger.clone(), vec![0; rank + 1]),
                    (bigger.clone(), (2..rank + 2).collect()),
                    (vec![7; rank + 1], (0..rank).collect()),
                ] {
                    let case = format!("{shape:?} {lhs:?}, shape={target:?}, dims={dims:?}");
                    cases.push((case, Primitive::BroadcastInDim { operand: x(), shape: target, broadcast_dimensions: dims }));
                }
            }
        }
        cases
    }

    /// `aval_eval`이 말한 shape, dtype과 실제 결과가 같은지
    #[test]
    fn primitives_match_aval_eval() {
        let mut mismatches = vec![];
        for (input, op) in primitive_cases() {
            let case = format!("{}({input})", primitive_name(&op));
            let rule = run(|| aval_eval(&op)).map(|outs| outs.into_iter().map(|a| (a.shape, a.dtype)).collect::<Vec<_>>());
            let real = run(|| bind(op)).map(|out| vec![(out.shape().to_vec(), out.dtype())]);
            compare(case, rule, real, &mut mismatches);
        }
        report(mismatches);
    }
}