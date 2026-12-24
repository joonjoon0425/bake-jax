use crate::array::Array;
use crate::array::layout::Layout;
use crate::array::odometer::Odometer;
use crate::array::storage::Storage;
use crate::array::utils::{contiguous_stride, numel};

pub(crate) fn assert_reduction(shape: &[usize], axes: &[usize]) -> Vec<bool> {
    let rank = shape.len();
    let mut seen = vec![false; rank];
    for &dim in axes {
        assert!(dim < rank, "reduction: dimensions given as axes should be smaller than rank of the shape");
        if seen[dim] {
            panic!("reduction: dimensions given as axes must be all unique");
        } else {
            seen[dim] = true
        }
    }
    seen
}

pub(crate) fn reduced_shape_axes_unremoved_and_stride(shape: &[usize], axes: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut reduced_shape_axes_unremoved = shape.to_vec();
    for &dim in axes.iter() {
        reduced_shape_axes_unremoved[dim] = 1;
    }
    let mut reduction_stride = contiguous_stride(&reduced_shape_axes_unremoved);
    for &dim in axes.iter() {
        reduction_stride[dim] = 0;
    }
    (reduced_shape_axes_unremoved, reduction_stride)
}

pub(crate) fn reduced_shape(reduced_shape_axes_unremoved: &[usize], reduced: &[bool]) -> Vec<usize> {
    reduced_shape_axes_unremoved.iter().enumerate()
            .filter(|(i, _)| !reduced[*i])
            .map(|(_, d)| *d)
            .collect()
}

pub(crate) fn reduce_odometer<T: Copy>(src: &[T], src_odo: Odometer, reduction_odo: Odometer, dst_len: usize, init: T, reduce_f: impl Fn(T, T) -> T) -> Vec<T> {
    let mut dst = vec![init; dst_len];
    for (src_idx, dst_idx) in src_odo.iter().zip(reduction_odo.iter()) {
        dst[dst_idx] = reduce_f(dst[dst_idx], src[src_idx]);
    }
    dst
}

macro_rules! reduce_op {
    (@arm $op:ident, $dtype:literal, $operand:ident, $odo:ident, $reduction_odo:ident, $reduced_shape:ident, [unsupported]) => {
        { let _ = $operand; panic!("{} is not supported for {}", stringify!($op), stringify!($dtype)) }        
    };
    (@arm $op:ident, $dtype:literal, $operand:ident, $odo:ident, $reduction_odo:ident, $reduced_shape:ident, [$f:expr, $init: expr]) => {
        {
            let data = reduce_odometer($operand, $odo, $reduction_odo, numel(&$reduced_shape), $init, $f);
            Array::from_vec(data, $reduced_shape)
        }
    };
    ($op:ident, bool: $fb:tt, i64: $fi:tt, f64: $ff:tt, $doc:literal) => {
        impl Array {
            #[doc = $doc]
            pub fn $op(self, axes: Vec<usize>) -> Array {
                let reduced = assert_reduction(self.shape(), &axes);
                let (reduced_shape_axes_unremoved, reduction_stride) = reduced_shape_axes_unremoved_and_stride(self.shape(), &axes);
                
                let reduced_shape = reduced_shape(&reduced_shape_axes_unremoved, &reduced);

                let odo = Odometer::new(self.layout());
                let reduction_layout = Layout::new(self.shape().to_vec(), reduction_stride, 0);
                let reduction_odo = Odometer::new(&reduction_layout);

                match &self.storage {
                    Storage::Bool(a) => { reduce_op!(@arm $op, "bool", a, odo, reduction_odo, reduced_shape, $fb) },
                    Storage::I64(a) => { reduce_op!(@arm $op, "i64", a, odo, reduction_odo, reduced_shape, $fi) },
                    Storage::F64(a) => { reduce_op!(@arm $op, "f64", a, odo, reduction_odo, reduced_shape, $ff) }
                }
            }
        }
    }
}

reduce_op!(
    reduce_sum,
    bool: [unsupported],
    i64: [|x, y| x + y, 0],
    f64: [|x, y| x + y, 0.0],
    "reduction with summation\n - removes reduced dimensions"
);

reduce_op!(
    reduce_prod,
    bool: [unsupported],
    i64: [|x, y| x * y, 1],
    f64: [|x, y| x * y, 1.0],
    "reduction with production\n - removes reduced dimensions"
);

#[cfg(test)]
mod claude_tests {
    use std::panic::catch_unwind;

    use crate::array::Array;
    use crate::array::storage::Storage;
    use crate::tensor::dtype::DType;

    fn i64s(data: Vec<i64>, shape: Vec<usize>) -> Array { Array::from_vec(data, shape) }
    fn f64s(data: Vec<f64>, shape: Vec<usize>) -> Array { Array::from_vec(data, shape) }

    /// compare shape and elements (views are read through `contiguous`)
    fn assert_same(output: &Array, ans: &Array) {
        assert_eq!(output.shape(), ans.shape(), "shape mismatch");
        match (&output.contiguous().storage, &ans.contiguous().storage) {
            (Storage::Bool(output), Storage::Bool(ans)) => assert_eq!(output, ans),
            (Storage::I64(output), Storage::I64(ans)) => assert_eq!(output, ans),
            (Storage::F64(output), Storage::F64(ans)) => assert_eq!(output, ans),
            _ => panic!("dtype mismatch")
        }
    }

    #[test]
    fn reduce_sum() {
        let x = || i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]);
        // (operand, axes, ans)
        let cases = vec![
            // 축 하나
            (x(), vec![0], i64s(vec![5, 7, 9], vec![3])),
            (x(), vec![1], i64s(vec![6, 15], vec![2])),
            // 모든 축 -> 스칼라
            (x(), vec![0, 1], i64s(vec![21], vec![])),
            // 축의 순서는 상관없음
            (x(), vec![1, 0], i64s(vec![21], vec![])),
            // 축이 없으면 그대로
            (x(), vec![], x()),
            (i64s(vec![7], vec![]), vec![], i64s(vec![7], vec![])),
            // 가운데 축
            (i64s((1..=12).collect(), vec![2, 3, 2]), vec![1], i64s(vec![9, 12, 27, 30], vec![2, 2])),
            // 떨어져 있는 두 축
            (i64s((1..=12).collect(), vec![2, 3, 2]), vec![0, 2], i64s(vec![18, 26, 34], vec![3])),
            // 크기 1 축: 줄인 축만 사라지고 나머지는 남음
            (i64s(vec![1, 2, 3], vec![1, 3, 1]), vec![0], i64s(vec![1, 2, 3], vec![3, 1])),
            // f64
            (f64s(vec![0.5, -1.5, 2.0, 4.0], vec![2, 2]), vec![0], f64s(vec![2.5, 2.5], vec![2])),
        ];
        for (operand, axes, ans) in cases {
            assert_same(&operand.reduce_sum(axes), &ans);
        }
    }

    #[test]
    fn reduce_prod() {
        let x = || i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]);
        // (operand, axes, ans)
        let cases = vec![
            (x(), vec![0], i64s(vec![4, 10, 18], vec![3])),
            (x(), vec![1], i64s(vec![6, 120], vec![2])),
            (x(), vec![0, 1], i64s(vec![720], vec![])),
            (x(), vec![], x()),
            (f64s(vec![0.5, -1.5, 2.0, 4.0], vec![2, 2]), vec![0], f64s(vec![1.0, -6.0], vec![2])),
        ];
        for (operand, axes, ans) in cases {
            assert_same(&operand.reduce_prod(axes), &ans);
        }
    }

    /// 크기 0 축: 더할 원소가 없으면 초기값
    #[test]
    fn empty() {
        let x = || i64s(vec![], vec![2, 0]);
        assert_same(&x().reduce_sum(vec![1]), &i64s(vec![0, 0], vec![2]));
        assert_same(&x().reduce_sum(vec![0]), &i64s(vec![], vec![0]));
        assert_same(&x().reduce_sum(vec![0, 1]), &i64s(vec![0], vec![]));
        assert_same(&x().reduce_prod(vec![1]), &i64s(vec![1, 1], vec![2]));
        assert_same(&f64s(vec![], vec![0]).reduce_prod(vec![0]), &f64s(vec![1.0], vec![]));
    }

    /// 연속이 아닌 view
    #[test]
    fn views() {
        // transpose: [[1, 4], [2, 5], [3, 6]]
        let t = i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]).broadcast_in_dim(vec![3, 2], vec![1, 0]);
        assert_same(&t.clone().reduce_sum(vec![0]), &i64s(vec![6, 15], vec![2]));
        assert_same(&t.reduce_sum(vec![1]), &i64s(vec![5, 7, 9], vec![3]));
        // 늘린 축을 줄이면 늘린 횟수만큼 더해짐
        let b = i64s(vec![1, 2, 3], vec![3]).broadcast_in_dim(vec![4, 3], vec![1]);
        assert_same(&b.clone().reduce_sum(vec![0]), &i64s(vec![4, 8, 12], vec![3]));
        assert_same(&b.reduce_sum(vec![1]), &i64s(vec![6, 6, 6, 6], vec![4]));
    }

    /// 원본은 바뀌지 않음
    #[test]
    fn keeps_operand() {
        let x = i64s(vec![1, 2, 3, 4], vec![2, 2]);
        let _ = x.clone().reduce_sum(vec![0]);
        assert_same(&x, &i64s(vec![1, 2, 3, 4], vec![2, 2]));
    }

    /// 모든 multi-index (row-major 순서)
    fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
        shape.iter().fold(vec![vec![]], |acc, &n| {
            acc.iter().flat_map(|idx| (0..n).map(move |i| { let mut idx = idx.clone(); idx.push(i); idx })).collect()
        })
    }

    /// 정의대로 계산: 남은 축의 좌표가 같은 원소끼리 모음
    fn naive(x: &Array, axes: &[usize], init: i64, f: impl Fn(i64, i64) -> i64) -> Array {
        let Storage::I64(data) = &x.storage else { unreachable!() };
        let kept: Vec<usize> = (0..x.shape().len()).filter(|d| !axes.contains(d)).collect();
        let out_shape: Vec<usize> = kept.iter().map(|&d| x.shape()[d]).collect();
        let out = indices(&out_shape).iter().map(|out_idx| {
            indices(x.shape()).iter()
                .filter(|idx| kept.iter().zip(out_idx).all(|(&d, &o)| idx[d] == o))
                .map(|idx| data[idx.iter().zip(x.stride()).map(|(i, s)| i * s).sum::<usize>()])
                .fold(init, &f)
        }).collect();
        i64s(out, out_shape)
    }

    /// 모든 축 조합을 정의와 비교
    #[test]
    fn all_axes_match_definition() {
        for shape in [vec![], vec![3], vec![2, 3], vec![2, 1, 3], vec![2, 3, 2, 2], vec![2, 0, 3]] {
            let rank = shape.len();
            let numel = shape.iter().product::<usize>() as i64;
            let x = i64s((0..numel).map(|v| v % 4 - 1).collect(), shape.clone());
            // 축을 뒤집은 view
            let reversed = x.clone().broadcast_in_dim(shape.iter().rev().copied().collect(), (0..rank).rev().collect());
            // 앞에 축을 늘린 view
            let stretched = x.clone().broadcast_in_dim([vec![2], shape].concat(), (1..=rank).collect());
            for x in [x, reversed, stretched] {
                let rank = x.shape().len();
                for mask in 0..1usize << rank {
                    let axes: Vec<usize> = (0..rank).filter(|d| mask >> d & 1 == 1).collect();
                    assert_same(&x.clone().reduce_sum(axes.clone()), &naive(&x, &axes, 0, |a, b| a + b));
                    assert_same(&x.clone().reduce_prod(axes.clone()), &naive(&x, &axes, 1, |a, b| a * b));
                }
            }
        }
    }

    #[test]
    fn invalid() {
        let x = || Array::zeros(vec![2, 3], DType::I64);
        // 범위를 벗어난 축
        assert!(catch_unwind(|| x().reduce_sum(vec![2])).is_err());
        // 겹치는 축
        assert!(catch_unwind(|| x().reduce_sum(vec![1, 1])).is_err());
        // 스칼라에는 줄일 축이 없음
        assert!(catch_unwind(|| i64s(vec![1], vec![]).reduce_sum(vec![0])).is_err());
        // bool은 지원하지 않음
        assert!(catch_unwind(|| Array::zeros(vec![2], DType::Bool).reduce_sum(vec![0])).is_err());
        assert!(catch_unwind(|| Array::zeros(vec![2], DType::Bool).reduce_prod(vec![0])).is_err());
    }
}