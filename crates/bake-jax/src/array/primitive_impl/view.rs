use crate::array::Array;

/// panics if the arguments violate the constraints of `stablehlo.broadcast_in_dim`
pub(crate) fn assert_broadcast_in_dim(operand_shape: &[usize], shape: &[usize], broadcast_dimensions: &[usize]) {
    // C2
    assert_eq!(operand_shape.len(), broadcast_dimensions.len(), "broadcast_in_dim: operand rank and broadcast_dimensions length mismatch");
    let mut seen = vec![false; shape.len()];
    for (&n, &d) in operand_shape.iter().zip(broadcast_dimensions) {
        // C3, C4, C5
        assert!(d < shape.len(), "broadcast_in_dim: dimension {d} out of range for rank {}", shape.len());
        assert!(!seen[d], "broadcast_in_dim: dimension {d} is not unique");
        assert!(n == 1 || n == shape[d], "broadcast_in_dim: cannot broadcast size {n} to size {}", shape[d]);
        seen[d] = true;
    }
}

impl Array {
    pub fn broadcast_in_dim(self, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Array {
        assert_broadcast_in_dim(self.shape(), &shape, &broadcast_dimensions);
        let original_stride = self.stride();
        let mut result_stride = vec![0; shape.len()];
        for (i, (&src_shape, target_dim)) in self.shape().iter().zip(broadcast_dimensions.into_iter()).enumerate() {
            if src_shape == shape[target_dim] {
                // shape equals
                result_stride[target_dim] = original_stride[i];
            } else {
                // src_shape == 1
                result_stride[target_dim] = 0;
            }
        }
        let storage = self.storage().clone();
        Array::from_storage(storage, shape, result_stride, self.offset())
    }
}

#[cfg(test)]
mod claude_tests {
    use std::panic::catch_unwind;
    use std::rc::Rc;

    use crate::array::Array;
    use crate::array::storage::Storage;

    fn i64s(data: Vec<i64>, shape: Vec<usize>) -> Array { Array::from_vec(data, shape) }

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
    fn broadcast_in_dim() {
        // (operand, shape, broadcast_dimensions, stride, ans)
        let cases = vec![
            // 스칼라 -> [3]
            (i64s(vec![5], vec![]), vec![3], vec![], vec![0], vec![5, 5, 5]),
            // 앞에 새 축 (NumPy 방식)
            (i64s(vec![1, 2, 3], vec![3]), vec![2, 3], vec![1], vec![0, 1], vec![1, 2, 3, 1, 2, 3]),
            // 뒤에 새 축
            (i64s(vec![1, 2, 3], vec![3]), vec![3, 2], vec![0], vec![1, 0], vec![1, 1, 2, 2, 3, 3]),
            // 크기 1 축 늘리기 + 앞에 새 축
            (i64s(vec![1, 2], vec![2, 1]), vec![2, 2, 3], vec![1, 2], vec![0, 1, 0], vec![1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2]),
            // StableHLO 스펙의 예제
            (i64s(vec![1, 2, 3], vec![1, 3]), vec![2, 3, 2], vec![2, 1], vec![0, 1, 0], vec![1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3]),
            // transpose
            (i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]), vec![3, 2], vec![1, 0], vec![1, 3], vec![1, 4, 2, 5, 3, 6]),
            // 그대로
            (i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]), vec![2, 3], vec![0, 1], vec![3, 1], vec![1, 2, 3, 4, 5, 6]),
        ];
        for (operand, shape, dims, stride, ans) in cases {
            let output = operand.broadcast_in_dim(shape.clone(), dims);
            assert_eq!(output.stride(), stride);
            assert_same(&output, &i64s(ans, shape));
        }
    }

    #[test]
    fn keeps_dtype() {
        let output = Array::from_vec(vec![true, false], vec![2]).broadcast_in_dim(vec![2, 2], vec![1]);
        assert_same(&output, &Array::from_vec(vec![true, false, true, false], vec![2, 2]));
        let output = Array::from_vec(vec![0.5f64, -1.5], vec![2]).broadcast_in_dim(vec![2, 2], vec![0]);
        assert_same(&output, &Array::from_vec(vec![0.5f64, 0.5, -1.5, -1.5], vec![2, 2]));
    }

    /// 크기 0 축
    #[test]
    fn empty() {
        assert_same(&i64s(vec![], vec![0]).broadcast_in_dim(vec![2, 0], vec![1]), &i64s(vec![], vec![2, 0]));
        assert_same(&i64s(vec![7], vec![1]).broadcast_in_dim(vec![0], vec![0]), &i64s(vec![], vec![0]));
    }

    /// 데이터를 복사하지 않음
    #[test]
    fn shares_storage() {
        let operand = i64s(vec![1, 2, 3], vec![3]);
        let output = operand.clone().broadcast_in_dim(vec![4, 3], vec![1]);
        match (&operand.storage, &output.storage) {
            (Storage::I64(a), Storage::I64(b)) => assert!(Rc::ptr_eq(a, b)),
            _ => unreachable!()
        }
    }

    /// view를 다시 broadcast
    #[test]
    fn broadcast_of_view() {
        // [2, 3] -> transpose [3, 2] -> [2, 3, 2]
        let output = i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3])
            .broadcast_in_dim(vec![3, 2], vec![1, 0])
            .broadcast_in_dim(vec![2, 3, 2], vec![1, 2]);
        assert_same(&output, &i64s(vec![1, 4, 2, 5, 3, 6, 1, 4, 2, 5, 3, 6], vec![2, 3, 2]));
    }

    /// 모든 multi-index (row-major 순서)
    fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
        shape.iter().fold(vec![vec![]], |acc, &n| {
            acc.iter().flat_map(|idx| (0..n).map(move |i| { let mut idx = idx.clone(); idx.push(i); idx })).collect()
        })
    }

    /// 스펙의 C2~C5
    fn is_valid(operand_shape: &[usize], shape: &[usize], dims: &[usize]) -> bool {
        operand_shape.len() == dims.len()
            && dims.iter().all(|&d| d < shape.len())
            && (1..dims.len()).all(|i| !dims[..i].contains(&dims[i]))
            && operand_shape.iter().zip(dims).all(|(&n, &d)| n == 1 || n == shape[d])
    }

    /// 스펙의 정의를 그대로 계산한 값과 비교 (rank 3 이하, 축 크기 1~3의 모든 경우)
    /// - operand_index[d] = 0                                   (dim(operand, d) = 1)
    /// - operand_index[d] = result_index[broadcast_dimensions[d]] (그 외)
    #[test]
    fn matches_spec_definition() {
        let shapes: Vec<Vec<usize>> = (0..=3)
            .flat_map(|rank| indices(&vec![3; rank]))
            .map(|idx| idx.into_iter().map(|i| i + 1).collect())
            .collect();
        let mut valid = 0;
        for operand_shape in shapes.iter() {
            let n: usize = operand_shape.iter().product();
            let data: Vec<i64> = (0..n as i64).collect();
            let operand = i64s(data.clone(), operand_shape.clone());
            for shape in shapes.iter() {
                for dims in indices(&vec![shape.len(); operand_shape.len()]) {
                    if !is_valid(operand_shape, shape, &dims) { continue; }
                    valid += 1;
                    let ans = indices(shape).iter().map(|result_index| {
                        // row-major offset of operand_index
                        let offset = operand_shape.iter().zip(dims.iter()).fold(0, |acc, (&n, &d)| {
                            acc * n + if n == 1 { 0 } else { result_index[d] }
                        });
                        data[offset]
                    }).collect();
                    assert_same(&operand.clone().broadcast_in_dim(shape.clone(), dims), &i64s(ans, shape.clone()));
                }
            }
        }
        // 비교가 실제로 돌았는지 확인
        assert!(valid > 100, "only {valid} cases were checked");
    }

    // ---- constraints ----

    #[test]
    fn invalid_arguments() {
        // (operand_shape, shape, broadcast_dimensions, message)
        let cases: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, &str)> = vec![
            // C2: rank와 dims 길이가 다름
            (vec![3], vec![2, 3], vec![], "length mismatch"),
            (vec![3], vec![3, 3], vec![0, 1], "length mismatch"),
            // C3: 범위 밖
            (vec![3], vec![2, 3], vec![2], "out of range"),
            // C4: 중복
            (vec![2, 2], vec![2, 2], vec![0, 0], "not unique"),
            // C5: 크기가 다르고 1도 아님
            (vec![3], vec![2, 4], vec![1], "cannot broadcast"),
            // C5: 줄이는 방향은 안 됨
            (vec![3], vec![1], vec![0], "cannot broadcast"),
        ];
        for (operand_shape, shape, dims, message) in cases {
            let error = catch_unwind(|| {
                Array::zeros(operand_shape.clone(), crate::tensor::dtype::DType::I64).broadcast_in_dim(shape.clone(), dims.clone())
            }).expect_err("must panic");
            let error = error.downcast_ref::<&str>().map(|s| s.to_string())
                .or_else(|| error.downcast_ref::<String>().cloned())
                .unwrap();
            assert!(error.contains(message), "unexpected message: {error}");
        }
    }

    // ---- kernels on views ----

    /// view에 대한 연산 == contiguous로 만든 뒤의 연산
    #[test]
    fn kernels_respect_stride() {
        let base = i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]);
        let views = vec![
            // transpose: 원소 수가 같아서 stride를 무시해도 panic하지 않는 경우
            base.broadcast_in_dim(vec![3, 2], vec![1, 0]),
            i64s(vec![5], vec![]).broadcast_in_dim(vec![3, 2], vec![]),
            i64s(vec![1, 2, 3], vec![3]).broadcast_in_dim(vec![3, 2], vec![0]),
            i64s(vec![1, 2], vec![2]).broadcast_in_dim(vec![3, 2], vec![1]),
            i64s(vec![6, 5, 4, 3, 2, 1], vec![3, 2]),
        ];
        for a in views.iter() {
            assert_same(&a.clone().neg(), &a.contiguous().neg());
            for b in views.iter() {
                let (ca, cb) = (a.contiguous(), b.contiguous());
                assert_same(&a.clone().add(b.clone()), &ca.clone().add(cb.clone()));
                assert_same(&a.clone().sub(b.clone()), &ca.clone().sub(cb.clone()));
                assert_same(&a.clone().mul(b.clone()), &ca.clone().mul(cb.clone()));
                assert_same(&a.clone().lt(b.clone()), &ca.clone().lt(cb));
            }
        }
    }

    /// 위 테스트의 기준값이 되는 구체적인 값
    #[test]
    fn kernels_on_views_values() {
        let t = i64s(vec![1, 2, 3, 4, 5, 6], vec![2, 3]).broadcast_in_dim(vec![3, 2], vec![1, 0]);
        assert_same(&t.clone().neg(), &i64s(vec![-1, -4, -2, -5, -3, -6], vec![3, 2]));
        // 스칼라 곱 = broadcast + mul
        let two = i64s(vec![2], vec![]).broadcast_in_dim(vec![3, 2], vec![]);
        assert_same(&two.mul(t), &i64s(vec![2, 8, 4, 10, 6, 12], vec![3, 2]));
        // [1, 2, 3]을 행마다, [10, 20]을 열마다
        let row = i64s(vec![1, 2, 3], vec![3]).broadcast_in_dim(vec![2, 3], vec![1]);
        let col = i64s(vec![10, 20], vec![2]).broadcast_in_dim(vec![2, 3], vec![0]);
        assert_same(&row.clone().add(col.clone()), &i64s(vec![11, 12, 13, 21, 22, 23], vec![2, 3]));
        assert_same(&row.sub(col), &i64s(vec![-9, -8, -7, -19, -18, -17], vec![2, 3]));
    }
}