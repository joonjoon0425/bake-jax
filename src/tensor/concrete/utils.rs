//! utility functions

pub(crate) fn contiguous_stride(shape: &[usize]) -> Vec<usize> {
    let mut d = 1;
    let mut stride = shape.to_vec();
    for s in stride.iter_mut().rev() {
        let tmp = *s;
        *s = d;
        d *= tmp;
    }
    stride
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    if shape.len() == 0 {
        1
    } else {
        shape.iter().product()
    }
}


#[cfg(test)]
mod test {
    use crate::tensor::concrete::utils::{contiguous_stride, numel};

    fn shape_stride() -> Vec<(Vec<usize>, Vec<usize>)> {
        vec![
            (vec![1, 2, 3, 4], vec![24, 12, 4, 1]),
            (vec![3, 1, 2, 4], vec![8, 8, 4, 1]),
            (vec![2, 5], vec![5, 1]),
            (vec![1, 1, 1], vec![1, 1, 1])
        ]
    }

    fn shape_numel() -> Vec<(Vec<usize>, usize)> {
        vec![
            (vec![1, 2, 3, 4], 24),
            (vec![3, 1, 2, 4], 24),
            (vec![2, 5], 10),
            (vec![1, 1, 1], 1),
            (vec![], 1),
            (vec![2], 2),
            (vec![1], 1)
        ]
    }

    #[test]
    fn stride_test() {
        for (shape, stride) in shape_stride() {
            let output = contiguous_stride(&shape);
            assert_eq!(stride, output);
        }
    }

    #[test]
    fn numel_test() {
        for (shape, n) in shape_numel() {
            let output = numel(&shape);
            assert_eq!(n, output)
        }
    }
}