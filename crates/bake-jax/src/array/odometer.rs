//! shape-stride odometer

use crate::array::utils::numel;

#[derive(Debug, Clone)]
pub struct Odometer<'a> {
    shape: &'a[usize],
    stride: &'a[usize],
    total: usize,
}

impl<'a> Odometer<'a> {
    pub fn new(shape: &'a[usize], stride: &'a[usize]) -> Self {
        assert_eq!(shape.len(), stride.len(), "Odometer::new: shape and stride length mismatch");
        let total = numel(&shape);
        Self {
            shape,
            stride,
            total,
        }
    }

    #[allow(unused)]
    pub fn index(&self, coord: &[usize]) -> usize {
        for (&c, &s) in coord.iter().zip(self.shape.iter()) {
            assert!(c < s, "Odometer::index: given coordinate must satisfy coordinate < shape for each element");
        }
        let mut index = 0;
        for (&c, &s) in coord.iter().zip(self.stride.iter()) {
            index += c * s
        }
        index
    }

    pub fn iter(&self) -> OdometerIterator<'a> {
        let counter = vec![0; self.shape.len()];
        OdometerIterator {
            shape: self.shape,
            stride: self.stride,
            odometer: counter,
            count: 0,
            total: self.total,    
        }
    }

    pub fn len(&self) -> usize { self.total }
}

#[derive(Debug, Clone)]
pub struct OdometerIterator<'a> {
    shape: &'a[usize],
    stride: &'a[usize],
    odometer: Vec<usize>,
    count: usize,
    total: usize
}

impl<'a> Iterator for OdometerIterator<'a> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.count >= self.total {
            None
        } else {
            // count up
            self.count += 1;
            // compute the index first
            let mut idx = 0;
            for (&c, &st) in self.odometer.iter().zip(self.stride.iter()) { idx += c * st }
            // count up odometer
            for (c, &sh) in self.odometer.iter_mut().zip(self.shape.iter()).rev() {
                if *c < sh - 1 {
                    *c += 1;
                    break;
                } else {
                    *c = 0;
                }
            }
            Some(idx)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.total - self.count;
        (left, Some(left))
    }
}

#[cfg(test)]
mod tests {
    use crate::array::odometer::Odometer;
    use crate::array::utils::contiguous_stride;

    #[test]
    fn contiguous() {
        let shape = vec![3, 2, 4];
        let stride = contiguous_stride(&shape);
        let odo = Odometer::new(&shape, &stride);

        for (i, idx) in odo.iter().enumerate() {
            assert_eq!(i, idx)
        }
    }

    #[test]
    fn transposed() {
        // contiguous [3, 2] was transposed
        // - shape [2, 3] 
        // - stride [1, 2]
        let shape = vec![2, 3];
        let stride = vec![1, 2];
        let odo = Odometer::new(&shape, &stride);

        let ans = [0, 2, 4, 1, 3, 5];

        for (&ans, idx) in ans.iter().zip(odo.iter()) {
            assert_eq!(ans, idx);
        }
    }

    #[test]
    fn broadcasted() {
        // contiguous [3, 1] was broadcasted to [3, 2]
        // - shape [3, 2]
        // - stride [1, 0]
        let shape = vec![3, 2];
        let stride = vec![1, 0];
        let odo = Odometer::new(&shape, &stride);

        let ans = [0, 0, 1, 1, 2, 2];

        for (&ans, idx) in ans.iter().zip(odo.iter()) {
            assert_eq!(ans, idx);
        }
    }

    #[test]
    fn index() {
        // contiguous [3, 1] was broadcasted to [3, 2]
        // - shape [3, 2]
        // - stride [1, 0]
        let shape = vec![3, 2];
        let stride = vec![1, 0];
        let odo = Odometer::new(&shape, &stride);

        let coord = [2, 1];
        let ans = 2;

        assert_eq!(ans, odo.index(&coord))
    }
}