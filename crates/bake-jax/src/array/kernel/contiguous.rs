use crate::array::Array;
use crate::array::storage::Storage;
use crate::array::odometer::Odometer;

impl Array {
    /// make contiguous array
    /// - if it is already contiguous, it just calls `clone()` 
    pub fn contiguous(&self) -> Array {
        if self.is_contiguous() {
            self.clone()
        }
        else {
            let odometer = Odometer::new(&self.shape, &self.stride);
            // CPU
            match &self.storage {
                Storage::Bool(b) => {
                    let data = clone_slice_with_odometer(&b, odometer);
                    Array::from_vec(data, self.shape().to_vec())
                },
                Storage::I64(i) => {
                    let data = clone_slice_with_odometer(&i, odometer);
                    Array::from_vec(data, self.shape().to_vec())
                },
                Storage::F64(f) => {
                    let data = clone_slice_with_odometer(&f, odometer);
                    Array::from_vec(data, self.shape().to_vec())
                },
            }
        }
        
    }
}

fn clone_slice_with_odometer<T: Clone>(arr: &[T], odometer: Odometer) -> Vec<T> {
    let mut result = Vec::with_capacity(odometer.len());
    for idx in odometer.iter() {
        result.push(arr[idx].clone());
    }
    result
}