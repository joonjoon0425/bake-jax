use crate::{tensor::Tensor, tree::Axes};
/// tree structure
pub trait Tree: Sized {
    /// the structure of `Tree`
    type Structure: PartialEq + std::fmt::Debug;
    /// the axis type of `Tree`
    type Axes;
    /// flatten itself and turn it into vector of `Tensor`, writing it in given `&mut Vec`, and returns structure
    /// - this function can be called alone, but has wrapper function `tree_flatten` which allocates `Vec` automatically
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure;
    /// take the vector of `Tensor` and restucture it like `self`
    /// - this function can be called alone, but has wrapper function `tree_unflatten` which checks the leftover length
    fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self;
    /// flatten the axes into `Vec<Option<usize>>`
    /// - this function can be called alone, but has wrapper function `tree_flatten_axes` which allocates `Vec` automatically
    fn flatten_axes(structure: &Self::Structure, axes: &Axes<Self>, leaves: &mut Vec<Option<usize>>);
}

/// flatten the given tree into `Vec<Tensor>`
/// # Return
/// - returns a tuple of flattened `tree` and the structure of `tree`
pub fn tree_flatten<T: Tree>(tree: T) -> (Vec<Tensor>, T::Structure) {
    let mut leaves = vec![];
    let structure = tree.flatten(&mut leaves);
    (leaves, structure)
}

/// flatten the given axes into `Vec<Option<usize>>`
/// # Return
/// - returns a flattened `axes`
pub fn tree_flatten_axes<T: Tree>(structure: &T::Structure, axes: &Axes<T>) -> Vec<Option<usize>> {
    let mut leaves = vec![];
    T::flatten_axes(structure, axes, &mut leaves);
    leaves
}

/// unflatten the given `Vec<Tensor>`
/// # Return
/// - returns an unflattened `leaves`
/// # Panics
/// - when the given `leaves` does not matches the `structure`
pub fn tree_unflatten<T: Tree>(structure: &T::Structure, leaves: Vec<Tensor>) -> T {
    let mut leaves_iter = leaves.into_iter();
    let unflattened = T::unflatten(structure, &mut leaves_iter);
    assert!(leaves_iter.len() == 0, "tree_unflatten::<{}>: the number of Tensor is more than required", std::any::type_name::<T>());
    unflattened
}

fn flatten_msg<T: Tree>() -> String {
    format!("<{} as Tree>::unflatten: the number of Tensor is less than required", std::any::type_name::<T>())
}

// implementations
impl Tree for Tensor {
    type Structure = ();
    type Axes = Option<usize>;
    
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
        leaves.push(self);
    }
    
    fn unflatten(_structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
        flattened.next().expect(&flatten_msg::<Self>())
    }

    fn flatten_axes(_structure: &Self::Structure, axes: &Axes<Self>, leaves: &mut Vec<Option<usize>>) {
        let axis = match axes {
            Axes::All(axis) => axis,
            Axes::Each(axis) => axis
        };
        leaves.push(*axis)
    }
}

impl<T: Tree> Tree for Vec<T> {
    type Structure = Vec<T::Structure>;
    type Axes = Vec<Axes<T>>;

    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
        self.into_iter().map(|tree| { tree.flatten(leaves) }).collect()
    }

    fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
        structure.iter().map(|st| T::unflatten(st, flattened)).collect()
    }

    fn flatten_axes(structure: &Self::Structure, axes: &Axes<Self>, leaves: &mut Vec<Option<usize>>) {
        match axes {
            Axes::All(axes) => {
                for st in structure {
                    T::flatten_axes(st, &Axes::All(*axes), leaves);
                }
            },
            Axes::Each(axes) => {
                // check the tree structure and axes structure (length is all)
                assert_eq!(structure.len(), axes.len(), "<{} as Tree>::flatten_axes: given axes length does not matches with given structure length", std::any::type_name::<Self>());
                for (st, axes) in structure.iter().zip(axes.into_iter()) {
                    T::flatten_axes(st, axes, leaves);
                }
            }
        }
    }
}

impl<T: Tree> Tree for Option<T> {
    type Structure = Option<T::Structure>;
    type Axes = Option<Axes<T>>;

    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
        match self {
            Some(tree) => Some(tree.flatten(leaves)),
            None => None,
        }
    }

    fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
        match structure {
            Some(structure) => Some(<T as Tree>::unflatten(structure, flattened)),
            None => None,
        }
    }

    fn flatten_axes(structure: &Self::Structure, axes: &Axes<Self>, leaves: &mut Vec<Option<usize>>) {
        match axes {
            Axes::All(axes) => {
                match structure {
                    Some(st) => T::flatten_axes(st, &Axes::All(*axes), leaves),
                    None => {},
                }
            },
            Axes::Each(axes) => {
                match (structure, axes) {
                    (Some(st), Some(axes)) => T::flatten_axes(st, axes, leaves),
                    (None, None) => {},
                    _ => panic!("<{} as Tree>::flatten_axes: `structure` and `axes` must coincide: cannot be (Some, None) or (None, Some)", std::any::type_name::<Self>()),
                }
            }
        }
    }
}

macro_rules! impl_tree_tuple {
    ($($T:ident $a:tt),+) => {
        impl<$($T: Tree,)+> Tree for ($($T,)+) {
            type Structure = ($($T::Structure,)+);
            type Axes = ($(Axes<$T>,)+);

            fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Structure {
                #[allow(non_snake_case)]
                let ($($T,)+) = self;
                ($($T.flatten(leaves),)+)
            }

            fn unflatten(structure: &Self::Structure, flattened: &mut impl Iterator<Item = Tensor>) -> Self {
                #[allow(non_snake_case)]
                let ($($T,)+) = structure;
                ($($T::unflatten($T, flattened),)+)
            }

            fn flatten_axes(structure: &Self::Structure, axes: &Axes<Self>, leaves: &mut Vec<Option<usize>>) {
                #[allow(non_snake_case)]
                let ($($T, )+) = structure;
                match axes {
                    Axes::All(axes) => {
                        $($T::flatten_axes($T, &Axes::All(*axes), leaves);)+
                    },
                    Axes::Each(axes) => {
                        let ($($a, )+) = axes;
                        $($T::flatten_axes($T, $a, leaves);)+
                    }
                }
            }
        }
    };
}

impl_tree_tuple!(A a, B b);
impl_tree_tuple!(A a, B b, C c);
impl_tree_tuple!(A a, B b, C c, D d);
impl_tree_tuple!(A a, B b, C c, D d, E e);
impl_tree_tuple!(A a, B b, C c, D d, E e, F f);
impl_tree_tuple!(A a, B b, C c, D d, E e, F f, G g);
impl_tree_tuple!(A a, B b, C c, D d, E e, F f, G g, H h);
impl_tree_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i);
impl_tree_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i, J j);
impl_tree_tuple!(A a, B b, C c, D d, E e, F f, G g, H h, I i, J j, K k);

#[cfg(test)]
mod claude_tests {
//! tests for `Tree`
//! - round trip: `tree_unflatten(structure, tree_flatten(tree)) == tree`
//! - leaf order, structure comparison and wrong number of leaves

    use std::mem::size_of;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::rc::Rc;

    use crate::tensor::Tensor;
    use crate::tree::{Tree, tree_flatten, tree_unflatten};

    #[derive(Debug, Clone, Tree)]
    struct Linear { w: Tensor, b: Option<Tensor> }

    #[derive(Debug, Clone, Tree)]
    struct Mlp { layers: Vec<Linear>, head: (Tensor, Linear) }

    #[derive(Debug, Clone, Tree)]
    struct Generic<T: Tree, U, const N: usize> where U: Tree { x: Vec<T>, y: (U, Tensor) }

    // 매크로가 만드는 지역 변수, 인자와 겹치기 쉬운 이름
    #[derive(Debug, Clone, Tree)]
    struct Names { leaves: Tensor, structure: Tensor, flattened: Tensor, f: Tensor, other: Tensor, r#type: Tensor }

    fn t(v: i64) -> Tensor { Tensor::from_vec(vec![v], vec![]) }
    fn linear(w: i64, b: Option<i64>) -> Linear { Linear { w: t(w), b: b.map(t) } }

    /// 값이 같은지가 아니라 같은 텐서인지 비교
    fn same_leaves(a: &[Tensor], b: &[Tensor]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| match (a, b) {
            (Tensor::Concrete(a), Tensor::Concrete(b)) => Rc::ptr_eq(a, b),
            _ => false
        })
    }

    /// flatten -> `ans`와 같은 순서, unflatten -> 다시 flatten하면 같은 잎과 구조
    fn assert_round_trip<T: Tree + Clone>(tree: T, ans: &[&Tensor]) {
        let ans: Vec<Tensor> = ans.iter().map(|&a| a.clone()).collect();
        let (leaves, structure) = tree_flatten(tree);
        assert!(same_leaves(&leaves, &ans), "leaves are different or in different order");
        let (again, again_structure) = tree_flatten(tree_unflatten::<T>(&structure, leaves));
        assert!(same_leaves(&again, &ans), "round trip changed the leaves");
        assert_eq!(structure, again_structure);
    }

    #[test]
    fn tensor_tuple_vec_option() {
        let (a, b, c) = (&t(1), &t(2), &t(3));
        let o = |t: &Tensor| t.clone();
        assert_round_trip(o(a), &[a]);
        // 튜플, 중첩 튜플 (앞쪽과 뒤쪽의 잎 개수가 다름)
        assert_round_trip((o(a), o(b)), &[a, b]);
        assert_round_trip(((o(a), o(b)), o(c)), &[a, b, c]);
        assert_round_trip((o(a), (o(b), o(c))), &[a, b, c]);
        // Vec
        assert_round_trip(vec![o(a), o(b), o(c)], &[a, b, c]);
        assert_round_trip(vec![vec![o(a)], vec![], vec![o(b), o(c)]], &[a, b, c]);
        assert_round_trip(vec![(o(a), o(b)), (o(c), o(a))], &[a, b, c, a]);
        assert_round_trip(Vec::<Tensor>::new(), &[]);
        // Option: None은 잎이 없음
        assert_round_trip((Some(o(a)), None::<Tensor>, Some(o(b))), &[a, b]);
        assert_round_trip(None::<(Tensor, Tensor)>, &[]);
    }

    #[test]
    fn derived_struct() {
        let (a, b, c, d, e) = (&t(1), &t(2), &t(3), &t(4), &t(5));
        let o = |t: &Tensor| t.clone();
        // 필드를 선언한 순서대로
        assert_round_trip(Linear { b: Some(o(b)), w: o(a) }, &[a, b]);
        assert_round_trip(Linear { w: o(a), b: None }, &[a]);
        assert_round_trip(
            Mlp { layers: vec![Linear { w: o(a), b: Some(o(b)) }, Linear { w: o(c), b: None }], head: (o(d), Linear { w: o(e), b: None }) },
            &[a, b, c, d, e]
        );
        assert_round_trip(Mlp { layers: vec![], head: (o(a), Linear { w: o(b), b: None }) }, &[a, b]);
        assert_round_trip(
            Names { leaves: o(a), structure: o(b), flattened: o(c), f: o(d), other: o(e), r#type: o(a) },
            &[a, b, c, d, e, a]
        );
    }

    #[test]
    fn derived_generic_struct() {
        let (a, b, c, d) = (&t(1), &t(2), &t(3), &t(4));
        let o = |t: &Tensor| t.clone();
        assert_round_trip(Generic::<Tensor, Linear, 2> { x: vec![o(a), o(b)], y: (Linear { w: o(c), b: None }, o(d)) }, &[a, b, c, d]);
        assert_round_trip(
            Generic::<_, _, 0> { x: vec![(o(a), o(b))], y: (Generic::<Tensor, Tensor, 1> { x: vec![], y: (o(c), o(d)) }, o(a)) },
            &[a, b, c, d, a]
        );
    }

    /// 한 구조로 여러 번 복원할 수 있음 (primal과 tangent)
    #[test]
    fn structure_is_reusable() {
        let (_, structure) = tree_flatten((t(0), vec![t(0)]));
        for v in [1, 2] {
            let leaves = vec![t(v), t(v + 10)];
            let tree: (Tensor, Vec<Tensor>) = tree_unflatten(&structure, leaves.clone());
            assert!(same_leaves(&[tree.0, tree.1[0].clone()], &leaves));
        }
    }

    #[test]
    fn structure_eq() {
        let st = |layers: Vec<Linear>| tree_flatten(Mlp { layers, head: (t(0), linear(0, None)) }).1;
        // 값은 구조에 들어가지 않음
        assert_eq!(st(vec![linear(1, Some(2))]), st(vec![linear(3, Some(4))]));
        // Vec의 길이
        assert_ne!(st(vec![linear(1, None)]), st(vec![linear(1, None), linear(2, None)]));
        // Option의 유무
        assert_ne!(st(vec![linear(1, Some(2))]), st(vec![linear(1, None)]));
        // 잎의 개수는 같지만 위치가 다름
        assert_ne!(st(vec![linear(1, Some(2)), linear(3, None)]), st(vec![linear(1, None), linear(2, Some(3))]));
        assert_ne!(tree_flatten(vec![vec![t(1)], vec![]]).1, tree_flatten(vec![vec![], vec![t(1)]]).1);
    }

    /// 구조는 텐서를 붙잡지 않고, 타입으로 정해지는 구조는 크기가 0
    #[test]
    fn structure_holds_no_tensor() {
        let x = t(1);
        let (leaves, _structure) = tree_flatten((x, t(2)));
        let Tensor::Concrete(array) = &leaves[0] else { panic!("expected concrete tensor") };
        assert_eq!(Rc::strong_count(array), 1);
        assert_eq!(size_of::<<((Tensor, Tensor), Tensor) as Tree>::Structure>(), 0);
        assert_eq!(size_of::<<Names as Tree>::Structure>(), 0);
    }

    #[test]
    fn wrong_number_of_leaves() {
        let (leaves, structure) = tree_flatten(Mlp { layers: vec![linear(1, Some(2))], head: (t(3), linear(4, None)) });
        let run = |leaves: Vec<Tensor>| catch_unwind(AssertUnwindSafe(|| { tree_unflatten::<Mlp>(&structure, leaves); }));
        assert!(run(leaves.clone()).is_ok());
        assert!(run(leaves[1..].to_vec()).is_err());
        assert!(run([leaves, vec![t(0)]].concat()).is_err());
    }
}