use bake_jax::prelude::*;


#[test]
#[should_panic]
fn issue_1() {
    let x = Tensor::from_vec(vec!(1.0, 2.0), vec!(2));
    let y = Tensor::from_vec(vec!(10.0), vec!());

    // two tensors, but three entries in `in_axes`
    let in_axes = Axes::Each(vec!(Axes::All(Some(0)), Axes::All(None), Axes::All(Some(0))));
    let out = vmap(|v: Vec<Tensor>| &v[0] + &v[1], in_axes)(vec!(x, y));
    println!("{out:?}");
}