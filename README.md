<div align="center">

# **BAKE-JAX** <br> [![License](https://img.shields.io/badge/License-MIT-f15a24?style=flat-square)](#license)
</div>

> [!NOTE]
> `bake-jax` is part of project `bake`.

**`bake-jax`** is minimal jax-like deep learning framework for `bake` project. It has following features:
- works eagerly outside `bake_jax::compile`
- only compiles when requred (when `bake_jax::compile` is used)
- planning to use PJRT backend
- planning to make Lux-like interface for the nn layer. (parameter and state is separated from the neural network itself)

# License
Licensed under the [MIT License](LICENSE).