# Finite Elements for the Wave Equation

## Christian Lentz

## Description

This repository implements a finite element method to solve the scalar wave equation in 2D Euclidean space. This project was completed as the
course project for *CS 150: Large-Scale Methods in Scientific Computing* during the Fall 2026 semester as Tufts University.

## Contributions

The original work in this repository is as follows:

- **mesh.py** uses the [GMSH](https://gmsh.info/) package to generate test data.
- **plot.py** includes methods to plot finite element meshes and animated solution profiles.
- **galerkin.py** implementes a Galerkin spatial discretization over P2 elements using *Dunavant triangle quadrature* on the reference element.
- **solve.py** implements the main solver using the implicit midpoint rule for time integration and [Jax](https://docs.jax.dev/en/latest/) for
vectorized assembly of the sparse global system.
- **convergence.py** implements a method to compute L2 error over the mesh. This is used to conduct a convergence study to asses the quality of the implementation.

## Getting Started

The file `solve.py` is a good place to start. Its main method incudes code to visualize solution profiles and run convergence studies.
