# CategoricalPopulationDynamics.jl

A Julia package for categorical and functorial approaches to structured population models, built on [Catlab.jl](https://github.com/AlgebraicJulia/Catlab.jl).

## Overview

CategoricalPopulationDynamics.jl provides a mathematical framework for specifying, composing, and transforming structured population models using applied category theory. Population models are represented as *projection nets* — labelled Petri-net-like structures whose transitions carry demographic kernels — and manipulated via functorial operations such as Kan extensions, stratification, and compositional assembly.

Key capabilities include:

- **Projection nets**: `LabelledProjectionNet` and `ValuedProjectionNet` for categorical specification of population models with named stages and transitions.
- **Discretisation & prolongation (`left_kan_extension` / `right_kan_extension`)**: quadrature projection from continuous IPM kernels to discrete MPM matrices and piecewise-constant prolongation back (satisfying the retraction identity $\text{Lan}_D \circ \text{Ran}_D = \text{Id}$; function names follow the categorical motivation while remaining numerical projection/prolongation operators rather than a formal adjunction).
- **Stratification**: spatial or environmental stratification via Kronecker products, with commutativity guarantees.
- **Composition**: assemble complex models from simpler components using undirected wiring diagrams and structured cospans.
- **Time-lagged models**: functorial lag expansion (`lag_expand`) with a delay endofunctor for modelling reproductive delays.
- **Responsive nets and pooled systems**: named transitions that respond to a context (`respond`), pools shared by the components of a community (`Pool`, `PooledProjectionSystem`), and refinement of a life cycle by stage durations and strata (`expand_stage`, `stratify`) that keeps names and responses.
- **Lowering and lifting**: convert between categorical nets and concrete matrix population models or integral projection models.

## Quick Start

```julia
using CategoricalPopulationDynamics
using StructuredPopulationCore: lambda

# Define a valued projection net
vnet = ValuedProjectionNet([:seed, :small, :large],
    :survival => [(:seed => :small) => 0.2, (:small => :large) => 0.4,
                  (:small => :small) => 0.3, (:large => :large) => 0.7],
    :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0])

# Materialize to a projection matrix
A = to_matrix(vnet)
println("lambda = ", lambda(A))

# Time-lag expansion
vnet_lag = lag_expand(vnet, Dict(:fecundity => 1))
A_lag = to_matrix(vnet_lag)
println("Lagged lambda = ", lambda(A_lag))
```

## Installation

This package is not yet registered in the Julia General registry. Install directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/ecorecipes/StructuredPopulationCore.jl")   # the package StructuredPopulationCore
Pkg.add(url="https://github.com/ecorecipes/CategoricalPopulationDynamics.jl")
```

To enable the optional extensions for matrix and integral projection model interop, also install:

```julia
Pkg.add(url="https://github.com/ecorecipes/MatrixProjectionModels.jl")
Pkg.add(url="https://github.com/ecorecipes/IntegralProjectionModels.jl")
```

## Related Packages

- [ProjectionModels.jl](https://github.com/ecorecipes/StructuredPopulationCore.jl) — the package StructuredPopulationCore: shared abstractions for projection models
- [MatrixProjectionModels.jl](https://github.com/ecorecipes/MatrixProjectionModels.jl) — discrete-stage matrix population models
- [IntegralProjectionModels.jl](https://github.com/ecorecipes/IntegralProjectionModels.jl) — continuous-state integral projection models
- [Catlab.jl](https://github.com/AlgebraicJulia/Catlab.jl) — applied category theory in Julia
