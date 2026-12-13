# CategoricalPopulationDynamics.jl

A Julia package for categorical and functorial approaches to structured population models, built on [Catlab.jl](https://github.com/AlgebraicJulia/Catlab.jl).

## Features

- **Projection nets**: `LabelledProjectionNet` and `ValuedProjectionNet` for categorical specification of structured population models, with stage expansion (`expand_stage`) and named stratification (`stratify`)
- **Responsive nets & pooled systems**: `ResponsiveProjectionNet` (`respond`, `inflow`, `after_step`, `births`, `meshes`), `Pool`, and `PooledProjectionSystem` for state- and environment-dependent demographic models without hand-written simulation loops
- **Open communities (UWD composition)**: `OpenCommunity`, `species`, `community`, `subcommunity`, and Catlab's `compose` for composing multi-species communities along undirected wiring diagrams (with nested composites, shared/private pools, and deterministic or demographic-stochastic `advance`)
- **Discretisation & coarsening**: quadrature discretisation (`left_kan_extension`: midpoint, trapezoidal, Simpson), piecewise-constant embedding (`right_kan_extension`), and uniform or measure-weighted functorial `coarsen`
- **Stratification & time lags**: spatial/trait stratification via Kronecker products (`stratify`), lag expansion (`lag_expand`, `lag_stratify`), and timescale nesting (`TimescaleEmbedding`, `nest`, `⋉`)
- **Environmental stochasticity**: `StochasticKernelSet`, `stochastic_growth_rate`, `tuljapurkar_bound`, and `variance_decomposition`
- **Cross-backend lowering/lifting**: lower one categorical specification to matrix (`MPMTarget`, `StateDependentMPMTarget`, `DemographicMPMTarget`), integral (`IPMTarget`, `CoupledIPMTarget`, `DemographicIPMTarget`), continuous-time ODE/DDE/CTMC (`FiniteStateDynamicsTarget`, `DemographicFiniteStateTarget`, `ContinuousIPMTarget`, `PSPMTarget`), and individual-based Ark ECS (`IBMStageTarget`) backends

## Quick Start

```julia
using CategoricalPopulationDynamics
using StructuredPopulationCore: lambda

# 1. Define a valued projection net and attach density-dependent responses
life = ValuedProjectionNet([:seedling, :adult],
    :establishing => [(:seedling => :adult) => 0.30],
    :persisting   => [(:adult => :adult) => 0.50],
    :seeding      => [(:adult => :seedling) => 6.0])

A = to_matrix(life)
println("Density-independent λ = ", lambda(A))

# 2. Wrap into a ResponsiveProjectionNet and OpenCommunity
crowding(ctx) = max(0.0, 1 - ctx.pool.space / 1000.0)
grass_net = births(respond(life, :seeding => crowding), :seeding)
grass = species(:grass, grass_net; occupies = [:space => [:seedling => 0.1, :adult => 1.0]])

shrub_life = ValuedProjectionNet([:seedling, :juvenile, :adult],
    :establishing => [(:seedling => :juvenile) => 0.30],
    :maturing     => [(:juvenile => :adult) => 0.50],
    :persisting   => [(:adult => :adult) => 0.95],
    :seeding      => [(:adult => :seedling) => 3.0])
shrub = species(:shrub, births(respond(shrub_life, :seeding => crowding), :seeding);
                occupies = [:space => [0.1, 1.0, 4.0]])

# Compose along shared pools (or an explicit Catlab @relation UWD via `compose`)
com = community(grass, shrub)
n0 = state_vector(com, :grass => [50.0, 10.0], :shrub => [5.0, 0.0, 1.0])
n1 = advance(com, n0, nothing)

# 3. Time-lag expansion
vnet_lag = lag_expand(life, Dict(:seeding => 1))
println("Lagged λ = ", lambda(to_matrix(vnet_lag)))
```

## Vignettes

| # | Vignette | Description |
|---|----------|-------------|
| 1 | [Introduction to Categorical Projection Models](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/01_introduction/01_introduction.md) | Core concepts: projection nets, categorical specification of population models |
| 2 | [Discretisation and Prolongation Between IPMs and MPMs](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/02_kan_extensions/02_kan_extensions.md) | Quadrature projection (`left_kan_extension`) and piecewise-constant prolongation (`right_kan_extension`) satisfying a retraction identity |
| 3 | [Compositional Model Construction](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/03_composition/03_composition.md) | Composing models via undirected wiring diagrams and structured cospans |
| 4 | [Stratification and Coarsening](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/04_stratification_coarsening/04_stratification_coarsening.md) | Spatial stratification via Kronecker products |
| 5 | [Lowering and Lifting](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/05_lowering_lifting/05_lowering_lifting.md) | Converting between categorical nets and concrete matrix/IPM models |
| 6 | [Reconstructing a Published IPM from PADRINO](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/06_padrino_reconstruction/06_padrino_reconstruction.md) | Lifting a PADRINO IPM into a categorical projection net |
| 7 | [Decomposing a COMADRE Matrix Model](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/07_comadre_reconstruction/07_comadre_reconstruction.md) | Loggerhead sea turtle conservation analysis via categorical decomposition |
| 8 | [Valued Projection Nets](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/08_valued_nets/08_valued_nets.md) | Associating numeric data with transitions and materializing to matrices |
| 9 | [Environmental vs Demographic Stochasticity](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/09_stochastic_deterministic/09_stochastic_deterministic.md) | A categorical perspective on stochastic population models |
| 10 | [Time-Lagged Categorical Projection Models](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl/blob/main/vignettes/10_time_lag/10_time_lag.md) | Functorial lag expansion with delay endofunctor |

## Installation

This package is not yet registered in the Julia General registry. Install directly from GitHub (the StructuredPopulationCore dependency, from the [ProjectionModels.jl](https://github.com/ecorecipes/StructuredPopulationCore.jl) repository, must be installed first):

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

## Related

- [ProjectionModels.jl](https://github.com/ecorecipes/StructuredPopulationCore.jl) — the package StructuredPopulationCore: shared abstractions
- [MatrixProjectionModels.jl](https://github.com/ecorecipes/MatrixProjectionModels.jl) — discrete-stage matrix models
- [IntegralProjectionModels.jl](https://github.com/ecorecipes/IntegralProjectionModels.jl) — continuous-state IPMs
- [FiniteStatePopulationDynamics.jl](https://github.com/ecorecipes/FiniteStatePopulationDynamics.jl) — discrete-state continuous-time dynamics (finite-state lowering target)
- [ContinuousStatePopulationDynamics.jl](https://github.com/ecorecipes/ContinuousStatePopulationDynamics.jl) — continuous-state continuous-time dynamics (continuous-state lowering target)
- [PhysiologicallyBasedDemographicModels.jl](https://github.com/ecorecipes/PhysiologicallyBasedDemographicModels.jl) — application-level PBDM reference suite
- [Catlab.jl](https://github.com/AlgebraicJulia/Catlab.jl) — applied category theory
