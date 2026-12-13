# Coupled Demographic Systems: Sterile Insect Technique as a ProjectionSystem
Simon Frost

## Overview

Many applied demographic problems involve **two or more interacting
populations** whose matrices depend on each other’s state. Sterile
Insect Technique (SIT) is the canonical example: a wild, reproductively
competent population shares a mating pool with a released, sterile
population. Every day

1.  sterile adults *dilute* the effective fertility of wild females,
2.  an operational programme *releases* additional sterile adults, and
3.  both populations are projected by their own Lefkovitch matrix.

None of the existing categorical constructs (`ValuedProjectionNet`,
`NestableVPN`, or `LabelledProjectionNet`) can carry the mutual coupling
on their own — each is a single model. `ProjectionSystemNet` is the thin
categorical wrapper that bundles several component nets into a *named
system*, and `StateDependentMPMTarget` is the lowering target that turns
the bundle into a coupled, stateful `CoupledMPMProblem` in
`MatrixProjectionModels.jl`.

This vignette closes the coverage gap for three previously unused
exports:

- [`ProjectionSystemNet`](#building-the-system)
- [`component_names`](#building-the-system)
- [`StateDependentMPMTarget`](#lowering-to-a-coupled-mpm)

## Setup

``` julia
using CategoricalPopulationDynamics
using MatrixProjectionModels
using StructuredPopulationCore: lambda
using LinearAlgebra
using Plots
```

## Two local models

We model wild (`:wild`) and sterile (`:sterile`) mosquitoes on a common
juvenile/adult stage decomposition. Survival numbers are illustrative
and on the same order used in the SIT modelling literature for *Aedes
albopictus* (Dumont & Tchuenche, 2012).

``` julia
wild = ValuedProjectionNet([:juvenile, :adult],
    :survival   => [(:juvenile => :adult) => 0.40,
                    (:adult    => :adult) => 0.70],
    :fecundity  => [(:adult    => :juvenile) => 1.50])

sterile = ValuedProjectionNet([:juvenile, :adult],
    :survival   => [(:juvenile => :adult) => 0.20,
                    (:adult    => :adult) => 0.80])

stage_names(wild), stage_names(sterile)
```

    ([:juvenile, :adult], [:juvenile, :adult])

Each component materializes as a standalone matrix via `to_matrix`:

``` julia
A_wild_iso = to_matrix(wild)
λ_wild_iso = lambda(A_wild_iso)
```

    1.2

``` julia
A_sterile_iso = to_matrix(sterile)
λ_sterile_iso = lambda(A_sterile_iso)
```

    0.8

In isolation the wild population grows (`λ > 1`) and the sterile
population decays. Coupling has to happen at lowering time.

## Building the system

A `ProjectionSystemNet` is a named, ordered bundle of components. The
ordering is preserved so that lowered `PopulationSystem` layouts are
reproducible.

``` julia
system = ProjectionSystemNet(:wild => wild, :sterile => sterile)
component_names(system)
```

    2-element Vector{Symbol}:
     :wild
     :sterile

Components are accessible by name, and the system participates in
dictionary protocols (`keys`, `length`, `pairs`):

``` julia
length(system), keys(system), haskey(system, :wild)
```

    (2, [:wild, :sterile], true)

``` julia
system[:wild] === wild
```

    true

## Lowering to a coupled MPM

`StateDependentMPMTarget` is the lowering target that takes a
`ProjectionSystemNet` and produces a `CoupledMPMProblem`. Its keyword
arguments describe:

- `initial_populations`: stage vectors for each component, keyed by
  component name
- `state`: a `NamedTuple` of auxiliary shared parameters (here, sterile
  mating competitiveness $\gamma$)
- `component_transforms`: state-dependent matrix transforms applied each
  day (here, diluting wild fecundity by the SIT mating fraction
  $\phi = W / (W + \gamma S)$ where $W$ and $S$ are live wild and
  sterile adult abundances)
- `events`: scheduled perturbations (here, a single-day sterile adult
  release)
- `observables`: per-day scalar summaries of the whole system (total
  population and the live fertility dilution factor $\phi$)
- `metadata`: per-component species/type/patch tags that survive into
  the lowered `PopulationComponent`

``` julia
function sit_dilution(sys)
    W = sys[:wild].population[2]
    S = sys[:sterile].population[2]
    γ = get_state(sys, :competitiveness)
    return (W + γ * S) > 0 ? W / (W + γ * S) : 1.0
end

function build_sit_target(release_amount::Real; release_day::Int = 5, tspan = (0, 20))
    return StateDependentMPMTarget(
        Dict(:wild => [10.0, 2.0], :sterile => [0.0, 0.0]),
        tspan;
        state = (competitiveness = 1.0,),
        component_transforms = Dict(
            :wild => (base_mpm, sys, day, p) -> begin
                A = copy(Matrix(base_mpm.A))
                A[1, 2] *= sit_dilution(sys)  # sterile adults dilute wild fertility
                MatrixProjectionModel(A; stage_names = base_mpm.stage_names)
            end,
        ),
        events = release_amount > 0 ?
            [SingleDayRelease(:sterile, float(release_amount), release_day; stage_idx = 2)] :
            Any[],
        observables = [
            Observable(:total, (sys, day, p) -> total_population(sys)),
            Observable(:dilution, (sys, day, p) -> sit_dilution(sys)),
        ],
        metadata = Dict(
            :wild    => (species = :fly, type = :wild,    patch = :north),
            :sterile => (species = :fly, type = :sterile, patch = :north)),
    )
end

target = build_sit_target(50.0)
```

    StateDependentMPMTarget{Dict{Symbol, AbstractVector}, Nothing, Vector{Union{}}, Vector{Union{}}, Vector{SingleDayRelease{Float64}}, Vector{Observable}, Dict{Symbol, @NamedTuple{species::Symbol, type::Symbol, patch::Symbol}}, @NamedTuple{competitiveness::Float64}, Dict{Symbol, var"#5#6"}}(Dict{Symbol, AbstractVector}(:wild => [10.0, 2.0], :sterile => [0.0, 0.0]), (0, 20), nothing, Union{}[], Union{}[], SingleDayRelease{Float64}[SingleDayRelease{Float64}(:release_sterile, :sterile, 2, 50.0, 5)], Observable[Observable{var"#7#8"}(:total, var"#7#8"()), Observable{var"#9#10"}(:dilution, var"#9#10"())], Dict(:wild => (species = :fly, type = :wild, patch = :north), :sterile => (species = :fly, type = :sterile, patch = :north)), (competitiveness = 1.0,), Dict(:wild => var"#5#6"()), false)

The categorical step is a single `lower` call. No hand-rolled matrix
bookkeeping is needed: the extension threads the ordered components into
a `PopulationSystem`, attaches the stateful machinery, and returns a
problem object that `MatrixProjectionModels.solve` understands.

``` julia
prob = lower(system, target)
prob isa CoupledMPMProblem
```

    true

The lowered system carries the metadata and shared state we attached:

``` julia
(prob.system[:wild].species,
 prob.system[:wild].type,
 prob.system[:sterile].type,
 get_state(prob.system, :competitiveness))
```

    (:fly, :wild, :sterile, 1.0)

## Solving

`DirectIteration` is the deterministic matrix-multiplication solver. It
applies, for each day in `tspan`: substeps → rules → events → component
projection → observables.

``` julia
sol = solve(prob, DirectIteration())
sol.retcode, length(sol[:wild]), length(sol[:sterile])
```

    (:Success, 21, 21)

## Trajectories and release-size response

We compare three sterile release sizes (`0`, `20`, and `50` sterile
adults released on day 5) to verify that sterile releases genuinely
dilute wild fertility and suppress the wild trajectory:

``` julia
sol_0  = solve(lower(system, build_sit_target(0.0)),  DirectIteration())
sol_20 = solve(lower(system, build_sit_target(20.0)), DirectIteration())
sol_50 = sol

wild_end_0  = sum(sol_0[:wild][end])
wild_end_20 = sum(sol_20[:wild][end])
wild_end_50 = sum(sol_50[:wild][end])

println("Final wild population (day 20):")
println("  No release (S =  0): ", round(wild_end_0; digits = 2))
println("  Release    (S = 20): ", round(wild_end_20; digits = 2))
println("  Release    (S = 50): ", round(wild_end_50; digits = 2))
println("Minimum fertility dilution factor (S = 50): ",
        round(minimum(sol_50.observables[:dilution]); digits = 4))
@assert wild_end_50 < wild_end_20 < wild_end_0
```

    Final wild population (day 20):
      No release (S =  0): 324.74
      Release    (S = 20): 59.65
      Release    (S = 50): 4.26
    Minimum fertility dilution factor (S = 50): 0.2147

``` julia
days = 0:length(sol[:wild]) - 1
wild_0  = [sum(v) for v in sol_0[:wild]]
wild_20 = [sum(v) for v in sol_20[:wild]]
wild_50 = [sum(v) for v in sol_50[:wild]]
sterile_50 = [sum(v) for v in sol_50[:sterile]]

p1 = plot(days, wild_0;  label = "wild (no release)", lw = 2, ls = :dash, color = :gray)
plot!(p1, days, wild_20; label = "wild (S = 20)",     lw = 2, color = :darkorange)
plot!(p1, days, wild_50; label = "wild (S = 50)",     lw = 2, marker = :circle, color = :steelblue)
plot!(p1, days, sterile_50; label = "sterile (S = 50)", lw = 2, ls = :dot, color = :firebrick)
vline!(p1, [5]; label = "release", lw = 1, ls = :dash, color = :black)
xlabel!(p1, "day"); ylabel!(p1, "population size"); title!(p1, "SIT-coupled demography")

p2 = plot(days, sol_50.observables[:dilution];
          label = "φ = W / (W + γS)", lw = 2, color = :purple,
          xlabel = "day", ylabel = "fertility dilution", ylims = (0, 1.05),
          title = "Wild fertility dilution (S = 50)")
vline!(p2, [5]; label = false, lw = 1, ls = :dash, color = :black)
plot(p1, p2; layout = (1, 2), size = (900, 380))
```

![](24_coupled_sit_system_files/figure-commonmark/cell-14-output-1.svg)

Releasing 50 sterile adults on day 5 drops the wild fertility factor to
0.215 and reduces the day-20 wild population from 324.7 (no release) to
4.3 (a 98.7% reduction).

## Inspecting the effective wild matrix

Because `:wild` uses a `component_transform`, its lowered model is a
function of the live system state. Evaluating it on day 0 (before
release) recovers the base matrix (`λ = 1.2`), while right after release
its fecundity entry is scaled by the live mating-dilution factor:

``` julia
prob_inspect = lower(system, build_sit_target(50.0))
m_before = prob_inspect.system[:wild].model(prob_inspect.system, 0, nothing)
println("Before release (S = 0): A = ", Matrix(m_before.A), ", λ = ", round(lambda(m_before); digits = 4))
prob_inspect.system[:sterile].population[2] = 50.0
m_after = prob_inspect.system[:wild].model(prob_inspect.system, 5, nothing)
println("After release (S = 50): A = ", round.(Matrix(m_after.A); digits = 4),
        ", λ = ", round(lambda(m_after); digits = 4))
@assert lambda(m_after) < 1.0 < lambda(m_before)
```

    Before release (S = 0): A = [0.0 1.5; 0.4 0.7], λ = 1.2
    After release (S = 50): A = [0.0 0.0577; 0.4 0.7], λ = 0.7315

## Summary

| Export | Where |
|----|----|
| `ProjectionSystemNet` | `system = ProjectionSystemNet(:wild => wild, :sterile => sterile)` |
| `component_names` | iteration / TOC of the bundle |
| `StateDependentMPMTarget` | target wired with `state` / `component_transforms` / `events` / `observables` |

Coupling is expressed once, at the lowering step. The individual
`ValuedProjectionNet`s remain pure categorical specifications — free of
any runtime, rule, or event semantics — and the SIT mating-dilution
logic is confined to the target’s `component_transforms` and `events`.
This preserves the library’s core separation between demographic
structure and execution semantics.

## References

- Dumont, Y. and Tchuenche, J. M. (2012). Mathematical studies on the
  sterile insect technique for the Chikungunya disease and *Aedes
  albopictus*. *Journal of Mathematical Biology* 65:809–854.
