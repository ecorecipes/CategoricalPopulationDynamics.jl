# Continuous-Time Integral Projection: Perennial Herb Size Dynamics
Simon Frost

## Overview

The classical integral projection model (IPM) in vignettes 05, 06 and 16
is a *discrete-time* map on a continuous size distribution — one
projection per census. For plants and long-lived animals with
asynchronous vital events, the continuous-time formulation `du/dt = Q u`
on a meshed size axis is often more natural: survival, growth, and
reproduction act as continuous operators, and time resolution is
decoupled from the bin width.

`ContinuousIPMTarget` is the categorical-to-continuous-time-IPM bridge
provided by the `ContinuousStatePopulationDynamics` extension. Like
`IPMTarget`, it takes one `ContinuousProjectionDomain` per state and a
dictionary of kernel functions, but it emits a
`ContinuousIPMProblem`/ODE rather than a discrete iteration.

This vignette walks through:

1.  Specifying a perennial herb life cycle as a single-state
    `LabelledProjectionNet` with two integral transitions (`growth` and
    `fecundity`), paired with a size-dependent diagonal mortality hazard
    `mortality_rate(z)` applied via `generator_transform`
2.  Discretising the integral kernels explicitly via
    `left_kan_extension`
3.  Lowering to `ContinuousIPMTarget` to obtain a continuous-time
    demographic generator
4.  Solving the resulting ODE on a size mesh
5.  Comparing the continuous-time stable size distribution against both
    the semigroup step `exp(Q Δt)` and a discrete-time `IPMTarget`
    lowering

The species is modelled on *Carduus nutans* (musk thistle), a classic
IPM system (Ellner & Rees 2006), with vital rates reparameterised to
give an interpretable continuous-time trajectory rather than a
per-census projection.

## Setup

``` julia
using CategoricalPopulationDynamics
using ContinuousStatePopulationDynamics
using IntegralProjectionModels
using StructuredPopulationCore: lambda
using LinearAlgebra
using Plots

const CPD = CategoricalPopulationDynamics
const CSPD = ContinuousStatePopulationDynamics
const IPM = IntegralProjectionModels
```

    IntegralProjectionModels

## Life-cycle kernels

Sizes are log-leaf area (dimensionless), on a bounded domain. Rates (in
day⁻¹) represent instantaneous hazards of survival loss, growth, and
fecundity. Values here are illustrative, chosen so that the CTMC
trajectory equilibrates within the simulation window.

``` julia
# Size-dependent mortality hazard (smaller plants have higher mortality)
mortality_rate(z) = 0.05 * exp(-0.4 * z)

# Growth transition rate kernel — individuals redistribute smoothly upward in size
growth(z_new, z) = 0.08 * exp(-0.5 * ((z_new - (z + 0.2)) / 0.3)^2) /
                    (0.3 * sqrt(2π))

# Fecundity: size-dependent reproduction to a recruit size-distribution
fecundity(z_new, z) = 0.02 * max(z - 1.0, 0.0) *
                      exp(-0.5 * ((z_new - 0.5) / 0.4)^2) /
                      (0.4 * sqrt(2π))
```

    fecundity (generic function with 1 method)

Mortality is a pointwise diagonal hazard $-\mu(z)\delta(z' - z)$ rather
than a smooth off-diagonal integral kernel. Accordingly, the
`LabelledProjectionNet` carries the two integral transitions (`:growth`
and `:fecundity`), while `generator_transform` closes the
mass-conserving growth operator and subtracts the diagonal mortality
hazard $\mu(z)$ without cancelling fecundity:

$$Q = \bigl(G_{\text{growth}} - \operatorname{Diag}(\mathbf{1}^\top G_{\text{growth}})\bigr) - \operatorname{Diag}(\mu(z)) + G_{\text{fecundity}}$$

## The categorical schema

``` julia
net = LabelledProjectionNet([:size],
    :growth    => (:size => :size),
    :fecundity => (:size => :size))
```

<div class="c-set">
<span class="c-set-summary">CategoricalPopulationDynamics.LabelledProjectionNet {S:1, T:2, Src:2, Tgt:2, Name:0}</span>

|   S | sname |
|----:|------:|
|   1 |  size |

|   T |     tname |
|----:|----------:|
|   1 |    growth |
|   2 | fecundity |

| Src | src_t | src_s |
|----:|------:|------:|
|   1 |     1 |     1 |
|   2 |     2 |     1 |

| Tgt | tgt_t | tgt_s |
|----:|------:|------:|
|   1 |     1 |     1 |
|   2 |     2 |     1 |

</div>

## Discretisation via `left_kan_extension` and lowering target

We discretise the growth and fecundity kernels explicitly with
`left_kan_extension` on a 60-bin size domain, then build
`generator_transform` so growth conserves individuals,
`mortality_rate(z)` removes individuals, and `fecundity` adds recruits:

``` julia
domain = ContinuousProjectionDomain(0.0, 4.0, 60)
mesh = CPD.meshpoints(domain)

# Discretise the integral sub-kernels explicitly via left_kan_extension
G_growth = left_kan_extension(growth, domain)
G_fec    = left_kan_extension(fecundity, domain)
μ_vec    = mortality_rate.(mesh)

# Demographic generator transform:
# lower() passes G = G_growth + G_fec; subtract growth outflow and mortality on the diagonal
growth_outflow = vec(sum(G_growth; dims = 1))
generator_transform = G -> Matrix(G) .- Diagonal(growth_outflow .+ μ_vec)

target = ContinuousIPMTarget(
    :size => domain;
    u0 = fill(1.0 / 60, 60),
    tspan = (0.0, 40.0),
    generator_transform = generator_transform,
)
```

    ContinuousIPMTarget{Vector{Float64}, Float64, Nothing, Nothing, var"#2#3", Nothing, Nothing}(Dict{Symbol, ContinuousProjectionDomain}(:size => ContinuousProjectionDomain{Float64}(0.0, 4.0, 60)), [0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666  …  0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666, 0.016666666666666666], (0.0, 40.0), nothing, nothing, var"#2#3"(), false, nothing, nothing)

## Lower the net

``` julia
prob = lower(net, target, Dict(
    :growth    => growth,
    :fecundity => fecundity,
))

@show typeof(prob)
@show prob.domain.n_meshpoints
@show prob.tspan
```

    typeof(prob) = ContinuousStatePopulationDynamics.ContinuousIPMProblem{StructuredPopulationCore.SimpleIPM, Matrix{Float64}, StructuredPopulationCore.ContinuousDomain{Float64}, Vector{Float64}, Float64, Nothing, Nothing}
    prob.domain.n_meshpoints = 60
    prob.tspan = (0.0, 40.0)

    (0.0, 40.0)

### Inspect the generator

``` julia
Q = prob.generator
Q_expected = (G_growth .- Diagonal(growth_outflow)) .- Diagonal(μ_vec) .+ G_fec
@assert Q ≈ Q_expected

col_sums = vec(sum(Q; dims = 1))
r_dom = maximum(real.(eigvals(Matrix(Q))))
println("Column sums (fecundity minus mortality): min = ",
        round(minimum(col_sums); digits = 5), ", max = ",
        round(maximum(col_sums); digits = 5))
println("Dominant eigenvalue (intrinsic rate r):  ", round(r_dom; digits = 5), " day⁻¹")
```

    Column sums (fecundity minus mortality): min = -0.04934, max = 0.04285
    Dominant eigenvalue (intrinsic rate r):  -0.00594 day⁻¹

Because mortality removes small plants and fecundity adds recruits from
large plants, column sums are negative for small sizes (-0.0493) and
positive for the largest plants (0.0429), and total abundance is no
longer conserved.

## Solve the continuous-time IPM

``` julia
using OrdinaryDiffEq
odeprob = CSPD.to_ode_problem(prob)
sol = OrdinaryDiffEq.solve(odeprob, Tsit5(); saveat = 1.0, reltol = 1e-9, abstol = 1e-11);
println("ODE solve retcode = ", sol.retcode, ", saved ", length(sol.t), " time points")
```

    ODE solve retcode = Success, saved 41 time points

``` julia
t_grid = sol.t
u_mat = reduce(hcat, sol.u)
total = vec(sum(u_mat; dims = 1))
println("Total abundance: t = 0 → ", round(total[1]; digits = 4),
        ", t = ", t_grid[end], " → ", round(total[end]; digits = 4))
@assert !isapprox(total[end], total[1]; atol = 1e-3)

plot(t_grid, total;
    xlabel = "Time (days)",
    ylabel = "Total abundance",
    title = "Perennial herb: total population under continuous-time IPM",
    legend = false,
    linewidth = 2)
```

    Total abundance: t = 0 → 1.0, t = 40.0 → 0.8054

![](23_perennial_continuous_ipm_files/figure-commonmark/cell-9-output-2.svg)

``` julia
plot(mesh, u_mat[:, end];
    xlabel = "Size z (log leaf area)",
    ylabel = "Density",
    title = "Size distribution at t = $(t_grid[end])",
    legend = false,
    linewidth = 2,
    color = :darkgreen)
```

![](23_perennial_continuous_ipm_files/figure-commonmark/cell-10-output-1.svg)

## Compare with a discrete-time IPM lowering

To compare continuous-time and discrete-time formulations on the same
net, we compare the normalised continuous-time profile
`u(40) / sum(u(40))` and the exact leading eigenvector of `Q` (which
equals the leading eigenvector of the discrete semigroup step
`exp(Q * Δt)`) against a discrete-time `IPMTarget` lowering with
annualised survival `exp(-mortality_rate(z))`:

``` julia
# Leading eigenvector of the continuous-time generator Q (identical to exp(Q * Δt))
ev_Q = eigen(Matrix(Q))
w_Q = real.(ev_Q.vectors[:, argmax(real.(ev_Q.values))])
w_Q = abs.(w_Q) ./ sum(abs.(w_Q))

# Discrete-time IPM lowering of the same net with survival-weighted growth + fecundity
disc_growth(z_new, z) = exp(-mortality_rate(z)) *
    exp(-0.5 * ((z_new - (z + 0.2)) / 0.3)^2) / (0.3 * sqrt(2π))
target_ipm = IPMTarget(:size => domain)
ipm_prob = lower(net, target_ipm, Dict(
    :growth    => disc_growth,
    :fecundity => fecundity,
))
ipm_sol = IPM.solve(ipm_prob, IPM.EigenAnalysis())
λ_ipm = IPM.lambda(ipm_sol)
w_ipm = IPM.stable_distribution(ipm_sol)

u_ctmc = u_mat[:, end] ./ sum(u_mat[:, end])
w_ipm_norm = w_ipm ./ sum(w_ipm)

l1_ctmc_vs_eigQ = sum(abs.(u_ctmc .- w_Q))
l1_eigQ_vs_ipm  = sum(abs.(w_Q .- w_ipm_norm))
println("Discrete IPM λ = ", round(λ_ipm; digits = 6))
println("L1 distance (ODE t=40 vs leading eigenmode of Q): ", round(l1_ctmc_vs_eigQ; digits = 4))
println("L1 distance (continuous Q mode vs discrete IPM):  ", round(l1_eigQ_vs_ipm; digits = 4))
```

    Discrete IPM λ = 0.914159
    L1 distance (ODE t=40 vs leading eigenmode of Q): 0.145
    L1 distance (continuous Q mode vs discrete IPM):  0.7094

``` julia
plot(mesh, u_ctmc;
    xlabel = "Size z",
    ylabel = "Normalised density",
    title = "Size distribution: continuous-time ODE vs eigenmode vs discrete IPM",
    label = "Continuous ODE (t = 40)",
    linewidth = 2,
    color = :steelblue)
plot!(mesh, w_Q;
    label = "Leading eigenmode of Q (= exp(Q Δt))",
    linewidth = 2,
    linestyle = :dot,
    color = :darkgreen)
plot!(mesh, w_ipm_norm;
    label = "Discrete IPM (IPMTarget)",
    linewidth = 2,
    linestyle = :dash,
    color = :firebrick)
```

![](23_perennial_continuous_ipm_files/figure-commonmark/cell-12-output-1.svg)

Note that the continuous-time ODE at $t = 40$ is still approaching the
leading eigenmode of $Q$ ($L^1$ distance 0.145), while the discrete-time
`IPMTarget` model (which applies one full growth jump per step rather
than a slow continuous hazard rate `0.08 day⁻¹`) concentrates more mass
at larger sizes ($L^1$ distance 0.709), illustrating how discrete-step
and continuous-rate semantics differ even on the same
`LabelledProjectionNet`.

## Summary

- A single `LabelledProjectionNet` drives both `ContinuousIPMTarget` and
  `IPMTarget`, sharing the same `Dict{Symbol, kernel_function}`
  interface.
- Discretising the integral kernels via `left_kan_extension` and
  applying `mortality_rate(z)` on the diagonal inside
  `generator_transform` yields a demographic generator where total
  abundance responds to mortality and fecundity (here declining from
  `1.0` to 0.805 over 40 days, intrinsic rate $r =$ -0.00594 day⁻¹).
- Comparing the ODE snapshot, the leading eigenmode of $Q$ (identical to
  the semigroup step $\exp(Q\Delta t)$), and a discrete-time `IPMTarget`
  lowering separates transient approach from differences in continuous
  vs discrete time semantics.

This vignette exercises the
`CategoricalPopulationDynamicsContinuousStatePopulationDynamicsExt`
extension and closes the coverage gap for `ContinuousIPMTarget`.
