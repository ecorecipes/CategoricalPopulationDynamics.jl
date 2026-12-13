# Continuous-Time Stage Dynamics: Mosquito Development as a Generator
Simon Frost

## Overview

The case studies in vignettes 06–10 lower categorical projection nets
into **discrete-time** matrix (MPM) or integral (IPM) models. The
categorical toolkit also supports **continuous-time finite-state**
lowering via `FiniteStateDynamicsTarget`, which turns a net with
concrete stage-transition rates into a generator problem for the
FiniteStatePopulationDynamics backend.

This vignette demonstrates that path using a four-stage mosquito life
cycle (*Aedes aegypti* — egg → larva → pupa → adult) at a reference
temperature of 27 °C. The development rates come from standard
temperature-dependent models of culicid development and are handled here
as *rates* (per-day hazards), not per-time-step transition
probabilities. We show that the same categorical specification can be
lowered to either a discrete MPM or a continuous-time finite-state
chain, and that the two agree in the appropriate limit.

The vignette covers:

1.  Express the life cycle as a `ValuedProjectionNet` with rate values
2.  Lower to `FiniteStateDynamicsTarget` to obtain a generator ODE
3.  Simulate via the FiniteStatePopulationDynamics solver
4.  Compare the continuous-time solution to a matrix-exponential
    reference
5.  Lower the same net to `MPMTarget` for a side-by-side discrete
    benchmark

## Setup

``` julia
using CategoricalPopulationDynamics
using CategoricalPopulationDynamics: ⊕, ⊘
using FiniteStatePopulationDynamics
using MatrixProjectionModels
using StructuredPopulationCore: lambda
using LinearAlgebra
using Plots

const CPD = CategoricalPopulationDynamics
const FSPD = FiniteStatePopulationDynamics
const MPM = MatrixProjectionModels
```

    MatrixProjectionModels

## Life-cycle rates

Mosquito development and adult survival are often summarised by
stage-specific daily rates. We adopt illustrative reference values for
*Ae. aegypti* at 27 °C inspired by Focks et al. (1993) and Otero et
al. (2006):

| Transition      | Rate (day⁻¹) | Symbol            |
|-----------------|--------------|-------------------|
| egg → larva     | 0.33         | `egg_hatch`       |
| larva → pupa    | 0.15         | `larva_develop`   |
| pupa → adult    | 0.55         | `pupa_emerge`     |
| egg mortality   | 0.01         | absorbed into E/L |
| larva mortality | 0.05         | absorbed into L/P |
| pupa mortality  | 0.05         | absorbed into P/A |
| adult mortality | 0.08         | `adult_death`     |

For simplicity we treat mortality separately from progression, and we
place a single fecundity rate on the adult → egg edge (5 eggs per female
per day).

``` julia
stages = [:egg, :larva, :pupa, :adult]

progression = [
    (:egg   => :larva)  => 0.33,
    (:larva => :pupa)   => 0.15,
    (:pupa  => :adult)  => 0.55,
]

mortality = [
    (:egg   => :egg)   => -0.01,
    (:larva => :larva) => -0.05,
    (:pupa  => :pupa)  => -0.05,
    (:adult => :adult) => -0.08,
]

reproduction = [
    (:adult => :egg)   => 5.0,
]

vnet = ValuedProjectionNet(stages,
    :progression  => progression,
    :mortality    => mortality,
    :reproduction => reproduction)
```

    ValuedProjectionNet{Float64}(CategoricalPopulationDynamics.LabelledProjectionNet:
      S = 1:4
      T = 1:8
      Src = 1:8
      Tgt = 1:8
      Name = 1:0
      src_t : Src → T = [1, 2, 3, 4, 5, 6, 7, 8]
      src_s : Src → S = [1, 2, 3, 4, 1, 2, 3, 4]
      tgt_t : Tgt → T = [1, 2, 3, 4, 5, 6, 7, 8]
      tgt_s : Tgt → S = [1, 2, 3, 4, 2, 3, 4, 1]
      sname : S → Name = [:egg, :larva, :pupa, :adult]
      tname : T → Name = [:mortality, :mortality, :mortality, :mortality, :progression, :progression, :progression, :reproduction], [:egg, :larva, :pupa, :adult], Dict(:mortality => [(:egg => :egg) => -0.01, (:larva => :larva) => -0.05, (:pupa => :pupa) => -0.05, (:adult => :adult) => -0.08], :progression => [(:egg => :larva) => 0.33, (:larva => :pupa) => 0.15, (:pupa => :adult) => 0.55], :reproduction => [(:adult => :egg) => 5.0]))

We can inspect the aggregated transition matrix. Each cell records the
net *rate* at which population leaves the source stage (columns) and
arrives in the target stage (rows), before we form the generator.

``` julia
Q_raw = to_matrix(vnet)
display(Q_raw)
```

    4×4 Matrix{Float64}:
     -0.01   0.0    0.0    5.0
      0.33  -0.05   0.0    0.0
      0.0    0.15  -0.05   0.0
      0.0    0.0    0.55  -0.08

Because the raw matrix `Q_raw` records off-diagonal progression rates
(`egg → larva`, `larva → pupa`, `pupa → adult`), diagonal mortality
hazards (`-0.01, -0.05, -0.05, -0.08`), and adult reproduction
(`adult → egg = 5.0`), forming the true continuous-time **demographic
generator** requires subtracting only the *progression* outflow from
each stage’s diagonal:

- **Progression** conserves individuals: leaving stage $j$ at rate $r_j$
  subtracts $r_j$ from $Q_{jj}$ and adds $r_j$ to $Q_{j+1, j}$.
- **Mortality** removes individuals: $-\mu_j$ stays on the diagonal
  $Q_{jj}$ without transferring elsewhere.
- **Reproduction** creates new eggs without consuming adults: $+b$ sits
  in $Q_{\text{egg}, \text{adult}}$ with no compensating $-b$ on
  $Q_{\text{adult}, \text{adult}}$.

Notice that subtracting the *total* column sum
`G .- Diagonal(vec(sum(G; dims = 1)))` would cancel mortality and turn
reproduction into a mass-conserving transfer. Using the 3-argument
`generator_transform(G, domain, spec)` lets us separate the named
transitions directly from the `ValuedProjectionNet`:

``` julia
generator_transform = (G, domain, spec) -> begin
    P = transition_matrix(spec, :progression)
    M = transition_matrix(spec, :mortality)
    R = transition_matrix(spec, :reproduction)
    (P .- Diagonal(vec(sum(P; dims = 1)))) .+ M .+ R
end
```

    #2 (generic function with 1 method)

## Lower to a finite-state generator problem

The categorical specification and the target together produce a
`FiniteStateGeneratorProblem` — a structured ODE `du/dt = Q u` wrapped
with state metadata.

``` julia
target = FiniteStateDynamicsTarget(;
    domain = DiscreteProjectionDomain(stages),
    u0 = [100.0, 0.0, 0.0, 0.0],       # start with 100 eggs
    tspan = (0.0, 20.0),
    generator_transform = generator_transform,
)

prob = lower(vnet, target)
@show typeof(prob)
@show prob.domain.labels
@show prob.tspan
```

    typeof(prob) = FiniteStatePopulationDynamics.FiniteStateGeneratorProblem{FiniteStatePopulationDynamics.SimpleFiniteStateStructure, Matrix{Float64}, StructuredPopulationCore.DiscreteDomain, Vector{Float64}, Float64, Nothing, Nothing, Nothing}
    prob.domain.labels = [:egg, :larva, :pupa, :adult]
    prob.tspan = (0.0, 20.0)

    (0.0, 20.0)

### Inspect the generator

``` julia
Q = prob.generator
display(Q)
col_sums = round.(vec(sum(Q; dims = 1)), digits = 6)
r_dom = maximum(real.(eigvals(Matrix(Q))))
println("Column sums (net per-capita production rate): ", col_sums)
println("Dominant eigenvalue (intrinsic growth rate r): ", round(r_dom, digits = 4), " day⁻¹")
@assert col_sums[1:3] ≈ [-0.01, -0.05, -0.05]
@assert col_sums[4] ≈ 5.0 - 0.08
```

    Column sums (net per-capita production rate): [-0.01, -0.05, -0.05, 4.92]
    Dominant eigenvalue (intrinsic growth rate r): 0.3308 day⁻¹

    4×4 Matrix{Float64}:
     -0.34   0.0    0.0    5.0
      0.33  -0.2    0.0    0.0
      0.0    0.15  -0.6    0.0
      0.0    0.0    0.55  -0.08

Immature columns sum to $-\mu_j < 0$ (mortality loss), whereas the adult
column sums to $b - \mu_{\text{adult}} =$ 4.92 day⁻¹ (net birth rate
minus adult death), yielding exponential population growth at intrinsic
rate $r =$ 0.3308 day⁻¹.

### Simulate the ODE

`FiniteStatePopulationDynamics` exposes the problem via
`to_ode_problem`. We pass tight solver tolerances
(`reltol = 1e-10, abstol = 1e-12`) so numerical integration matches the
exact matrix exponential to high precision:

``` julia
using OrdinaryDiffEq
odeprob = FSPD.to_ode_problem(prob)
sol = OrdinaryDiffEq.solve(odeprob, Tsit5(); saveat = 0.5, reltol = 1e-10, abstol = 1e-12)
t_grid = sol.t
u_grid = reduce(hcat, sol.u)'
total_u = vec(sum(u_grid; dims = 2))
println("Total abundance: t=0 → ", round(total_u[1], digits = 2),
        ", t=", t_grid[end], " → ", round(total_u[end], digits = 1))
@assert total_u[end] > total_u[1]
```

    Total abundance: t=0 → 100.0, t=20.0 → 30011.1

``` julia
plot(t_grid, u_grid;
    xlabel = "Time (days)",
    ylabel = "Abundance (log scale)",
    yscale = :log10,
    ylims = (1e-1, maximum(u_grid) * 2),
    title = "Aedes continuous-time demographic lowering from ValuedProjectionNet",
    label = reshape(String.(stages), 1, :),
    linewidth = 2)
```

![](22_mosquito_ctmc_files/figure-commonmark/cell-9-output-1.svg)

### Matrix-exponential sanity check

Because the generator is time-homogeneous, `u(t) = exp(Q t) u(0)`. We
compare the solver trajectory to the exact matrix exponential at
`t = 10.0` days:

``` julia
t_check = 10.0
u_exact = exp(Matrix(Q) .* t_check) * prob.u0
u_solver = sol(t_check)
rel_err = norm(u_exact - u_solver) / norm(u_exact)
@show round.(u_exact; digits = 6)
@show round.(u_solver; digits = 6)
println("Relative error at t = $t_check: ", round(rel_err; sigdigits = 3))
@assert isapprox(u_exact, u_solver; rtol = 1e-7, atol = 1e-7)
```

    round.(u_exact; digits = 6) = [594.19316, 367.045767, 58.946142, 79.536967]
    round.(u_solver; digits = 6) = [594.19316, 367.045767, 58.946142, 79.536967]
    Relative error at t = 10.0: 2.05e-12

## Compare with a discrete-time MPM lowering

To compare continuous-time and discrete-time semantics cleanly, we
construct a discrete-time `ValuedProjectionNet` for an explicit Euler
step of width `Δt = 0.1` day (`A_Δt = I + Δt * Q`, whose entries are all
non-negative transition probabilities/reproduction rates) and lower it
to `MPMTarget()`:

``` julia
Δt = 0.1
A_dt = Matrix(I + Δt * Q)
@assert all(>=(0.0), A_dt)

disc_entries = [
    (stages[j] => stages[i]) => A_dt[i, j]
    for j in 1:4, i in 1:4 if !iszero(A_dt[i, j])
]
vnet_disc = ValuedProjectionNet(stages, :step => disc_entries)
mpm = lower(vnet_disc, MPMTarget())

λ_mpm = lambda(mpm)
r_from_mpm = log(λ_mpm) / Δt
println("MPM size: ", size(mpm), ", stages: ", mpm.stage_names)
println("Discrete step λ(Δt = $Δt):       ", round(λ_mpm; digits = 6))
println("Implied rate log(λ)/Δt:          ", round(r_from_mpm; digits = 6), " day⁻¹")
println("Continuous-time generator r:     ", round(r_dom; digits = 6), " day⁻¹")
@assert isapprox((Matrix(mpm) - I) / Δt, Q; atol = 1e-12)
```

    MPM size: (4, 4), stages: [:egg, :larva, :pupa, :adult]
    Discrete step λ(Δt = 0.1):       1.033078
    Implied rate log(λ)/Δt:          0.325423 day⁻¹
    Continuous-time generator r:     0.330776 day⁻¹

Recovering the generator via `(Matrix(mpm) - I) / Δt` matches `Q` to
machine precision, and as $\Delta t \to 0$ the implied exponential
growth rate $\log(\lambda)/\Delta t =$ 0.3254 day⁻¹ approaches the exact
continuous-time intrinsic growth rate $r =$ 0.3308 day⁻¹.

## Summary

- `ValuedProjectionNet` + `FiniteStateDynamicsTarget` + `lower` is the
  continuous-time analogue of the `MPMTarget` path already covered by
  vignette 08.
- Separating progression, mortality, and reproduction in
  `generator_transform` produces a genuine demographic generator whose
  columns sum to $-\mu_j$ for immature stages and
  $b - \mu_{\text{adult}} =$ 4.92 for adults, so abundance grows
  exponentially rather than staying fixed.
- With tight ODE tolerances (`reltol = 1e-10, abstol = 1e-12`), the
  `Tsit5()` trajectory matches `exp(Q * t) * u0` to relative error
  2.1e-12.
- An explicit Euler step `I + Δt * Q` lowered through `MPMTarget()`
  recovers `Q` exactly via `(A - I) / Δt` and converges to the same
  intrinsic growth rate as `Δt → 0`.

## References

- Focks, D. A., Haile, D. G., Daniels, E., and Mount, G. A. (1993).
  Dynamic life table model for *Aedes aegypti* (Diptera: Culicidae):
  analysis of the literature and model development. *Journal of Medical
  Entomology*, 30(6), 1003–1017.
- Otero, M., Solari, H. G., and Schweigmann, N. (2006). A stochastic
  population dynamics model for *Aedes aegypti*: formulation and
  application to a city with temperate climate. *Bulletin of
  Mathematical Biology*, 68(8), 1945–1974.
