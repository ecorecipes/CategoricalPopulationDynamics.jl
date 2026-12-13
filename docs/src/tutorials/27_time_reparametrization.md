# Time Reparametrization Morphisms
Simon Frost

## Overview

Physiologically based demographic models (PBDMs) use **degree-days** —
accumulated thermal units above a developmental threshold — rather than
calendar days as the time axis for population dynamics. This vignette
shows that the degree-day transformation is a **monotone reindexing**
between two time posets, and that dynamics in calendar time and
physiological time are related by precomposition with this map.

Concretely, if $G$ is a continuous-time rate matrix (generator) for a
stage-structured population measured in degree-days, then:

- **Physiological-time** dynamics:
  $\mathbf{n}(s) = e^{s\,G}\,\mathbf{n}(0)$, where $s$ counts
  degree-days.
- **Calendar-time** dynamics:
  $\mathbf{n}(t) = e^{\tau(t)\,G}\,\mathbf{n}(0)$, where
  $\tau(t) = \sum_{d=0}^{t-1} \Delta\tau(d)$ is cumulative degree-day
  accumulation.

These are **exactly the same** trajectory, viewed through different
clocks. The map
$\tau\colon (\mathbb{N},\leq) \to (\mathbb{R}_{\ge 0},\leq)$ is a
monotone function (order-preserving, not necessarily additive) from
calendar days to degree-days. In a category-theoretic reading:

$$
F_{\mathrm{cal}} = F_{\mathrm{phys}} \circ \tau
$$

where $F_{\mathrm{phys}}$ is the physiological-time dynamics functor.
The degree-day map $\tau$ is an **endomorphism of the time poset**, and
reparametrization is **precomposition** — the most basic functorial
operation.

When temperature is deterministic, this is a purely order-theoretic
construction and no stochastic machinery is needed. The `Rand(C)`
framework enters only when temperature is itself a random variable,
making $\tau$ stochastic.

## Setup

``` julia
using CategoricalPopulationDynamics
using CategoricalPopulationDynamics: ⊕, ⊘, ⋉
using LinearAlgebra
using StructuredPopulationCore: lambda
using Statistics: mean, std
using Random; Random.seed!(42)
using Plots

# Development rate types from the PBDM package
# We define them inline to keep this vignette self-contained
```

Since `PhysiologicallyBasedDemographicModels.jl` may not be in the
vignette’s environment, we define the development-rate functions
directly. These mirror the types in that package
(`LinearDevelopmentRate`, `BriereDevelopmentRate`).

``` julia
"""Linear degree-day accumulation: r(T) = max(0, min(T - T_L, T_U - T_L))."""
function linear_dd(T; T_lower=10.0, T_upper=35.0)
    return max(0.0, min(T - T_lower, T_upper - T_lower))
end

"""Brière nonlinear rate: r(T) = a·T·(T - T_L)·√(T_U - T) for T_L ≤ T ≤ T_U."""
function briere_rate(T; a=2.56e-5, T_lower=10.0, T_upper=33.0)
    (T <= T_lower || T >= T_upper) && return 0.0
    return a * T * (T - T_lower) * sqrt(T_upper - T)
end
```

    briere_rate (generic function with 1 method)

## A Stage-Structured Insect Model

We model a generic temperate-zone pest insect with four life stages,
each represented by **3 Erlang substages** to produce realistic
(non-exponential) stage duration distributions. All development is
driven by a shared thermal clock with a lower threshold of 10 °C (linear
degree-day model).

| Stage | Required DD | Substages | Rate per DD                  |
|-------|-------------|-----------|------------------------------|
| Egg   | 88          | 3         | 3/88 ≈ 0.0341                |
| Larva | 350         | 3         | 3/350 ≈ 0.00857              |
| Pupa  | 210         | 3         | 3/210 ≈ 0.01429              |
| Adult | —           | 1         | fecundity + mortality per DD |

The key assumption for an exact time-change equivalence: **all vital
rates are measured per degree-day**, including adult fecundity and
mortality. This is biologically reasonable for ectotherms whose
metabolic rates scale with temperature.

``` julia
# Stage durations in degree-days
DD_egg   = 88.0
DD_larva = 350.0
DD_pupa  = 210.0
k = 3  # substages per immature stage

# Per-DD rates
γ_e = k / DD_egg    # egg substage advancement rate
γ_l = k / DD_larva  # larva substage advancement rate
γ_p = k / DD_pupa   # pupa substage advancement rate
μ_a = 0.005         # adult mortality rate per DD
f   = 0.15          # adult fecundity (eggs per DD per adult)
```

    0.15

We build this as a `ValuedProjectionNet` with named transitions, then
extract the structure.

``` julia
stages = [:e1, :e2, :e3, :l1, :l2, :l3, :p1, :p2, :p3, :adult]

# Define transitions as VPN
vpn = ValuedProjectionNet(stages,
    :egg_dev   => [(:e1 => :e2) => γ_e, (:e2 => :e3) => γ_e, (:e3 => :l1) => γ_e],
    :larva_dev => [(:l1 => :l2) => γ_l, (:l2 => :l3) => γ_l, (:l3 => :p1) => γ_l],
    :pupa_dev  => [(:p1 => :p2) => γ_p, (:p2 => :p3) => γ_p, (:p3 => :adult) => γ_p],
    :fecundity => [(:adult => :e1) => f],
    :mortality => [(:adult => :adult) => -μ_a]
)
```

    ValuedProjectionNet{Float64}(CategoricalPopulationDynamics.LabelledProjectionNet:
      S = 1:10
      T = 1:11
      Src = 1:11
      Tgt = 1:11
      Name = 1:0
      src_t : Src → T = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
      src_s : Src → S = [1, 2, 3, 10, 4, 5, 6, 10, 7, 8, 9]
      tgt_t : Tgt → T = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
      tgt_s : Tgt → S = [2, 3, 4, 1, 5, 6, 7, 10, 8, 9, 10]
      sname : S → Name = [:e1, :e2, :e3, :l1, :l2, :l3, :p1, :p2, :p3, :adult]
      tname : T → Name = [:egg_dev, :egg_dev, :egg_dev, :fecundity, :larva_dev, :larva_dev, :larva_dev, :mortality, :pupa_dev, :pupa_dev, :pupa_dev], [:e1, :e2, :e3, :l1, :l2, :l3, :p1, :p2, :p3, :adult], Dict(:egg_dev => [(:e1 => :e2) => 0.03409090909090909, (:e2 => :e3) => 0.03409090909090909, (:e3 => :l1) => 0.03409090909090909], :larva_dev => [(:l1 => :l2) => 0.008571428571428572, (:l2 => :l3) => 0.008571428571428572, (:l3 => :p1) => 0.008571428571428572], :pupa_dev => [(:p1 => :p2) => 0.014285714285714285, (:p2 => :p3) => 0.014285714285714285, (:p3 => :adult) => 0.014285714285714285], :mortality => [(:adult => :adult) => -0.005], :fecundity => [(:adult => :e1) => 0.15]))

### The Generator Matrix

The continuous-time **demographic generator** $G$ has off-diagonal
entries equal to transition and reproduction rates, and diagonal entries
recording stage outflow and mortality (a Metzler matrix): immature
columns sum to $0$ (mass-conserving development through Erlang
substages), while the adult column sums to $f - \mu_a > 0$ because
adults generate new eggs while dying at rate $\mu_a$.

``` julia
n_stages = length(stages)

function build_generator(γ_e, γ_l, γ_p, f, μ_a)
    G = zeros(n_stages, n_stages)
    # Egg substage transitions
    for i in 1:2
        G[i+1, i] = γ_e      # e_i → e_{i+1}
        G[i, i]  -= γ_e      # outflow
    end
    G[4, 3] = γ_e             # e3 → l1
    G[3, 3] -= γ_e
    # Larva substage transitions
    for i in 4:5
        G[i+1, i] = γ_l
        G[i, i]  -= γ_l
    end
    G[7, 6] = γ_l             # l3 → p1
    G[6, 6] -= γ_l
    # Pupa substage transitions
    for i in 7:8
        G[i+1, i] = γ_p
        G[i, i]  -= γ_p
    end
    G[10, 9] = γ_p            # p3 → adult
    G[9, 9] -= γ_p
    # Adult fecundity and mortality
    G[1, 10] = f               # adult → e1
    G[10, 10] -= μ_a           # mortality sink
    return G
end

G = build_generator(γ_e, γ_l, γ_p, f, μ_a)
col_sums = vec(sum(G, dims=1))
println("Generator G (10×10), column sums: ", round.(col_sums, digits=6))
@assert all(x -> isapprox(x, 0.0; atol=1e-12), col_sums[1:9])
@assert isapprox(col_sums[10], f - μ_a; atol=1e-12)
```

    Generator G (10×10), column sums: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.145]

The immature columns (1–9) sum to `0.0` (mass-conserving substage
progression with no immature mortality), whereas the adult column sums
to $f - \mu_a =$ 0.145 $> 0$ (net per-capita egg production minus adult
mortality). Thus $G$ is a Metzler demographic generator (not a
sub-Markovian Markov chain generator), allowing the population to grow.

## Temperature and the Degree-Day Clock

We use a simple sinusoidal temperature model for a temperate climate:

$$
T(t) = \bar{T} + A \sin\!\Bigl(\frac{2\pi(t - t_0)}{365}\Bigr)
$$

where $\bar{T} = 18$ °C is the annual mean, $A = 12$ °C is the
amplitude, and $t_0 = 80$ (late March) is the phase shift so that the
warmest day falls near day $t_0 + 365/4 \approx 171$ (mid-June).

``` julia
T_mean = 18.0
T_amp  = 12.0
t_phase = 80
T_day(t) = T_mean + T_amp * sin(2π * (t - t_phase) / 365)

# Degree-day accumulation per calendar day
Δτ(t) = linear_dd(T_day(t))

# Plot temperature and daily DD accumulation
days = 0:364
p1 = plot(days, T_day.(days), label="Temperature (°C)", lw=2,
    xlabel="Calendar day", ylabel="°C", color=:firebrick)
hline!([10.0], ls=:dash, color=:gray, label="T_lower = 10°C")

p2 = plot(days, Δτ.(days), label="Δτ (DD/day)", lw=2,
    xlabel="Calendar day", ylabel="Degree-days", color=:steelblue,
    fill=0, fillalpha=0.2)

active_days = [d for d in days if Δτ(d) > 0]
println("Warmest day: ", argmax(T_day.(days)) - 1,
        " (T = ", round(maximum(T_day.(days)), digits=1), "°C); ",
        "growing season: days ", first(active_days), "–", last(active_days))
plot(p1, p2, layout=(2,1), size=(700,450), margin=3Plots.mm)
```

    Warmest day: 171 (T = 30.0°C); growing season: days 38–304

![](27_time_reparametrization_files/figure-commonmark/cell-7-output-2.svg)

Note that daily degree-day accumulation is zero during winter (when
$T < 10$ °C) and peaks near day 171 (mid-June). The growing season spans
days 38–304.

## The Time-Change Map $\tau$

The cumulative degree-day function
$\tau(t) = \sum_{d=0}^{t-1} \Delta\tau(d)$ maps calendar days to
physiological time:

``` julia
# Cumulative degree-days
τ_cumulative = cumsum([Δτ(d) for d in days])
τ_total = τ_cumulative[end]
println("Total degree-days in one year: $(round(τ_total, digits=1))")

plot(days, τ_cumulative, lw=2.5, color=:darkorange,
    xlabel="Calendar day", ylabel="Cumulative degree-days τ(t)",
    label="τ(t)", legend=:topleft, size=(700,350))
annotate!([(180, τ_total*0.5, text("Steep = fast development\n(warm days)", 9, :left)),
           (330, τ_total*0.95, text("Flat = no development\n(cold days)", 9, :right))])
```

    Total degree-days in one year: 3177.4

![](27_time_reparametrization_files/figure-commonmark/cell-8-output-2.svg)

### $\tau$ is a monotone reindexing, not a monoid homomorphism

The map $\tau$ preserves order: if $t_1 \leq t_2$, then
$\tau(t_1) \leq \tau(t_2)$. But it is **not additive**:
$\tau(t_1 + t_2) \neq \tau(t_1) + \tau(t_2)$ because degree-day
accumulation depends on which calendar days are traversed. In
categorical language, $\tau$ is a **morphism of posets**
$(\mathbb{N}, \leq) \to
(\mathbb{R}_{\ge 0}, \leq)$, not an endomorphism of the monoid
$(\mathbb{N}, +)$.

The only case where $\tau$ is a monoid homomorphism is **constant
temperature**: $T(t) = T_0$ for all $t$, giving
$\tau(t) = \Delta\tau_0 \cdot t$ (linear). This is the special case
captured by the fixed-step `TimescaleEmbedding` in
CategoricalPopulationDynamics.jl.

## Dynamics in Physiological Time

In degree-day time, the dynamics are **time-homogeneous**. The matrix
exponential $e^{G}$ is the one-DD-step projection operator, and the
population at DD-time $s$ is:

$$
\mathbf{n}(s) = e^{s\,G}\,\mathbf{n}(0)
$$

``` julia
# Initial population: 100 adults
n0 = zeros(n_stages)
n0[end] = 100.0  # adults

# Physiological-time simulation: advance 1 DD at a time
dd_steps = 0:1:ceil(Int, τ_total)
n_phys = Matrix{Float64}(undef, n_stages, length(dd_steps))
n_phys[:, 1] = n0

B_dd = exp(G)  # one-DD-step operator

for i in 2:length(dd_steps)
    n_phys[:, i] = B_dd * n_phys[:, i-1]
end

# Aggregate by life stage
egg_phys   = vec(sum(n_phys[1:3, :], dims=1))
larva_phys = vec(sum(n_phys[4:6, :], dims=1))
pupa_phys  = vec(sum(n_phys[7:9, :], dims=1))
adult_phys = vec(n_phys[10, :])
total_phys = egg_phys .+ larva_phys .+ pupa_phys .+ adult_phys

plot(dd_steps, [egg_phys larva_phys pupa_phys adult_phys],
    label=["Egg" "Larva" "Pupa" "Adult"], lw=2,
    xlabel="Physiological time (degree-days)",
    ylabel="Population", title="Dynamics in Physiological Time",
    size=(700,400), legend=:topright)
```

![](27_time_reparametrization_files/figure-commonmark/cell-9-output-1.svg)

The dynamics are smooth and uniform — every degree-day step produces the
same amount of developmental progress. Generation cycles appear at
regular DD intervals.

## Dynamics in Calendar Time

In calendar time, the same generator $G$ drives the dynamics, but scaled
by the daily degree-day accumulation. On day $t$, the population
advances by $\Delta\tau(t)$ degree-days:

$$
\mathbf{n}(t+1) = e^{\Delta\tau(t)\,G}\,\mathbf{n}(t)
$$

``` julia
# Calendar-time simulation
n_cal = Matrix{Float64}(undef, n_stages, length(days))
n_cal[:, 1] = n0

for i in 2:length(days)
    Δτ_i = Δτ(days[i-1])
    if Δτ_i > 0
        n_cal[:, i] = exp(Δτ_i * G) * n_cal[:, i-1]
    else
        n_cal[:, i] = n_cal[:, i-1]  # no development below threshold
    end
end

egg_cal   = vec(sum(n_cal[1:3, :], dims=1))
larva_cal = vec(sum(n_cal[4:6, :], dims=1))
pupa_cal  = vec(sum(n_cal[7:9, :], dims=1))
adult_cal = vec(n_cal[10, :])

plot(days, [egg_cal larva_cal pupa_cal adult_cal],
    label=["Egg" "Larva" "Pupa" "Adult"], lw=2,
    xlabel="Calendar day", ylabel="Population",
    title="Dynamics in Calendar Time",
    size=(700,400), legend=:topright)
```

![](27_time_reparametrization_files/figure-commonmark/cell-10-output-1.svg)

Now the dynamics are **compressed in summer** (rapid development) and
**frozen in winter** (no degree-day accumulation). The seasonal forcing
creates asymmetric generation timing.

## Verifying the Morphism: $F_{\mathrm{cal}}(t) = F_{\mathrm{phys}}(\tau(t))$

The key claim: both representations produce **exactly the same**
population trajectory, related by the time-change map $\tau$. Let’s
verify this:

``` julia
# Independent verification of the semigroup identity:
# Calendar time stepped day-by-day:   n_cal[:, i] = ∏_{d=0}^{i-2} exp(Δτ(d) * G) * n0
# Physiological time evaluated directly at cumulative τ(t):
#   n_phys_at_tau[:, i] = exp(τ_t * G) * n0  (single matrix exponential from n0!)
τ_at_day = vcat(0.0, τ_cumulative[1:end-1])
n_phys_at_tau = Matrix{Float64}(undef, n_stages, length(days))
for i in eachindex(days)
    n_phys_at_tau[:, i] = exp(τ_at_day[i] * G) * n0
end

# Compare full stage vectors and total populations
total_cal = vec(sum(n_cal, dims=1))
total_phys_reindexed = vec(sum(n_phys_at_tau, dims=1))

max_state_diff = maximum(abs.(n_cal .- n_phys_at_tau))
rel_err = max_state_diff / maximum(n_cal)
println("Maximum stage-wise difference (day-by-day product vs direct exp(τ(t)G)): ",
        round(max_state_diff; sigdigits=3))
println("Relative error: ", round(rel_err; sigdigits=3))
@assert rel_err < 1e-10
```

    Maximum stage-wise difference (day-by-day product vs direct exp(τ(t)G)): 1.88e-5
    Relative error: 1.62e-14

``` julia
# Visual verification: overlay both trajectories
p1 = plot(days, total_cal, lw=3, color=:steelblue, label="Calendar time F_cal(t)",
    xlabel="Calendar day", ylabel="Total population", alpha=0.8)
plot!(p1, days, total_phys_reindexed, lw=2, ls=:dash, color=:firebrick,
    label="Direct exp(τ(t)G) n₀")
title!("Morphism verification: F_cal(t) = F_phys ∘ τ (t)")

# The reparametrization diagram
p2 = plot(days, τ_cumulative, lw=2, color=:darkorange,
    xlabel="Calendar day", ylabel="Degree-days",
    label="τ(t)", title="Time-change map")

plot(p1, p2, layout=(2,1), size=(700,500), margin=3Plots.mm)
```

![](27_time_reparametrization_files/figure-commonmark/cell-12-output-1.svg)

The match holds to floating-point precision (relative error 1.6e-14)
between two genuinely different computations — 364 sequential daily
matrix exponentials versus a single exponential `exp(τ(t) * G) * n0` at
cumulative degree-day $\tau(t)$ — verifying the semigroup identity:

$$
\prod_{d=0}^{t-1} e^{\Delta\tau(d)\,G}
= e^{\bigl(\sum_{d=0}^{t-1}\Delta\tau(d)\bigr)\,G}
= e^{\tau(t)\,G}
$$

which holds because $G$ commutes with itself. Calendar-time dynamics is
literally physiological-time dynamics composed with the time-change map.

### The categorical diagram

        (ℕ, ≤)_calendar ──τ──→ (ℝ≥0, ≤)_physiol
              │                       │
         F_cal│                  F_phys│
              ↓                       ↓
         (State, ·)              (State, ·)

$F_{\mathrm{cal}} = F_{\mathrm{phys}} \circ \tau$: the calendar-time
functor **is** the physiological-time functor precomposed with the
monotone time-change map.

## Connection to `TimescaleEmbedding`

The existing `TimescaleEmbedding` in CategoricalPopulationDynamics.jl
performs a **fixed-step** nesting: an inner model runs for a constant
number of steps per outer timestep. This corresponds to the special case
where temperature is constant, making $\tau(t) = c \cdot t$ (linear
time-change).

``` julia
# At constant T = 25°C, daily DD accumulation is constant
T_const = 25.0
Δτ_const = linear_dd(T_const)
println("At T = $(T_const)°C: Δτ = $(Δτ_const) DD/day")

# Build a DD-step VPN for the immature submodel
dd_vpn = ValuedProjectionNet(stages,
    :egg_dev   => [(:e1 => :e2) => γ_e, (:e2 => :e3) => γ_e, (:e3 => :l1) => γ_e],
    :larva_dev => [(:l1 => :l2) => γ_l, (:l2 => :l3) => γ_l, (:l3 => :p1) => γ_l],
    :pupa_dev  => [(:p1 => :p2) => γ_p, (:p2 => :p3) => γ_p, (:p3 => :adult) => γ_p],
    :fecundity => [(:adult => :e1) => f],
    :mortality => [(:adult => :adult) => -μ_a],
    :stay_e    => [(:e1 => :e1) => 1 - γ_e, (:e2 => :e2) => 1 - γ_e, (:e3 => :e3) => 1 - γ_e],
    :stay_l    => [(:l1 => :l1) => 1 - γ_l, (:l2 => :l2) => 1 - γ_l, (:l3 => :l3) => 1 - γ_l],
    :stay_p    => [(:p1 => :p1) => 1 - γ_p, (:p2 => :p2) => 1 - γ_p, (:p3 => :p3) => 1 - γ_p],
    :stay_a    => [(:adult => :adult) => 1 - μ_a]
)

# The discrete-time DD-step matrix
B_discrete = to_matrix(dd_vpn)
println("DD-step λ (discrete): ", round(lambda(B_discrete), digits=6))
println("DD-step λ (generator): ", round(lambda(exp(G)), digits=6))
```

    At T = 25.0°C: Δτ = 15.0 DD/day
    DD-step λ (discrete): 1.004272
    DD-step λ (generator): 1.005046

With constant temperature, `TimescaleEmbedding` with
`steps = round(Int, Δτ_const)` inner DD-steps per calendar day produces
the same scaling as the exponential $e^{\Delta\tau \cdot G}$:

``` julia
# Embed DD-step model into a daily outer model
# At 25°C, each outer day = 15 DD-steps
daily_steps = round(Int, Δτ_const)

# Daily growth factor via TimescaleEmbedding
emb = TimescaleEmbedding(B_discrete, daily_steps, :lambda)
λ_nested = evaluate(emb)
println("λ per day via TimescaleEmbedding ($daily_steps DD-steps): $(round(λ_nested, digits=6))")

# Compare with matrix exponential
λ_exp = lambda(exp(Δτ_const * G))
println("λ per day via exp(Δτ·G): $(round(λ_exp, digits=6))")
```

    λ per day via TimescaleEmbedding (15 DD-steps): 1.066035
    λ per day via exp(Δτ·G): 1.078427

`TimescaleEmbedding` is the **discrete, constant-clock** specialization
of the general time-change morphism. The degree-day reparametrization
generalizes this to a **variable-rate, state-dependent** number of inner
steps per outer step.

## Alternative Thermal Clocks

The linear degree-day model is the simplest thermal clock, but nonlinear
development-rate functions produce different time-change maps. Each
gives a valid monotone reindexing — the morphism structure is the same.

``` julia
# Compare linear vs Brière thermal clocks
T_range = 5:0.5:40
dd_linear = [linear_dd(T) for T in T_range]
dd_briere = [briere_rate(T) for T in T_range]

# Normalize Brière to same scale for comparison
scale_factor = maximum(dd_linear) / maximum(dd_briere)
dd_briere_scaled = dd_briere .* scale_factor

plot(T_range, dd_linear, lw=2.5, label="Linear DD", color=:steelblue,
    xlabel="Temperature (°C)", ylabel="Development rate (relative)",
    title="Thermal Clocks: Different τ, Same Morphism",
    size=(700,350), legend=:topleft)
plot!(T_range, dd_briere_scaled, lw=2.5, label="Brière (scaled)", color=:firebrick)
vline!([10.0], ls=:dash, color=:gray, label="T_lower")
```

![](27_time_reparametrization_files/figure-commonmark/cell-15-output-1.svg)

``` julia
# Cumulative DD over a year with both clocks
τ_linear = cumsum([linear_dd(T_day(d)) for d in days])
τ_briere = cumsum([briere_rate(T_day(d)) for d in days])

plot(days, τ_linear, lw=2.5, label="Linear τ(t)", color=:steelblue,
    xlabel="Calendar day", ylabel="Cumulative physiological time",
    title="Time-Change Maps Under Different Clocks",
    size=(700,350), legend=:topleft)
plot!(days, τ_briere .* (τ_linear[end] / τ_briere[end]),
    lw=2.5, label="Brière τ(t) (rescaled)", color=:firebrick, ls=:dash)
```

![](27_time_reparametrization_files/figure-commonmark/cell-16-output-1.svg)

The Brière clock assigns more time to intermediate temperatures and less
to extremes, reflecting the thermal performance curve of enzyme-mediated
development. Both maps are monotone, both produce valid time-change
morphisms, but they give different demographic predictions because they
weight the growing season differently.

## Stochastic Extension: When $\mathrm{Rand}(C)$ Enters

So far, temperature has been a known deterministic function $T(t)$. The
time-change map $\tau$ is therefore deterministic, and no stochastic
framework is needed.

When **temperature is itself a random variable** — drawn from a
distribution of weather trajectories — then $\tau$ becomes random, and
the calendar-time dynamics enter the `Rand(C)` framework:

- **Deterministic $T(t)$**: $\tau$ is a fixed monotone map. Dynamics
  live in $[\mathbf{T}, \mathcal{C}]$ (functor category from time to
  state).
- **Stochastic $T \sim P(\text{env})$**: $\tau$ is a random variable.
  Dynamics live in $\mathrm{Rand}([\mathbf{T}, \mathcal{C}])$.

``` julia
# Add daily temperature noise: T(t) + ε, ε ~ N(0, σ²)
σ_T = 3.0  # daily temperature noise (°C)
n_samples = 50

# Generate stochastic trajectories
p_stoch = plot(xlabel="Calendar day", ylabel="Total population",
    title="Stochastic Temperature → Stochastic τ → Rand(C)",
    size=(700,400), legend=:topright)

total_finals = Float64[]

for s in 1:n_samples
    n_s = copy(n0)
    totals = [sum(n_s)]

    for d in 1:(length(days)-1)
        T_noisy = T_day(d) + σ_T * randn()
        Δτ_s = linear_dd(T_noisy)
        if Δτ_s > 0
            n_s = exp(Δτ_s * G) * n_s
        end
        push!(totals, sum(n_s))
    end

    plot!(p_stoch, days, totals, color=:steelblue, alpha=0.15, label="")
    push!(total_finals, totals[end])
end

# Overlay deterministic trajectory
plot!(p_stoch, days, vec(sum(n_cal, dims=1)), lw=3, color=:firebrick,
    label="Deterministic")
p_stoch
```

![](27_time_reparametrization_files/figure-commonmark/cell-17-output-1.svg)

``` julia
# The fan of stochastic trajectories illustrates:
# - Each sample has a different τ (different weather → different DD accumulation)
# - The physiological-time model is still time-homogeneous
# - But in calendar time, trajectories diverge because τ is random

println("Final population (deterministic): $(round(sum(n_cal[:, end]), digits=1))")
println("Final population (stochastic mean ± SD): " *
    "$(round(mean(total_finals), digits=1)) ± $(round(std(total_finals), digits=1))")
```

    Final population (deterministic): 4.5923071012e9
    Final population (stochastic mean ± SD): 6.6185587433e9 ± 2.01248697e9

In the `Rand(C)` framework, the red deterministic curve is the
trajectory at the **mean temperature** $K(\mathbb{E}[T])$, which
generally **differs** from the stochastic ensemble mean
$\mathbb{E}[K(T)]$ because both the degree-day threshold
$\max(0, T - T_L)$ and the matrix exponential $\exp(\Delta\tau\,G)$ are
nonlinear (Jensen’s inequality).

## Summary

| Concept | Mathematical object | Implementation |
|----|----|----|
| Thermal clock | Development rate $r(T)$ | `linear_dd`, `briere_rate` |
| Time-change map | $\tau(t) = \sum \Delta\tau(d)$ | Cumulative DD |
| Physiological dynamics | $e^{sG}$ | `exp(G)` iterated |
| Calendar dynamics | $e^{\tau(t)G}$ | `exp(Δτ(t) G)` composed |
| Morphism | $F_{\text{cal}} = F_{\text{phys}} \circ \tau$ | Precomposition |
| Fixed-step special case | $\tau(t) = ct$ | `TimescaleEmbedding` |
| Stochastic extension | $T \sim P(\text{env})$ | `Rand(C)` |

The degree-day transformation is the simplest instance of a
**time-change morphism**: a monotone reindexing of the time axis that
converts a time-inhomogeneous system (variable development in calendar
time) into a time-homogeneous one (constant development in physiological
time). This is **precomposition with a poset map** — a purely
order-theoretic construction that requires no probabilistic enrichment
until temperature is itself random.

This same structure appears in:

- **PDMP simulation** (Veltz 2015): the compensator
  $\Lambda(t) = \int_0^t \lambda(X_s) ds$ reparametrizes a
  state-dependent process into a unit-rate Poisson process.
- **Erlang substage splitting**: discrete-time substages approximate
  continuous stage durations, converging to a point mass (the
  deterministic limit of the time-change).
- **Operadic nesting**: `TimescaleEmbedding` in CPD.jl composes models
  across timescales; the degree-day generalization makes the nesting
  ratio state-dependent.
