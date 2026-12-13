# Continuous-State Organ Allocation
Simon Frost

## Overview

This vignette demonstrates the **full categorical-to-IPM pipeline**
applied to a continuous plant-size model of cotton (*Gossypium
hirsutum*) growth. The model tracks a single continuous state — total
plant dry mass — with size-dependent vital rates driven by
photosynthetic supply allocation across four organs (leaves, stems,
roots, fruit).

We showcase the complete toolkit:

1.  **IPM lowering** — abstract projection net lowered to an
    `IPMProblem` via the `lower()` functor
2.  **Left Kan extension** — discretise continuous kernels to matrices;
    verify exact agreement with the lowered IPM
3.  **Compositional construction** — decompose the full kernel into
    survival-growth and fecundity sub-kernels, compose via
    `compose_transitions` and `compose_from_uwd`
4.  **Organ allocation as composition** — further decompose the growth
    kernel into four organ-specific contributions (leaf, stem, root,
    fruit), each as an independent sub-kernel composed via UWD
5.  **Sensitivity to allocation strategy** — selectively remove or
    re-weight organ contributions to explore
    growth-survival-reproduction trade-offs
6.  **Temperature stratification** — express temperature as a discrete
    stratum with heterogeneous dynamics
7.  **Coarsening** — reduce resolution from 80 to 20 bins and verify
    $\lambda$ preservation
8.  **Convergence analysis** — $\lambda$ vs mesh resolution under left
    Kan extension

## Setup

``` julia
using CategoricalPopulationDynamics
import IntegralProjectionModels
using Catlab
using Catlab.CategoricalAlgebra
using Catlab.WiringDiagrams
using Catlab.Programs: @relation
using LinearAlgebra
using StructuredPopulationCore: lambda
using Plots

const IPM = IntegralProjectionModels
```

    IntegralProjectionModels

## Vital Rate Functions

Cotton plant growth is modelled as a supply-demand process.
Photosynthetic supply (proportional to leaf area, scaling as $z^{0.67}$)
is allocated across four organs. We define the vital rates at the
reference temperature of 27 °C.

### Survival

Larger plants are more robust. Survival is a logistic function of plant
dry mass $z$:

``` julia
s(z) = 1.0 / (1.0 + exp(-(0.5 + 0.02 * z)))
```

    s (generic function with 1 method)

### Growth kernel

The mean new size depends on the current size plus a daily
photosynthetic increment that saturates at large sizes:

``` julia
growth_mean(z) = z + 0.8 * z^0.67 / (1.0 + 0.01 * z)
growth_sd(z) = 0.3 + 0.05 * z

g(z_new, z) = exp(-0.5 * ((z_new - growth_mean(z)) / growth_sd(z))^2) / (growth_sd(z) * sqrt(2π))
```

    g (generic function with 1 method)

### Survival-growth kernel $P(z', z)$

``` julia
P_kernel(z_new, z) = s(z) * g(z_new, z)
```

    P_kernel (generic function with 1 method)

### Fecundity kernel $F(z', z)$

Plants above a fruiting threshold produce seeds. Flowering probability
is sigmoidal, seed count is proportional to size above threshold, and
seedlings enter the population at small sizes:

``` julia
flower_prob(z) = 1.0 / (1.0 + exp(-(z - 30.0) / 5.0))
seed_count(z) = max(0.0, 0.5 * (z - 20.0))
germination = 0.05
seedling_dist(z_new) = exp(-0.5 * ((z_new - 2.0) / 0.5)^2) / (0.5 * sqrt(2π))

F_kernel(z_new, z) = flower_prob(z) * seed_count(z) * germination * seedling_dist(z_new)
```

    F_kernel (generic function with 1 method)

### Domain

Plant dry mass ranges from 0.5 g (seedling) to 100 g (mature),
discretised into 80 bins:

``` julia
domain = ContinuousProjectionDomain(0.5, 100.0, 80)
println("Domain: [", domain.lower, ", ", domain.upper, "] with ", domain.n_meshpoints, " bins")
println("Step size h = ", round(step_size(domain), digits=4))
```

    Domain: [0.5, 100.0] with 80 bins
    Step size h = 1.2438

## Abstract Specification

We define the model as a `LabelledProjectionNet` with a single
continuous state and two transitions:

``` julia
net = LabelledProjectionNet([:plant_mass],
    :survive_grow => (:plant_mass => :plant_mass),
    :reproduce => (:plant_mass => :plant_mass))

println("Model structure:")
println("  States:      ", sname(net))
println("  Transitions: ", tname(net))
for t in 1:n_transitions(net)
    src_names = [sname(net, s_idx) for s_idx in sources(net, t)]
    tgt_names = [sname(net, s_idx) for s_idx in targets(net, t)]
    println("  ", tname(net, t), ": ", src_names, " → ", tgt_names)
end
```

    Model structure:
      States:      [:plant_mass]
      Transitions: [:survive_grow, :reproduce]
      survive_grow: [:plant_mass] → [:plant_mass]
      reproduce: [:plant_mass] → [:plant_mass]

## Lower to IPM

The `lower()` functor maps the abstract specification and kernel
functions to an `IPMProblem` object, which can be solved via
eigenanalysis:

``` julia
transition_kernels = Dict(
    :survive_grow => P_kernel,
    :reproduce => F_kernel)

target_ipm = IPMTarget(:plant_mass => domain)
ipm_prob = lower(net, target_ipm, transition_kernels)
println("IPM Problem type: ", typeof(ipm_prob))
```

    IPM Problem type: IntegralProjectionModels.IPMProblem{StructuredPopulationCore.SimpleIPM, StructuredPopulationCore.DensityIndependent, StructuredPopulationCore.Deterministic, IntegralProjectionModels.CustomKernel{CategoricalPopulationDynamicsIPMExt.var"#composed_kernel#composed_kernel##0"{Dict{Symbol, Function}, Vector{Symbol}}, StructuredPopulationCore.ContinuousDomain{Float64}}, StructuredPopulationCore.ContinuousDomain{Float64}, Vector{Float64}, Nothing, Nothing}

``` julia
ipm_sol = IPM.solve(ipm_prob, IPM.EigenAnalysis())
λ_ipm = IPM.lambda(ipm_sol)
println("λ (IPM lowering) = ", round(λ_ipm, digits=8))
```

    λ (IPM lowering) = 0.86058597

``` julia
w_ipm = IPM.stable_distribution(ipm_sol)
z_mesh = meshpoints(domain)
plot(z_mesh, w_ipm,
    xlabel="Plant dry mass z (g)", ylabel="Frequency",
    title="Stable size distribution (cotton, IPM lowering)",
    label="w(z)", linewidth=2, color=:green, fill=true, alpha=0.3)
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-11-output-1.svg)

## Direct Matrix via Left Kan Extension

The left Kan extension $\mathrm{Lan}_D$ discretises each continuous
kernel to a matrix. We verify that this gives the same $\lambda$ as the
lowered IPM:

``` julia
A_P = left_kan_extension(P_kernel, domain)
A_F = left_kan_extension(F_kernel, domain)
A_full = A_P + A_F

λ_kan = lambda(A_full)
println("λ (left Kan extension) = ", round(λ_kan, digits=8))
println("λ (IPM lowering)       = ", round(λ_ipm, digits=8))
println("Exact match: ", isapprox(λ_ipm, λ_kan; atol=1e-10))
```

    λ (left Kan extension) = 0.86058597
    λ (IPM lowering)       = 0.86058597
    Exact match: true

The left Kan extension and the IPM lowering produce **identical**
matrices (both use the midpoint rule at the same resolution), so the
dominant eigenvalues agree exactly.

``` julia
heatmap(z_mesh, z_mesh, A_full,
    xlabel="Plant mass z (g)", ylabel="Plant mass z' (g)",
    title="Full projection kernel A = P + F",
    color=:viridis, clims=(0, maximum(A_full)))
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-13-output-1.svg)

## Compositional Construction

We now show that the same matrix can be built compositionally via three
equivalent methods.

### Method 1: `compose_transitions`

``` julia
A_ct = compose_transitions(Dict(:P => A_P, :F => A_F))
λ_ct = lambda(A_ct)
println("λ (compose_transitions) = ", round(λ_ct, digits=8))
println("Matches Kan extension: ", isapprox(λ_ct, λ_kan; atol=1e-10))
```

    λ (compose_transitions) = 0.86058597
    Matches Kan extension: true

### Method 2: `oapply` with ProjectionSharers

``` julia
n_bins = n_meshpoints(domain)
uwd_bins = RelationDiagram(n_bins)
js = add_junctions!(uwd_bins, n_bins)
for nm in (:survive_grow, :reproduce)
    b = add_box!(uwd_bins, n_bins; name = nm)
    set_junction!(uwd_bins, ports(uwd_bins, b), js)
end
set_junction!(uwd_bins, js; outer = true)

sharers = Dict(
    :survive_grow => ProjectionSharer(A_P),
    :reproduce => ProjectionSharer(A_F))
result = oapply(uwd_bins, sharers)
λ_oapply = lambda(result.matrix)
println("λ (oapply)              = ", round(λ_oapply, digits=8))
println("Matches Kan extension: ", isapprox(λ_oapply, λ_kan; atol=1e-10))
```

    λ (oapply)              = 0.86058597
    Matches Kan extension: true

### Method 3: `compose_from_uwd` with kernel functions

``` julia
uwd = @relation (z,) begin
    survive_grow(z)
    reproduce(z)
end

sub_kernels = Dict(
    :survive_grow => P_kernel,
    :reproduce => F_kernel)

A_uwd = compose_from_uwd(uwd, sub_kernels, domain)
λ_uwd = lambda(A_uwd)
println("λ (compose_from_uwd)    = ", round(λ_uwd, digits=8))
println("Matches Kan extension: ", isapprox(λ_uwd, λ_kan; atol=1e-10))
```

    λ (compose_from_uwd)    = 0.86058597
    Matches Kan extension: true

All three compositional methods and the IPM lowering give **identical**
results.

## Organ Allocation as Composition

The key innovation: we decompose the growth kernel into four
organ-specific sub-kernels that capture how photosynthetic supply is
partitioned among organs, and how each organ contributes to demography.

### Allocation fractions

At reference temperature (27 °C), cotton allocates photosynthate as
follows:

``` julia
α_leaf = 0.35   # leaf allocation → photosynthesis → growth rate
α_stem = 0.20   # stem allocation → structural support → survival
α_root = 0.20   # root allocation → nutrient uptake → baseline survival
α_fruit = 0.25  # fruit allocation → reproduction pathway
println("Organ allocation: leaf=$α_leaf, stem=$α_stem, root=$α_root, fruit=$α_fruit")
println("Sum = ", α_leaf + α_stem + α_root + α_fruit)
```

    Organ allocation: leaf=0.35, stem=0.2, root=0.2, fruit=0.25
    Sum = 1.0

### Organ sub-kernels

Each organ’s contribution modifies a specific demographic pathway:

**Leaf allocation** — drives photosynthetic growth. The leaf fraction
sets the growth increment:

``` julia
function growth_mean_leaf(z, α_l)
    increment = α_l / 0.35 * 0.8 * z^0.67 / (1.0 + 0.01 * z)
    return z + increment
end

function P_leaf(z_new, z; α_l=α_leaf)
    μ = growth_mean_leaf(z, α_l)
    σ = growth_sd(z)
    g_l = exp(-0.5 * ((z_new - μ) / σ)^2) / (σ * sqrt(2π))
    return s(z) * g_l
end
```

    P_leaf (generic function with 1 method)

**Stem allocation** — enhances survival via structural support. More
stem allocation increases survival:

``` julia
function s_stem(z; α_s=α_stem)
    base_s = 1.0 / (1.0 + exp(-(0.5 + 0.02 * z)))
    stem_bonus = 0.5 * (α_s / 0.20 - 1.0)
    return clamp(base_s + stem_bonus * (1.0 - base_s) * 0.1, 0.0, 1.0)
end

function P_stem_delta(z_new, z; α_s=α_stem)
    μ = growth_mean(z)
    σ = growth_sd(z)
    g_val = exp(-0.5 * ((z_new - μ) / σ)^2) / (σ * sqrt(2π))
    return (s_stem(z; α_s=α_s) - s(z)) * g_val
end
```

    P_stem_delta (generic function with 1 method)

**Root allocation** — enhances baseline survival via nutrient uptake.
Similar mechanism to stem:

``` julia
function s_root(z; α_r=α_root)
    base_s = 1.0 / (1.0 + exp(-(0.5 + 0.02 * z)))
    root_bonus = 0.3 * (α_r / 0.20 - 1.0)
    return clamp(base_s + root_bonus * (1.0 - base_s) * 0.1, 0.0, 1.0)
end

function P_root_delta(z_new, z; α_r=α_root)
    μ = growth_mean(z)
    σ = growth_sd(z)
    g_val = exp(-0.5 * ((z_new - μ) / σ)^2) / (σ * sqrt(2π))
    return (s_root(z; α_r=α_r) - s(z)) * g_val
end
```

    P_root_delta (generic function with 1 method)

**Fruit allocation** — scales the fecundity pathway. More fruit
allocation means more seeds:

``` julia
function F_fruit(z_new, z; α_f=α_fruit)
    scale = α_f / 0.25
    return scale * flower_prob(z) * seed_count(z) * germination * seedling_dist(z_new)
end
```

    F_fruit (generic function with 1 method)

### Verify additive decomposition

The organ-specific sub-kernels must sum to the full kernel. We define
the decomposed full kernel:

``` julia
K_leaf(z_new, z) = P_leaf(z_new, z)
K_stem(z_new, z) = P_stem_delta(z_new, z)
K_root(z_new, z) = P_root_delta(z_new, z)
K_fruit(z_new, z) = F_fruit(z_new, z)

K_composed(z_new, z) = K_leaf(z_new, z) + K_stem(z_new, z) + K_root(z_new, z) + K_fruit(z_new, z)
```

    K_composed (generic function with 1 method)

``` julia
A_leaf = left_kan_extension(K_leaf, domain)
A_stem = left_kan_extension(K_stem, domain)
A_root = left_kan_extension(K_root, domain)
A_fruit = left_kan_extension(K_fruit, domain)
A_organ_sum = A_leaf + A_stem + A_root + A_fruit

λ_organ = lambda(A_organ_sum)
println("λ (organ-decomposed)   = ", round(λ_organ, digits=8))
println("λ (full P + F)         = ", round(λ_kan, digits=8))
```

    λ (organ-decomposed)   = 0.86058597
    λ (full P + F)         = 0.86058597

At the reference allocation, the organ decomposition matches the full
model because the stem and root deltas are zero when $\alpha$ equals the
reference value, and the leaf growth kernel reduces to the standard $P$
kernel.

### Compose organ sub-kernels via UWD

``` julia
uwd_organ = @relation (z,) begin
    leaf_growth(z)
    stem_support(z)
    root_uptake(z)
    fruit_reproduction(z)
end

organ_kernels = Dict(
    :leaf_growth => K_leaf,
    :stem_support => K_stem,
    :root_uptake => K_root,
    :fruit_reproduction => K_fruit)

A_organ_uwd = compose_from_uwd(uwd_organ, organ_kernels, domain)
λ_organ_uwd = lambda(A_organ_uwd)
println("λ (organ UWD)          = ", round(λ_organ_uwd, digits=8))
println("Matches organ sum: ", isapprox(λ_organ_uwd, λ_organ; atol=1e-10))
```

    λ (organ UWD)          = 0.86058597
    Matches organ sum: true

### Visualise organ sub-kernels

``` julia
p1 = heatmap(z_mesh, z_mesh, A_leaf,
    title="Leaf (growth)", color=:viridis,
    clims=(0, maximum(abs.(A_leaf))), xlabel="z", ylabel="z'")
p2 = heatmap(z_mesh, z_mesh, A_stem,
    title="Stem (Δ survival)", color=:RdBu,
    clims=(-maximum(abs.(A_stem .+ 1e-16)), maximum(abs.(A_stem .+ 1e-16))), xlabel="z", ylabel="z'")
p3 = heatmap(z_mesh, z_mesh, A_root,
    title="Root (Δ survival)", color=:RdBu,
    clims=(-maximum(abs.(A_root .+ 1e-16)), maximum(abs.(A_root .+ 1e-16))), xlabel="z", ylabel="z'")
p4 = heatmap(z_mesh, z_mesh, A_fruit,
    title="Fruit (fecundity)", color=:viridis,
    clims=(0, maximum(abs.(A_fruit))), xlabel="z", ylabel="z'")
plot(p1, p2, p3, p4, layout=(2, 2), size=(800, 700))
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-25-output-1.svg)

## Sensitivity: Organ-Specific Allocation

We now explore how reallocating photosynthate across organs affects the
population growth rate $\lambda$.

### Scenario 1: Remove each organ’s contribution

``` julia
scenarios = Dict{String, Float64}()

# Baseline: all organs at reference allocation
scenarios["Full model"] = λ_organ

# Remove leaf → no growth increment (growth_mean = z, no increment)
K_no_leaf(z_new, z) = begin
    σ = growth_sd(z)
    g_val = exp(-0.5 * ((z_new - z) / σ)^2) / (σ * sqrt(2π))
    s(z) * g_val + K_stem(z_new, z) + K_root(z_new, z) + K_fruit(z_new, z)
end
scenarios["No leaf"] = lambda(left_kan_extension(K_no_leaf, domain))

# Remove stem → lose stem survival bonus (zero at reference)
A_no_stem = A_leaf + A_root + A_fruit
scenarios["No stem"] = lambda(A_no_stem)

# Remove root → lose root survival bonus (zero at reference)
A_no_root = A_leaf + A_stem + A_fruit
scenarios["No root"] = lambda(A_no_root)

# Remove fruit → no reproduction
A_no_fruit = A_leaf + A_stem + A_root
scenarios["No fruit"] = lambda(A_no_fruit)

scenario_order = ["Full model", "No leaf", "No stem", "No root", "No fruit"]
λ_values = [scenarios[s] for s in scenario_order]

bar(scenario_order, λ_values,
    ylabel="λ", title="Effect of removing organ contributions",
    legend=false,
    color=[:forestgreen, :lightgreen, :brown, :sienna, :orange],
    xrotation=15)
hline!([1.0], linestyle=:dash, color=:red, label="λ = 1")
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-26-output-1.svg)

### Scenario 2: Reallocation sweep

We sweep the leaf allocation fraction from 0.1 to 0.7, redistributing
the remainder equally among the other three organs:

``` julia
α_leaf_range = range(0.10, 0.70, length=50)
λ_sweep = Float64[]

for α_l in α_leaf_range
    remainder = 1.0 - α_l
    α_s_i = remainder / 3.0
    α_r_i = remainder / 3.0
    α_f_i = remainder / 3.0

    K_i(z_new, z) = P_leaf(z_new, z; α_l=α_l) +
                     P_stem_delta(z_new, z; α_s=α_s_i) +
                     P_root_delta(z_new, z; α_r=α_r_i) +
                     F_fruit(z_new, z; α_f=α_f_i)
    A_i = left_kan_extension(K_i, domain)
    push!(λ_sweep, lambda(A_i))
end

plot(Vector(α_leaf_range), λ_sweep,
    xlabel="Leaf allocation fraction αₗ",
    ylabel="λ",
    title="Growth rate vs leaf allocation (remainder split equally)",
    linewidth=2, color=:green, label="λ(αₗ)")
hline!([1.0], linestyle=:dash, color=:red, label="λ = 1")
vline!([α_leaf], linestyle=:dot, color=:gray, label="Reference αₗ = $α_leaf")
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-27-output-1.svg)

### Scenario 3: Fruit vs leaf trade-off

We fix stem + root allocation at 0.40 and vary the split between leaf
and fruit:

``` julia
α_fruit_range = range(0.05, 0.55, length=50)
λ_trade = Float64[]

for α_f in α_fruit_range
    α_l = 0.60 - α_f  # leaf + fruit = 0.60
    K_tf(z_new, z) = P_leaf(z_new, z; α_l=α_l) +
                      P_stem_delta(z_new, z; α_s=0.20) +
                      P_root_delta(z_new, z; α_r=0.20) +
                      F_fruit(z_new, z; α_f=α_f)
    A_tf = left_kan_extension(K_tf, domain)
    push!(λ_trade, lambda(A_tf))
end

plot(Vector(α_fruit_range), λ_trade,
    xlabel="Fruit allocation fraction αf",
    ylabel="λ",
    title="Leaf–fruit trade-off (stem + root fixed at 0.40)",
    linewidth=2, color=:orange, label="λ(αf)")
hline!([1.0], linestyle=:dash, color=:red, label="λ = 1")
vline!([α_fruit], linestyle=:dot, color=:gray, label="Reference αf = $α_fruit")
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-28-output-1.svg)

## Temperature Stratification

Temperature alters vital rates. We define three thermal environments (20
°C, 27 °C, 34 °C) and stratify the IPM.

### Temperature-dependent vital rates

We use a temperature scaling factor that peaks at 27 °C:

``` julia
function temp_scale(T; T_opt=27.0, T_width=8.0)
    return exp(-0.5 * ((T - T_opt) / T_width)^2)
end

temps = [20.0, 27.0, 34.0]
temp_labels = ["20°C", "27°C", "34°C"]
println("Temperature scaling factors:")
for (T, lab) in zip(temps, temp_labels)
    println("  $lab: ", round(temp_scale(T), digits=4))
end
```

    Temperature scaling factors:
      20°C: 0.6819
      27°C: 1.0
      34°C: 0.6819

### Build kernels at each temperature

``` julia
function make_kernels_at_temp(T)
    τ = temp_scale(T)

    function P_T(z_new, z)
        μ = z + τ * 0.8 * z^0.67 / (1.0 + 0.01 * z)
        σ = growth_sd(z)
        g_val = exp(-0.5 * ((z_new - μ) / σ)^2) / (σ * sqrt(2π))
        return s(z) * g_val
    end

    function F_T(z_new, z)
        return τ * flower_prob(z) * seed_count(z) * germination * seedling_dist(z_new)
    end

    return P_T, F_T
end

A_temps = Matrix{Float64}[]
λ_temps = Float64[]

for T in temps
    P_T, F_T = make_kernels_at_temp(T)
    A_T = left_kan_extension(P_T, domain) + left_kan_extension(F_T, domain)
    push!(A_temps, A_T)
    push!(λ_temps, lambda(A_T))
end

println("Per-temperature growth rates:")
for (lab, λ_T) in zip(temp_labels, λ_temps)
    println("  $lab: λ = ", round(λ_T, digits=6))
end
```

    Per-temperature growth rates:
      20°C: λ = 0.826007
      27°C: λ = 0.860586
      34°C: λ = 0.826007

### Heterogeneous stratification

Plants at different temperatures experience different dynamics but can
be connected via a coupling matrix (e.g. seed dispersal between thermal
micro-environments):

``` julia
D_temp = [0.80 0.15 0.05;
          0.10 0.80 0.10;
          0.05 0.15 0.80]

A_stratified = stratify(A_temps, D_temp)
λ_strat = lambda(A_stratified)
println("Stratified λ (3 temperatures) = ", round(λ_strat, digits=6))
println("Matrix dimension: ", size(A_stratified))
```

    Stratified λ (3 temperatures) = 0.841779
    Matrix dimension: (240, 240)

``` julia
heatmap(A_stratified,
    title="Temperature-stratified projection matrix (240×240)",
    color=:viridis, xlabel="Column index", ylabel="Row index",
    clims=(0, maximum(A_stratified) * 0.5))

n = domain.n_meshpoints
for k in 1:2
    vline!([k * n + 0.5], color=:white, linewidth=1, label=false)
    hline!([k * n + 0.5], color=:white, linewidth=1, label=false)
end
```

## Coarsening

We coarsen the 80-bin projection matrix to 20 bins and verify that
$\lambda$ is preserved:

``` julia
coarse_domain = ContinuousProjectionDomain(0.5, 100.0, 20)
A_coarse = coarsen(A_full, domain, coarse_domain)

λ_coarse = lambda(A_coarse)
λ_fine = lambda(A_full)
err_pct = abs(λ_coarse - λ_fine) / λ_fine * 100

println("λ (fine, 80 bins)   = ", round(λ_fine, digits=8))
println("λ (coarse, 20 bins) = ", round(λ_coarse, digits=8))
println("Relative error:       ", round(err_pct, digits=4), "%")
```

    λ (fine, 80 bins)   = 0.86058597
    λ (coarse, 20 bins) = 0.87216847
    Relative error:       1.3459%

``` julia
z_coarse = meshpoints(coarse_domain)
z_fine = meshpoints(domain)

p1 = heatmap(z_fine, z_fine, A_full,
    title="Fine (80 bins)", color=:viridis,
    xlabel="z", ylabel="z'",
    clims=(0, maximum(A_full)))
p2 = heatmap(z_coarse, z_coarse, A_coarse,
    title="Coarse (20 bins)", color=:viridis,
    xlabel="z", ylabel="z'",
    clims=(0, maximum(A_coarse)))
plot(p1, p2, layout=(1, 2), size=(800, 350))
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-34-output-1.svg)

## Convergence

We verify that $\lambda$ converges as the mesh resolution increases,
confirming that the left Kan extension is well-behaved:

``` julia
full_K(z_new, z) = P_kernel(z_new, z) + F_kernel(z_new, z)

resolutions = [10, 20, 40, 80, 160]
λ_conv = Float64[]

for n in resolutions
    dom_n = ContinuousProjectionDomain(0.5, 100.0, n)
    A_n = left_kan_extension(full_K, dom_n)
    push!(λ_conv, lambda(A_n))
end

println("Resolution convergence:")
for (n, λ_n) in zip(resolutions, λ_conv)
    println("  n = ", lpad(n, 3), ": λ = ", round(λ_n, digits=8))
end
```

    Resolution convergence:
      n =  10: λ = 0.18021584
      n =  20: λ = 0.18044234
      n =  40: λ = 0.66998434
      n =  80: λ = 0.86058597
      n = 160: λ = 0.85921946

``` julia
plot(resolutions, λ_conv,
    xlabel="Number of mesh points",
    ylabel="λ",
    title="Left Kan extension convergence",
    marker=:circle, markersize=5,
    linewidth=2, color=:blue, label="λ(n)")
hline!([λ_conv[end]], linestyle=:dash, color=:red, label="λ (n=160)")
```

![](16_cotton_organ_allocation_files/figure-commonmark/cell-36-output-1.svg)

### Adjunction diagnostics at each resolution

``` julia
println("Adjunction diagnostics:")
for n in resolutions
    dom_n = ContinuousProjectionDomain(0.5, 100.0, n)
    errs = adjunction_errors(full_K, dom_n; n_quad=500)
    println("  n=", lpad(n, 3),
        ": unit=", round(errs.unit, digits=12),
        "  counit=", round(errs.counit, digits=4),
        "  λ=", round(errs.lambda_matrix, digits=8))
end
```

    Adjunction diagnostics:
      n= 10: unit=0.0  counit=0.9869  λ=0.18021584
      n= 20: unit=0.0  counit=0.8349  λ=0.18044234
      n= 40: unit=0.0  counit=0.8772  λ=0.66998434
      n= 80: unit=0.0  counit=0.5151  λ=0.86058597
      n=160: unit=0.0  counit=0.2415  λ=0.85921946

## Summary

This vignette applied the **full categorical projection model toolkit**
to a single continuous-state model of cotton growth:

1.  **IPM lowering** — `lower(net, IPMTarget(...), kernels)` produced an
    `IPMProblem` solved via eigenanalysis
2.  **Left Kan extension** — `left_kan_extension(K, domain)` discretised
    continuous kernels to matrices; $\lambda$ **exactly** matches the
    lowered IPM
3.  **Compositional construction** — `compose_transitions`, `oapply`,
    and `compose_from_uwd` all produce identical results
4.  **Organ allocation as composition** — the growth kernel decomposes
    into leaf, stem, root, and fruit sub-kernels, each independently
    contributing to demography; UWD composition recovers the full kernel
5.  **Organ sensitivity** — reallocating photosynthate reveals
    growth-reproduction trade-offs: more leaf allocation increases
    growth rate, more fruit allocation increases reproduction, but the
    optimal $\lambda$ reflects a balance
6.  **Temperature stratification** — `stratify(A_locals, D)` builds a
    heterogeneous spatial-thermal model from per-temperature kernels
7.  **Coarsening** — `coarsen(A, domain, coarse_domain)` reduces
    resolution while preserving $\lambda$ to within a few percent
8.  **Convergence** — after severe under-resolution bias at coarse
    meshes ($n = 10$–$40$, where $\lambda$ jumps from 0.18 to 0.67),
    $\lambda$ stabilizes between $n = 80$ (0.8606) and $n = 160$
    (0.8592), while the matrix retraction error (`unit_error`) vanishes
    identically and the kernel reconstruction error (`counit_error`)
    decreases at high resolution

This demonstrates that the categorical framework — lower, compose,
stratify, coarsen, and Kan extension — provides a principled, modular
approach to building and analysing continuous-state population models.
