# PBDM Supply–Demand via Timescale Nesting
Simon Frost

## Overview

**Physiologically based demographic models** (PBDMs) couple an
organism’s resource acquisition (supply) to its vital rates (demand).
The PBDM paradigm introduced by Gutierrez and collaborators (Gutierrez
et al., 1975; Gutierrez & Baumgärtner, 1984) formalises this as a
hierarchy of timescales:

1.  **Resource dynamics** (fast) — photosynthesis, foraging, carbon
    fixation
2.  **Organism demography** (medium) — survival, development,
    reproduction
3.  **Community interactions** (slow) — herbivory, parasitism, crop
    yield

This vignette demonstrates how **timescale nesting** with `⋉` maps
directly onto the PBDM supply–demand framework. We build a simplified
cotton–bollworm system where:

| Level | Process | Timescale | States |
|----|----|----|----|
| 1 | Photosynthetic carbon supply | Hourly (12 h/day) | Light-limited, saturated |
| 2 | Cotton plant growth | Daily (120 d/season) | Vegetative, fruiting, mature |
| 3 | Bollworm pest pressure | Seasonal | Clean, infested |

Changes in radiation or temperature at Level 1 cascade through carbon
supply → plant growth → pest carrying capacity, providing an integrated
physiologically grounded demographic projection.

## Setup

``` julia
using CategoricalPopulationDynamics
using CategoricalPopulationDynamics: ⊕, ⊘, ⋉
using LinearAlgebra
using StructuredPopulationCore: lambda
using Plots
```

## Biological Background

**Cotton** (*Gossypium hirsutum*) is a perennial grown as an annual
crop. Carbon fixed through photosynthesis is allocated to vegetative
organs (leaves, stems, roots) and reproductive organs (squares, bolls).
The allocation fraction shifts seasonally: early-season growth is
predominantly vegetative, mid-season plants flower and set fruit, and
late-season mature bolls accumulate lint (Gutierrez et al., 1975).

**Bollworm** (*Helicoverpa* spp.) larvae feed on cotton squares and
bolls. Their population growth depends on the availability of fruiting
structures — a direct link between plant supply and pest demand.

In the PBDM framework, the plant’s daily carbon budget determines how
fast it transitions through developmental stages, and the abundance of
fruiting stages determines the bollworm’s effective reproduction rate.

## Level 1: Photosynthetic Carbon Supply

We model the plant’s instantaneous photosynthetic state as a two-state
Markov chain operating on an **hourly** timescale. Leaves are either
**light-limited** (below saturating irradiance) or **saturated** (at
maximum photosynthetic rate). Temperature and cloudiness affect the
transition rates.

``` julia
"""
    photosynthesis_rate(T; T_opt=27.0, T_width=8.0)

Gaussian temperature response for net photosynthesis.
Peaks at `T_opt` °C with half-maximum width `T_width` °C.
Based on cotton photosynthetic response curves (Reddy et al., 1991).
"""
function photosynthesis_rate(T; T_opt=27.0, T_width=8.0)
    return exp(-0.5 * ((T - T_opt) / T_width)^2)
end

function make_carbon_vpn(T; cloud_factor=1.0)
    photo = photosynthesis_rate(T)
    # Light capture rate: fraction of hours achieving saturating irradiance
    light_capture = 0.35 * photo * cloud_factor
    # Light loss: saturated → limited (cloud passage, leaf angle change)
    light_loss = 0.12
    # Persistence
    limited_stay   = 0.60
    saturated_stay = 0.92

    limited  = ValuedProjectionNet([:light_limited, :saturated],
        :light_capture => [(:light_limited => :saturated) => light_capture])
    loss     = ValuedProjectionNet([:light_limited, :saturated],
        :light_loss    => [(:saturated => :light_limited) => light_loss])
    persist  = ValuedProjectionNet([:light_limited, :saturated],
        :persistence   => [(:light_limited => :light_limited) => limited_stay,
                           (:saturated => :saturated)         => saturated_stay])
    return limited ⊕ loss ⊕ persist
end
```

    make_carbon_vpn (generic function with 1 method)

At optimal temperature (27 °C), the carbon supply model yields:

``` julia
carbon_27 = make_carbon_vpn(27.0)
A_carbon = to_matrix(carbon_27)
λ_c = lambda(A_carbon)

println("Carbon supply matrix (27°C):")
display(round.(A_carbon, digits=4))
println("\nλ_carbon = ", round(λ_c, digits=4))
println("Daily supply index (λ^12) = ", round(λ_c^12, digits=4))
```

    Carbon supply matrix (27°C):

    λ_carbon = 1.02
    Daily supply index (λ^12) = 1.2682

    2×2 Matrix{Float64}:
     0.6   0.12
     0.35  0.92

``` julia
T_range = 5:1:45
supply_index = [lambda(to_matrix(make_carbon_vpn(T)))^12 for T in T_range]

plot(T_range, supply_index,
    xlabel="Temperature (°C)", ylabel="Daily carbon supply (λ¹²)",
    title="Cotton photosynthetic supply index",
    linewidth=2, color=:forestgreen, legend=false,
    size=(600, 350))
vline!([27], linestyle=:dash, color=:gray, alpha=0.5)
annotate!(29, maximum(supply_index)*0.95, text("T_opt = 27°C", 8, :gray))
```

![](21_tritrophic_nesting_files/figure-commonmark/cell-5-output-1.svg)

The Gaussian temperature response produces a symmetric supply curve
centred on 27 °C. At temperature extremes, carbon supply drops sharply —
plants fix less carbon when cold (enzyme limitation) or hot (stomatal
closure).

## Level 2: Cotton Plant Growth

The plant growth model tracks three developmental stages on a **daily**
timescale:

- **Vegetative**: leaf and stem growth (carbon invested in canopy
  expansion)
- **Fruiting**: flowers, squares, and developing bolls
- **Mature**: harvestable bolls with lint and seed

The development rate from vegetative → fruiting depends on accumulated
carbon (photoperiod and temperature effects in the full PBDM). We model
this as a transition scaled by the carbon supply sub-model.

``` julia
# Plant growth parameters (daily rates at 27°C reference)
# Development: fraction advancing per day
dev_veg_to_fruit = 0.05   # ~20 days vegetative phase
dev_fruit_to_mat = 0.04   # ~25 days fruiting phase

# Survival: fraction remaining in stage
surv_veg   = 0.95    # vegetative survival
surv_fruit = 0.92    # fruiting survival (square/boll shed)
surv_mat   = 0.98    # mature survival (bolls persist)

# Fecundity: new vegetative growth / fruiting feedback from mature plants
regrowth = 0.20

development = ValuedProjectionNet([:vegetative, :fruiting, :mature],
    :development => [(:vegetative => :fruiting) => dev_veg_to_fruit,
                     (:fruiting => :mature)     => dev_fruit_to_mat])

survival = ValuedProjectionNet([:vegetative, :fruiting, :mature],
    :survival => [(:vegetative => :vegetative) => surv_veg - dev_veg_to_fruit,
                  (:fruiting => :fruiting)     => surv_fruit - dev_fruit_to_mat,
                  (:mature => :mature)         => surv_mat])

fecundity = ValuedProjectionNet([:vegetative, :fruiting, :mature],
    :fecundity => [(:mature => :vegetative) => regrowth])

plant_base = development ⊕ survival ⊕ fecundity
```

    ValuedProjectionNet{Float64}(CategoricalPopulationDynamics.LabelledProjectionNet:
      S = 1:3
      T = 1:6
      Src = 1:6
      Tgt = 1:6
      Name = 1:0
      src_t : Src → T = [1, 2, 3, 4, 5, 6]
      src_s : Src → S = [1, 2, 3, 1, 2, 3]
      tgt_t : Tgt → T = [1, 2, 3, 4, 5, 6]
      tgt_s : Tgt → S = [2, 3, 1, 1, 2, 3]
      sname : S → Name = [:vegetative, :fruiting, :mature]
      tname : T → Name = [:development, :development, :fecundity, :survival, :survival, :survival], [:vegetative, :fruiting, :mature], Dict(:survival => [(:vegetative => :vegetative) => 0.8999999999999999, (:fruiting => :fruiting) => 0.88, (:mature => :mature) => 0.98], :development => [(:vegetative => :fruiting) => 0.05, (:fruiting => :mature) => 0.04], :fecundity => [(:mature => :vegetative) => 0.2]))

### Nesting Carbon Supply into Development

The key PBDM insight: the rate at which plants advance from vegetative
to fruiting stages depends on daily carbon fixation. We nest the
photosynthetic supply model into the `:development` transition:

``` julia
carbon_emb = TimescaleEmbedding(make_carbon_vpn(27.0), 12, :lambda)
plant_nested = plant_base ⋉ (:development => carbon_emb)
println(plant_nested)
```

    NestableVPN{Float64}(3 stages, 3 transitions, 1 embeddings)
      :development ⋉ TimescaleEmbedding(steps=12, extract=lambda)

``` julia
A_plant = to_matrix(plant_nested)
λ_plant = lambda(A_plant)

println("Plant growth matrix (27°C):")
display(round.(A_plant, digits=4))
println("\nλ_plant = ", round(λ_plant, digits=4))
eff_dev = A_plant[2,1]
println("Effective veg → fruit rate = ", round(eff_dev, digits=4),
        " (base: ", dev_veg_to_fruit, ")")
```

    Plant growth matrix (27°C):

    λ_plant = 1.0189
    Effective veg → fruit rate = 0.0634 (base: 0.05)

    3×3 Matrix{Float64}:
     0.9     0.0     0.2
     0.0634  0.88    0.0
     0.0     0.0507  0.98

## Level 3: Bollworm Pest Pressure

The bollworm population depends on the availability of fruiting
structures. We model two crop states on a **seasonal** timescale:

- **Clean**: no significant pest damage
- **Infested**: bollworm population established, fruit loss occurring

The clean → infested transition rate is proportional to plant
productivity (more fruit = more oviposition sites and larval food). The
infested → clean transition represents pest control (natural enemies,
pesticides, host resistance).

``` julia
pest_base = ValuedProjectionNet([:clean, :infested],
    :infestation  => [(:clean => :infested) => 1.0],     # placeholder, nested
    :control      => [(:infested => :clean) => 0.15],    # 15% pest control/day
    :crop_persist => [(:clean => :clean)    => 0.85,
                      (:infested => :infested) => 0.70]) # infested plants lose more
```

    ValuedProjectionNet{Float64}(CategoricalPopulationDynamics.LabelledProjectionNet:
      S = 1:2
      T = 1:4
      Src = 1:4
      Tgt = 1:4
      Name = 1:0
      src_t : Src → T = [1, 2, 3, 4]
      src_s : Src → S = [2, 1, 2, 1]
      tgt_t : Tgt → T = [1, 2, 3, 4]
      tgt_s : Tgt → S = [1, 1, 2, 2]
      sname : S → Name = [:clean, :infested]
      tname : T → Name = [:control, :crop_persist, :crop_persist, :infestation], [:clean, :infested], Dict(:control => [(:infested => :clean) => 0.15], :infestation => [(:clean => :infested) => 1.0], :crop_persist => [(:clean => :clean) => 0.85, (:infested => :infested) => 0.7]))

### Two-Level Nesting: Carbon → Plant → Pest

We nest the entire plant model (which itself contains the carbon
sub-model) into the pest’s infestation transition. The plant’s seasonal
growth rate determines how many fruiting structures are available for
bollworm colonisation.

``` julia
plant_emb = TimescaleEmbedding(plant_nested, 120, :lambda, scale=0.25)
pest_nested = pest_base ⋉ (:infestation => plant_emb)
println(pest_nested)
```

    NestableVPN{Float64}(2 stages, 3 transitions, 1 embeddings)
      :infestation ⋉ TimescaleEmbedding(steps=120, extract=lambda, scale=0.25)

``` julia
A_pest = to_matrix(pest_nested)
λ_pest = lambda(A_pest)
eff_infest = evaluate(plant_emb)

println("Pest pressure matrix:")
display(round.(A_pest, digits=4))
println("\nEffective infestation rate = ", round(eff_infest, digits=4))
println("Crop system λ = ", round(λ_pest, digits=4))
if λ_pest > 1
    println("→ Pest pressure INCREASING")
else
    println("→ Pest pressure CONTAINED")
end
```

    Pest pressure matrix:

    Effective infestation rate = 2.3742
    Crop system λ = 1.3765
    → Pest pressure INCREASING

    2×2 Matrix{Float64}:
     0.85    0.15
     2.3742  0.7

## Temperature Sensitivity Cascade

A core advantage of the PBDM approach is that physiological responses at
the leaf level propagate mechanistically to the population level. We
sweep temperature and observe how carbon supply → plant growth → pest
pressure cascade through the hierarchy.

``` julia
T_sweep = 10.0:0.5:42.0
results = map(T_sweep) do T
    # Level 1: carbon supply
    carbon = make_carbon_vpn(T)
    c_emb = TimescaleEmbedding(carbon, 12, :lambda)
    supply = evaluate(c_emb)

    # Level 2: plant growth with nested carbon
    plant = plant_base ⋉ (:development => c_emb)
    λ_pl = lambda(to_matrix(plant))

    # Level 3: pest pressure with nested plant
    p_emb = TimescaleEmbedding(plant, 120, :lambda, scale=0.25)
    pest = pest_base ⋉ (:infestation => p_emb)
    λ_pe = lambda(to_matrix(pest))

    (T=T, supply=supply, λ_plant=λ_pl, λ_pest=λ_pe,
     infestation=evaluate(p_emb))
end

Ts = [r.T for r in results]
outbreak_Ts = [r.T for r in results if r.λ_pest > 1.0]
@assert !isempty(outbreak_Ts) && results[1].λ_pest < 1.0 && results[end].λ_pest < 1.0
println("Plant λ range: [", round(minimum(r.λ_plant for r in results), digits=4), ", ",
    round(maximum(r.λ_plant for r in results), digits=4), "]")
println("Pest λ range:  [", round(minimum(r.λ_pest for r in results), digits=4), ", ",
    round(maximum(r.λ_pest for r in results), digits=4), "]")
println("Pest outbreak window (λ_pest > 1): ", first(outbreak_Ts), "°C – ", last(outbreak_Ts), "°C")
```

    Plant λ range: [0.988, 1.0189]
    Pest λ range:  [0.8952, 1.3765]
    Pest outbreak window (λ_pest > 1): 19.0°C – 35.0°C

``` julia
p1 = plot(Ts, [r.supply for r in results],
    ylabel="Daily supply (λ¹²)", title="Level 1: Carbon fixation",
    linewidth=2, color=:forestgreen, legend=false)
vline!([27], linestyle=:dash, color=:gray, alpha=0.3)

p2 = plot(Ts, [r.λ_plant for r in results],
    ylabel="Daily λ", title="Level 2: Plant growth",
    linewidth=2, color=:goldenrod, legend=false)
hline!([1.0], linestyle=:dash, color=:red, alpha=0.5)

p3 = plot(Ts, [r.infestation for r in results],
    ylabel="Infestation rate", title="Level 2 → 3: Pest colonisation",
    linewidth=2, color=:brown, legend=false)

p4 = plot(Ts, [r.λ_pest for r in results],
    xlabel="Temperature (°C)", ylabel="Seasonal λ",
    title="Level 3: Pest system",
    linewidth=2, color=:crimson, legend=false)
hline!([1.0], linestyle=:dash, color=:red, alpha=0.5)

plot(p1, p2, p3, p4, layout=(2,2), size=(800, 600),
    plot_title="PBDM temperature cascade: cotton–bollworm")
```

![](21_tritrophic_nesting_files/figure-commonmark/cell-13-output-1.svg)

The cascade shows how the Gaussian photosynthetic optimum (27 °C)
creates a clear thermal window for pest outbreaks: plant daily $\lambda$
rises from 0.988 at the extremes to 1.0189 at 27 °C, driving seasonal
pest $\lambda$ above 1 between 19.0 °C and 35.0 °C (peaking at 1.3765).
Below 19.0 °C or above 35.0 °C, plant growth is too slow to sustain
bollworm outbreaks ($\lambda_{\text{pest}} < 1$).

## Cloud Cover Sensitivity

We can also sweep a non-temperature driver — **cloud cover** — which
affects only Level 1 (photosynthetic light capture) but cascades upward:

``` julia
cloud_range = 0.2:0.05:1.0
cloud_results = map(cloud_range) do cf
    carbon = make_carbon_vpn(27.0; cloud_factor=cf)
    c_emb = TimescaleEmbedding(carbon, 12, :lambda)
    plant = plant_base ⋉ (:development => c_emb)
    p_emb = TimescaleEmbedding(plant, 120, :lambda, scale=0.25)
    pest = pest_base ⋉ (:infestation => p_emb)
    (cloud=cf, λ_pest=lambda(to_matrix(pest)),
     supply=evaluate(c_emb))
end

plot(
    [r.cloud for r in cloud_results],
    [r.λ_pest for r in cloud_results],
    xlabel="Cloud factor (1.0 = clear sky)",
    ylabel="Pest system λ",
    title="Cloud cover effect on pest dynamics (T = 27°C)",
    linewidth=2, color=:steelblue, legend=false,
    size=(600, 350))
hline!([1.0], linestyle=:dash, color=:red, alpha=0.5)
```

![](21_tritrophic_nesting_files/figure-commonmark/cell-14-output-1.svg)

## Modifying Processes with ⊘

The compositional framework allows targeted intervention modelling. For
example, simulating a **Bt cotton** variety where fruiting survival
increases (bollworm feeding reduced):

``` julia
# Bt cotton: increase fruiting survival from 0.95 to 0.98
plant_bt = plant_nested ⊘ (:survival => ((from, to), val) ->
    from == :fruiting && to == :fruiting ? val + 0.03 : val)

println("Conventional cotton λ_plant = ",
    round(lambda(to_matrix(plant_nested)), digits=4))
println("Bt cotton λ_plant           = ",
    round(lambda(to_matrix(plant_bt)), digits=4))
```

    Conventional cotton λ_plant = 1.0189
    Bt cotton λ_plant           = 1.0249

Simulating **irrigation** by boosting the carbon supply sub-model’s
persistence rates (less water stress → sustained photosynthesis):

``` julia
# Irrigated: modify the carbon supply model's saturated persistence
carbon_irrigated = make_carbon_vpn(35.0)  # hot conditions
carbon_irrigated_boost = carbon_irrigated ⊘ (:persistence =>
    ((from, to), val) -> from == :saturated ? val + 0.05 : val)

supply_dryland  = lambda(to_matrix(make_carbon_vpn(35.0)))^12
supply_irrigated = lambda(to_matrix(carbon_irrigated_boost))^12
println("Carbon supply at 35°C (dryland):   ", round(supply_dryland, digits=4))
println("Carbon supply at 35°C (irrigated): ", round(supply_irrigated, digits=4))
println("Irrigation benefit: +$(round((supply_irrigated/supply_dryland - 1)*100, digits=1))%")
```

    Carbon supply at 35°C (dryland):   0.8443
    Carbon supply at 35°C (irrigated): 1.4147
    Irrigation benefit: +67.6%

## Independent Validation: Spectral Nesting vs Explicit Coupled Simulation

`TimescaleEmbedding(..., 12, :lambda)` summarizes the 12-hour inner
carbon chain by its asymptotic spectral factor $\lambda_c^{12}$ (the
timescale-separation limit). How closely does that asymptotic
approximation match an **independent explicit coupled simulation** that
steps the 2-state hourly carbon model for 12 hours every day without
ever computing $\lambda_c$?

We test both from a non-equilibrium morning state (`c0 = [1.0, 0.0]`,
all leaves initially light-limited) and from the inner carbon model’s
stable distribution `w_c`:

``` julia
# Independent coupled simulation: explicitly iterate hourly carbon matrix A_c
# for 12 hours each day to obtain the realized daily supply factor ||A_c^12 c|| / ||c||,
# then project the 3-stage plant matrix over a season and measure its realized daily growth.
function explicit_coupled_plant_λ(T; from_equilibrium::Bool = false, n_days::Int = 400)
    A_c = to_matrix(make_carbon_vpn(T))
    if from_equilibrium
        ev = eigen(A_c)
        c = real.(ev.vectors[:, argmax(real.(ev.values))])
        c = abs.(c) ./ sum(abs.(c))
    else
        c = [1.0, 0.0]  # morning dawn: 100% light-limited
    end

    A_base = to_matrix(plant_base)
    n_plant = [1.0, 0.0, 0.0]
    for _ in 1:n_days
        # Run 12 explicit hourly steps of the carbon chain (no eigenvalue reduction)
        c_end = copy(c)
        for _ in 1:12
            c_end = A_c * c_end
        end
        realized_supply = sum(c_end) / sum(c)
        # Re-normalize inner state for the next day (or reset to dawn if non-equilibrium)
        c = from_equilibrium ? (c_end ./ sum(c_end)) : [1.0, 0.0]

        A_day = copy(A_base)
        A_day[2, 1] *= realized_supply
        A_day[3, 2] *= realized_supply
        n_plant = A_day * n_plant
        n_plant ./= sum(n_plant)
    end
    # Estimate daily growth rate from the next step
    A_last = copy(A_base)
    c_end = A_c^12 * c
    realized_supply = sum(c_end) / sum(c)
    A_last[2, 1] *= realized_supply
    A_last[3, 2] *= realized_supply
    n_next = A_last * n_plant
    return sum(n_next) / sum(n_plant)
end

# Nested approach via ⋉
function nested_plant_λ(T)
    c_emb = TimescaleEmbedding(make_carbon_vpn(T), 12, :lambda)
    plant = plant_base ⋉ (:development => c_emb)
    return lambda(to_matrix(plant))
end

println(rpad("T(°C)", 8), rpad("Nested λ", 12), rpad("Explicit (eq)", 16), rpad("Explicit (dawn)", 16), "Eq |Δλ|")
println("-"^62)
max_eq_diff = 0.0
for T in [15.0, 20.0, 27.0, 35.0, 40.0]
    ln = nested_plant_λ(T)
    le_eq = explicit_coupled_plant_λ(T; from_equilibrium=true, n_days=400)
    le_dawn = explicit_coupled_plant_λ(T; from_equilibrium=false, n_days=400)
    diff = abs(ln - le_eq)
    max_eq_diff = max(max_eq_diff, diff)
    println(rpad(T, 8), rpad(round(ln, digits=6), 12),
            rpad(round(le_eq, digits=6), 16),
            rpad(round(le_dawn, digits=6), 16),
            round(diff, sigdigits=3))
end
@assert max_eq_diff < 1e-4
```

    T(°C)   Nested λ    Explicit (eq)   Explicit (dawn) Eq |Δλ|
    --------------------------------------------------------------
    15.0    0.993489    0.993489        0.982495        2.22e-16
    20.0    1.005473    1.005473        0.994065        2.22e-16
    27.0    1.018935    1.018935        1.012386        2.22e-16
    35.0    1.002649    1.002649        0.990761        2.22e-16
    40.0    0.991906    0.991906        0.981589        0.0

When the fast carbon model starts at its quasi-stationary distribution,
the independent explicit hourly-step simulation agrees with `⋉`
(`TimescaleEmbedding(..., :lambda)`) to within 2.2e-16 across all
temperatures. When reset to 100% light-limited leaves every dawn, the
explicit simulation reveals a small transient departure from the
spectral approximation — quantifying exactly what the
timescale-separation assumption neglects.

## Summary

This vignette demonstrated how the PBDM supply–demand paradigm maps to
**timescale nesting** in CategoricalPopulationDynamics.jl:

| PBDM Concept | Categorical Operation | Example |
|----|----|----|
| Resource acquisition (supply) | Inner `ValuedProjectionNet` | Carbon fixation model |
| Demand coupling | `⋉` nesting with `TimescaleEmbedding` | Supply → development rate |
| Trophic cascading | Recursive nesting | Plant → pest infestation |
| Environmental sensitivity | Temperature sweep of innermost model | Gaussian photosynthetic response |
| Intervention | `⊘` modification of nested processes | Bt cotton, irrigation |

The key insight: **fast-timescale physiology** (hourly photosynthesis)
and **slow-timescale demography** (seasonal crop/pest dynamics) compose
cleanly when each level is a self-contained projection model embedded
via `⋉`.
