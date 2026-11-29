"""
Environmental stochasticity via the Rand(C) construction.

Implements weighted iid kernel collections and stochastic growth-rate diagnostics backed by
`ResilienceCore.furstenberg_kesten` and `ResilienceCore.tuljapurkar_growth_rate`:
- `StochasticKernelSet`: weighted iid kernel collection
- `furstenberg_kesten_rate` & `stochastic_growth_rate`: top Furstenberg–Kesten Lyapunov exponent
  `log(λ_s) = lim_{T→∞} (1/T) log ‖A_{eₜ} ⋯ A_{e₁} n₀‖`
  (reduces to `exp(E[log λ(K_e)])` only for 1D or commuting matrices with a shared
  dominant eigenvector)
- `tuljapurkar_growth_rate`: small-noise Tuljapurkar (1982) approximation
  `log λ_s ≈ log λ₀ − τ² / (2 λ₀²)`
- `tuljapurkar_bound`: Cohen–Tuljapurkar upper bound `λ_s ≤ ρ(E[K])` together with the
  Tuljapurkar small-noise approximation fields
- `variance_decomposition`: environmental variance of per-environment dominant eigenvalues
  `Var_env[λ(K_e)]` (environmental component only; does not estimate demographic variance)

## Model cube classification

The 8 model types arise from 3 binary axes:
- Discretisation: continuous (Meas/Stoch) vs discrete (Mat/FinStoch)
- Environmental: deterministic vs random (Rand(·))
- Demographic: deterministic vs stochastic
"""

using LinearAlgebra
using Random

# ---------------------------------------------------------------------------
# StochasticKernelSet: Rand(C) morphism
# ---------------------------------------------------------------------------

"""
    StochasticKernelSet{T<:AbstractMatrix}

A collection of transition matrices with associated probabilities,
representing an iid environmental stochasticity model.

Corresponds to Lean's `RandMorph` (RandCategory.lean, Result 103):
- `morphisms`: `Fin n_env → Mat(n, n)`
- `weights`: `Fin n_env → ℝ` with `sum(weights) = 1`

## Assumptions
- Environments are drawn **iid** from the weight distribution
- Each kernel `matrices[e]` should be a valid (non-negative) transition matrix
- For Tuljapurkar's inequality: kernels should be primitive (irreducible + aperiodic)
"""
struct StochasticKernelSet{T<:AbstractMatrix}
    matrices::Vector{T}
    weights::Vector{Float64}

    function StochasticKernelSet(matrices::Vector{T}, weights::Vector{Float64}) where {T<:AbstractMatrix}
        length(matrices) == length(weights) ||
            throw(ArgumentError("matrices and weights must have the same length"))
        length(matrices) > 0 ||
            throw(ArgumentError("must provide at least one matrix"))
        all(w -> w >= 0, weights) ||
            throw(ArgumentError("weights must be non-negative"))
        s = sum(weights)
        s > 0 || throw(ArgumentError("weights must sum to a positive value"))
        # Normalize
        w_normalized = weights ./ s
        n = size(matrices[1], 1)
        all(M -> size(M) == (n, n), matrices) ||
            throw(ArgumentError("all matrices must be the same size"))
        new{T}(matrices, w_normalized)
    end
end

"""Construct with uniform weights."""
StochasticKernelSet(matrices::Vector{T}) where {T<:AbstractMatrix} =
    StochasticKernelSet(matrices, ones(length(matrices)))

"""Number of environmental states."""
n_environments(sks::StochasticKernelSet) = length(sks.matrices)

"""State dimension (n × n matrices)."""
state_dim(sks::StochasticKernelSet) = size(sks.matrices[1], 1)

# ---------------------------------------------------------------------------
# Dirac embedding: δ(A) — deterministic matrix as trivial random environment
# Lean: Result 104 (diracEmbed)
# ---------------------------------------------------------------------------

"""
    dirac_embed(A::AbstractMatrix)

Embed a deterministic matrix as a `StochasticKernelSet` with a single
environment of weight 1. (Lean: `diracEmbed`, Result 104)
"""
dirac_embed(A::AbstractMatrix) = StochasticKernelSet([A], [1.0])

# ---------------------------------------------------------------------------
# Expectation functor: E[K] = Σ_e w_e K_e
# Lean: Result 105 (randExpect)
# ---------------------------------------------------------------------------

"""
    expected_kernel(sks::StochasticKernelSet)

Compute the mean kernel E[K] = Σ_e w_e · K_e.
(Lean: `envMeanKernel`, `randExpect`, Results 97/105)

Left inverse of `dirac_embed`: `expected_kernel(dirac_embed(A)) == A`.
(Lean: Result 106)
"""
function expected_kernel(sks::StochasticKernelSet)
    E_K = zeros(state_dim(sks), state_dim(sks))
    for (M, w) in zip(sks.matrices, sks.weights)
        E_K .+= w .* M
    end
    return E_K
end

# ---------------------------------------------------------------------------
# Stochastic growth rate: Furstenberg–Kesten Lyapunov exponent &
# Tuljapurkar (1982) small-noise approximation (delegated to ResilienceCore)
# ---------------------------------------------------------------------------

"""
    tuljapurkar_growth_rate(sks::StochasticKernelSet) -> NamedTuple

Small-noise Tuljapurkar (1982) approximation to the stochastic growth rate of `sks`,
delegating directly to `ResilienceCore.tuljapurkar_growth_rate(sks.matrices, sks.weights)`.

Returns `(log_lambda_0, log_lambda_tuljapurkar, lambda_tuljapurkar, tau_squared)`.
"""
function tuljapurkar_growth_rate(sks::StochasticKernelSet)
    return ResilienceCore.tuljapurkar_growth_rate(sks.matrices, sks.weights)
end

function furstenberg_kesten(rng::AbstractRNG, sks::StochasticKernelSet;
                            steps::Integer = 20_000,
                            burnin::Integer = 1_000,
                            batches::Integer = 20)
    return ResilienceCore.furstenberg_kesten(rng, sks.matrices, sks.weights;
                                             steps = steps, burnin = burnin, batches = batches)
end

function furstenberg_kesten(sks::StochasticKernelSet; kwargs...)
    return furstenberg_kesten(Random.default_rng(), sks; kwargs...)
end

"""
    furstenberg_kesten_rate(sks::StochasticKernelSet;
                            steps=20_000, burnin=1_000, batches=20,
                            rng=Random.default_rng()) -> NamedTuple
    furstenberg_kesten_rate(rng::AbstractRNG, sks::StochasticKernelSet;
                            steps=20_000, burnin=1_000, batches=20) -> NamedTuple

Estimate the top Furstenberg–Kesten Lyapunov exponent `log λ_s` and stochastic growth rate
`λ_s` of `sks` by delegating to `ResilienceCore.furstenberg_kesten`.

Returns a `NamedTuple` with fields `(log_lambda_s, lambda_s, se, ci_lower, ci_upper)`.
"""
function furstenberg_kesten_rate(rng::AbstractRNG, sks::StochasticKernelSet;
                                 steps::Integer = 20_000,
                                 burnin::Integer = 1_000,
                                 batches::Integer = 20)
    fk = ResilienceCore.furstenberg_kesten(rng, sks.matrices, sks.weights;
                                           steps = steps, burnin = burnin, batches = batches)
    se = (batches > 1 && isfinite(fk.log_lambda_s)) ? fk.se : NaN
    # Guard zero-variance deterministic runs against O(batch_len * eps) summation drift
    round_floor = max(Float64(steps) / max(Float64(batches), 1.0), 1.0) *
                  eps(max(1.0, abs(fk.log_lambda_s)))
    half_width = isfinite(se) ? max(1.96 * se, round_floor) : NaN
    ci_lo = isfinite(fk.log_lambda_s) && isfinite(half_width) ? fk.log_lambda_s - half_width : NaN
    ci_hi = isfinite(fk.log_lambda_s) && isfinite(half_width) ? fk.log_lambda_s + half_width : NaN
    return (
        log_lambda_s = fk.log_lambda_s,
        lambda_s = fk.lambda_s,
        se = se,
        ci_lower = ci_lo,
        ci_upper = ci_hi,
    )
end

function furstenberg_kesten_rate(sks::StochasticKernelSet;
                                 steps::Integer = 20_000,
                                 burnin::Integer = 1_000,
                                 batches::Integer = 20,
                                 rng::AbstractRNG = Random.default_rng())
    return furstenberg_kesten_rate(rng, sks; steps = steps, burnin = burnin, batches = batches)
end

"""
    stochastic_growth_rate(sks::StochasticKernelSet;
                           horizon=10_000, burn_in=1000, n_replicates=5,
                           rng=Random.default_rng())

Estimate the stochastic growth rate λ_s via `ResilienceCore.furstenberg_kesten` (top
Furstenberg–Kesten Lyapunov exponent over `n_replicates` batches of `horizon` steps after
`burn_in` relaxation steps):

    log(λ_s) = lim_{T→∞} (1/T) · log ‖A_{eₜ} ⋯ A_{e₁} n₀‖

where environments `eₜ` are drawn iid from the weight distribution. If a trajectory reaches
extinction (`‖v_new‖ == 0`), its log growth rate is recorded as `-Inf` (`lambda_s = 0.0`)
rather than dividing `0.0 / 0`.

Returns a NamedTuple with:
- `lambda_s`: estimated stochastic growth rate
- `log_lambda_s`: log of stochastic growth rate (Lyapunov exponent)
- `se`: batch standard error (`NaN` if `n_replicates == 1` or extinct)
- `ci_lower`, `ci_upper`: 95% confidence interval for `log(λ_s)`
- `horizon`, `burn_in`, `n_replicates`: simulation parameters used

## References
- Furstenberg & Kesten (1960), "Products of Random Matrices"
- Tuljapurkar (1990), "Population Dynamics in Variable Environments"
"""
function stochastic_growth_rate(sks::StochasticKernelSet;
                                horizon::Int=10_000,
                                burn_in::Int=1000,
                                n_replicates::Int=5,
                                rng::AbstractRNG=Random.default_rng())
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
    burn_in >= 0 || throw(ArgumentError("burn_in must be >= 0, got $burn_in"))
    n_replicates >= 1 || throw(ArgumentError("n_replicates must be >= 1, got $n_replicates"))

    total_steps = horizon * n_replicates
    fk = furstenberg_kesten_rate(rng, sks; steps = total_steps, burnin = burn_in, batches = n_replicates)

    return (
        lambda_s = fk.lambda_s,
        log_lambda_s = fk.log_lambda_s,
        se = fk.se,
        ci_lower = fk.ci_lower,
        ci_upper = fk.ci_upper,
        horizon = horizon,
        burn_in = burn_in,
        n_replicates = n_replicates,
    )
end

# ---------------------------------------------------------------------------
# Tuljapurkar's bound: λ_s ≤ ρ(E[K]) + small-noise approximation
# ---------------------------------------------------------------------------

"""
    tuljapurkar_bound(sks::StochasticKernelSet)

Compute the Cohen–Tuljapurkar upper bound `λ_s ≤ ρ(E[K])` and the Tuljapurkar (1982)
small-noise approximation `log λ_s ≈ log λ₀ − τ² / (2 λ₀²)` via
`ResilienceCore.tuljapurkar_growth_rate`.

Returns a NamedTuple with:
- `bound`: ρ(E[K]) — upper bound on λ_s
- `is_primitive`: whether E[K] is primitive
- `expected_kernel`: the mean kernel E[K]
- `log_lambda_0`: `log ρ(E[K])`
- `log_lambda_tuljapurkar`: small-noise Tuljapurkar approximation to `log λ_s` (`NaN` if
  `E[K]` lacks a positive non-defective real dominant eigenvalue)
- `lambda_tuljapurkar`: `exp(log_lambda_tuljapurkar)`
- `tau_squared`: small-noise environmental variance `τ² = Σ_k p_k (vᵀ (A_k - Ā) w)²`

## Assumptions (for the bound to be valid)
- Environments are iid
- All kernels are non-negative
- E[K] is primitive (irreducible and aperiodic) for unique positive stable structure
"""
function tuljapurkar_bound(sks::StochasticKernelSet)
    E_K = expected_kernel(sks)
    is_prim = _is_primitive(E_K)

    tulj = try
        ResilienceCore.tuljapurkar_growth_rate(sks.matrices, sks.weights)
    catch e
        e isa ArgumentError || rethrow()
        nothing
    end

    if tulj !== nothing
        ρ = exp(tulj.log_lambda_0)
        return (
            bound = ρ,
            is_primitive = is_prim,
            expected_kernel = E_K,
            log_lambda_0 = tulj.log_lambda_0,
            log_lambda_tuljapurkar = tulj.log_lambda_tuljapurkar,
            lambda_tuljapurkar = tulj.lambda_tuljapurkar,
            tau_squared = tulj.tau_squared,
        )
    else
        ρ = maximum(abs.(eigvals(E_K)))
        return (
            bound = ρ,
            is_primitive = is_prim,
            expected_kernel = E_K,
            log_lambda_0 = ρ > 0.0 ? log(ρ) : -Inf,
            log_lambda_tuljapurkar = NaN,
            lambda_tuljapurkar = NaN,
            tau_squared = NaN,
        )
    end
end

function _bool_mat_mul(X::Matrix{Int}, Y::Matrix{Int})
    return Int.((X * Y) .> 0)
end

"""
Check if a non-negative matrix is primitive (some positive power has all strictly positive
entries) using boolean/integer adjacency reachability via binary exponentiation at the
Wielandt bound `(n - 1)^2 + 1`, avoiding floating-point underflow or overflow.
"""
function _is_primitive(A::AbstractMatrix; max_power::Int=0)
    n = size(A, 1)
    size(A, 2) == n || return false
    n == 0 && return false
    any(<(0), A) && return false
    if n == 1
        return A[1, 1] > 0
    end
    power = max_power > 0 ? max_power : (n - 1)^2 + 1
    base = Int.(A .> 0)
    result = Matrix{Int}(I, n, n)
    p = power
    while p > 0
        if isodd(p)
            result = _bool_mat_mul(result, base)
        end
        p >>= 1
        if p > 0
            base = _bool_mat_mul(base, base)
        end
    end
    return all(>(0), result)
end

# ---------------------------------------------------------------------------
# Environmental variance of per-environment dominant eigenvalues
# ---------------------------------------------------------------------------

"""
    variance_decomposition(sks::StochasticKernelSet)

Compute the **environmental variance** of per-environment dominant eigenvalues across the
environments in `sks`:

- `lambda_env`: vector of per-environment dominant eigenvalues `ρ(K_e)`
- `mean_lambda`: weighted mean `∑_e w_e ρ(K_e)`
- `var_env`: weighted environmental variance `∑_e w_e (ρ(K_e) - mean_lambda)^2`

Note: this function computes the **environmental variance component only**; it does not
estimate demographic variance (which depends on finite population size `N` and
individual-level vital-rate distributions).
"""
function variance_decomposition(sks::StochasticKernelSet)
    lambdas = [maximum(abs.(eigvals(M))) for M in sks.matrices]
    mean_λ = sum(sks.weights .* lambdas)
    var_env = sum(sks.weights .* (lambdas .- mean_λ).^2)

    return (lambda_env=lambdas, mean_lambda=mean_λ, var_env=var_env)
end

# ---------------------------------------------------------------------------
# Model cube classification
# Lean: Results 109-110
# ---------------------------------------------------------------------------

"""
    ModelCubeVertex

Classification of a structured population model along three binary axes:
- `discrete`: true if state is discretised (Mat/FinStoch), false if continuous (Meas/Stoch)
- `env_stochastic`: true if environmental stochasticity (Rand(·))
- `demo_stochastic`: true if demographic stochasticity (finite-N sampling)

The 8 vertices correspond to categories in the commutative cube:
  Meas → Stoch → Mat → FinStoch (+ Rand(·) versions of each)
"""
struct ModelCubeVertex
    discrete::Bool
    env_stochastic::Bool
    demo_stochastic::Bool
end

function Base.show(io::IO, v::ModelCubeVertex)
    state = v.discrete ? "Mat" : "Meas"
    demo = v.demo_stochastic ? "Stoch" : ""
    if v.demo_stochastic
        state = v.discrete ? "FinStoch" : "Stoch"
    end
    env = v.env_stochastic ? "Rand($state)" : state
    print(io, env)
end
