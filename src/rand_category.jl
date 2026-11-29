"""
Environmental stochasticity via the Rand(C) construction.

Implements weighted iid kernel collections and stochastic growth-rate diagnostics:
- `StochasticKernelSet`: weighted iid kernel collection
- `stochastic_growth_rate`: top Lyapunov exponent
  `log(λ_s) = lim_{T→∞} (1/T) log ‖A_{eₜ} ⋯ A_{e₁} n₀‖`
  (reduces to `exp(E[log λ(K_e)])` only for 1D or commuting matrices with a shared
  dominant eigenvector)
- `tuljapurkar_bound`: upper bound `λ_s ≤ ρ(E[K])` for iid nonnegative kernels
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
# Stochastic growth rate: top Lyapunov exponent (Furstenberg–Kesten)
# Note: λ_s = exp(E[log λ(K_e)]) holds in general only for 1D or commuting
# matrices sharing a dominant eigenvector; for non-commuting matrices the
# random matrix product must be evaluated directly.
# ---------------------------------------------------------------------------

"""
    stochastic_growth_rate(sks::StochasticKernelSet;
                           horizon=10_000, burn_in=1000, n_replicates=5,
                           rng=Random.default_rng())

Estimate the stochastic growth rate λ_s via simulation of a random matrix
product.

The stochastic growth rate is given by the top Lyapunov exponent (Furstenberg–Kesten):
    log(λ_s) = lim_{T→∞} (1/T) · log ‖A_{eₜ} ⋯ A_{e₁} n₀‖

where environments `eₜ` are drawn iid from the weight distribution. (This simplifies to
`exp(E[log λ(K_e)])` only in 1D or when the matrices commute with a shared dominant
eigenvector.) If a trajectory reaches extinction (`sum(v_new) <= 0`), its log growth rate
is recorded as `-Inf` (`lambda_s = 0.0`) rather than dividing `0.0 / 0`.

Returns a NamedTuple with:
- `lambda_s`: estimated stochastic growth rate
- `log_lambda_s`: log of stochastic growth rate (Lyapunov exponent)
- `se`: standard error across replicates (`NaN` if `n_replicates == 1` or extinct)
- `ci_lower`, `ci_upper`: 95% confidence interval for `log(λ_s)`
- `horizon`, `burn_in`, `n_replicates`: simulation parameters used

## References
- Tuljapurkar (1990), "Population Dynamics in Variable Environments"
"""
function stochastic_growth_rate(sks::StochasticKernelSet;
                                horizon::Int=10_000,
                                burn_in::Int=1000,
                                n_replicates::Int=5,
                                rng::AbstractRNG=Random.default_rng())
    n = state_dim(sks)
    cum_weights = cumsum(sks.weights)

    log_lambdas = Float64[]
    for _ in 1:n_replicates
        # Random initial vector (positive)
        v = rand(rng, n)
        v ./= sum(v)

        log_growth_sum = 0.0
        count = 0
        extinct = false
        for t in 1:(horizon + burn_in)
            # Sample environment
            u = rand(rng)
            e = searchsortedfirst(cum_weights, u)
            e = clamp(e, 1, length(sks.matrices))

            # Apply matrix
            v_new = sks.matrices[e] * v
            total = sum(v_new)
            if total > 0
                v_new ./= total
                if t > burn_in
                    log_growth_sum += log(total)
                    count += 1
                end
            else
                extinct = true
                break
            end
            v = v_new
        end
        if extinct || count == 0
            push!(log_lambdas, -Inf)
        else
            push!(log_lambdas, log_growth_sum / count)
        end
    end

    mean_log_λ = sum(log_lambdas) / length(log_lambdas)
    se = if length(log_lambdas) > 1 && all(isfinite, log_lambdas)
        std_dev = sqrt(sum((x - mean_log_λ)^2 for x in log_lambdas) / (length(log_lambdas) - 1))
        std_dev / sqrt(length(log_lambdas))
    else
        NaN
    end

    return (
        lambda_s = exp(mean_log_λ),
        log_lambda_s = mean_log_λ,
        se = se,
        ci_lower = isfinite(se) ? mean_log_λ - 1.96 * se : NaN,
        ci_upper = isfinite(se) ? mean_log_λ + 1.96 * se : NaN,
        horizon = horizon,
        burn_in = burn_in,
        n_replicates = n_replicates
    )
end

# ---------------------------------------------------------------------------
# Tuljapurkar's bound: λ_s ≤ ρ(E[K])
# ---------------------------------------------------------------------------

"""
    tuljapurkar_bound(sks::StochasticKernelSet)

Compute the Cohen–Tuljapurkar upper bound on the stochastic growth rate for iid
nonnegative kernels:
    λ_s ≤ ρ(E[K])

where `ρ` denotes the spectral radius (dominant eigenvalue).

This follows from Jensen's inequality applied to the concave scalar logarithm on the
expected 1-norm of the random matrix product (`E[log ‖A_{eₜ}⋯A_{e₁} n₀‖₁] ≤ log E[‖A_{eₜ}⋯A_{e₁} n₀‖₁] = log ‖E[K]ᵗ n₀‖₁`
by iid independence and linearity of expectation for nonnegative matrices), dividing by `t`
and letting `t → ∞`. (Note: `log ρ(·)` itself is **not** concave on nonnegative matrices.)

Returns a NamedTuple with:
- `bound`: ρ(E[K]) — upper bound on λ_s
- `is_primitive`: whether E[K] is primitive
- `expected_kernel`: the mean kernel E[K]

## Assumptions (for the bound to be valid)
- Environments are iid
- All kernels are non-negative
- E[K] is primitive (irreducible and aperiodic) for unique positive stable structure
"""
function tuljapurkar_bound(sks::StochasticKernelSet)
    E_K = expected_kernel(sks)
    evals = eigvals(E_K)
    ρ = maximum(abs.(evals))

    # Check primitivity: irreducible + aperiodic
    is_prim = _is_primitive(E_K)

    return (bound=ρ, is_primitive=is_prim, expected_kernel=E_K)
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
