"""
Kernel-to-matrix discretisation and matrix-to-kernel piecewise-constant embedding operators.

- **`left_kan_extension`**: kernel density → transition matrix (quadrature discretisation)
- **`right_kan_extension`**: transition matrix → piecewise-constant kernel density (bin-wise embedding)

The function names `left_kan_extension` and `right_kan_extension` are retained for API
compatibility. Mathematically, they form a quadrature discretisation (projection) and
piecewise-constant embedding (prolongation) pair satisfying the grid retraction identity
`left_kan_extension(right_kan_extension(A, dom), dom) ≈ A`, rather than a composable
Left/Right Kan extension adjunction ``\\mathrm{Lan}_D \\dashv D^* \\dashv \\mathrm{Ran}_D``
along the same functor.

## Quadrature Rules

Three 1D bin-quadrature rules are supported for integrating the source variable ``z`` over
each bin ``[a_j, b_j]`` (evaluating the target variable ``z'`` at bin midpoints ``z_i``):

- `:midpoint` — `A[i,j] = h·K(zᵢ, zⱼ)`, 1D per-bin quadrature error O(h²) with coefficient M₂/24
- `:trapezoidal` — endpoint-average weighting, 1D per-bin quadrature error O(h²) with coefficient M₂/12
- `:simpson` — `(K(zᵢ, aⱼ) + 4K(zᵢ, mⱼ) + K(zᵢ, bⱼ))/6`, 1D per-bin quadrature error O(h⁴) with coefficient M₄/720

Because the target variable ``z'`` is evaluated at bin midpoints, global eigenvalue
convergence ``|\\lambda_h - \\lambda|`` is ``O(h^2)`` for all three rules (though Simpson's
rule typically has a smaller leading error constant than midpoint).

**Note on positivity and normalisation:** All three rules use strictly positive weights
(including Simpson's weights `1/6, 4/6, 1/6`), so any nonnegative kernel density ``K \\ge 0``
produces a nonnegative matrix without clamping. Use `ensure_nonneg=true` only when
discretising approximate or signed kernels that may take negative values, and
`normalize_columns=true` to rescale positive columns to sum to 1 (column-stochastic
normalisation under the package's `M[to, from]` convention).
"""

# ---------------------------------------------------------------------------
# Quadrature rule enum
# ---------------------------------------------------------------------------

"""
    QuadratureRule

1D bin-quadrature rule for source-bin integration in kernel discretisation.

- `Midpoint()` — 1D bin quadrature order O(h²), coefficient M₂/24
- `Trapezoidal()` — 1D bin quadrature order O(h²), coefficient M₂/12
- `Simpson()` — 1D bin quadrature order O(h⁴), coefficient M₄/720 (global 2D operator
  eigenvalue convergence remains O(h²) due to midpoint evaluation in the target variable)
"""
abstract type QuadratureRule end
struct Midpoint <: QuadratureRule end
struct Trapezoidal <: QuadratureRule end
struct Simpson <: QuadratureRule end

"""
    theoretical_error_order(::QuadratureRule)

Return the 1D per-bin quadrature convergence order of the rule (2 for midpoint and
trapezoidal, 4 for Simpson). Note that global 2D kernel eigenvalue convergence is O(h²)
for all three rules because the target variable is evaluated at bin midpoints.
"""
theoretical_error_order(::Midpoint) = 2
theoretical_error_order(::Trapezoidal) = 2
theoretical_error_order(::Simpson) = 4

"""
    theoretical_error_coefficient(::QuadratureRule)

Return the leading 1D per-bin quadrature error coefficient (numerator/denominator of M_k·h^p bound).
"""
theoretical_error_coefficient(::Midpoint) = (1, 24)    # M₂·h²/24
theoretical_error_coefficient(::Trapezoidal) = (1, 12) # M₂·h²/12
theoretical_error_coefficient(::Simpson) = (1, 720)    # M₄·h⁴/720

# ---------------------------------------------------------------------------
# Discretisation (left_kan_extension)
# ---------------------------------------------------------------------------

"""
    left_kan_extension(kernel_fn, domain; rule=:midpoint, ensure_nonneg=false, normalize_columns=false)

Discretise a continuous kernel density `kernel_fn(z_new, z)` into a matrix.

## Quadrature rules

- `:midpoint` (default) — `A[i,j] = h·K(zᵢ, zⱼ)` where `zᵢ` are bin midpoints.
  1D per-bin error O(h²) with coefficient M₂/24.
- `:trapezoidal` — averages kernel values at source-bin endpoints `aⱼ, bⱼ`.
  1D per-bin error O(h²) with coefficient M₂/12.
- `:simpson` — weighted combination: `h·(K(zᵢ, aⱼ) + 4K(zᵢ, mⱼ) + K(zᵢ, bⱼ))/6`.
  1D per-bin error O(h⁴) with coefficient M₄/720 (all weights `1/6, 4/6, 1/6` are strictly
  positive; global operator eigenvalue convergence remains O(h²) due to midpoint evaluation
  in the target variable `zᵢ`).

## Post-processing options

- `ensure_nonneg=true`: clamp any negative entries to zero (relevant only if `kernel_fn`
  itself can return negative values; all three quadrature rules have positive weights).
- `normalize_columns=true`: rescale every column with positive sum so its entries sum to 1
  (column-stochastic normalisation under the package's `M[to, from]` convention; applied
  independently of `ensure_nonneg`). The deprecated alias `normalize_rows` is still accepted
  for backwards compatibility and performs the same column normalisation.
"""
function left_kan_extension(
        kernel_fn, domain::ContinuousProjectionDomain;
        rule::Symbol = :midpoint,
        ensure_nonneg::Bool = false,
        normalize_columns::Bool = false,
        normalize_rows::Union{Nothing, Bool} = nothing
    )
    A = if rule == :midpoint
        _midpoint_discretise(kernel_fn, domain)
    elseif rule == :trapezoidal
        _trapezoidal_discretise(kernel_fn, domain)
    elseif rule == :simpson
        _simpson_discretise(kernel_fn, domain)
    else
        throw(ArgumentError("Unknown quadrature rule: $rule. Use :midpoint, :trapezoidal, or :simpson."))
    end
    _postprocess!(A; ensure_nonneg, normalize_columns, normalize_rows)
    return A
end

# On the core package's `ContinuousDomain`, `left_kan_extension(kernel_fn, domain)` is
# StructuredPopulationCore's method (the midpoint rule, the same matrix as above). When it is
# called with keyword options it hands over to this method, so the quadrature rules and the
# positivity options work on that domain too.
function discretise_kernel(kernel_fn, domain::ContinuousDomain; options...)
    cpd = ContinuousProjectionDomain(domain.lower, domain.upper, domain.n_meshpoints)
    return left_kan_extension(kernel_fn, cpd; options...)
end

"""
    left_kan_extension(kernel_fn, tgt_domain, src_domain; rule=:midpoint, ...)

Rectangular discretisation of a kernel `kernel_fn(z_new, z)` where the source
variable `z` ranges over `src_domain` and the target variable `z_new` over
`tgt_domain`. Produces an `n_tgt × n_src` matrix whose quadrature weight is
taken over the source domain (the integration variable for density-to-density operators).
When `tgt_domain == src_domain` this reduces to the square single-domain method, and
it is used to assemble the off-diagonal blocks of a multi-state generator.
"""
function left_kan_extension(
        kernel_fn, tgt_domain::ContinuousProjectionDomain,
        src_domain::ContinuousProjectionDomain;
        rule::Symbol = :midpoint,
        ensure_nonneg::Bool = false,
        normalize_columns::Bool = false,
        normalize_rows::Union{Nothing, Bool} = nothing
    )
    A = if rule == :midpoint
        _midpoint_discretise(kernel_fn, tgt_domain, src_domain)
    elseif rule == :trapezoidal
        _trapezoidal_discretise(kernel_fn, tgt_domain, src_domain)
    elseif rule == :simpson
        _simpson_discretise(kernel_fn, tgt_domain, src_domain)
    else
        throw(ArgumentError("Unknown quadrature rule: $rule. Use :midpoint, :trapezoidal, or :simpson."))
    end
    _postprocess!(A; ensure_nonneg, normalize_columns, normalize_rows)
    return A
end

_to_cpd(d::ContinuousProjectionDomain) = d
_to_cpd(d::ContinuousDomain) = ContinuousProjectionDomain(d.lower, d.upper, d.n_meshpoints)

function left_kan_extension(
        kernel_fn,
        tgt_domain::ContinuousProjectionDomain,
        src_domain::ContinuousDomain;
        kwargs...,
    )
    return left_kan_extension(kernel_fn, tgt_domain, _to_cpd(src_domain); kwargs...)
end

function left_kan_extension(
        kernel_fn,
        tgt_domain::ContinuousDomain,
        src_domain::ContinuousProjectionDomain;
        kwargs...,
    )
    return left_kan_extension(kernel_fn, _to_cpd(tgt_domain), src_domain; kwargs...)
end

function left_kan_extension(
        kernel_fn,
        tgt_domain::ContinuousDomain,
        src_domain::ContinuousDomain;
        kwargs...,
    )
    return left_kan_extension(kernel_fn, _to_cpd(tgt_domain), _to_cpd(src_domain); kwargs...)
end

# ---------------------------------------------------------------------------
# Internal: midpoint rule (original implementation)
# ---------------------------------------------------------------------------

"""Midpoint rule: A[i,j] = h · K(zᵢ, zⱼ)"""
function _midpoint_discretise(kernel_fn, domain::ContinuousProjectionDomain)
    z = meshpoints(domain)
    h = step_size(domain)
    m = length(z)
    A = zeros(m, m)
    @inbounds for j in 1:m
        for i in 1:m
            A[i, j] = h * kernel_fn(z[i], z[j])
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Internal: trapezoidal rule
#
# Lean reference: TrapezoidalRule.lean
# trapezoidalAverage(f, I) = (f(I.a) + f(I.b)) / 2
#
# For a 2D kernel K(z',z), integrate over the source bin [aⱼ, bⱼ]:
#   ∫ K(zᵢ', z) dz ≈ h · (K(zᵢ', aⱼ) + K(zᵢ', bⱼ)) / 2
# where zᵢ' is the midpoint of the target bin.
# ---------------------------------------------------------------------------

"""Trapezoidal rule: A[i,j] = h · (K(zᵢ, aⱼ) + K(zᵢ, bⱼ)) / 2"""
function _trapezoidal_discretise(kernel_fn, domain::ContinuousProjectionDomain)
    z = meshpoints(domain)
    edges = bounds(domain)
    h = step_size(domain)
    m = length(z)
    A = zeros(m, m)
    @inbounds for j in 1:m
        aj, bj = edges[j], edges[j + 1]
        for i in 1:m
            A[i, j] = h * (kernel_fn(z[i], aj) + kernel_fn(z[i], bj)) / 2
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Internal: Simpson's rule
#
# Lean reference: SimpsonRule.lean
# simpsonAverage(f, I) = (f(I.a) + 4·f(I.midpoint) + f(I.b)) / 6
# Proven: simpsonAverage = 2/3·midpoint + 1/3·trapezoidal
#
# For a 2D kernel, integrate over source bin [aⱼ, bⱼ]:
#   ∫ K(zᵢ', z) dz ≈ h · (K(zᵢ', aⱼ) + 4·K(zᵢ', mⱼ) + K(zᵢ', bⱼ)) / 6
# ---------------------------------------------------------------------------

"""Simpson's rule: A[i,j] = h · (K(zᵢ, aⱼ) + 4K(zᵢ, mⱼ) + K(zᵢ, bⱼ)) / 6"""
function _simpson_discretise(kernel_fn, domain::ContinuousProjectionDomain)
    z = meshpoints(domain)  # midpoints mⱼ of each bin
    edges = bounds(domain)
    h = step_size(domain)
    m = length(z)
    A = zeros(m, m)
    @inbounds for j in 1:m
        aj, bj = edges[j], edges[j + 1]
        mj = z[j]  # midpoint = meshpoint
        for i in 1:m
            A[i, j] = h * (kernel_fn(z[i], aj) + 4 * kernel_fn(z[i], mj) + kernel_fn(z[i], bj)) / 6
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Internal: rectangular (two-domain) discretisation
#
# Rows index the target-domain midpoints (z_new); columns index the source
# domain (z). The quadrature weight is taken over the source domain, since the
# generator acts by integrating against the source variable.
# ---------------------------------------------------------------------------

function _midpoint_discretise(
        kernel_fn, tgt::ContinuousProjectionDomain,
        src::ContinuousProjectionDomain
    )
    zt = meshpoints(tgt)
    zs = meshpoints(src)
    h = step_size(src)
    A = zeros(length(zt), length(zs))
    @inbounds for j in eachindex(zs)
        for i in eachindex(zt)
            A[i, j] = h * kernel_fn(zt[i], zs[j])
        end
    end
    return A
end

function _trapezoidal_discretise(
        kernel_fn, tgt::ContinuousProjectionDomain,
        src::ContinuousProjectionDomain
    )
    zt = meshpoints(tgt)
    edges = bounds(src)
    h = step_size(src)
    A = zeros(length(zt), src.n_meshpoints)
    @inbounds for j in 1:src.n_meshpoints
        aj, bj = edges[j], edges[j + 1]
        for i in eachindex(zt)
            A[i, j] = h * (kernel_fn(zt[i], aj) + kernel_fn(zt[i], bj)) / 2
        end
    end
    return A
end

function _simpson_discretise(
        kernel_fn, tgt::ContinuousProjectionDomain,
        src::ContinuousProjectionDomain
    )
    zt = meshpoints(tgt)
    zs = meshpoints(src)
    edges = bounds(src)
    h = step_size(src)
    A = zeros(length(zt), length(zs))
    @inbounds for j in eachindex(zs)
        aj, bj = edges[j], edges[j + 1]
        mj = zs[j]
        for i in eachindex(zt)
            A[i, j] = h * (kernel_fn(zt[i], aj) + 4 * kernel_fn(zt[i], mj) + kernel_fn(zt[i], bj)) / 6
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Post-processing for positivity / column-stochastic normalisation
# ---------------------------------------------------------------------------

function _postprocess!(
        A::AbstractMatrix;
        ensure_nonneg::Bool = false,
        normalize_columns::Bool = false,
        normalize_rows::Union{Nothing, Bool} = nothing
    )
    if normalize_rows !== nothing
        Base.depwarn(
            "`normalize_rows` is deprecated (under `M[to, from]` it normalises columns); " *
                "use `normalize_columns` instead.",
            :left_kan_extension
        )
        normalize_columns = normalize_columns || normalize_rows
    end
    if ensure_nonneg
        @. A = max(A, 0.0)
    end
    if normalize_columns
        for j in axes(A, 2)
            s = sum(@view A[:, j])
            if s > 0
                A[:, j] ./= s
            end
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Piecewise-constant embedding (right_kan_extension)
# ---------------------------------------------------------------------------

"""
    right_kan_extension(A::AbstractMatrix, domain::ContinuousProjectionDomain)

Construct a piecewise-constant kernel density function from a matrix and domain.

Each bin ``j \\in \\{1, \\dots, m\\}`` covers the half-open interval
``B_j = [a_j, a_{j+1})`` (with ``a_j = z_{\\min} + (j - 1)h`` and the final bin closed at
``z_{\\max}``), clamped to ``\\{1, \\dots, m\\}`` outside ``[z_{\\min}, z_{\\max}]``:

``K_{\\mathrm{pw}}(z', z) = A_{ij} / h \\quad \\text{where } z \\in B_j,\\; z' \\in B_i``
"""
function right_kan_extension(A::AbstractMatrix, domain::ContinuousProjectionDomain)
    z_min = domain.lower
    h = step_size(domain)
    m_rows = size(A, 1)
    m_cols = size(A, 2)
    function piecewise_kernel(z_new, z)
        j = clamp(floor(Int, (z - z_min) / h) + 1, 1, m_cols)
        i = clamp(floor(Int, (z_new - z_min) / h) + 1, 1, m_rows)
        return A[i, j] / h
    end
    return piecewise_kernel
end
# (for the core package's `ContinuousDomain` the method is StructuredPopulationCore's, with the same result)
