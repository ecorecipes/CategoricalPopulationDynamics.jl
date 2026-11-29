"""
Compositional spectral analysis, stratification, and measure-weighted lumping bridge
(Phase D Wave 2 — Bridge 2).

Connects `CategoricalPopulationDynamics` coarsening (`coarsen`), pullback stratification
(`StratificationResult`, `pullback_stratify`), and `ValuedProjectionNet` operators directly
to `ResilienceCore`'s `LumpingBound`, `CoarseningBound`, and factored `kronecker_spectrum`,
and provides an AD-compatible dominant eigenvalue routine (`dominant_eigenvalue` / `lambda`)
supporting `ForwardDiff.Dual` and arbitrary `Real` number types.
"""

# ---------------------------------------------------------------------------
# AD-compatible dominant eigenvalue & lambda methods on categorical nets
# ---------------------------------------------------------------------------

function _pure_scale_shift(A::AbstractMatrix{T}) where {T<:Real}
    # Estimate spectral scale from A^2 using only comparisons (which inspect primal values
    # on Dual numbers), yielding a pure Float64 shift α > 0 carrying zero AD partials.
    M = A * A
    m = zero(T)
    for x in M
        ax = abs(x)
        if ax > m
            m = ax
        end
    end
    m <= zero(T) && return 1.0
    α = 1.0
    while α * α < m && α < 1e75
        α *= 2.0
    end
    while α * α > 4.0 * m && α > 1e-75
        α *= 0.5
    end
    return α
end

function _shifted_power_eigenvector(B::AbstractMatrix{Te}, maxiter::Int, tol::Real) where {Te<:Real}
    n = size(B, 1)
    w = fill(inv(Te(n)), n)
    w_new = similar(w)
    for _ in 1:maxiter
        mul!(w_new, B, w)
        s = sum(w_new)
        if abs(s) > 1e-15
            w_new ./= s
        else
            idx = argmax(abs.(w_new))
            denom = w_new[idx]
            abs(denom) <= 1e-30 && break
            w_new ./= denom
        end
        diff = zero(Te)
        for i in 1:n
            d = abs(w_new[i] - w[i])
            if d > diff
                diff = d
            end
        end
        copyto!(w, w_new)
        diff < tol && break
    end
    return w
end

"""
    dominant_eigenvalue(A::AbstractMatrix; maxiter = 5000, tol = 1e-13)

Compute the dominant real eigenvalue of a square projection matrix `A`.

- For BLAS floating-point matrices (`Float32`, `Float64`, `ComplexF32`, `ComplexF64`) and
  integer/rational matrices, delegates to `LinearAlgebra.eigvals`.
- For non-BLAS `Real` element types such as `ForwardDiff.Dual`, custom dual numbers, or
  `BigFloat`, runs shifted power iteration on ``B = A + \\alpha I`` (so even periodic /
  imprimitive life-cycle matrices such as those from [`expand_stage`](@ref) have a strictly
  dominant eigenvalue) and evaluates the bi-orthogonal Rayleigh quotient
  ``\\frac{v^\\top B w}{v^\\top w} - \\alpha``. By stationarity of the Rayleigh quotient
  (Caswell's eigenvalue sensitivity identity), both value and forward-mode derivatives
  agree with exact analytical elasticities.
"""
function dominant_eigenvalue(A::AbstractMatrix{T};
                             maxiter::Int = 5000,
                             tol::Real = 1e-13) where {T}
    size(A, 1) == size(A, 2) || throw(DimensionMismatch(
        "dominant_eigenvalue requires a square matrix, got size $(size(A))"))
    n = size(A, 1)
    n > 0 || throw(ArgumentError("dominant_eigenvalue requires a non-empty matrix"))
    if T <: LinearAlgebra.BlasFloat
        return maximum(real.(eigvals(A)))
    elseif T <: Union{Integer, Rational}
        return maximum(real.(eigvals(Matrix{Float64}(A))))
    elseif T <: Real
        Te = float(T)
        n == 1 && return Te(A[1, 1])
        α = _pure_scale_shift(A)
        B = Matrix{Te}(A)
        for i in 1:n
            B[i, i] += α
        end
        w = _shifted_power_eigenvector(B, maxiter, tol)
        v = _shifted_power_eigenvector(Matrix{Te}(transpose(B)), maxiter, tol)
        vw = dot(v, w)
        if abs(vw) > 1e-15
            return dot(v, B * w) / vw - α
        else
            ww = dot(w, w)
            return dot(w, B * w) / ww - α
        end
    else
        return maximum(real.(eigvals(A)))
    end
end

"""
    lambda(vnet::ValuedProjectionNet)
    lambda(tpn::TypedProjectionNet)
    lambda(res::StratificationResult)

Dominant eigenvalue of a valued, typed, or pullback-stratified projection net via
[`dominant_eigenvalue`](@ref)`(to_matrix(x))`, supporting both BLAS floats and
forward-mode AD dual numbers (`ForwardDiff.Dual`).
"""
lambda(vnet::ValuedProjectionNet) = dominant_eigenvalue(to_matrix(vnet))
lambda(tpn::TypedProjectionNet) = dominant_eigenvalue(to_matrix(tpn))
lambda(res::StratificationResult) = dominant_eigenvalue(to_matrix(res))

# ---------------------------------------------------------------------------
# Bridge 2: FinFunction lumping bounds, CoarseningBound & PF coarsening
# ---------------------------------------------------------------------------

function _finfunction_to_groups(f::FinFunction)
    n_fine = length(dom(f))
    n_coarse = length(codom(f))
    n_fine > 0 || throw(ArgumentError("FinFunction domain must be non-empty"))
    n_coarse > 0 || throw(ArgumentError("FinFunction codomain must be non-empty"))
    groups = [Int[] for _ in 1:n_coarse]
    for i in 1:n_fine
        c = Int(f(i))
        (1 <= c <= n_coarse) || throw(ArgumentError(
            "FinFunction maps $i to $c outside codomain 1:$n_coarse"))
        push!(groups[c], i)
    end
    for (c, grp) in enumerate(groups)
        isempty(grp) && throw(ArgumentError(
            "FinFunction is not surjective: coarse fibre $c is empty"))
    end
    return groups
end

function _partition_to_finfunction(partition::AbstractVector{<:Integer})
    isempty(partition) && throw(ArgumentError("partition must be non-empty"))
    all(>=(1), partition) || throw(ArgumentError("partition entries must be positive integers"))
    n_coarse = Int(maximum(partition))
    return FinFunction(Int.(partition), n_coarse)
end

function _domains_to_finfunction(from::ContinuousProjectionDomain,
                                 to::ContinuousProjectionDomain)
    n_fine = from.n_meshpoints
    n_coarse = to.n_meshpoints
    n_fine % n_coarse == 0 || throw(ArgumentError(
        "n_fine ($n_fine) must be a multiple of n_coarse ($n_coarse)"))
    bins_per_coarse = n_fine ÷ n_coarse
    return FinFunction([((i - 1) ÷ bins_per_coarse) + 1 for i in 1:n_fine], n_coarse)
end

"""
    lumping_bound(A::AbstractMatrix, f::FinFunction, π = ones(size(A, 1)); p = 2, pf_tol = 1e-10) -> ResilienceCore.LumpingBound
    lumping_bound(A::AbstractMatrix, partition::AbstractVector{<:Integer}, π = ones(size(A, 1)); p = 2, pf_tol = 1e-10) -> ResilienceCore.LumpingBound
    lumping_bound(A::AbstractMatrix, from::ContinuousProjectionDomain, to::ContinuousProjectionDomain, π = ones(size(A, 1)); p = 2, pf_tol = 1e-10) -> ResilienceCore.LumpingBound

Convert the state-aggregation morphism `f : FinSet(n) → FinSet(m)` (or integer partition /
domain pair) into partition groups and call `ResilienceCore.lumping_error(A, groups, π; p, pf_tol)`.

The returned `ResilienceCore.LumpingBound` satisfies `lb.coarse_matrix ≈ coarsen(A, f, π)`
and reports exact spectral error (`lambda_error`), strong lumpability defect
(`kemeny_snell_defect`), Bauer–Fike perturbation bound (`bauer_fike_bound`), and
Perron–Frobenius invariance status (`exact_pf_invariant`).
"""
function lumping_bound(A::AbstractMatrix, f::FinFunction,
                       π::AbstractVector{<:Real} = ones(size(A, 1));
                       p::Real = 2, pf_tol::Real = 1e-10)
    _check_square_matrix(A)
    n_fine = length(dom(f))
    n_fine == size(A, 1) || throw(DimensionMismatch(
        "Matrix size $(size(A, 1)) does not match FinFunction domain $n_fine"))
    groups = _finfunction_to_groups(f)
    return ResilienceCore.lumping_error(A, groups, π; p = p, pf_tol = pf_tol)
end

function lumping_bound(A::AbstractMatrix, partition::AbstractVector{<:Integer},
                       π::AbstractVector{<:Real} = ones(size(A, 1));
                       p::Real = 2, pf_tol::Real = 1e-10)
    return lumping_bound(A, _partition_to_finfunction(partition), π; p = p, pf_tol = pf_tol)
end

function lumping_bound(A::AbstractMatrix,
                       from::ContinuousProjectionDomain,
                       to::ContinuousProjectionDomain,
                       π::AbstractVector{<:Real} = ones(size(A, 1));
                       p::Real = 2, pf_tol::Real = 1e-10)
    return lumping_bound(A, _domains_to_finfunction(from, to), π; p = p, pf_tol = pf_tol)
end

"""
    coarsen_with_bound(A::AbstractMatrix, f::FinFunction, π = ones(size(A, 1));
                       fine_model = :fine, coarse_model = :coarse,
                       metric = :tv, p = 1, pf_tol = 1e-10) -> NamedTuple
    coarsen_with_bound(A::AbstractMatrix, partition::AbstractVector{<:Integer}, π = ones(size(A, 1)); kwargs...) -> NamedTuple
    coarsen_with_bound(A::AbstractMatrix, from::ContinuousProjectionDomain, to::ContinuousProjectionDomain, π = ones(size(A, 1)); kwargs...) -> NamedTuple

Coarsen `A` along `f` with reference weights `π` and emit a Bridge 2/3 fidelity bundle:

- `matrix`: coarsened operator `coarsen(A, f, π)` (matching `lumping.coarse_matrix`)
- `lumping`: `ResilienceCore.LumpingBound` from [`lumping_bound`](@ref)
- `bound`: `ResilienceCore.CoarseningBound` from `ResilienceCore.coarsening_bound`, ready
  for downstream Bridge 3 consumption (e.g. `CategoricalDecisionAnalysis.with_error` and
  `ResilienceCore.derivation_ledger`).
"""
function coarsen_with_bound(A::AbstractMatrix, f::FinFunction,
                            π::AbstractVector{<:Real} = ones(size(A, 1));
                            fine_model::Symbol = :fine,
                            coarse_model::Symbol = :coarse,
                            metric::Symbol = :tv,
                            p::Real = 1,
                            pf_tol::Real = 1e-10)
    A_coarse = coarsen(A, f, π)
    lb = lumping_bound(A, f, π; p = p, pf_tol = pf_tol)
    cb = ResilienceCore.coarsening_bound(lb;
                                         fine_model = fine_model,
                                         coarse_model = coarse_model,
                                         metric = metric)
    return (matrix = A_coarse, lumping = lb, bound = cb)
end

function coarsen_with_bound(A::AbstractMatrix, partition::AbstractVector{<:Integer},
                            π::AbstractVector{<:Real} = ones(size(A, 1));
                            kwargs...)
    return coarsen_with_bound(A, _partition_to_finfunction(partition), π; kwargs...)
end

function coarsen_with_bound(A::AbstractMatrix,
                            from::ContinuousProjectionDomain,
                            to::ContinuousProjectionDomain,
                            π::AbstractVector{<:Real} = ones(size(A, 1));
                            kwargs...)
    return coarsen_with_bound(A, _domains_to_finfunction(from, to), π; kwargs...)
end

function _pf_right_eigenvector(A::AbstractMatrix)
    _check_square_matrix(A)
    n = size(A, 1)
    n > 0 || throw(ArgumentError("pf_coarsen requires a non-empty matrix"))
    A_mat = Matrix{Float64}(A)
    all(isfinite, A_mat) || throw(ArgumentError("A must contain only finite entries"))
    all(>=(0.0), A_mat) || throw(ArgumentError(
        "pf_coarsen requires a nonnegative matrix (Perron–Frobenius theorem)"))

    F = eigen(A_mat)
    idx = argmax(real.(F.values))
    λ = real(F.values[idx])
    (λ >= 0.0 && abs(imag(F.values[idx])) <= 1e-8 * max(1.0, λ)) || throw(ArgumentError(
        "A does not have a nonnegative real dominant eigenvalue, got $(F.values[idx])"))

    w = real.(F.vectors[:, idx])
    max_idx = argmax(abs.(w))
    if w[max_idx] < 0.0
        w = -w
    end
    scale = maximum(abs, w)
    scale > 0.0 || throw(ArgumentError("degenerate Perron–Frobenius eigenvector"))
    all(x -> x >= -1e-10 * scale, w) || throw(ArgumentError(
        "dominant right eigenvector of A is not nonnegative"))
    w = max.(w, 0.0)
    s = sum(w)
    s > 0.0 || throw(ArgumentError("Perron–Frobenius eigenvector has zero sum"))
    return w ./ s
end

"""
    pf_coarsen(A::AbstractMatrix, f::FinFunction;
               fine_model = :fine, coarse_model = :coarse,
               metric = :tv, p = 1, pf_tol = 1e-10) -> NamedTuple
    pf_coarsen(A::AbstractMatrix, partition::AbstractVector{<:Integer}; kwargs...) -> NamedTuple
    pf_coarsen(A::AbstractMatrix, from::ContinuousProjectionDomain, to::ContinuousProjectionDomain; kwargs...) -> NamedTuple

Compute the exact normalized right Perron–Frobenius eigenvector `π` of a nonnegative matrix
`A` and coarsen `A` along `f` via [`coarsen_with_bound`](@ref)`(A, f, π; ...)`.

Because `A π = λ π`, the coarsened operator `A_coarse = S A W_π` satisfies
`A_coarse (S π) = λ (S π)` and preserves the dominant eigenvalue exactly
(`lumping.exact_pf_invariant == true`, `lumping.lambda_error < 1e-12`).

Returns `(matrix, lumping, bound, weights)`.
"""
function pf_coarsen(A::AbstractMatrix, f::FinFunction;
                    fine_model::Symbol = :fine,
                    coarse_model::Symbol = :coarse,
                    metric::Symbol = :tv,
                    p::Real = 1,
                    pf_tol::Real = 1e-10)
    π = _pf_right_eigenvector(A)
    res = coarsen_with_bound(A, f, π;
                             fine_model = fine_model,
                             coarse_model = coarse_model,
                             metric = metric,
                             p = p,
                             pf_tol = pf_tol)
    return (matrix = res.matrix, lumping = res.lumping, bound = res.bound, weights = π)
end

function pf_coarsen(A::AbstractMatrix, partition::AbstractVector{<:Integer}; kwargs...)
    return pf_coarsen(A, _partition_to_finfunction(partition); kwargs...)
end

function pf_coarsen(A::AbstractMatrix,
                    from::ContinuousProjectionDomain,
                    to::ContinuousProjectionDomain; kwargs...)
    return pf_coarsen(A, _domains_to_finfunction(from, to); kwargs...)
end

# ---------------------------------------------------------------------------
# Bridge 2: Stratified spectra & pullback-vs-Kronecker verification
# ---------------------------------------------------------------------------

_sort_spectrum(vals::AbstractVector{ComplexF64}) =
    sort(vals; by = z -> (-real(z), -imag(z)))

function _spectrum_matching_distance(λ1::AbstractVector{ComplexF64},
                                     λ2::AbstractVector{ComplexF64})
    n = length(λ1)
    n == length(λ2) || throw(DimensionMismatch(
        "Spectra have different lengths: $n vs $(length(λ2))"))
    n == 0 && return 0.0
    if n <= 400
        # Sort all pairwise distances and greedily assign closest unmatched pairs.
        pairs = Vector{Tuple{Float64, Int, Int}}(undef, n * n)
        k = 0
        for i in 1:n, j in 1:n
            k += 1
            pairs[k] = (abs(λ1[i] - λ2[j]), i, j)
        end
        sort!(pairs; by = first)
        used1 = falses(n)
        used2 = falses(n)
        max_err = 0.0
        matched = 0
        for (d, i, j) in pairs
            if !used1[i] && !used2[j]
                used1[i] = true
                used2[j] = true
                d > max_err && (max_err = d)
                matched += 1
                matched == n && break
            end
        end
        return max_err
    else
        used2 = falses(n)
        max_err = 0.0
        for i in 1:n
            best_d = Inf
            best_j = 0
            for j in 1:n
                used2[j] && continue
                d = abs(λ1[i] - λ2[j])
                if d < best_d
                    best_d = d
                    best_j = j
                end
            end
            used2[best_j] = true
            best_d > max_err && (max_err = best_d)
        end
        return max_err
    end
end

"""
    stratified_spectrum(res::StratificationResult; continuous = false) -> NamedTuple
    stratified_spectrum(vnet::ValuedProjectionNet, D::AbstractMatrix; continuous = false) -> NamedTuple

Compute the spectrum, leading asymptotic growth rate, and resilience of a stratified model
using `ResilienceCore` conventions:

- For a [`StratificationResult`](@ref) `res`: evaluates the eigenvalues of `to_matrix(res)`
  and reports `growth_rate` (`ρ(A)` for discrete time, `α(A)` for continuous time),
  equilibrium `resilience` (`−log ρ(A)` or `−α(A)`), and projection damping resilience
  (`log(λ₁/|λ₂|)` or `Re λ₁ − Re λ₂`).
- For `(vnet, D)`: computes the exact factored spectrum directly via
  `ResilienceCore.kronecker_spectrum`, `ResilienceCore.stratified_growth_rate`, and
  `ResilienceCore.stratified_resilience` without forming the dense Kronecker matrix.
"""
function stratified_spectrum(res::StratificationResult; continuous::Bool = false)
    A = Matrix{Float64}(to_matrix(res))
    n = size(A, 1)
    if n == 0
        return (eigenvalues = ComplexF64[],
                growth_rate = NaN,
                resilience = NaN,
                projection_resilience = NaN,
                continuous = continuous,
                factors = res.factors,
                n_states = 0)
    end
    evals = _sort_spectrum(ComplexF64.(eigvals(A)))
    if continuous
        gr = ResilienceCore.growth_rate(ResilienceCore.Generator(A))
        res_eq = ResilienceCore.resilience(ResilienceCore.ContinuousJacobian(A))
        res_proj = ResilienceCore.resilience(ResilienceCore.Generator(A))
    else
        gr = ResilienceCore.growth_rate(ResilienceCore.ProjectionMatrix(A))
        res_eq = ResilienceCore.resilience(ResilienceCore.DiscreteJacobian(A))
        res_proj = ResilienceCore.resilience(ResilienceCore.ProjectionMatrix(A))
    end
    return (eigenvalues = evals,
            growth_rate = gr,
            resilience = res_eq,
            projection_resilience = res_proj,
            continuous = continuous,
            factors = res.factors,
            n_states = n)
end

function stratified_spectrum(vnet::ValuedProjectionNet, D::AbstractMatrix;
                             continuous::Bool = false)
    A_local = Matrix{Float64}(to_matrix(vnet))
    D_mat = Matrix{Float64}(D)
    evals = _sort_spectrum(ResilienceCore.kronecker_spectrum(A_local, D_mat; continuous = continuous))
    gr = ResilienceCore.stratified_growth_rate(A_local, D_mat; continuous = continuous)
    res_eq = ResilienceCore.stratified_resilience(A_local, D_mat; continuous = continuous)
    return (eigenvalues = evals,
            growth_rate = gr,
            resilience = res_eq,
            continuous = continuous,
            n_states = size(A_local, 1) * size(D_mat, 1))
end

"""
    kronecker_check(vnet::ValuedProjectionNet, D::AbstractMatrix;
                    strata = nothing, tol = 1e-11) -> NamedTuple

Verify compositional spectral equivalence between Catlab pullback stratification and
`ResilienceCore.kronecker_spectrum`:

1. Types `vnet` and a spatial `patch_network(strata, B; coupling = Dict(:transition => D))`
   over the single-stage, single-transition type net `B`.
2. Computes the genuine Catlab pullback `res = pullback_stratify(tpn_model, tpn_patch)`.
3. Checks that `eigvals(to_matrix(res))` matches
   `ResilienceCore.kronecker_spectrum(to_matrix(vnet), D)` within `tol` (default `1e-11`),
   and checks exact matrix agreement `to_matrix(res) ≈ kron(D, to_matrix(vnet))`.

Returns a `NamedTuple` with `(passed, max_error, matrix_error, growth_rate_error,
pullback_eigenvalues, kronecker_eigenvalues, stratification, tol)`.
"""
function kronecker_check(vnet::ValuedProjectionNet, D::AbstractMatrix;
                         strata::Union{Nothing, AbstractVector{Symbol}} = nothing,
                         tol::Real = 1e-11)
    size(D, 1) == size(D, 2) || throw(DimensionMismatch(
        "D must be a square matrix, got size $(size(D))"))
    k = size(D, 1)
    k > 0 || throw(ArgumentError("D must be non-empty"))
    strata_names = strata === nothing ? [Symbol(:patch_, i) for i in 1:k] : collect(Symbol, strata)
    length(strata_names) == k || throw(DimensionMismatch(
        "length(strata) = $(length(strata_names)) must match size(D, 1) = $k"))

    B = LabelledProjectionNet([:stage], :transition => (:stage => :stage))
    t_types = Dict{Symbol, Symbol}(tn => :transition for tn in transition_names(vnet))
    tpn_model = typed_projection_net(vnet, B; transition_types = t_types)
    tpn_patch = patch_network(strata_names, B; coupling = Dict(:transition => D))
    res = pullback_stratify(tpn_model, tpn_patch; name_a = :demography, name_b = :patches)

    A_local = Matrix{Float64}(to_matrix(vnet))
    D_mat = Matrix{Float64}(D)
    A_pullback = Matrix{Float64}(to_matrix(res))

    pb_evals = _sort_spectrum(ComplexF64.(eigvals(A_pullback)))
    kr_evals = _sort_spectrum(ResilienceCore.kronecker_spectrum(A_local, D_mat; continuous = false))

    max_err = _spectrum_matching_distance(pb_evals, kr_evals)
    mat_err = isempty(A_pullback) ? 0.0 : maximum(abs, A_pullback .- kron(D_mat, A_local))
    gr_pb = isempty(pb_evals) ? 0.0 : maximum(abs, pb_evals)
    gr_kr = isempty(A_local) ? 0.0 : ResilienceCore.stratified_growth_rate(A_local, D_mat; continuous = false)
    gr_err = abs(gr_pb - gr_kr)

    return (passed = max_err <= tol,
            max_error = max_err,
            matrix_error = mat_err,
            growth_rate_error = gr_err,
            pullback_eigenvalues = pb_evals,
            kronecker_eigenvalues = kr_evals,
            stratification = res,
            tol = Float64(tol))
end
