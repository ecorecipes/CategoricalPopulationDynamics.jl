"""
Coarsening: pushforward / state-aggregation of transition matrices along bin-aggregation maps.

Supports both uniform fibre-averaging (`coarsen(A, f)`) and measure-weighted functorial
coarsening (`coarsen(A, f, weights)` or `coarsen(A, f; weights=π)`).
"""

function _check_square_matrix(A::AbstractMatrix)
    return size(A, 1) == size(A, 2) || throw(
        DimensionMismatch(
            "coarsen expects a square matrix, got size $(size(A))"
        )
    )
end

function _validate_weights(weights::AbstractVector, n_fine::Int)
    length(weights) == n_fine || throw(
        DimensionMismatch(
            "weights length $(length(weights)) does not match fine state count $n_fine"
        )
    )
    return all(>=(0), weights) || throw(ArgumentError("coarsening weights must be non-negative"))
end

"""
    coarsen(A::AbstractMatrix, f::FinFunction; weights=nothing)
    coarsen(A::AbstractMatrix, f::FinFunction, weights::AbstractVector)
    coarsen(A::AbstractMatrix, partition::AbstractVector{<:Integer}; weights=nothing)
    coarsen(A::AbstractMatrix, partition::AbstractVector{<:Integer}, weights::AbstractVector)

Coarsen an `n_fine × n_fine` transition matrix `A` along a map
`f: FinSet(n_fine) → FinSet(n_coarse)` (or integer partition vector mapping each fine
index `1:n_fine` to a coarse index `1:n_coarse`).

- **Uniform (`weights = nothing`)**: averages columns uniformly within each fibre
  `f⁻¹(c)`. This matches uniform within-bin density, **but is NOT functorial under
  composition when fibres have unequal sizes** (because uniform weights on the fine space
  push forward to fibre-size weights, not uniform weights, on the intermediate space).
- **Measure-weighted (`weights = π`)**: uses the conditional-expectation prolongation
  `Q_{f,π}[j, c] = π[j] / ∑_{k ∈ f⁻¹(c)} π[k]`, yielding `R_{f,π}(A) = P_f A Q_{f,π}`.
  This is **strictly functorial** in the category of measure-equipped finite sets:
  with pushforward weights `(f_* π)[c] = ∑_{j ∈ f⁻¹(c)} π[j]`,
  `coarsen(coarsen(A, f, π), g, f_* π) == coarsen(A, g ∘ f, π)` even for unequal fibre
  sizes. Moreover, when `π` is the positive right Perron–Frobenius eigenvector of `A`
  (`A π = λ π`), `coarsen(A, f, π)` preserves the dominant eigenvalue `λ` **exactly**
  with right eigenvector `f_* π`.
"""
function coarsen(
        A::AbstractMatrix, f::FinFunction;
        weights::Union{Nothing, AbstractVector} = nothing
    )
    _check_square_matrix(A)
    n_fine = length(dom(f))
    n_coarse = length(codom(f))
    n_fine == size(A, 1) || throw(
        DimensionMismatch(
            "Matrix size $(size(A, 1)) does not match FinFunction domain $n_fine"
        )
    )

    if weights === nothing
        fibre_sizes = zeros(Int, n_coarse)
        for i in 1:n_fine
            fibre_sizes[f(i)] += 1
        end

        A_coarse = zeros(float(eltype(A)), n_coarse, n_coarse)
        for j_fine in 1:n_fine
            c_j = f(j_fine)
            inv_sz = 1.0 / fibre_sizes[c_j]
            for i_fine in 1:n_fine
                c_i = f(i_fine)
                A_coarse[c_i, c_j] += A[i_fine, j_fine] * inv_sz
            end
        end
        return A_coarse
    end

    _validate_weights(weights, n_fine)
    T = float(promote_type(eltype(A), eltype(weights)))
    fibre_weights = zeros(T, n_coarse)
    for i in 1:n_fine
        fibre_weights[f(i)] += weights[i]
    end

    A_coarse = zeros(T, n_coarse, n_coarse)
    for j_fine in 1:n_fine
        c_j = f(j_fine)
        fw = fibre_weights[c_j]
        fw > 0 || continue
        w_rel = weights[j_fine] / fw
        iszero(w_rel) && continue
        for i_fine in 1:n_fine
            c_i = f(i_fine)
            A_coarse[c_i, c_j] += A[i_fine, j_fine] * w_rel
        end
    end
    return A_coarse
end

coarsen(A::AbstractMatrix, f::FinFunction, weights::AbstractVector) =
    coarsen(A, f; weights = weights)

function coarsen(
        A::AbstractMatrix, partition::AbstractVector{<:Integer};
        weights::Union{Nothing, AbstractVector} = nothing
    )
    _check_square_matrix(A)
    isempty(partition) && throw(ArgumentError("partition must be non-empty"))
    n_fine = length(partition)
    n_fine == size(A, 1) || throw(
        DimensionMismatch(
            "Matrix size $(size(A, 1)) does not match partition length $n_fine"
        )
    )
    all(>=(1), partition) || throw(ArgumentError("partition entries must be positive integers"))
    n_coarse = Int(maximum(partition))
    f = FinFunction(Int.(partition), n_coarse)
    return coarsen(A, f; weights = weights)
end

coarsen(A::AbstractMatrix, partition::AbstractVector{<:Integer}, weights::AbstractVector) =
    coarsen(A, partition; weights = weights)

"""
    coarsen(A::AbstractMatrix, from::ContinuousProjectionDomain, to::ContinuousProjectionDomain; weights=nothing)
    coarsen(A::AbstractMatrix, from::ContinuousProjectionDomain, to::ContinuousProjectionDomain, weights::AbstractVector)

Coarsen a transition matrix from a fine domain to a coarser domain.
Constructs the `FinFunction` internally from the domain pair (all fibres have equal size
`n_fine ÷ n_coarse`). Optional `weights` specifies the fine-grid reference measure.
"""
function coarsen(
        A::AbstractMatrix,
        from::ContinuousProjectionDomain,
        to::ContinuousProjectionDomain;
        weights::Union{Nothing, AbstractVector} = nothing
    )
    _check_square_matrix(A)
    n_fine = from.n_meshpoints
    n_coarse = to.n_meshpoints
    n_fine == size(A, 1) || throw(
        DimensionMismatch(
            "Matrix size $(size(A, 1)) does not match from_domain meshpoints $n_fine"
        )
    )
    n_fine % n_coarse == 0 || throw(
        ArgumentError(
            "n_fine ($n_fine) must be a multiple of n_coarse ($n_coarse)"
        )
    )
    bins_per_coarse = n_fine ÷ n_coarse

    f = FinFunction(
        [((i - 1) ÷ bins_per_coarse) + 1 for i in 1:n_fine],
        n_coarse
    )
    return coarsen(A, f; weights = weights)
end

coarsen(
    A::AbstractMatrix,
    from::ContinuousProjectionDomain,
    to::ContinuousProjectionDomain,
    weights::AbstractVector
) =
    coarsen(A, from, to; weights = weights)
# (for a pair of the core package's `ContinuousDomain`s the method is StructuredPopulationCore's,
# with the same result)
