"""
Time-lagged categorical projection models.

Provides functorial expansion of projection nets with time-delay structure:
states `S → S × {0,...,L}` (L+1 copies), transitions placed at assigned lag
offsets, plus identity shift transitions on the sub-diagonal.
"""

using StructuredPopulationCore: TimeLagStructure, expand_lag_matrix

"""
    lag_expand(pn::LabelledProjectionNet, lag_assignment::Dict{Symbol, Int})

Expand a `LabelledProjectionNet` with time-lag structure.

Each state `s` becomes `L+1` copies `s_lag0, s_lag1, ..., s_lagL`. Each transition
is placed at its assigned lag offset (default 0 = immediate). Identity shift
transitions `shift_s_lag{k}_to_{k+1}` are added on the sub-diagonal.

Returns a new `LabelledProjectionNet` with the expanded state and transition sets.
"""
function lag_expand(
        pn::LabelledProjectionNet,
        lag_assignment::Dict{Symbol, Int}
    )
    max_lag = maximum(values(lag_assignment); init = 0)
    max_lag > 0 || throw(ArgumentError("At least one lag must be > 0"))

    states_orig = sname(pn)
    n_s = length(states_orig)

    # Build expanded state names: s_lag0, s_lag1, ...
    expanded_states = Symbol[]
    for k in 0:max_lag
        for s in states_orig
            push!(expanded_states, Symbol(s, :_lag, k))
        end
    end

    expanded = LabelledProjectionNet()
    state_ids = Dict{Symbol, Int}()
    for s in expanded_states
        state_ids[s] = add_part!(expanded, :S; sname = s)
    end

    # Original transitions placed at their lag offset, preserving all source and
    # target incidences on the same transition.
    for t_idx in 1:n_transitions(pn)
        t_name = tname(pn, t_idx)
        lag_k = get(lag_assignment, t_name, 0)
        expanded_tname = lag_k == 0 ? Symbol(t_name, :_lag0) : Symbol(t_name, :_lag, lag_k)
        tid = add_part!(expanded, :T; tname = expanded_tname)

        for src_idx in sources(pn, t_idx)
            src_name = Symbol(sname(pn, src_idx), :_lag, lag_k)
            add_part!(expanded, :Src; src_t = tid, src_s = state_ids[src_name])
        end
        for tgt_idx in targets(pn, t_idx)
            tgt_name = Symbol(sname(pn, tgt_idx), :_lag, 0)
            add_part!(expanded, :Tgt; tgt_t = tid, tgt_s = state_ids[tgt_name])
        end
    end

    # Identity shift transitions: s_lag{k} → s_lag{k+1} for k = 0, ..., L-1
    for k in 0:(max_lag - 1)
        for s in states_orig
            src = Symbol(s, :_lag, k)
            tgt = Symbol(s, :_lag, k + 1)
            shift_name = Symbol(:shift_, s, :_lag, k, :_to_, k + 1)
            tid = add_part!(expanded, :T; tname = shift_name)
            add_part!(expanded, :Src; src_t = tid, src_s = state_ids[src])
            add_part!(expanded, :Tgt; tgt_t = tid, tgt_s = state_ids[tgt])
        end
    end

    return expanded
end

"""
    lag_expand(vnet::ValuedProjectionNet, lag_assignment::Dict{Symbol, Int})

Expand a `ValuedProjectionNet` with time-lag structure, preserving transition values.

Transitions are placed at their assigned lag offset, and identity shift transitions
(value = 1.0) are added on the sub-diagonal. The result can be materialized via
`to_matrix` to produce the `(L+1)n × (L+1)n` augmented projection matrix.
"""
function lag_expand(
        vnet::ValuedProjectionNet{T},
        lag_assignment::Dict{Symbol, Int}
    ) where {T}
    max_lag = maximum(values(lag_assignment); init = 0)
    max_lag > 0 || throw(ArgumentError("At least one lag must be > 0"))

    stages = stage_names(vnet)
    n = length(stages)

    # Build expanded stage names
    expanded_stages = Symbol[]
    for k in 0:max_lag
        for s in stages
            push!(expanded_stages, Symbol(s, :_lag, k))
        end
    end

    # Build expanded transitions with values
    expanded_transitions = Pair{Symbol, Vector{Pair{Pair{Symbol, Symbol}, T}}}[]

    for (t_name, entries) in vnet.transition_values
        lag_k = get(lag_assignment, t_name, 0)
        expanded_tname = lag_k == 0 ? Symbol(t_name, :_lag0) : Symbol(t_name, :_lag, lag_k)
        expanded_entries = Pair{Pair{Symbol, Symbol}, T}[]
        for ((from, to), val) in entries
            # Source from lag_k copy, target to lag_0 copy
            expanded_from = Symbol(from, :_lag, lag_k)
            expanded_to = Symbol(to, :_lag, 0)
            push!(expanded_entries, (expanded_from => expanded_to) => val)
        end
        push!(expanded_transitions, expanded_tname => expanded_entries)
    end

    # Identity shift transitions: value = 1.0
    for k in 0:(max_lag - 1)
        for s in stages
            src = Symbol(s, :_lag, k)
            tgt = Symbol(s, :_lag, k + 1)
            shift_name = Symbol(:shift_, s, :_lag, k, :_to_, k + 1)
            push!(expanded_transitions, shift_name => [(src => tgt) => one(T)])
        end
    end

    return ValuedProjectionNet(expanded_stages, expanded_transitions...)
end

"""
    lag_stratify(components::AbstractVector{<:AbstractMatrix},
                 dispersal::AbstractMatrix,
                 lag_structure::TimeLagStructure)

Combined time-lag and spatial stratification in `patch × lag × stage` state ordering.

Demographic transition components `[K_0, K_1, ..., K_L]` (top block row of the
lag-augmented operator) are spatially stratified by `dispersal` (`D ⊗ K_k`), while the
delay-shift memory registers remain strictly local to each patch (`I_p ⊗ S_shift`, i.e.,
`kron(I_p, I_m)` per shift step in `lag × patch × stage` ordering). This avoids
double-dispersing lagged transitions (`D^2 ⊗ F`) and guarantees exact permutation
similarity with stratify-then-lag:

``\\Pi \\cdot \\text{lag\\_stratify}([K_0, \\dots, K_L], D, L) \\cdot \\Pi^\\top = \\text{expand\\_lag\\_matrix}([\\text{stratify}(K_0, D), \\dots, \\text{stratify}(K_L, D)], L)``

preserving the entire spectrum (including for lossy dispersal matrices with ``\\rho(D) < 1``).
"""
function lag_stratify(
        components::AbstractVector{<:AbstractMatrix},
        dispersal::AbstractMatrix,
        lag_structure::TimeLagStructure
    )
    L = lag_structure.max_lag
    length(components) == L + 1 ||
        throw(ArgumentError("Expected $(L + 1) lag kernels, got $(length(components))"))
    m = size(components[1], 1)
    for (i, K) in enumerate(components)
        size(K) == (m, m) ||
            throw(DimensionMismatch("All lag kernels must be $m × $m; kernel $i is $(size(K))"))
    end
    size(dispersal, 1) == size(dispersal, 2) ||
        throw(DimensionMismatch("dispersal matrix must be square, got $(size(dispersal))"))

    p = size(dispersal, 1)
    T = promote_type(map(eltype, components)..., eltype(dispersal))
    n_lag = (L + 1) * m

    # Stratify demographic transition blocks (top block row of the lag matrix) by dispersal D.
    K_demo = zeros(T, n_lag, n_lag)
    for k in 0:L
        cols = (k * m + 1):((k + 1) * m)
        K_demo[1:m, cols] .= components[k + 1]
    end
    A = stratify(K_demo, dispersal)

    # Delay-shift memory registers use patch-local identity shifts (I_p ⊗ I_m per lag step),
    # NOT dispersal D, so historical states are remembered without re-dispersal.
    for s in 1:p
        base = (s - 1) * n_lag
        for k in 0:(L - 1)
            row_off = base + (k + 1) * m
            col_off = base + k * m
            for i in 1:m
                A[row_off + i, col_off + i] += one(T)
            end
        end
    end
    return A
end
