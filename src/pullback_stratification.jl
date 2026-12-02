"""
True categorical stratification via Catlab pullbacks in the slice category
``\\mathbf{ProjectionNet} / B``.

A typed projection net consists of a [`LabelledProjectionNet`](@ref) equipped with a
natural ACSet homomorphism ``\\tau : U(X) \\to U(B)`` into a shared type net ``B``,
together with numeric weights and process names on every elementary transition.
Stratifying two models ``(X, \\tau_X)`` and ``(Y, \\tau_Y)`` over the same type net ``B``
computes the genuine Catlab pullback ``X \\times_B Y`` in `C-Set`, multiplies paired
transition weights, and preserves the composed typing morphism
``\\tau_{X \\times_B Y} : U(X \\times_B Y) \\to U(B)`` so pullbacks iterate arbitrarily
(e.g., `Stage ×_B Patch ×_B Season`) and support non-Cartesian multi-type schemas
(e.g., host stages stratified over spatial patches sharing a single environmental pool).
"""

# ---------------------------------------------------------------------------
# Forgetful functor: LabelledProjectionNet -> ProjectionNet
# ---------------------------------------------------------------------------

"""
    unlabel(pn::LabelledProjectionNet) -> ProjectionNet

Forgetful functor stripping the `sname` and `tname` attributes from a
[`LabelledProjectionNet`](@ref) while preserving all states (`S`), transitions (`T`),
input arcs (`Src`), and output arcs (`Tgt`) in identical part order.

Stripping labels allows `Catlab.CategoricalAlgebra.pullback` to operate directly in
`C-Set` over [`SchProjectionNet`](@ref) without attribute collisions.
"""
function unlabel(pn::LabelledProjectionNet)
    out = ProjectionNet()
    add_parts!(out, :S, nparts(pn, :S))
    add_parts!(out, :T, nparts(pn, :T))
    for i in parts(pn, :Src)
        add_part!(out, :Src; src_t = subpart(pn, i, :src_t), src_s = subpart(pn, i, :src_s))
    end
    for i in parts(pn, :Tgt)
        add_part!(out, :Tgt; tgt_t = subpart(pn, i, :tgt_t), tgt_s = subpart(pn, i, :tgt_s))
    end
    return out
end

unlabel(pn::ProjectionNet) = pn

# Internal Catlab 0.17 ACSetCategory helpers for ProjectionNet.
_pnet_cat(pn::ProjectionNet) = infer_acset_cat(pn)
_pnet_compose(cat, f::ACSetTransformation, g::ACSetTransformation) =
    Catlab.compose[cat](f, g)
_pnet_pullback(cat, f::ACSetTransformation, g::ACSetTransformation) =
    Catlab.CategoricalAlgebra.pullback[cat](f, g)

# ---------------------------------------------------------------------------
# TypedProjectionNet
# ---------------------------------------------------------------------------

"""
    TypedProjectionNet{T<:Real}

An object in the slice category ``\\mathbf{ProjectionNet} / B`` carrying numeric
transition weights and process names.

# Fields
- `net::LabelledProjectionNet`: Domain projection net (labelled states and transitions)
- `type_net::LabelledProjectionNet`: Shared type net ``B`` defining state and transition types
- `type_map::ACSetTransformation`: Natural ACSet homomorphism ``U(\\text{net}) \\to U(B)``
- `weights::Vector{T}`: Numeric weight for each transition part `1:n_transitions(net)`
- `process_names::Vector{Symbol}`: Process name for each transition part `1:n_transitions(net)`
"""
struct TypedProjectionNet{T <: Real}
    net::LabelledProjectionNet
    type_net::LabelledProjectionNet
    type_map::ACSetTransformation
    weights::Vector{T}
    process_names::Vector{Symbol}

    function TypedProjectionNet{T}(
            net::LabelledProjectionNet,
            type_net::LabelledProjectionNet,
            type_map::ACSetTransformation,
            weights::AbstractVector{T},
            process_names::AbstractVector{Symbol}
        ) where {T <: Real}
        nt = n_transitions(net)
        length(weights) == nt || throw(
            DimensionMismatch(
                "weights length ($(length(weights))) must match n_transitions(net) ($nt)"
            )
        )
        length(process_names) == nt || throw(
            DimensionMismatch(
                "process_names length ($(length(process_names))) must match n_transitions(net) ($nt)"
            )
        )
        dom(type_map) == unlabel(net) || throw(
            ArgumentError(
                "dom(type_map) must equal unlabel(net)"
            )
        )
        codom(type_map) == unlabel(type_net) || throw(
            ArgumentError(
                "codom(type_map) must equal unlabel(type_net)"
            )
        )
        is_natural(type_map) || throw(
            ArgumentError(
                "type_map must be a natural ACSetTransformation"
            )
        )
        return new{T}(net, type_net, type_map, collect(T, weights), collect(Symbol, process_names))
    end
end

function TypedProjectionNet(
        net::LabelledProjectionNet,
        type_net::LabelledProjectionNet,
        type_map::ACSetTransformation,
        weights::AbstractVector{T},
        process_names::AbstractVector{Symbol}
    ) where {T <: Real}
    return TypedProjectionNet{T}(net, type_net, type_map, weights, process_names)
end

function Base.show(io::IO, tpn::TypedProjectionNet{T}) where {T}
    return print(
        io, "TypedProjectionNet{$T}(",
        n_states(tpn.net), " states, ",
        n_transitions(tpn.net), " transitions; type_net=",
        n_states(tpn.type_net), "×", n_transitions(tpn.type_net), ")"
    )
end

# ---------------------------------------------------------------------------
# Typing morphism resolution helpers
# ---------------------------------------------------------------------------

function _type_state_index(type_net::LabelledProjectionNet)
    idx = Dict{Symbol, Int}()
    for s in 1:n_states(type_net)
        sn = sname(type_net, s)
        haskey(idx, sn) && throw(
            ArgumentError(
                "type_net has duplicate state name :$sn"
            )
        )
        idx[sn] = s
    end
    return idx
end

function _resolve_single_state_type(
        val, type_state_idx::Dict{Symbol, Int},
        type_net::LabelledProjectionNet, label::Symbol
    )
    if val isa Symbol
        haskey(type_state_idx, val) || throw(
            ArgumentError(
                "Unknown state type :$val for state :$label (available: $(sname(type_net)))"
            )
        )
        return type_state_idx[val]
    elseif val isa Integer
        1 <= val <= n_states(type_net) || throw(
            ArgumentError(
                "State type index $val out of range 1:$(n_states(type_net)) for state :$label"
            )
        )
        return Int(val)
    else
        throw(
            ArgumentError(
                "State type for :$label must be a Symbol or Int, got $(typeof(val))"
            )
        )
    end
end

function _resolve_state_types(
        state_names_list::AbstractVector{Symbol},
        type_net::LabelledProjectionNet,
        state_types
    )
    nS = length(state_names_list)
    n_type_S = n_states(type_net)
    n_type_S > 0 || throw(ArgumentError("type_net must have at least one state"))
    type_state_idx = _type_state_index(type_net)

    if state_types === nothing
        if n_type_S == 1
            return fill(1, nS)
        else
            return Int[
                haskey(type_state_idx, sn) ? type_state_idx[sn] :
                    throw(
                        ArgumentError(
                            "Cannot infer state type for :$sn with multi-state type_net " *
                            "$(sname(type_net)); pass `state_types` explicitly"
                        )
                    )
                    for sn in state_names_list
            ]
        end
    elseif state_types isa AbstractVector
        length(state_types) == nS || throw(
            DimensionMismatch(
                "state_types length ($(length(state_types))) must match number of states ($nS)"
            )
        )
        return Int[
            _resolve_single_state_type(state_types[i], type_state_idx, type_net, state_names_list[i])
                for i in 1:nS
        ]
    elseif state_types isa AbstractDict
        S_map = Vector{Int}(undef, nS)
        for (i, sn) in enumerate(state_names_list)
            if haskey(state_types, i)
                S_map[i] = _resolve_single_state_type(state_types[i], type_state_idx, type_net, sn)
            elseif haskey(state_types, sn)
                S_map[i] = _resolve_single_state_type(state_types[sn], type_state_idx, type_net, sn)
            elseif n_type_S == 1
                S_map[i] = 1
            elseif haskey(type_state_idx, sn)
                S_map[i] = type_state_idx[sn]
            else
                throw(
                    ArgumentError(
                        "Missing state type for :$sn in state_types (type_net states: $(sname(type_net)))"
                    )
                )
            end
        end
        return S_map
    elseif state_types isa Function
        return Int[
            _resolve_single_state_type(state_types(sn), type_state_idx, type_net, sn)
                for sn in state_names_list
        ]
    else
        throw(
            ArgumentError(
                "Unsupported state_types specification of type $(typeof(state_types))"
            )
        )
    end
end

function _resolve_single_transition_type(
        val, pn::LabelledProjectionNet, t::Int,
        S_map::Vector{Int},
        type_net::LabelledProjectionNet,
        type_trans_by_name::Dict{Symbol, Vector{Int}}
    )
    tn = tname(pn, t)
    if val isa Integer
        1 <= val <= n_transitions(type_net) || throw(
            ArgumentError(
                "Transition type index $val out of range 1:$(n_transitions(type_net)) for transition #$t (:$tn)"
            )
        )
        return Int(val)
    elseif val isa Symbol
        cands = get(type_trans_by_name, val, Int[])
        isempty(cands) && throw(
            ArgumentError(
                "Unknown transition type :$val for transition #$t (:$tn); " *
                    "available type transitions: $(tname(type_net))"
            )
        )
        length(cands) == 1 && return cands[1]
        # Disambiguate overloaded transition names in type_net via source/target state types
        src_types = Set(S_map[s] for s in sources(pn, t))
        tgt_types = Set(S_map[s] for s in targets(pn, t))
        matched = Int[
            c for c in cands
                if issubset(src_types, Set(sources(type_net, c))) &&
                issubset(tgt_types, Set(targets(type_net, c)))
        ]
        length(matched) == 1 && return matched[1]
        throw(
            ArgumentError(
                "Ambiguous transition type :$val for transition #$t (:$tn) in type_net"
            )
        )
    else
        throw(
            ArgumentError(
                "Transition type for #$t (:$tn) must be a Symbol or Int, got $(typeof(val))"
            )
        )
    end
end

function _resolve_transition_types(
        pn::LabelledProjectionNet,
        S_map::Vector{Int},
        type_net::LabelledProjectionNet,
        transition_types
    )
    nT = n_transitions(pn)
    type_trans_by_name = Dict{Symbol, Vector{Int}}()
    for tid in 1:n_transitions(type_net)
        push!(get!(type_trans_by_name, tname(type_net, tid), Int[]), tid)
    end

    if transition_types === nothing
        return Int[
            _resolve_single_transition_type(tname(pn, t), pn, t, S_map, type_net, type_trans_by_name)
                for t in 1:nT
        ]
    elseif transition_types isa AbstractVector
        length(transition_types) == nT || throw(
            DimensionMismatch(
                "transition_types length ($(length(transition_types))) must match n_transitions(net) ($nT)"
            )
        )
        return Int[
            _resolve_single_transition_type(transition_types[t], pn, t, S_map, type_net, type_trans_by_name)
                for t in 1:nT
        ]
    elseif transition_types isa AbstractDict
        T_map = Vector{Int}(undef, nT)
        for t in 1:nT
            tn = tname(pn, t)
            spec = if haskey(transition_types, t)
                transition_types[t]
            elseif haskey(transition_types, tn)
                transition_types[tn]
            elseif haskey(type_trans_by_name, tn)
                tn
            else
                throw(
                    ArgumentError(
                        "Missing transition type for #$t (:$tn) in transition_types " *
                            "(available type transitions: $(tname(type_net)))"
                    )
                )
            end
            T_map[t] = _resolve_single_transition_type(spec, pn, t, S_map, type_net, type_trans_by_name)
        end
        return T_map
    elseif transition_types isa Function
        return Int[
            _resolve_single_transition_type(transition_types(tname(pn, t)), pn, t, S_map, type_net, type_trans_by_name)
                for t in 1:nT
        ]
    else
        throw(
            ArgumentError(
                "Unsupported transition_types specification of type $(typeof(transition_types))"
            )
        )
    end
end

function _build_type_map(
        pn::LabelledProjectionNet,
        type_net::LabelledProjectionNet;
        state_types = nothing,
        transition_types = nothing
    )
    S_map = _resolve_state_types(sname(pn), type_net, state_types)
    T_map = _resolve_transition_types(pn, S_map, type_net, transition_types)

    u_pn = unlabel(pn)
    u_type = unlabel(type_net)

    # Infer Src arc map from matching (src_t, src_s) incidences in type_net
    nSrc = nparts(u_pn, :Src)
    Src_map = Vector{Int}(undef, nSrc)
    src_cursor = Dict{Tuple{Int, Int}, Int}()
    for e in 1:nSrc
        t = subpart(u_pn, e, :src_t)
        s = subpart(u_pn, e, :src_s)
        tt = T_map[t]
        ts = S_map[s]
        matches = Int[et for et in incident(u_type, tt, :src_t) if subpart(u_type, et, :src_s) == ts]
        if isempty(matches)
            expected = [sname(type_net, st) for st in sources(type_net, tt)]
            throw(
                ArgumentError(
                    "Transition #$t (:$(tname(pn, t))) has source state :$(sname(pn, s)) " *
                        "(typed as :$(sname(type_net, ts))), which does not match any source state " *
                        "of type transition :$(tname(type_net, tt)) (expected: $expected)"
                )
            )
        end
        k = get(src_cursor, (t, ts), 0) + 1
        src_cursor[(t, ts)] = k
        Src_map[e] = matches[mod1(k, length(matches))]
    end

    # Infer Tgt arc map from matching (tgt_t, tgt_s) incidences in type_net
    nTgt = nparts(u_pn, :Tgt)
    Tgt_map = Vector{Int}(undef, nTgt)
    tgt_cursor = Dict{Tuple{Int, Int}, Int}()
    for e in 1:nTgt
        t = subpart(u_pn, e, :tgt_t)
        s = subpart(u_pn, e, :tgt_s)
        tt = T_map[t]
        ts = S_map[s]
        matches = Int[et for et in incident(u_type, tt, :tgt_t) if subpart(u_type, et, :tgt_s) == ts]
        if isempty(matches)
            expected = [sname(type_net, st) for st in targets(type_net, tt)]
            throw(
                ArgumentError(
                    "Transition #$t (:$(tname(pn, t))) has target state :$(sname(pn, s)) " *
                        "(typed as :$(sname(type_net, ts))), which does not match any target state " *
                        "of type transition :$(tname(type_net, tt)) (expected: $expected)"
                )
            )
        end
        k = get(tgt_cursor, (t, ts), 0) + 1
        tgt_cursor[(t, ts)] = k
        Tgt_map[e] = matches[mod1(k, length(matches))]
    end

    type_map = ACSetTransformation(u_pn, u_type; S = S_map, T = T_map, Src = Src_map, Tgt = Tgt_map)
    is_natural(type_map) || throw(
        ArgumentError(
            "Constructed typing morphism failed naturality check"
        )
    )
    return type_map
end

# ---------------------------------------------------------------------------
# Constructors: typed_projection_net
# ---------------------------------------------------------------------------

"""
    typed_projection_net(pn::LabelledProjectionNet, type_net::LabelledProjectionNet;
                         state_types = nothing, transition_types = nothing,
                         weights = ones(Float64, n_transitions(pn)),
                         process_names = copy(tname(pn))) -> TypedProjectionNet

Type a [`LabelledProjectionNet`](@ref) over `type_net`, constructing the natural
`ACSetTransformation` from `unlabel(pn)` to `unlabel(type_net)` and automatically
inferring the `Src` and `Tgt` arc components.

- If `state_types === nothing` and `type_net` has a single state, every state in `pn`
  maps to it; otherwise state names are matched to `sname(type_net)`.
- If `transition_types === nothing`, each transition's name is matched to `tname(type_net)`.
- Both `state_types` and `transition_types` accept a `Dict`, a `Vector` of symbols or
  indices, or a mapping function.
- Throws `ArgumentError` if a transition's source or target state types do not match
  its assigned type transition in `type_net`.
"""
function typed_projection_net(
        pn::LabelledProjectionNet,
        type_net::LabelledProjectionNet;
        state_types = nothing,
        transition_types = nothing,
        weights::AbstractVector{<:Real} = ones(Float64, n_transitions(pn)),
        process_names::AbstractVector{Symbol} = copy(tname(pn))
    )
    type_map = _build_type_map(
        pn, type_net;
        state_types = state_types, transition_types = transition_types
    )
    T = eltype(weights)
    return TypedProjectionNet{T}(pn, type_net, type_map, weights, process_names)
end

"""
    typed_projection_net(vnet::ValuedProjectionNet, type_net::LabelledProjectionNet;
                         state_types = nothing, transition_types = nothing) -> TypedProjectionNet

Type a [`ValuedProjectionNet`](@ref) over `type_net`, preserving its exact multi-stage,
multi-transition topology, numeric weights, and process names.
"""
function typed_projection_net(
        vnet::ValuedProjectionNet{T},
        type_net::LabelledProjectionNet;
        state_types = nothing,
        transition_types = nothing
    ) where {T}
    weights = T[]
    pnames = Symbol[]
    for tn in sort!(collect(keys(vnet.transition_values)))
        for (_, val) in vnet.transition_values[tn]
            push!(weights, val)
            push!(pnames, tn)
        end
    end
    return typed_projection_net(
        vnet.net, type_net;
        state_types = state_types,
        transition_types = transition_types,
        weights = weights,
        process_names = pnames
    )
end

# ---------------------------------------------------------------------------
# Canonical Ecological Stratum Factor Builders
# ---------------------------------------------------------------------------

"""
    stratum_network(strata::AbstractVector{Symbol}, type_net::LabelledProjectionNet;
                    coupling = Dict{Symbol,Any}(),
                    state_types = nothing) -> TypedProjectionNet

Build a general stratum network typed over an arbitrary (possibly multi-type) `type_net`.

Each stratum in `strata` is assigned a state type in `type_net` via `state_types`
(default: the unique state when `type_net` has 1 state, or matching `sname(type_net)`).
For each transition type `t` in `type_net` from state type `A` to state type `B`:
- If `t` is present in `coupling`:
  - A matrix `C` of size `(|strata_B|, |strata_A|)` creates weighted transitions
    `s_from => s_to` with weight `C[jt, jf]` for all nonzero entries.
  - A vector applies when one side has a single stratum.
  - A dictionary or list of `(s_from => s_to) => w` pairs specifies sparse weighted edges.
  - A scalar scales the default coupling pattern.
- If `t` is absent from `coupling`:
  - When `A == B`, identity self-transitions `s => s` with weight `1.0` are added.
  - When `A != B`, complete bipartite transitions `s_from => s_to` with weight `1.0` are added.
"""
function stratum_network(
        strata::AbstractVector{Symbol},
        type_net::LabelledProjectionNet;
        coupling::AbstractDict = Dict{Symbol, Any}(),
        state_types = nothing
    )
    isempty(strata) && throw(ArgumentError("at least one stratum is required"))
    allunique(strata) || throw(ArgumentError("strata must be distinct, got $(strata)"))
    n_states(type_net) > 0 || throw(ArgumentError("type_net must have at least one state"))

    valid_tnames = Set(tname(type_net))
    for k in keys(coupling)
        k in valid_tnames || throw(
            ArgumentError(
                "coupling given for unknown type transition :$k (available: $(tname(type_net)))"
            )
        )
    end

    strata_vec = collect(Symbol, strata)
    S_map = _resolve_state_types(strata_vec, type_net, state_types)

    pn = LabelledProjectionNet()
    stratum_id = Dict{Symbol, Int}()
    for s in strata_vec
        stratum_id[s] = add_part!(pn, :S; sname = s)
    end

    # Group strata by their type state index, preserving input order
    strata_by_type = Dict{Int, Vector{Symbol}}(ts => Symbol[] for ts in 1:n_states(type_net))
    for (s, ts) in zip(strata_vec, S_map)
        push!(strata_by_type[ts], s)
    end

    weights_raw = Real[]
    pnames = Symbol[]
    T_map = Int[]

    for tid in 1:n_transitions(type_net)
        tn_raw = tname(type_net, tid)
        tn_raw isa Symbol || throw(
            ArgumentError(
                "stratum_network expects Symbol transition names in type_net; " *
                    "transition #$tid has name $(repr(tn_raw))"
            )
        )
        tn = tn_raw
        srcs = sources(type_net, tid)
        tgts = targets(type_net, tid)
        (length(srcs) == 1 && length(tgts) == 1) || throw(
            ArgumentError(
                "stratum_network expects 1 source and 1 target per transition in type_net; " *
                    "transition :$tn has $(length(srcs)) source(s) and $(length(tgts)) target(s)"
            )
        )
        st_src = srcs[1]
        st_tgt = tgts[1]
        src_strata = strata_by_type[st_src]
        tgt_strata = strata_by_type[st_tgt]
        n_src = length(src_strata)
        n_tgt = length(tgt_strata)

        if haskey(coupling, tn)
            C = coupling[tn]
            if C isa AbstractMatrix
                size(C) == (n_tgt, n_src) || throw(
                    DimensionMismatch(
                        "coupling matrix for :$tn must be $(n_tgt)×$(n_src), got $(size(C))"
                    )
                )
                for (jf, sf) in enumerate(src_strata), (jt, st) in enumerate(tgt_strata)
                    w = C[jt, jf]
                    iszero(w) && continue
                    et = add_part!(pn, :T; tname = tn)
                    add_part!(pn, :Src; src_t = et, src_s = stratum_id[sf])
                    add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[st])
                    push!(weights_raw, w)
                    push!(pnames, tn)
                    push!(T_map, tid)
                end
            elseif C isa AbstractVector{<:Real}
                if n_tgt == 1 && length(C) == n_src
                    st = tgt_strata[1]
                    for (jf, sf) in enumerate(src_strata)
                        w = C[jf]
                        iszero(w) && continue
                        et = add_part!(pn, :T; tname = tn)
                        add_part!(pn, :Src; src_t = et, src_s = stratum_id[sf])
                        add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[st])
                        push!(weights_raw, w)
                        push!(pnames, tn)
                        push!(T_map, tid)
                    end
                elseif n_src == 1 && length(C) == n_tgt
                    sf = src_strata[1]
                    for (jt, st) in enumerate(tgt_strata)
                        w = C[jt]
                        iszero(w) && continue
                        et = add_part!(pn, :T; tname = tn)
                        add_part!(pn, :Src; src_t = et, src_s = stratum_id[sf])
                        add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[st])
                        push!(weights_raw, w)
                        push!(pnames, tn)
                        push!(T_map, tid)
                    end
                else
                    throw(
                        DimensionMismatch(
                            "vector coupling for :$tn has length $(length(C)), incompatible with $(n_tgt)×$(n_src)"
                        )
                    )
                end
            elseif C isa Real
                if !iszero(C)
                    if st_src == st_tgt
                        for s in src_strata
                            et = add_part!(pn, :T; tname = tn)
                            add_part!(pn, :Src; src_t = et, src_s = stratum_id[s])
                            add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[s])
                            push!(weights_raw, C)
                            push!(pnames, tn)
                            push!(T_map, tid)
                        end
                    else
                        for sf in src_strata, st in tgt_strata
                            et = add_part!(pn, :T; tname = tn)
                            add_part!(pn, :Src; src_t = et, src_s = stratum_id[sf])
                            add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[st])
                            push!(weights_raw, C)
                            push!(pnames, tn)
                            push!(T_map, tid)
                        end
                    end
                end
            elseif C isa AbstractDict || C isa AbstractVector{<:Pair}
                src_set = Set(src_strata)
                tgt_set = Set(tgt_strata)
                for ((sf, st), w) in C
                    sf in src_set || throw(
                        ArgumentError(
                            "Unknown source stratum :$sf for type transition :$tn"
                        )
                    )
                    st in tgt_set || throw(
                        ArgumentError(
                            "Unknown target stratum :$st for type transition :$tn"
                        )
                    )
                    iszero(w) && continue
                    et = add_part!(pn, :T; tname = tn)
                    add_part!(pn, :Src; src_t = et, src_s = stratum_id[sf])
                    add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[st])
                    push!(weights_raw, w)
                    push!(pnames, tn)
                    push!(T_map, tid)
                end
            else
                throw(
                    ArgumentError(
                        "Unsupported coupling specification for :$tn of type $(typeof(C))"
                    )
                )
            end
        else
            if st_src == st_tgt
                for s in src_strata
                    et = add_part!(pn, :T; tname = tn)
                    add_part!(pn, :Src; src_t = et, src_s = stratum_id[s])
                    add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[s])
                    push!(weights_raw, 1.0)
                    push!(pnames, tn)
                    push!(T_map, tid)
                end
            else
                for sf in src_strata, st in tgt_strata
                    et = add_part!(pn, :T; tname = tn)
                    add_part!(pn, :Src; src_t = et, src_s = stratum_id[sf])
                    add_part!(pn, :Tgt; tgt_t = et, tgt_s = stratum_id[st])
                    push!(weights_raw, 1.0)
                    push!(pnames, tn)
                    push!(T_map, tid)
                end
            end
        end
    end

    T_w = isempty(weights_raw) ? Float64 : _valued_eltype(promote_type(map(typeof, weights_raw)...))
    weights = T_w[convert(T_w, w) for w in weights_raw]
    return typed_projection_net(
        pn, type_net;
        state_types = S_map,
        transition_types = T_map,
        weights = weights,
        process_names = pnames
    )
end

"""
    patch_network(patches::AbstractVector{Symbol}, type_net::LabelledProjectionNet;
                  coupling = Dict{Symbol,Any}(),
                  state_type = first(sname(type_net)),
                  extra_states = Pair{Symbol,Symbol}[]) -> TypedProjectionNet

Build a spatial patch network typed over `type_net`.

Each transition type in `type_net` whose source and target are both `state_type` gets
either identity coupling ``I`` (if omitted from `coupling`) or the nonzero entries of
`coupling[tname]` as weighted transitions `p_from => p_to`. Optional `extra_states`
(e.g. `[:pool => :env]`) passes non-spatial compartments through cleanly for non-Cartesian
multi-type pullbacks so shared pools are not duplicated across patches.
"""
function patch_network(
        patches::AbstractVector{Symbol},
        type_net::LabelledProjectionNet;
        coupling::AbstractDict = Dict{Symbol, Any}(),
        state_type::Symbol = first(sname(type_net)),
        extra_states = Pair{Symbol, Symbol}[]
    )
    isempty(patches) && throw(ArgumentError("at least one patch is required"))
    allunique(patches) || throw(ArgumentError("patches must be distinct, got $(patches)"))
    state_type in sname(type_net) || throw(
        ArgumentError(
            "Unknown state_type :$state_type (available: $(sname(type_net)))"
        )
    )

    strata = collect(Symbol, patches)
    st_types = Symbol[state_type for _ in patches]
    seen = Set(strata)

    for (es_name, es_type) in extra_states
        es_sym = Symbol(es_name)
        et_sym = Symbol(es_type)
        es_sym in seen && throw(
            ArgumentError(
                "Duplicate state name :$es_sym in patches / extra_states"
            )
        )
        et_sym in sname(type_net) || throw(
            ArgumentError(
                "Unknown state type :$et_sym for extra state :$es_sym (available: $(sname(type_net)))"
            )
        )
        push!(seen, es_sym)
        push!(strata, es_sym)
        push!(st_types, et_sym)
    end

    return stratum_network(strata, type_net; coupling = coupling, state_types = st_types)
end

function _normalize_active_seasons(spec, seasons::Vector{Symbol}, season_set::Set{Symbol}, tn::Symbol)
    list = if spec isa Symbol
        Symbol[spec]
    elseif spec isa AbstractVector || spec isa Tuple || spec isa AbstractSet
        Symbol[Symbol(s) for s in spec]
    else
        throw(ArgumentError("active[:$tn] must be a Symbol or collection of Symbols, got $(typeof(spec))"))
    end
    for s in list
        s in season_set || throw(
            ArgumentError(
                "Unknown active season :$s for transition :$tn (available: $seasons)"
            )
        )
    end
    return list
end

function _resolve_season_weight(
        weights::AbstractDict, tn::Symbol, sf::Symbol,
        season_pos::Int, active_pos::Int,
        n_seasons::Int, n_active::Int, has_active::Bool,
        season_set::Set{Symbol}
    )
    haskey(weights, tn) || return 1.0
    wv = weights[tn]
    if wv isa Real
        return wv
    elseif wv isa AbstractDict
        for k in keys(wv)
            k in season_set || throw(
                ArgumentError(
                    "Unknown season :$k in weights[:$tn]"
                )
            )
        end
        return get(wv, sf, 1.0)
    elseif wv isa AbstractVector{<:Real}
        if length(wv) == n_seasons
            return wv[season_pos]
        elseif has_active && length(wv) == n_active
            return wv[active_pos]
        else
            throw(
                DimensionMismatch(
                    "weights[:$tn] has length $(length(wv)), expected $n_seasons" *
                        (has_active ? " or $n_active" : "")
                )
            )
        end
    else
        throw(
            ArgumentError(
                "Unsupported weights[:$tn] specification of type $(typeof(wv))"
            )
        )
    end
end

"""
    season_cycle(seasons::AbstractVector{Symbol}, type_net::LabelledProjectionNet;
                 active = Dict{Symbol,Any}(),
                 weights = Dict{Symbol,Any}(),
                 state_type = first(sname(type_net)),
                 extra_states = Pair{Symbol,Symbol}[]) -> TypedProjectionNet

Build a cyclic seasonal network `seasons[1] -> seasons[2] -> ... -> seasons[end] -> seasons[1]`
typed over `type_net`.

- `active[t]` optionally restricts transition type `t` to a subset of starting seasons
  (default: all cyclic edges).
- `weights[t]` optionally supplies a scalar weight, a per-season vector, or a
  `Dict(season => weight)` for transition type `t` (default: `1.0`).
- Optional `extra_states` (e.g. `[:pool => :env]`) carries non-seasonal compartments
  through multi-type pullbacks.
"""
function season_cycle(
        seasons::AbstractVector{Symbol},
        type_net::LabelledProjectionNet;
        active::AbstractDict = Dict{Symbol, Any}(),
        weights::AbstractDict = Dict{Symbol, Any}(),
        state_type::Symbol = first(sname(type_net)),
        extra_states = Pair{Symbol, Symbol}[]
    )
    isempty(seasons) && throw(ArgumentError("at least one season is required"))
    allunique(seasons) || throw(ArgumentError("seasons must be distinct, got $(seasons)"))
    state_type in sname(type_net) || throw(
        ArgumentError(
            "Unknown state_type :$state_type (available: $(sname(type_net)))"
        )
    )

    valid_tnames = Set(tname(type_net))
    for k in keys(active)
        k in valid_tnames || throw(
            ArgumentError(
                "active given for unknown type transition :$k (available: $(tname(type_net)))"
            )
        )
    end
    for k in keys(weights)
        k in valid_tnames || throw(
            ArgumentError(
                "weights given for unknown type transition :$k (available: $(tname(type_net)))"
            )
        )
    end

    seasons_vec = collect(Symbol, seasons)
    n_seasons = length(seasons_vec)
    season_idx = Dict(s => i for (i, s) in enumerate(seasons_vec))
    season_set = Set(seasons_vec)

    type_state_idx = _type_state_index(type_net)
    focal_type_id = type_state_idx[state_type]

    all_states = copy(seasons_vec)
    S_map = fill(focal_type_id, n_seasons)
    seen = Set(all_states)
    extras_by_type = Dict{Int, Vector{Symbol}}(ts => Symbol[] for ts in 1:n_states(type_net))

    for (es_name, es_type) in extra_states
        es_sym = Symbol(es_name)
        et_sym = Symbol(es_type)
        es_sym in seen && throw(
            ArgumentError(
                "Duplicate state name :$es_sym in seasons / extra_states"
            )
        )
        haskey(type_state_idx, et_sym) || throw(
            ArgumentError(
                "Unknown state type :$et_sym for extra state :$es_sym (available: $(sname(type_net)))"
            )
        )
        ts = type_state_idx[et_sym]
        push!(seen, es_sym)
        push!(all_states, es_sym)
        push!(S_map, ts)
        push!(extras_by_type[ts], es_sym)
    end

    pn = LabelledProjectionNet()
    state_id = Dict{Symbol, Int}()
    for s in all_states
        state_id[s] = add_part!(pn, :S; sname = s)
    end

    weights_raw = Real[]
    pnames = Symbol[]
    T_map = Int[]

    for tid in 1:n_transitions(type_net)
        tn_raw = tname(type_net, tid)
        tn_raw isa Symbol || throw(
            ArgumentError(
                "season_cycle expects Symbol transition names in type_net; " *
                    "transition #$tid has name $(repr(tn_raw))"
            )
        )
        tn = tn_raw
        srcs = sources(type_net, tid)
        tgts = targets(type_net, tid)
        (length(srcs) == 1 && length(tgts) == 1) || throw(
            ArgumentError(
                "season_cycle expects 1 source and 1 target per transition in type_net; " *
                    "transition :$tn has $(length(srcs)) source(s) and $(length(tgts)) target(s)"
            )
        )
        st_src = srcs[1]
        st_tgt = tgts[1]

        has_act = haskey(active, tn)
        act_seasons = has_act ? _normalize_active_seasons(active[tn], seasons_vec, season_set, tn) : seasons_vec

        if st_src == focal_type_id && st_tgt == focal_type_id
            for (k_act, sf) in enumerate(act_seasons)
                i = season_idx[sf]
                st = seasons_vec[mod1(i + 1, n_seasons)]
                w = _resolve_season_weight(
                    weights, tn, sf, i, k_act, n_seasons,
                    length(act_seasons), has_act, season_set
                )
                iszero(w) && continue
                et = add_part!(pn, :T; tname = tn)
                add_part!(pn, :Src; src_t = et, src_s = state_id[sf])
                add_part!(pn, :Tgt; tgt_t = et, tgt_s = state_id[st])
                push!(weights_raw, w)
                push!(pnames, tn)
                push!(T_map, tid)
            end
        elseif st_src == focal_type_id && st_tgt != focal_type_id
            tgt_extras = extras_by_type[st_tgt]
            for (k_act, sf) in enumerate(act_seasons)
                i = season_idx[sf]
                w = _resolve_season_weight(
                    weights, tn, sf, i, k_act, n_seasons,
                    length(act_seasons), has_act, season_set
                )
                iszero(w) && continue
                for et_s in tgt_extras
                    et = add_part!(pn, :T; tname = tn)
                    add_part!(pn, :Src; src_t = et, src_s = state_id[sf])
                    add_part!(pn, :Tgt; tgt_t = et, tgt_s = state_id[et_s])
                    push!(weights_raw, w)
                    push!(pnames, tn)
                    push!(T_map, tid)
                end
            end
        elseif st_src != focal_type_id && st_tgt == focal_type_id
            src_extras = extras_by_type[st_src]
            for (k_act, sf) in enumerate(act_seasons)
                i = season_idx[sf]
                st = seasons_vec[mod1(i + 1, n_seasons)]
                w = _resolve_season_weight(
                    weights, tn, sf, i, k_act, n_seasons,
                    length(act_seasons), has_act, season_set
                )
                iszero(w) && continue
                for ef_s in src_extras
                    et = add_part!(pn, :T; tname = tn)
                    add_part!(pn, :Src; src_t = et, src_s = state_id[ef_s])
                    add_part!(pn, :Tgt; tgt_t = et, tgt_s = state_id[st])
                    push!(weights_raw, w)
                    push!(pnames, tn)
                    push!(T_map, tid)
                end
            end
        else
            w = if haskey(weights, tn)
                weights[tn] isa Real || throw(
                    ArgumentError(
                        "Non-seasonal transition :$tn requires a scalar weight, got $(typeof(weights[tn]))"
                    )
                )
                weights[tn]
            else
                1.0
            end
            if !iszero(w)
                src_extras = extras_by_type[st_src]
                tgt_extras = extras_by_type[st_tgt]
                if st_src == st_tgt
                    for s in src_extras
                        et = add_part!(pn, :T; tname = tn)
                        add_part!(pn, :Src; src_t = et, src_s = state_id[s])
                        add_part!(pn, :Tgt; tgt_t = et, tgt_s = state_id[s])
                        push!(weights_raw, w)
                        push!(pnames, tn)
                        push!(T_map, tid)
                    end
                else
                    for ef in src_extras, et_s in tgt_extras
                        et = add_part!(pn, :T; tname = tn)
                        add_part!(pn, :Src; src_t = et, src_s = state_id[ef])
                        add_part!(pn, :Tgt; tgt_t = et, tgt_s = state_id[et_s])
                        push!(weights_raw, w)
                        push!(pnames, tn)
                        push!(T_map, tid)
                    end
                end
            end
        end
    end

    T_w = isempty(weights_raw) ? Float64 : _valued_eltype(promote_type(map(typeof, weights_raw)...))
    w_vec = T_w[convert(T_w, w) for w in weights_raw]
    return typed_projection_net(
        pn, type_net;
        state_types = S_map,
        transition_types = T_map,
        weights = w_vec,
        process_names = pnames
    )
end

# ---------------------------------------------------------------------------
# Genuine Catlab Pullback Engine: StratificationResult & pullback_stratify
# ---------------------------------------------------------------------------

"""
    StratificationResult{T<:Real}

Result of categorical pullback stratification ``A \\times_B C`` computed via
`Catlab.CategoricalAlgebra.pullback`.

# Fields
- `typed::TypedProjectionNet{T}`: Pullback net with deterministic stratum-major state order
  and composed typing morphism ``\\tau_P : U(P) \\to U(B)`` (supports iterated pullbacks)
- `valued::ValuedProjectionNet{T}`: Materialized [`ValuedProjectionNet`](@ref) matching `typed`
- `pullback_cone`: The raw Catlab `ACSetLimit` witness returned by `pullback`
- `proj1::ACSetTransformation`: Canonical natural projection ``\\pi_1 : U(P) \\to U(A)``
- `proj2::ACSetTransformation`: Canonical natural projection ``\\pi_2 : U(P) \\to U(C)``
- `factors::Tuple{Symbol,Symbol}`: Human-readable labels `(name_a, name_b)` of the two factors
- `sep::String`: Separator used when composing state/transition names
"""
struct StratificationResult{T <: Real}
    typed::TypedProjectionNet{T}
    valued::ValuedProjectionNet{T}
    pullback_cone::Any
    proj1::ACSetTransformation
    proj2::ACSetTransformation
    factors::Tuple{Symbol, Symbol}
    sep::String
end

function Base.show(io::IO, res::StratificationResult{T}) where {T}
    return print(
        io, "StratificationResult{$T}(",
        res.factors[1], " ×_B ", res.factors[2], ": ",
        n_states(res.typed), " states, ",
        n_transitions(res.typed), " transitions)"
    )
end

function _pullback_transition_name(
        a::TypedProjectionNet, b::TypedProjectionNet,
        t1::Int, t2::Int;
        sep::AbstractString = "_",
        transition_namer = nothing
    )
    p1 = a.process_names[t1]
    p2 = b.process_names[t2]
    if transition_namer !== nothing
        return Symbol(transition_namer(p1, p2))
    end
    b_srcs = sources(b.net, t2)
    b_tgts = targets(b.net, t2)
    type_tid = a.type_map[:T](t1)
    type_tname = tname(a.type_net, type_tid)
    if (p1 === p2 || p2 === type_tname) && length(b_srcs) == 1 && length(b_tgts) == 1
        sf = sname(b.net, b_srcs[1])
        st = sname(b.net, b_tgts[1])
        return stratum_transition(p1, sf, st; sep = sep)
    elseif p1 === p2
        return p1
    else
        return Symbol(p1, sep, p2)
    end
end

"""
    pullback_stratify(a::TypedProjectionNet, b::TypedProjectionNet;
                      sep = "_", name_a = :model, name_b = :strata,
                      state_namer = nothing, transition_namer = nothing,
                      collapse_identical = false) -> StratificationResult

Stratify two [`TypedProjectionNet`](@ref)s sharing the same underlying type net via a
genuine Catlab pullback in the slice category ``\\mathbf{ProjectionNet} / B``.

Pullback states are ordered deterministically in stratum-major order
`(π₂[:S](s), π₁[:S](s))`, so single-type spatial pullbacks satisfy
`to_matrix(res) == stratify(A, D) == kron(D, A)` directly without permutation.
Pullback transition weights multiply factor weights:
``w(t) = w_a(\\pi_1(t)) \\cdot w_b(\\pi_2(t))``.

The returned [`StratificationResult`](@ref) carries both the re-typed pullback net
(`res.typed`, supporting arbitrary iterated pullbacks such as
`Stage ×_B Patch ×_B Season`) and a materialized [`ValuedProjectionNet`](@ref)
(`res.valued`), together with the Catlab `ACSetLimit` cone and natural projection
morphisms `proj1`, `proj2`.
"""
function pullback_stratify(
        a::TypedProjectionNet{Ta}, b::TypedProjectionNet{Tb};
        sep::AbstractString = "_",
        name_a::Symbol = :model,
        name_b::Symbol = :strata,
        state_namer = nothing,
        transition_namer = nothing,
        collapse_identical::Bool = false
    ) where {Ta, Tb}
    unlabel(a.type_net) == unlabel(b.type_net) || throw(
        ArgumentError(
            "Cannot stratify TypedProjectionNets over incompatible type nets: " *
                "unlabel(a.type_net) != unlabel(b.type_net)"
        )
    )

    cat = _pnet_cat(dom(a.type_map))
    lim = _pnet_pullback(cat, a.type_map, b.type_map)
    P_raw = apex(lim)
    π₁_raw, π₂_raw = legs(lim)

    @assert is_natural(π₁_raw) "Pullback projection π₁ is not natural"
    @assert is_natural(π₂_raw) "Pullback projection π₂ is not natural"
    @assert force(_pnet_compose(cat, π₁_raw, a.type_map)) ==
        force(_pnet_compose(cat, π₂_raw, b.type_map)) "Pullback square does not commute"

    # Stratum-major state ordering: (π₂[:S](s), π₁[:S](s))
    nS = nparts(P_raw, :S)
    s_order = sort(collect(1:nS); by = s -> (π₂_raw[:S](s), π₁_raw[:S](s)))
    s_inv = Vector{Int}(undef, nS)
    for (new_s, raw_s) in enumerate(s_order)
        s_inv[raw_s] = new_s
    end

    p_snames = Vector{Symbol}(undef, nS)
    for (new_s, raw_s) in enumerate(s_order)
        s1 = sname(a.net, π₁_raw[:S](raw_s))
        s2 = sname(b.net, π₂_raw[:S](raw_s))
        p_snames[new_s] = if state_namer !== nothing
            Symbol(state_namer(s1, s2))
        elseif collapse_identical && s1 === s2
            s1
        else
            Symbol(s1, sep, s2)
        end
    end

    # Deterministic transition ordering grouped by sorted transition label, then (t2, t1)
    nT = nparts(P_raw, :T)
    raw_labels = Vector{Symbol}(undef, nT)
    for raw_t in 1:nT
        t1 = π₁_raw[:T](raw_t)
        t2 = π₂_raw[:T](raw_t)
        raw_labels[raw_t] = _pullback_transition_name(
            a, b, t1, t2;
            sep = sep, transition_namer = transition_namer
        )
    end
    t_order = sort(collect(1:nT); by = rt -> (raw_labels[rt], π₂_raw[:T](rt), π₁_raw[:T](rt)))

    T_out = promote_type(Ta, Tb)
    P_net = LabelledProjectionNet()
    for sn in p_snames
        add_part!(P_net, :S; sname = sn)
    end

    src_order = Int[]
    tgt_order = Int[]
    p_weights = Vector{T_out}(undef, nT)
    p_pnames = Vector{Symbol}(undef, nT)

    for (new_t, raw_t) in enumerate(t_order)
        t1 = π₁_raw[:T](raw_t)
        t2 = π₂_raw[:T](raw_t)
        lbl = raw_labels[raw_t]
        tid = add_part!(P_net, :T; tname = lbl)
        p_weights[new_t] = convert(T_out, a.weights[t1] * b.weights[t2])
        p_pnames[new_t] = lbl
        for raw_src in incident(P_raw, raw_t, :src_t)
            raw_s = subpart(P_raw, raw_src, :src_s)
            add_part!(P_net, :Src; src_t = tid, src_s = s_inv[raw_s])
            push!(src_order, raw_src)
        end
        for raw_tgt in incident(P_raw, raw_t, :tgt_t)
            raw_s = subpart(P_raw, raw_tgt, :tgt_s)
            add_part!(P_net, :Tgt; tgt_t = tid, tgt_s = s_inv[raw_s])
            push!(tgt_order, raw_tgt)
        end
    end

    # Canonical isomorphism ι : unlabel(P_net) -> P_raw transporting projections & typing map
    u_P = unlabel(P_net)
    ι = ACSetTransformation(u_P, P_raw; S = s_order, T = t_order, Src = src_order, Tgt = tgt_order)
    @assert is_natural(ι) "Reordering isomorphism ι is not natural"

    proj1 = force(_pnet_compose(cat, ι, π₁_raw))
    proj2 = force(_pnet_compose(cat, ι, π₂_raw))
    τ_P = force(_pnet_compose(cat, proj1, a.type_map))
    @assert is_natural(proj1) "Canonical projection proj1 is not natural"
    @assert is_natural(proj2) "Canonical projection proj2 is not natural"
    @assert is_natural(τ_P) "Composed typing morphism τ_P is not natural"
    @assert τ_P == force(_pnet_compose(cat, proj2, b.type_map)) "Canonical pullback square does not commute"

    typed_P = TypedProjectionNet{T_out}(P_net, a.type_net, τ_P, p_weights, p_pnames)

    # Materialize matching ValuedProjectionNet
    tv = Dict{Symbol, Vector{Pair{Pair{Symbol, Symbol}, T_out}}}()
    for t in 1:nT
        lbl = p_pnames[t]
        w = p_weights[t]
        entries = get!(tv, lbl, Pair{Pair{Symbol, Symbol}, T_out}[])
        for s_from in sources(P_net, t), s_to in targets(P_net, t)
            push!(entries, (p_snames[s_from] => p_snames[s_to]) => w)
        end
    end
    valued_net = _build_valued_net(p_snames, tv)
    valued_P = ValuedProjectionNet{T_out}(valued_net, copy(p_snames), tv)

    return StratificationResult{T_out}(
        typed_P, valued_P, lim, proj1, proj2, (name_a, name_b), String(sep)
    )
end

function pullback_stratify(
        res::StratificationResult, b::TypedProjectionNet;
        name_a::Symbol = Symbol(res.factors[1], :_x_, res.factors[2]),
        kwargs...
    )
    return pullback_stratify(res.typed, b; name_a = name_a, kwargs...)
end

function pullback_stratify(
        a::TypedProjectionNet, res::StratificationResult;
        name_b::Symbol = Symbol(res.factors[1], :_x_, res.factors[2]),
        kwargs...
    )
    return pullback_stratify(a, res.typed; name_b = name_b, kwargs...)
end

function pullback_stratify(
        a::StratificationResult, b::StratificationResult;
        name_a::Symbol = Symbol(a.factors[1], :_x_, a.factors[2]),
        name_b::Symbol = Symbol(b.factors[1], :_x_, b.factors[2]),
        kwargs...
    )
    return pullback_stratify(a.typed, b.typed; name_a = name_a, name_b = name_b, kwargs...)
end

"""
    stratify(a::TypedProjectionNet, b::TypedProjectionNet; kwargs...) -> StratificationResult
    stratify(a::StratificationResult, b::TypedProjectionNet; kwargs...) -> StratificationResult

Categorical stratification via Catlab pullback; delegates directly to [`pullback_stratify`](@ref).
"""
stratify(a::TypedProjectionNet, b::TypedProjectionNet; kwargs...) =
    pullback_stratify(a, b; kwargs...)
stratify(a::StratificationResult, b::TypedProjectionNet; kwargs...) =
    pullback_stratify(a, b; kwargs...)
stratify(a::TypedProjectionNet, b::StratificationResult; kwargs...) =
    pullback_stratify(a, b; kwargs...)
stratify(a::StratificationResult, b::StratificationResult; kwargs...) =
    pullback_stratify(a, b; kwargs...)

# ---------------------------------------------------------------------------
# Matrix materialization & accessors
# ---------------------------------------------------------------------------

"""
    to_matrix(tpn::TypedProjectionNet) -> Matrix

Materialize a [`TypedProjectionNet`](@ref) to its dense projection matrix by summing
every transition's weight into `A[target, source]`.
"""
function to_matrix(tpn::TypedProjectionNet{T}) where {T}
    n = n_states(tpn.net)
    A = zeros(T, n, n)
    for t in 1:n_transitions(tpn.net)
        w = tpn.weights[t]
        for s_from in sources(tpn.net, t), s_to in targets(tpn.net, t)
            A[s_to, s_from] += w
        end
    end
    return A
end

"""
    to_matrix(res::StratificationResult) -> Matrix

Materialize a [`StratificationResult`](@ref) to its dense projection matrix.
"""
to_matrix(res::StratificationResult) = to_matrix(res.valued)

"""
    stage_names(tpn::TypedProjectionNet) -> Vector{Symbol}
    stage_names(res::StratificationResult) -> Vector{Symbol}

Return the ordered state/stage names of a [`TypedProjectionNet`](@ref) or
[`StratificationResult`](@ref).
"""
stage_names(tpn::TypedProjectionNet) = copy(sname(tpn.net))
stage_names(res::StratificationResult) = stage_names(res.valued)

"""
    transition_names(tpn::TypedProjectionNet) -> Vector{Symbol}
    transition_names(res::StratificationResult) -> Vector{Symbol}

Return the transition process names of a [`TypedProjectionNet`](@ref) or
[`StratificationResult`](@ref).
"""
transition_names(tpn::TypedProjectionNet) = sort!(unique(tpn.process_names))
transition_names(res::StratificationResult) = transition_names(res.valued)

n_states(tpn::TypedProjectionNet) = n_states(tpn.net)
n_states(res::StratificationResult) = n_states(res.typed)
n_transitions(tpn::TypedProjectionNet) = n_transitions(tpn.net)
n_transitions(res::StratificationResult) = n_transitions(res.typed)

# ---------------------------------------------------------------------------
# Time-Lag Pullback Commutativity
# ---------------------------------------------------------------------------

"""
    lag_expand_typed(vnet::ValuedProjectionNet, lag_assignment::AbstractDict{Symbol, <:Integer};
                     type_net = LabelledProjectionNet([:stage],
                         :demographic => (:stage => :stage),
                         :memory_shift => (:stage => :stage))) -> TypedProjectionNet

Expand `vnet` via [`lag_expand`](@ref) and type it over a 2-transition type net with
`:demographic` and `:memory_shift` transitions:
- All expanded demographic transitions from `vnet` map to `:demographic`.
- All sub-diagonal delay-register identity shift transitions (`shift_*`) map to `:memory_shift`.

Pulling back the result with
`patch_network(patches, lag_typed.type_net; coupling = Dict(:demographic => D))`
applies dispersal `D` strictly to demographic transitions while keeping memory-shift
registers patch-local (`I_p`), reproducing [`lag_stratify`](@ref) exactly (with no
double-dispersal) and commuting with stratify-then-lag up to the canonical
`(patch, lag, stage) ↦ (lag, patch, stage)` swap permutation even for lossy dispersal
(``\\rho(D) < 1``).
"""
function lag_expand_typed(
        vnet::ValuedProjectionNet,
        lag_assignment::AbstractDict{Symbol, <:Integer};
        type_net::LabelledProjectionNet = LabelledProjectionNet(
            [:stage],
            :demographic => (:stage => :stage),
            :memory_shift => (:stage => :stage)
        )
    )
    lag_dict = Dict{Symbol, Int}(k => Int(v) for (k, v) in lag_assignment)
    lagged = lag_expand(vnet, lag_dict)

    max_lag = maximum(values(lag_dict); init = 0)
    shift_names = Set{Symbol}()
    for k in 0:(max_lag - 1), s in stage_names(vnet)
        push!(shift_names, Symbol(:shift_, s, :_lag, k, :_to_, k + 1))
    end

    t_types = Dict{Symbol, Symbol}()
    for tn in transition_names(lagged)
        t_types[tn] = tn in shift_names ? :memory_shift : :demographic
    end

    return typed_projection_net(lagged, type_net; transition_types = t_types)
end
