"""
Explicit typed management and ecological indicator ports on `OpenCommunity`
(Phase D Wave 2 — Bridge 5).

Elevates management interventions (`:remove`, `:press`, `:harvest`, `:custom`) and
ecological indicators to first-class open ports on [`OpenCommunity`](@ref) via
[`ManagedOpenCommunity`](@ref), preserving ports compositionally across undirected wiring
diagram composition ([`compose_managed`](@ref)), running finite-horizon rollouts with
`ResilienceCore.ModelLedger` provenance ([`rollout_outcomes`](@ref)), and discretizing
rollout dynamics into Catlab-free column-stochastic transition kernels and reward tables
([`discretize_rollout_kernels`](@ref)) ready for `CategoricalDecisionAnalysis` and
`OpenInfluenceDiagram` consumption.
"""

const VALID_MANAGEMENT_PORT_KINDS = (:remove, :press, :harvest, :custom)

function _default_port_apply(kind::Symbol)
    if kind === :remove || kind === :harvest
        return function (u_target::AbstractVector{<:Real}, level::Real)
            f = Float64(level)
            (isfinite(f) && 0.0 <= f <= 1.0) || throw(
                ArgumentError(
                    "ManagementPort(:$kind) level must be a finite fraction in [0, 1], got $level"
                )
            )
            return (1.0 - f) .* Float64.(u_target)
        end
    elseif kind === :press
        return function (u_target::AbstractVector{<:Real}, level::Real)
            f = Float64(level)
            (isfinite(f) && f >= 0.0) || throw(
                ArgumentError(
                    "ManagementPort(:press) level must be a finite nonnegative hazard intensity >= 0, got $level"
                )
            )
            return exp(-f) .* Float64.(u_target)
        end
    else
        throw(
            ArgumentError(
                "ManagementPort with kind = :$kind requires an explicit `apply` function"
            )
        )
    end
end

"""
    ManagementPort(name, kind, target_species, target_stages, apply)
    ManagementPort(name, kind, target_species; target_stages = Symbol[], apply = nothing)

A typed open management intervention port attached to an [`OpenCommunity`](@ref).

# Fields
- `name::Symbol`: unique port identifier (referenced by action specifications)
- `kind::Symbol`: one of `(:remove, :press, :harvest, :custom)`
- `target_species::Symbol`: focal species name in the community
- `target_stages::Vector{Symbol}`: stage or stage-group names within `target_species`
  (empty vector targets all stages of `target_species`)
- `apply::Function`: intervention map `apply(u_target::AbstractVector{Float64}, level) -> AbstractVector{<:Real}`
  returning the post-intervention target stage vector (3-arg `apply(u_full, idx, level)` is
  also supported for custom community-wide interventions).

When `apply = nothing`, built-in semantics are supplied:
- `:remove` / `:harvest`: proportional removal `u -> (1 - f) .* u` for `f ∈ [0, 1]`
- `:press`: mortality hazard press `u -> exp(-f) .* u` for `f ≥ 0`
"""
struct ManagementPort
    name::Symbol
    kind::Symbol
    target_species::Symbol
    target_stages::Vector{Symbol}
    apply::Function

    function ManagementPort(
            name::Symbol, kind::Symbol, target_species::Symbol,
            target_stages::AbstractVector{Symbol}, apply::Function
        )
        kind in VALID_MANAGEMENT_PORT_KINDS || throw(
            ArgumentError(
                "ManagementPort kind must be one of $(VALID_MANAGEMENT_PORT_KINDS), got :$kind"
            )
        )
        return new(name, kind, target_species, collect(Symbol, target_stages), apply)
    end
end

function ManagementPort(
        name::Symbol, kind::Symbol, target_species::Symbol;
        target_stages::AbstractVector{Symbol} = Symbol[],
        apply::Union{Nothing, Function} = nothing
    )
    kind in VALID_MANAGEMENT_PORT_KINDS || throw(
        ArgumentError(
            "ManagementPort kind must be one of $(VALID_MANAGEMENT_PORT_KINDS), got :$kind"
        )
    )
    fn = apply === nothing ? _default_port_apply(kind) : apply
    return ManagementPort(name, kind, target_species, target_stages, fn)
end

function Base.show(io::IO, p::ManagementPort)
    tgt = isempty(p.target_stages) ? ":$(p.target_species)" :
        "(:$(p.target_species), $(p.target_stages))"
    return print(io, "ManagementPort(:", p.name, ", kind=:", p.kind, ", target=", tgt, ")")
end

"""
    IndicatorPort(name, species, measure)
    IndicatorPort(name, species)

A typed open ecological indicator port attached to an [`OpenCommunity`](@ref).

# Fields
- `name::Symbol`: unique indicator identifier
- `species::Symbol`: focal species name, or `:community` / `:all` for community-wide metrics
- `measure::Function`: maps a step snapshot
  `(state, species_state, pools, env, removed, step)` (or 2-arg `(species_state, pools)`)
  to a scalar metric or discrete outcome bin label.

The 2-argument constructor defaults to total abundance `snap -> sum(snap.species_state)`.
"""
struct IndicatorPort
    name::Symbol
    species::Symbol
    measure::Function
end

IndicatorPort(name::Symbol, species::Symbol) =
    IndicatorPort(name, species, snap -> sum(snap.species_state))

function Base.show(io::IO, p::IndicatorPort)
    return print(io, "IndicatorPort(:", p.name, ", species=:", p.species, ")")
end

function _validate_management_port(c::OpenCommunity, p::ManagementPort)
    p.target_species in c.names || throw(
        ArgumentError(
            "ManagementPort :$(p.name) targets unknown species :$(p.target_species) (available: $(c.names))"
        )
    )
    if !isempty(p.target_stages)
        groups = c.system[p.target_species].groups
        for st in p.target_stages
            haskey(groups, st) || throw(
                ArgumentError(
                    "ManagementPort :$(p.name) targets unknown stage/group :$st of species :$(p.target_species)"
                )
            )
        end
    end
    return nothing
end

function _validate_indicator_port(c::OpenCommunity, p::IndicatorPort)
    (p.species in c.names || p.species === :community || p.species === :all) || throw(
        ArgumentError(
            "IndicatorPort :$(p.name) references unknown species :$(p.species) (available: $(c.names), :community, :all)"
        )
    )
    return nothing
end

"""
    ManagedOpenCommunity(community, management_ports, indicator_ports)

An [`OpenCommunity`](@ref) equipped with explicit typed [`ManagementPort`](@ref)s and
[`IndicatorPort`](@ref)s (Bridge 5 open dynamical decision interface).

Construct via [`with_management_ports`](@ref) and compose along undirected wiring diagrams
or shared pools via [`compose_managed`](@ref), preserving all management and indicator ports.
"""
struct ManagedOpenCommunity
    community::OpenCommunity
    management_ports::Vector{ManagementPort}
    indicator_ports::Vector{IndicatorPort}

    function ManagedOpenCommunity(
            community::OpenCommunity,
            mports::AbstractVector{ManagementPort},
            iports::AbstractVector{IndicatorPort}
        )
        mv = collect(ManagementPort, mports)
        iv = collect(IndicatorPort, iports)
        allunique(p.name for p in mv) || throw(
            ArgumentError(
                "ManagementPort names must be unique, got $([p.name for p in mv])"
            )
        )
        allunique(p.name for p in iv) || throw(
            ArgumentError(
                "IndicatorPort names must be unique, got $([p.name for p in iv])"
            )
        )
        for p in mv
            _validate_management_port(community, p)
        end
        for p in iv
            _validate_indicator_port(community, p)
        end
        return new(community, mv, iv)
    end
end

"""
    with_management_ports(c::OpenCommunity, mports, iports = IndicatorPort[]) -> ManagedOpenCommunity
    with_management_ports(c::OpenCommunity; management = ManagementPort[], indicators = IndicatorPort[]) -> ManagedOpenCommunity

Attach typed [`ManagementPort`](@ref)s and [`IndicatorPort`](@ref)s to an [`OpenCommunity`](@ref).
"""
function with_management_ports(
        c::OpenCommunity,
        mports::AbstractVector{ManagementPort},
        iports::AbstractVector{IndicatorPort} = IndicatorPort[]
    )
    return ManagedOpenCommunity(c, mports, iports)
end

function with_management_ports(
        c::OpenCommunity;
        management::AbstractVector{ManagementPort} = ManagementPort[],
        indicators::AbstractVector{IndicatorPort} = IndicatorPort[]
    )
    return ManagedOpenCommunity(c, management, indicators)
end

"""
    management_ports(mc) -> Vector{ManagementPort}

Return the typed [`ManagementPort`](@ref)s exposed by a managed community.
"""
management_ports(mc::ManagedOpenCommunity) = copy(mc.management_ports)

"""
    indicator_ports(mc) -> Vector{IndicatorPort}

Return the typed [`IndicatorPort`](@ref)s exposed by a managed community.
"""
indicator_ports(mc::ManagedOpenCommunity) = copy(mc.indicator_ports)

species_names(mc::ManagedOpenCommunity) = species_names(mc.community)
pool_names(mc::ManagedOpenCommunity; internal::Bool = false) =
    pool_names(mc.community; internal = internal)
diagram(mc::ManagedOpenCommunity) = diagram(mc.community)
system(mc::ManagedOpenCommunity) = system(mc.community)
Base.length(mc::ManagedOpenCommunity) = length(mc.community)

function Base.show(io::IO, mc::ManagedOpenCommunity)
    return print(
        io, "ManagedOpenCommunity(", join(species_names(mc), ", "),
        "; pools = [", join(pool_names(mc), ", "),
        "], management = [", join([p.name for p in mc.management_ports], ", "),
        "], indicators = [", join([p.name for p in mc.indicator_ports], ", "), "])"
    )
end

_as_managed(mc::ManagedOpenCommunity) = mc
_as_managed(c::OpenCommunity) = ManagedOpenCommunity(c, ManagementPort[], IndicatorPort[])

function _collect_composed_ports(
        components::AbstractVector{ManagedOpenCommunity},
        extra_management::AbstractVector{ManagementPort},
        extra_indicators::AbstractVector{IndicatorPort},
        prefix_ports::Bool
    )
    mports = ManagementPort[]
    iports = IndicatorPort[]
    seen_m = Set{Symbol}()
    seen_i = Set{Symbol}()

    for mc in components
        for p in mc.management_ports
            pname = p.name
            if pname in seen_m
                if prefix_ports
                    pname = Symbol(p.target_species, :_, p.name)
                else
                    throw(
                        ArgumentError(
                            "Duplicate ManagementPort name :$pname across composed communities; " *
                                "rename the port or pass `prefix_ports = true`"
                        )
                    )
                end
            end
            push!(seen_m, pname)
            push!(
                mports, pname === p.name ? p :
                    ManagementPort(pname, p.kind, p.target_species, p.target_stages, p.apply)
            )
        end
        for p in mc.indicator_ports
            pname = p.name
            if pname in seen_i
                if prefix_ports
                    pname = Symbol(p.species, :_, p.name)
                else
                    throw(
                        ArgumentError(
                            "Duplicate IndicatorPort name :$pname across composed communities; " *
                                "rename the port or pass `prefix_ports = true`"
                        )
                    )
                end
            end
            push!(seen_i, pname)
            push!(
                iports, pname === p.name ? p :
                    IndicatorPort(pname, p.species, p.measure)
            )
        end
    end

    append!(mports, extra_management)
    append!(iports, extra_indicators)
    return mports, iports
end

"""
    compose_managed(d::UndirectedWiringDiagram, components;
                    extra_management = ManagementPort[],
                    extra_indicators = IndicatorPort[],
                    prefix_ports = false) -> ManagedOpenCommunity
    compose_managed(components...;
                    extra_management = ManagementPort[],
                    extra_indicators = IndicatorPort[],
                    prefix_ports = false) -> ManagedOpenCommunity

Compose [`ManagedOpenCommunity`](@ref) (or plain [`OpenCommunity`](@ref)) components along
an undirected wiring diagram `d` (or by shared pool names via [`community`](@ref)),
preserving every component's [`ManagementPort`](@ref)s and [`IndicatorPort`](@ref)s and
optionally attaching composite-level `extra_management` and `extra_indicators`.
"""
function compose_managed(
        d::UndirectedWiringDiagram,
        components::AbstractVector;
        extra_management::AbstractVector{ManagementPort} = ManagementPort[],
        extra_indicators::AbstractVector{IndicatorPort} = IndicatorPort[],
        prefix_ports::Bool = false
    )
    managed_comps = ManagedOpenCommunity[_as_managed(c) for c in components]
    composed_comm = compose(d, OpenCommunity[mc.community for mc in managed_comps])
    mports, iports = _collect_composed_ports(managed_comps, extra_management, extra_indicators, prefix_ports)
    return ManagedOpenCommunity(composed_comm, mports, iports)
end

function compose_managed(
        components::Union{ManagedOpenCommunity, OpenCommunity}...;
        extra_management::AbstractVector{ManagementPort} = ManagementPort[],
        extra_indicators::AbstractVector{IndicatorPort} = IndicatorPort[],
        prefix_ports::Bool = false
    )
    isempty(components) && throw(ArgumentError("compose_managed requires at least one component"))
    managed_comps = ManagedOpenCommunity[_as_managed(c) for c in components]
    composed_comm = community((mc.community for mc in managed_comps)...)
    mports, iports = _collect_composed_ports(managed_comps, extra_management, extra_indicators, prefix_ports)
    return ManagedOpenCommunity(composed_comm, mports, iports)
end

# ---------------------------------------------------------------------------
# Provenance ledger for ManagedOpenCommunity
# ---------------------------------------------------------------------------

function derivation_ledger(mc::ManagedOpenCommunity; name::Union{Nothing, Symbol} = nothing)
    base = derivation_ledger(mc.community; name = name)
    model_name = base.model_name
    m_summary = [
        Dict{Symbol, Any}(
            :name => p.name, :kind => p.kind,
            :target_species => p.target_species,
            :target_stages => copy(p.target_stages)
        )
            for p in mc.management_ports
    ]
    i_summary = [
        Dict{Symbol, Any}(:name => p.name, :species => p.species)
            for p in mc.indicator_ports
    ]
    witness = Dict{Symbol, Any}(
        :management_ports => m_summary,
        :indicator_ports => i_summary,
        :n_management_ports => length(mc.management_ports),
        :n_indicator_ports => length(mc.indicator_ports),
    )
    ev = DerivationEvent(
        :intervene, model_name;
        inputs = Symbol[p.name for p in mc.management_ports],
        witness = witness,
        verification = :checked_runtime,
        note = "ManagedOpenCommunity with $(length(mc.management_ports)) management port(s) and $(length(mc.indicator_ports)) indicator port(s)"
    )
    out = record_event(base, ev)
    meta = copy(out.metadata)
    meta[:type] = :ManagedOpenCommunity
    meta[:management_ports] = Symbol[p.name for p in mc.management_ports]
    meta[:indicator_ports] = Symbol[p.name for p in mc.indicator_ports]
    return ModelLedger(model_name, out.events, meta)
end

derivation_events(mc::ManagedOpenCommunity; name::Union{Nothing, Symbol} = nothing) =
    derivation_events(derivation_ledger(mc; name = name))

# ---------------------------------------------------------------------------
# Internal port evaluation & action normalization
# ---------------------------------------------------------------------------

function _port_indices(c::OpenCommunity, p::ManagementPort)
    block = collect(c.layout[p.target_species])
    isempty(p.target_stages) && return block
    groups = c.system[p.target_species].groups
    idx = Int[]
    for st in p.target_stages
        append!(idx, groups[st])
    end
    return block[unique(idx)]
end

function _apply_management_port(
        p::ManagementPort, u_full::Vector{Float64},
        idx::Vector{Int}, level
    )
    u_sub = u_full[idx]
    if applicable(p.apply, u_sub, level)
        out = collect(Float64, p.apply(u_sub, level))
        length(out) == length(idx) || throw(
            DimensionMismatch(
                "ManagementPort :$(p.name) returned $(length(out)) entries, expected $(length(idx))"
            )
        )
        all(isfinite, out) || throw(
            ArgumentError(
                "ManagementPort :$(p.name) returned non-finite state values"
            )
        )
        u_next = copy(u_full)
        u_next[idx] = out
        return u_next
    elseif applicable(p.apply, u_full, idx, level)
        out = collect(Float64, p.apply(copy(u_full), idx, level))
        length(out) == length(u_full) || throw(
            DimensionMismatch(
                "ManagementPort :$(p.name) returned $(length(out)) entries, expected $(length(u_full))"
            )
        )
        all(isfinite, out) || throw(
            ArgumentError(
                "ManagementPort :$(p.name) returned non-finite state values"
            )
        )
        return out
    elseif level isa Bool
        if !level
            return copy(u_full)
        elseif applicable(p.apply, u_sub)
            out = collect(Float64, p.apply(u_sub))
            length(out) == length(idx) || throw(
                DimensionMismatch(
                    "ManagementPort :$(p.name) returned $(length(out)) entries, expected $(length(idx))"
                )
            )
            u_next = copy(u_full)
            u_next[idx] = out
            return u_next
        end
    end
    throw(MethodError(p.apply, (u_sub, level)))
end

function _evaluate_indicator(
        p::IndicatorPort, c::OpenCommunity,
        u::Vector{Float64}, pools, env,
        step_removed::Vector{Float64}, step::Int
    )
    sp_vec = (p.species === :community || p.species === :all) ? copy(u) : copy(u[c.layout[p.species]])
    snap = (
        state = u, species_state = sp_vec, pools = pools, env = env,
        removed = step_removed, step = step,
    )
    if applicable(p.measure, snap)
        return p.measure(snap)
    elseif applicable(p.measure, sp_vec, pools)
        return p.measure(sp_vec, pools)
    else
        throw(MethodError(p.measure, (snap,)))
    end
end

function _normalize_action_payload(payload, valid_ports::Set{Symbol})
    if payload === nothing
        return Dict{Symbol, Any}(), nothing
    end
    pairs_iter = if payload isa NamedTuple
        pairs(payload)
    elseif payload isa AbstractDict
        pairs(payload)
    elseif payload isa Pair
        (payload,)
    else
        throw(
            ArgumentError(
                "Action payload must be a NamedTuple, Dict, Pair, or nothing; got $(typeof(payload))"
            )
        )
    end
    levels = Dict{Symbol, Any}()
    steps_spec = nothing
    for (k_raw, v) in pairs_iter
        k = Symbol(k_raw)
        if k === :steps && !(k in valid_ports)
            steps_spec = v
        else
            k in valid_ports || throw(
                ArgumentError(
                    "Action references unknown ManagementPort :$k (available: $(sort!(collect(valid_ports))))"
                )
            )
            levels[k] = v
        end
    end
    return levels, steps_spec
end

function _normalize_actions(actions, valid_ports::Set{Symbol})
    raw_pairs = if actions isa NamedTuple
        Pair{Symbol, Any}[k => actions[k] for k in keys(actions)]
    elseif actions isa AbstractDict
        Pair{Symbol, Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractVector
        isempty(actions) && throw(ArgumentError("actions must be non-empty"))
        if all(x -> x isa Pair, actions)
            Pair{Symbol, Any}[Symbol(first(x)) => last(x) for x in actions]
        else
            Pair{Symbol, Any}[Symbol(:action_, i) => x for (i, x) in enumerate(actions)]
        end
    else
        throw(
            ArgumentError(
                "actions must be a Vector of Pairs, NamedTuple, Dict, or Vector of payloads; got $(typeof(actions))"
            )
        )
    end
    isempty(raw_pairs) && throw(ArgumentError("actions must be non-empty"))
    labels = Symbol[first(p) for p in raw_pairs]
    allunique(labels) || throw(ArgumentError("action names must be unique, got $labels"))
    parsed = Tuple{Symbol, Dict{Symbol, Any}, Any}[]
    for (lbl, payload) in raw_pairs
        lvls, steps_spec = _normalize_action_payload(payload, valid_ports)
        push!(parsed, (lbl, lvls, steps_spec))
    end
    return parsed
end

function _resolve_rollout_envs(horizon::Int, parameters, env, envs)
    if envs !== nothing
        length(envs) >= horizon || throw(
            DimensionMismatch(
                "envs has length $(length(envs)), shorter than horizon = $horizon"
            )
        )
        base_envs = Any[envs[t] for t in 1:horizon]
    else
        base = env !== nothing ? env : parameters
        base_envs = Any[base for _ in 1:horizon]
    end
    if envs !== nothing && parameters !== nothing
        if parameters isa NamedTuple
            base_envs = Any[e isa NamedTuple ? merge(e, parameters) : parameters for e in base_envs]
        end
    elseif env !== nothing && parameters !== nothing && env isa NamedTuple && parameters isa NamedTuple
        merged = merge(env, parameters)
        base_envs = Any[merged for _ in 1:horizon]
    end
    return base_envs
end

function _rollout_single(
        mc::ManagedOpenCommunity, u0_vec::Vector{Float64},
        port_levels::Dict{Symbol, Any}, steps_spec,
        step_envs::AbstractVector, horizon::Int
    )
    c = mc.community
    n_state = length(c)
    active_steps = steps_spec === nothing ? (1:horizon) : steps_spec

    states = Matrix{Float64}(undef, horizon + 1, n_state)
    removed = zeros(Float64, horizon + 1, n_state)
    u = copy(u0_vec)
    states[1, :] = u

    iport_names = Symbol[p.name for p in mc.indicator_ports]
    ind_series = Dict{Symbol, Vector{Any}}(nm => Vector{Any}(undef, horizon + 1) for nm in iport_names)

    # Initial indicators at t = 0
    pools0 = pool_totals(c, u, first(step_envs))
    zero_rem = zeros(Float64, n_state)
    for p in mc.indicator_ports
        ind_series[p.name][1] = _evaluate_indicator(p, c, u, pools0, first(step_envs), zero_rem, 0)
    end

    port_idx_map = Dict{Symbol, Vector{Int}}(p.name => _port_indices(c, p) for p in mc.management_ports)

    for t in 1:horizon
        env_t = step_envs[t]
        u_next = advance(c, u, env_t)
        step_rem = zeros(Float64, n_state)
        if t in active_steps
            for p in mc.management_ports
                haskey(port_levels, p.name) || continue
                u_before = copy(u_next)
                u_next = _apply_management_port(p, u_next, port_idx_map[p.name], port_levels[p.name])
                @. step_rem += max(0.0, u_before - u_next)
            end
        end
        states[t + 1, :] = u_next
        removed[t + 1, :] = step_rem

        pools_t = pool_totals(c, u_next, env_t)
        for p in mc.indicator_ports
            ind_series[p.name][t + 1] = _evaluate_indicator(p, c, u_next, pools_t, env_t, step_rem, t)
        end
        u = u_next
    end

    ind_nt = NamedTuple{Tuple(iport_names)}(
        Tuple(
            begin
                vals = ind_series[nm]
                all(v -> v isa Real, vals) ? Float64[Float64(v) for v in vals] : vals
            end
                for nm in iport_names
        )
    )
    term_nt = NamedTuple{Tuple(iport_names)}(Tuple(ind_nt[nm][end] for nm in iport_names))
    return (states = states, removed = removed, indicators = ind_nt, terminal_indicators = term_nt)
end

"""
    rollout_outcomes(mc::ManagedOpenCommunity, u0, actions;
                     horizon = 5, parameters = nothing,
                     env = nothing, envs = nothing) -> NamedTuple

Run finite-horizon deterministic rollouts of `mc` from initial state `u0` across discrete
`actions`, evaluating all [`IndicatorPort`](@ref)s at every step `0:horizon` and emitting a
`ResilienceCore.ModelLedger`.

`actions` may be a `Vector` of `label => payload` pairs, a `NamedTuple`, or a `Dict`, where
each payload maps [`ManagementPort`](@ref) names to intervention levels (and optionally
`steps` restricting when interventions apply; `(;)` or `nothing` is the unmanaged baseline).

Returns a `NamedTuple` with fields:
- `actions::Vector{Symbol}`: ordered action labels
- `horizon::Int`: rollout horizon
- `trajectories::NamedTuple`: per-action `(horizon + 1) × length(mc)` state matrices
- `removed::NamedTuple`: per-action `(horizon + 1) × length(mc)` step-removal matrices
- `indicators::NamedTuple`: per-action `NamedTuple` of length-(horizon + 1) indicator series
- `terminal_indicators::NamedTuple`: per-action `NamedTuple` of indicator values at `t = horizon`
- `ledger::ResilienceCore.ModelLedger`: provenance ledger recording the rollout
"""
function rollout_outcomes(
        mc::ManagedOpenCommunity, u0, actions;
        horizon::Int = 5,
        parameters = nothing,
        env = nothing,
        envs = nothing
    )
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
    u0_vec = state_vector(mc.community, u0)
    valid_ports = Set{Symbol}(p.name for p in mc.management_ports)
    parsed_actions = _normalize_actions(actions, valid_ports)
    step_envs = _resolve_rollout_envs(horizon, parameters, env, envs)

    action_labels = Symbol[a[1] for a in parsed_actions]
    traj_vals = Matrix{Float64}[]
    rem_vals = Matrix{Float64}[]
    ind_vals = NamedTuple[]
    term_vals = NamedTuple[]

    for (_, port_levels, steps_spec) in parsed_actions
        r = _rollout_single(mc, u0_vec, port_levels, steps_spec, step_envs, horizon)
        push!(traj_vals, r.states)
        push!(rem_vals, r.removed)
        push!(ind_vals, r.indicators)
        push!(term_vals, r.terminal_indicators)
    end

    base_ledger = derivation_ledger(mc)
    ev = DerivationEvent(
        :rollout, base_ledger.model_name;
        inputs = action_labels,
        witness = Dict{Symbol, Any}(
            :actions => action_labels,
            :horizon => horizon,
            :n_actions => length(action_labels),
            :management_ports => Symbol[p.name for p in mc.management_ports],
            :indicator_ports => Symbol[p.name for p in mc.indicator_ports],
            :n_states => length(mc.community),
        ),
        verification = :checked_runtime,
        note = "Finite-horizon rollout over $(length(action_labels)) action(s) for horizon=$horizon"
    )
    ledger = record_event(base_ledger, ev)

    key_tup = Tuple(action_labels)
    return (
        actions = action_labels,
        horizon = horizon,
        trajectories = NamedTuple{key_tup}(Tuple(traj_vals)),
        removed = NamedTuple{key_tup}(Tuple(rem_vals)),
        indicators = NamedTuple{key_tup}(Tuple(ind_vals)),
        terminal_indicators = NamedTuple{key_tup}(Tuple(term_vals)),
        ledger = ledger,
    )
end

# ---------------------------------------------------------------------------
# Discretized transition kernels & reward table (Catlab-free Bridge 5 output)
# ---------------------------------------------------------------------------

function _normalize_state_samples(c::OpenCommunity, item)
    # Single flat numeric state vector
    if item isa AbstractVector{<:Real}
        return Vector{Float64}[state_vector(c, item)]
        # Single species => stages pair list
    elseif item isa AbstractVector{<:Pair}
        return Vector{Float64}[state_vector(c, item)]
        # Ensemble of state samples inside one bin
    elseif item isa AbstractVector || item isa Tuple
        isempty(item) && throw(ArgumentError("state bin sample list must be non-empty"))
        return Vector{Float64}[state_vector(c, x) for x in item]
    else
        throw(ArgumentError("Unsupported state bin representative of type $(typeof(item))"))
    end
end

function _parse_state_bins(c::OpenCommunity, state_bins, classify)
    if state_bins isa NamedTuple &&
            (haskey(state_bins, :labels) || haskey(state_bins, :states)) &&
            (haskey(state_bins, :samples) || haskey(state_bins, :representatives))
        labels = Symbol[Symbol(s) for s in (haskey(state_bins, :labels) ? state_bins.labels : state_bins.states)]
        raw_samples = haskey(state_bins, :samples) ? state_bins.samples : state_bins.representatives
        length(labels) == length(raw_samples) || throw(
            DimensionMismatch(
                "state_bins labels ($(length(labels))) and samples ($(length(raw_samples))) must have equal length"
            )
        )
        bin_samples = [_normalize_state_samples(c, s) for s in raw_samples]
        clf = classify !== nothing ? classify : get(state_bins, :classify, nothing)
    else
        raw_pairs = if state_bins isa NamedTuple
            Pair{Symbol, Any}[k => state_bins[k] for k in keys(state_bins)]
        elseif state_bins isa AbstractDict
            Pair{Symbol, Any}[Symbol(k) => v for (k, v) in pairs(state_bins)]
        elseif state_bins isa AbstractVector && all(x -> x isa Pair, state_bins)
            Pair{Symbol, Any}[Symbol(first(x)) => last(x) for x in state_bins]
        else
            throw(
                ArgumentError(
                    "state_bins must be a Vector of `label => state(s)` Pairs, a NamedTuple, a Dict, " *
                        "or `(labels=..., samples=..., classify=...)`; got $(typeof(state_bins))"
                )
            )
        end
        isempty(raw_pairs) && throw(ArgumentError("state_bins must be non-empty"))
        labels = Symbol[first(p) for p in raw_pairs]
        bin_samples = [_normalize_state_samples(c, last(p)) for p in raw_pairs]
        clf = classify
    end

    isempty(labels) && throw(ArgumentError("state_bins must be non-empty"))
    allunique(labels) || throw(ArgumentError("state bin labels must be unique, got $labels"))

    centroids = [sum(samps) ./ length(samps) for samps in bin_samples]
    label_to_idx = Dict{Symbol, Int}(lbl => i for (i, lbl) in enumerate(labels))

    classifier = if clf === nothing
        u -> argmin(i -> norm(u .- centroids[i]), 1:length(centroids))
    else
        function (u)
            res = clf(u)
            if res isa Integer
                (1 <= res <= length(labels)) || throw(
                    ArgumentError(
                        "classify returned bin index $res outside 1:$(length(labels))"
                    )
                )
                return Int(res)
            elseif res isa Symbol
                haskey(label_to_idx, res) || throw(
                    ArgumentError(
                        "classify returned unknown bin label :$res (available: $labels)"
                    )
                )
                return label_to_idx[res]
            else
                throw(
                    ArgumentError(
                        "classify must return an Int bin index or Symbol label, got $(typeof(res))"
                    )
                )
            end
        end
    end

    return labels, bin_samples, classifier
end

function _extract_sample_reward(
        mc::ManagedOpenCommunity, rollout_res,
        reward_indicator::Union{Nothing, Symbol},
        reward_fn
    )
    if reward_fn !== nothing
        return Float64(reward_fn(rollout_res))
    elseif reward_indicator !== nothing
        haskey(rollout_res.terminal_indicators, reward_indicator) || throw(
            ArgumentError(
                "Unknown reward_indicator :$reward_indicator (available: $(keys(rollout_res.terminal_indicators)))"
            )
        )
        val = rollout_res.terminal_indicators[reward_indicator]
        val isa Real || throw(
            ArgumentError(
                "reward_indicator :$reward_indicator returned non-numeric value $(repr(val)); pass `reward_fn` instead"
            )
        )
        return Float64(val)
    elseif !isempty(mc.indicator_ports)
        first_name = first(mc.indicator_ports).name
        val = rollout_res.terminal_indicators[first_name]
        if val isa Real
            return Float64(val)
        end
    end
    return Float64(sum(view(rollout_res.states, size(rollout_res.states, 1), :)))
end

"""
    discretize_rollout_kernels(mc::ManagedOpenCommunity, state_bins, actions;
                               horizon = 1, parameters = nothing,
                               env = nothing, envs = nothing,
                               classify = nothing,
                               reward_indicator = nothing,
                               reward_fn = nothing) -> NamedTuple

Discretize finite-horizon rollouts of `mc` over discrete `state_bins` and `actions` into a
Catlab-free transition-kernel and reward representation ready for
`CategoricalDecisionAnalysis` or `OpenInfluenceDiagram` consumption.

`state_bins` may be:
- a `Vector` of `label => state` (or `label => [state1, state2, ...]`) pairs, a `NamedTuple`,
  or a `Dict` (assigning terminal states to the nearest bin centroid unless `classify` is given);
- a `NamedTuple` `(labels = ..., samples = ..., classify = ...)` with an explicit classifier
  mapping state vectors to bin labels or indices.

Returns a `NamedTuple` with fields:
- `states::Vector{Symbol}`: ordered discrete state bin labels (length `S`)
- `actions::Vector{Symbol}`: ordered action labels (length `A`)
- `transitions::NamedTuple`: per-action `S × S` **column-stochastic** transition matrices
  `P[next_state, curr_state] = P(S_{t+h} | S_t, action)`
- `rewards::Matrix{Float64}`: `A × S` expected reward matrix (`rewards[a, s]`)
- `horizon::Int`: rollout step horizon per transition
- `ledger::ResilienceCore.ModelLedger`: provenance ledger recording the kernel discretization
"""
function discretize_rollout_kernels(
        mc::ManagedOpenCommunity, state_bins, actions;
        horizon::Int = 1,
        parameters = nothing,
        env = nothing,
        envs = nothing,
        classify = nothing,
        reward_indicator::Union{Nothing, Symbol} = nothing,
        reward_fn = nothing
    )
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
    state_labels, bin_samples, classifier = _parse_state_bins(mc.community, state_bins, classify)
    valid_ports = Set{Symbol}(p.name for p in mc.management_ports)
    parsed_actions = _normalize_actions(actions, valid_ports)
    step_envs = _resolve_rollout_envs(horizon, parameters, env, envs)

    nS = length(state_labels)
    nA = length(parsed_actions)
    action_labels = Symbol[a[1] for a in parsed_actions]

    trans_mats = Matrix{Float64}[]
    rewards = zeros(Float64, nA, nS)

    for (a_idx, (_, port_levels, steps_spec)) in enumerate(parsed_actions)
        P = zeros(Float64, nS, nS)
        for j in 1:nS
            samps = bin_samples[j]
            n_samps = length(samps)
            rew_sum = 0.0
            for u0_vec in samps
                r = _rollout_single(mc, u0_vec, port_levels, steps_spec, step_envs, horizon)
                u_end = vec(r.states[end, :])
                i = classifier(u_end)
                P[i, j] += 1.0 / n_samps
                rew_sum += _extract_sample_reward(mc, r, reward_indicator, reward_fn)
            end
            rewards[a_idx, j] = rew_sum / n_samps
        end
        push!(trans_mats, P)
    end

    base_ledger = derivation_ledger(mc)
    ev = DerivationEvent(
        :coarsen, base_ledger.model_name;
        inputs = action_labels,
        witness = Dict{Symbol, Any}(
            :states => state_labels,
            :actions => action_labels,
            :horizon => horizon,
            :n_state_bins => nS,
            :n_actions => nA,
            :samples_per_bin => Int[length(s) for s in bin_samples],
        ),
        verification = :checked_runtime,
        note = "Discretized rollout kernels over $(nS) state bin(s) and $(nA) action(s) (horizon=$horizon)"
    )
    ledger = record_event(base_ledger, ev)

    return (
        states = state_labels,
        actions = action_labels,
        transitions = NamedTuple{Tuple(action_labels)}(Tuple(trans_mats)),
        rewards = rewards,
        horizon = horizon,
        ledger = ledger,
    )
end
