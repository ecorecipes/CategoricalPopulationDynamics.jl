"""
Compositional provenance & audit ledger (Phase B.2).

Extends `ResilienceCore.derivation_events` and `ResilienceCore.derivation_ledger` for
`ValuedProjectionNet`, `ResponsiveProjectionNet`, `PooledProjectionSystem`, and
`OpenCommunity`, so every net construction, response/inflow/stratification layer, and
undirected-wiring-diagram community composition produces a deterministic, JSON- and
Markdown-exportable `ResilienceCore.ModelLedger`.
"""

function _uwd_summary(d)
    nb = nparts(d, :Box)
    nj = nparts(d, :Junction)
    np = nparts(d, :Port)
    no = nparts(d, :OuterPort)
    j_vars = try
        Symbol[Symbol(v) for v in subpart(d, :variable)]
    catch
        Symbol[]
    end
    b_names = try
        Symbol[Symbol(b) for b in subpart(d, :name)]
    catch
        Symbol[]
    end
    outer_j = Int[junction(d, q; outer = true) for q in 1:no]
    box_j = [Int[junction(d, p) for p in ports(d, b)] for b in 1:nb]
    return Dict{Symbol, Any}(
        :n_boxes => nb,
        :n_junctions => nj,
        :n_ports => np,
        :n_outer_ports => no,
        :junction_variables => j_vars,
        :box_names => b_names,
        :outer_junctions => outer_j,
        :box_junctions => box_j,
    )
end

function derivation_events(vnet::ValuedProjectionNet; name::Symbol = :valued_projection_net)
    stages = copy(stage_names(vnet))
    transitions = _ordered_transition_names(vnet)
    n_entries = sum((length(vnet.transition_values[t]) for t in transitions); init = 0)
    witness = Dict{Symbol, Any}(
        :stages => stages,
        :transitions => transitions,
        :n_stages => length(stages),
        :n_transitions => length(transitions),
        :n_entries => n_entries,
    )
    ev = DerivationEvent(
        :build, name;
        inputs = transitions,
        witness = witness,
        verification = :checked_runtime,
        note = "ValuedProjectionNet with $(length(stages)) stage(s) and $(length(transitions)) transition(s)"
    )
    return DerivationEvent[ev]
end

function derivation_ledger(vnet::ValuedProjectionNet; name::Symbol = :valued_projection_net)
    events = derivation_events(vnet; name = name)
    meta = Dict{Symbol, Any}(
        :type => :ValuedProjectionNet,
        :n_stages => length(stage_names(vnet)),
        :n_transitions => length(vnet.transition_values),
    )
    return ModelLedger(name, events, meta)
end

function derivation_events(net::ResponsiveProjectionNet; name::Symbol = :responsive_projection_net)
    events = derivation_events(net.base; name = name)
    stages = stage_names(net)
    stage_set = Set(stages)

    aggregate_groups = sort!(Symbol[g for (g, idx) in net.groups if length(idx) > 1 || !(g in stage_set)])
    has_stratum_scoped = any(
        p -> (p.second isa _StratumScoped) ||
            (p.second isa _RefinedResponse && p.second.f isa _StratumScoped),
        net.responses
    ) ||
        any(p -> p.second isa _StratumScoped, net.inflows)
    has_refined = any(p -> p.second isa _RefinedResponse, net.responses)

    if !isempty(aggregate_groups) || has_stratum_scoped || has_refined
        witness = Dict{Symbol, Any}(
            :stages => copy(stages),
            :aggregate_groups => aggregate_groups,
            :n_stages => length(stages),
            :stratum_scoped => has_stratum_scoped,
            :refined_responses => has_refined,
        )
        push!(
            events, DerivationEvent(
                :stratify, name;
                inputs = aggregate_groups,
                witness = witness,
                verification = :checked_runtime,
                note = "Refined/stratified ResponsiveProjectionNet ($(length(stages)) stage(s), $(length(aggregate_groups)) aggregate group(s))"
            )
        )
    end

    if !isempty(net.responses)
        resp_transitions = unique(Symbol[p.first for p in net.responses])
        witness = Dict{Symbol, Any}(
            :transitions => resp_transitions,
            :n_responses => length(net.responses),
            :fecundity => copy(net.fecundity),
        )
        push!(
            events, DerivationEvent(
                :respond, name;
                inputs = resp_transitions,
                witness = witness,
                verification = :checked_runtime,
                note = "$(length(net.responses)) response(s) attached across $(length(resp_transitions)) transition(s)"
            )
        )
    end

    if !isempty(net.inflows)
        inflow_stages = unique(Symbol[p.first for p in net.inflows])
        witness = Dict{Symbol, Any}(
            :stages => inflow_stages,
            :n_inflows => length(net.inflows),
        )
        push!(
            events, DerivationEvent(
                :inflow, name;
                inputs = inflow_stages,
                witness = witness,
                verification = :checked_runtime,
                note = "$(length(net.inflows)) inflow(s) attached to $(length(inflow_stages)) stage(s)"
            )
        )
    end

    if !isempty(net.after)
        witness = Dict{Symbol, Any}(:n_after => length(net.after))
        push!(
            events, DerivationEvent(
                :after_step, name;
                witness = witness,
                verification = :checked_runtime,
                note = "$(length(net.after)) after-step hook(s) attached"
            )
        )
    end

    return events
end

function derivation_ledger(net::ResponsiveProjectionNet; name::Symbol = :responsive_projection_net)
    events = derivation_events(net; name = name)
    meta = Dict{Symbol, Any}(
        :type => :ResponsiveProjectionNet,
        :n_stages => length(stage_names(net)),
        :n_transitions => length(net.compiled),
        :n_responses => length(net.responses),
        :n_inflows => length(net.inflows),
        :n_after => length(net.after),
        :fecundity => copy(net.fecundity),
        :meshes => Symbol[m.name for m in net.meshes],
    )
    return ModelLedger(name, events, meta)
end

function derivation_ledger(sys::PooledProjectionSystem; name::Symbol = :pooled_projection_system)
    comps = copy(component_names(sys))
    pools = copy(pool_names(sys))
    children = ModelLedger[derivation_ledger(sys[sp]; name = sp) for sp in comps]
    witness = Dict{Symbol, Any}(
        :components => comps,
        :pools => pools,
        :n_components => length(comps),
        :n_pools => length(pools),
    )
    ev = DerivationEvent(
        :compose, name;
        inputs = comps,
        witness = witness,
        verification = :checked_runtime,
        note = "PooledProjectionSystem over $(length(comps)) component(s) and $(length(pools)) pool(s)"
    )
    meta = Dict{Symbol, Any}(
        :type => :PooledProjectionSystem,
        :components => comps,
        :pools => pools,
    )
    return merge_ledgers(name, children, ev; metadata = meta)
end

derivation_events(sys::PooledProjectionSystem; name::Symbol = :pooled_projection_system) =
    derivation_events(derivation_ledger(sys; name = name))

function _species_ledger(c::OpenCommunity, sp::Symbol; ledger_name::Symbol = sp)
    net = c.nets[sp]
    base_ledger = derivation_ledger(net; name = ledger_name)
    occupied = unique(Symbol[pool for (pool, comp, _) in c.contributions if comp === sp])
    alias_map = get(c.aliases, sp, Dict{Symbol, Symbol}())
    local_pools = sort!(collect(keys(alias_map)))
    occupied_set = Set(occupied)
    read_pools = Symbol[p for p in local_pools if !(get(alias_map, p, p) in occupied_set)]
    witness = Dict{Symbol, Any}(
        :species => sp,
        :stages => copy(stage_names(net)),
        :occupied_pools => occupied,
        :read_pools => read_pools,
        :local_pools => local_pools,
        :pool_aliases => Dict{Symbol, Symbol}(alias_map),
    )
    ev = DerivationEvent(
        :species, sp;
        inputs = occupied,
        witness = witness,
        verification = :checked_runtime,
        note = "OpenCommunity species :$(sp) ($(length(stage_names(net))) stage(s), $(length(occupied)) occupied pool(s), $(length(read_pools)) read-only pool(s))"
    )
    return record_event(base_ledger, ev)
end

function derivation_ledger(c::OpenCommunity; name::Union{Nothing, Symbol} = nothing)
    sps = copy(species_names(c))
    exposed = copy(pool_names(c))
    all_p = copy(pool_names(c; internal = true))
    d = diagram(c)

    if d === nothing && length(sps) == 1
        sp = only(sps)
        model_name = name === nothing ? sp : name
        l = _species_ledger(c, sp; ledger_name = model_name)
        meta = copy(l.metadata)
        meta[:type] = :OpenCommunity
        meta[:is_leaf] = true
        meta[:species] = sps
        meta[:exposed_pools] = exposed
        meta[:all_pools] = all_p
        return ModelLedger(model_name, l.events, meta)
    end

    children = ModelLedger[_species_ledger(c, sp) for sp in sps]
    model_name = name === nothing ? (isempty(sps) ? :open_community : Symbol(join(sps, "_"))) : name
    exposed_set = Set(exposed)
    internal_p = Symbol[p for p in all_p if !(p in exposed_set)]

    if d !== nothing
        uwd = _uwd_summary(d)
        witness = Dict{Symbol, Any}(
            :species => sps,
            :exposed_pools => exposed,
            :all_pools => all_p,
            :internal_pools => internal_p,
            :uwd => uwd,
        )
        ev = DerivationEvent(
            :compose, model_name;
            inputs = sps,
            witness = witness,
            verification = :checked_runtime,
            note = "Composed OpenCommunity over $(uwd[:n_boxes]) UWD box(es) and $(uwd[:n_junctions]) junction(s) ($(length(exposed)) exposed pool(s), $(length(internal_p)) internal)"
        )
        meta = Dict{Symbol, Any}(
            :type => :OpenCommunity,
            :is_leaf => false,
            :species => sps,
            :exposed_pools => exposed,
            :all_pools => all_p,
            :n_boxes => uwd[:n_boxes],
            :n_junctions => uwd[:n_junctions],
        )
        return merge_ledgers(model_name, children, ev; metadata = meta)
    else
        witness = Dict{Symbol, Any}(
            :species => sps,
            :exposed_pools => exposed,
            :all_pools => all_p,
            :internal_pools => internal_p,
        )
        ev = DerivationEvent(
            :subcommunity, model_name;
            inputs = sps,
            witness = witness,
            verification = :checked_runtime,
            note = "Subcommunity of $(length(sps)) species ($(length(exposed)) exposed pool(s))"
        )
        meta = Dict{Symbol, Any}(
            :type => :OpenCommunity,
            :is_leaf => false,
            :species => sps,
            :exposed_pools => exposed,
            :all_pools => all_p,
        )
        return merge_ledgers(model_name, children, ev; metadata = meta)
    end
end

derivation_events(c::OpenCommunity; name::Union{Nothing, Symbol} = nothing) =
    derivation_events(derivation_ledger(c; name = name))

function derivation_events(tpn::TypedProjectionNet; name::Symbol = :typed_projection_net)
    stages = copy(sname(tpn.net))
    processes = sort!(unique(tpn.process_names))
    type_states = copy(sname(tpn.type_net))
    type_transitions = copy(tname(tpn.type_net))
    witness = Dict{Symbol, Any}(
        :stages => stages,
        :processes => processes,
        :n_states => n_states(tpn.net),
        :n_transitions => n_transitions(tpn.net),
        :type_states => type_states,
        :type_transitions => type_transitions,
        :natural => is_natural(tpn.type_map),
    )
    ev = DerivationEvent(
        :type, name;
        inputs = type_transitions,
        witness = witness,
        verification = :checked_runtime,
        note = "TypedProjectionNet ($(n_states(tpn.net)) state(s), $(n_transitions(tpn.net)) transition(s)) typed over $(length(type_states)) state type(s) and $(length(type_transitions)) transition type(s)"
    )
    return DerivationEvent[ev]
end

function derivation_ledger(tpn::TypedProjectionNet; name::Symbol = :typed_projection_net)
    events = derivation_events(tpn; name = name)
    meta = Dict{Symbol, Any}(
        :type => :TypedProjectionNet,
        :n_states => n_states(tpn.net),
        :n_transitions => n_transitions(tpn.net),
        :type_states => copy(sname(tpn.type_net)),
        :type_transitions => copy(tname(tpn.type_net)),
    )
    return ModelLedger(name, events, meta)
end

function derivation_events(
        res::StratificationResult;
        name::Symbol = Symbol(res.factors[1], :_x_, res.factors[2])
    )
    type_states = copy(sname(res.typed.type_net))
    type_transitions = copy(tname(res.typed.type_net))
    n1 = nparts(codom(res.proj1), :S)
    n2 = nparts(codom(res.proj2), :S)
    np = n_states(res.typed.net)
    ntp = n_transitions(res.typed.net)
    u_p = unlabel(res.typed.net)
    commutes = is_natural(res.proj1) &&
        is_natural(res.proj2) &&
        is_natural(res.typed.type_map) &&
        dom(res.proj1) == u_p &&
        dom(res.proj2) == u_p
    witness = Dict{Symbol, Any}(
        :factors => res.factors,
        :n_states_1 => n1,
        :n_states_2 => n2,
        :n_states_pullback => np,
        :n_transitions_pullback => ntp,
        :type_states => type_states,
        :type_transitions => type_transitions,
        :commutes => commutes,
    )
    ev = DerivationEvent(
        :stratify, name;
        inputs = Symbol[res.factors[1], res.factors[2]],
        witness = witness,
        verification = :checked_runtime,
        note = "Catlab pullback stratification $(res.factors[1]) ×_B $(res.factors[2]) ($(n1) ×_B $(n2) -> $(np) state(s), $(ntp) transition(s))"
    )
    return DerivationEvent[ev]
end

function derivation_ledger(
        res::StratificationResult;
        name::Symbol = Symbol(res.factors[1], :_x_, res.factors[2])
    )
    events = derivation_events(res; name = name)
    meta = Dict{Symbol, Any}(
        :type => :StratificationResult,
        :factors => res.factors,
        :n_states_pullback => n_states(res.typed.net),
        :n_transitions_pullback => n_transitions(res.typed.net),
        :type_states => copy(sname(res.typed.type_net)),
        :type_transitions => copy(tname(res.typed.type_net)),
    )
    return ModelLedger(name, events, meta)
end
