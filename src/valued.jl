"""
Valued projection nets: LabelledProjectionNet + stage names + sparse transition values.

Follows the AlgebraicPetri `LabelledReactionNet` pattern — bundles categorical
structure with numeric data.

# Example
```julia
vnet = ValuedProjectionNet([:seed, :small, :large],
    :survival => [(:seed => :small) => 0.2, (:small => :large) => 0.4,
                  (:small => :small) => 0.3, (:large => :large) => 0.7],
    :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0])
```
"""

"""
    ValuedProjectionNet{T<:Real}

A projection net with named stages and sparse numeric values per transition.

# Fields
- `net::LabelledProjectionNet`: Multi-stage, multi-transition categorical topology with one
  `:S` part per stage (in `stage_names` order) and one `:T` part per elementary `(from => to)`
  transition entry (ordered by sorted transition process name, then entry order)
- `stage_names::Vector{Symbol}`: Ordered stage/bin labels
- `transition_values::Dict{Symbol, Vector{Pair{Pair{Symbol,Symbol}, T}}}`: Sparse entries per transition
"""
struct ValuedProjectionNet{T <: Real}
    net::LabelledProjectionNet
    stage_names::Vector{Symbol}
    transition_values::Dict{Symbol, Vector{Pair{Pair{Symbol, Symbol}, T}}}
end

# Promote Integer/Rational values to Float64 while preserving floating-point types
# (Float32, Float64, BigFloat) and non-AbstractFloat Real types such as ForwardDiff.Dual.
_valued_eltype(::Type{T}) where {T <: Real} =
    (T <: Integer || T <: Rational) ? Float64 : T
_net_eltype(::ValuedProjectionNet{T}) where {T} = T

function _build_valued_net(
        stage_names::AbstractVector{Symbol},
        transition_values::AbstractDict{Symbol, <:AbstractVector}
    )
    net = LabelledProjectionNet()
    stage_idx = Dict{Symbol, Int}()
    for s in stage_names
        sid = add_part!(net, :S; sname = s)
        stage_idx[s] = sid
    end
    for tname_val in sort!(collect(keys(transition_values)))
        for ((from, to), _) in transition_values[tname_val]
            tid = add_part!(net, :T; tname = tname_val)
            add_part!(net, :Src; src_t = tid, src_s = stage_idx[from])
            add_part!(net, :Tgt; tgt_t = tid, tgt_s = stage_idx[to])
        end
    end
    return net
end

"""
    ValuedProjectionNet(stage_names, transitions...)

Construct a `ValuedProjectionNet` from named stages and transition specifications.

Each transition is `name => [(from => to) => value, ...]`.

# Example
```julia
vnet = ValuedProjectionNet([:seed, :small, :large],
    :survival => [(:seed => :small) => 0.2, (:large => :large) => 0.7],
    :fecundity => [(:large => :seed) => 5.0])
```
"""
function ValuedProjectionNet(
        stage_names::AbstractVector{Symbol},
        transitions::Pair{Symbol, <:AbstractVector{<:Pair{Pair{Symbol, Symbol}, <:Real}}}...
    )
    stage_set = Set(stage_names)

    # Validate all stage references and determine element type
    all_vals = Real[]
    for (tname_val, entries) in transitions
        for ((from, to), val) in entries
            from in stage_set || throw(ArgumentError("Unknown stage name :$from in transition :$tname_val"))
            to in stage_set || throw(ArgumentError("Unknown stage name :$to in transition :$tname_val"))
            push!(all_vals, val)
        end
    end

    T = isempty(all_vals) ? Float64 : _valued_eltype(promote_type(map(typeof, all_vals)...))

    # Store transition values with promoted type
    tv = Dict{Symbol, Vector{Pair{Pair{Symbol, Symbol}, T}}}()
    for (tname_val, entries) in transitions
        tv[tname_val] = [((from => to) => convert(T, val)) for ((from, to), val) in entries]
    end

    # Build the real multi-stage, multi-transition LabelledProjectionNet
    ordered_stages = collect(Symbol, stage_names)
    net = _build_valued_net(ordered_stages, tv)

    return ValuedProjectionNet{T}(net, ordered_stages, tv)
end

"""
    stage_names(vnet::ValuedProjectionNet)

Return the ordered stage names.
"""
stage_names(vnet::ValuedProjectionNet) = vnet.stage_names

"""
    transition_names(vnet::ValuedProjectionNet)

Return the transition names. The names are stored in a `Dict`, so their order is not
fixed; use `sort(transition_names(vnet))` for a reproducible order.
"""
transition_names(vnet::ValuedProjectionNet) = collect(keys(vnet.transition_values))

function _stage_index(vnet::ValuedProjectionNet)
    return Dict(s => i for (i, s) in enumerate(vnet.stage_names))
end

function _transition_matrix(
        vnet::ValuedProjectionNet{T}, tname_val::Symbol,
        stage_idx::AbstractDict{Symbol, Int}
    ) where {T}
    haskey(vnet.transition_values, tname_val) ||
        throw(ArgumentError("Unknown transition :$tname_val"))
    n = length(vnet.stage_names)
    M = zeros(T, n, n)
    for ((from, to), val) in vnet.transition_values[tname_val]
        M[stage_idx[to], stage_idx[from]] += val
    end
    return M
end

"""
    transition_matrix(vnet::ValuedProjectionNet, tname::Symbol)

Materialize a single transition's sparse entries to a dense matrix.
Convention: `(from => to) => value` sets `M[to_idx, from_idx] = value`.
"""
function transition_matrix(vnet::ValuedProjectionNet{T}, tname_val::Symbol) where {T}
    return _transition_matrix(vnet, tname_val, _stage_index(vnet))
end

"""
    to_matrix(vnet::ValuedProjectionNet)

Materialize the sum of all transition matrices.
"""
function to_matrix(vnet::ValuedProjectionNet{T}) where {T}
    n = length(vnet.stage_names)
    A = zeros(T, n, n)
    stage_idx = _stage_index(vnet)
    for tname_val in keys(vnet.transition_values)
        A .+= _transition_matrix(vnet, tname_val, stage_idx)
    end
    return A
end

# ---------------------------------------------------------------------------
# merge: compose ValuedProjectionNets from smaller pieces
# ---------------------------------------------------------------------------

function _merge_two(a::ValuedProjectionNet{Ta}, b::ValuedProjectionNet{Tb}) where {Ta, Tb}
    a.stage_names == b.stage_names || throw(
        ArgumentError(
            "Cannot merge ValuedProjectionNets with different stage names: " *
                "$(a.stage_names) vs $(b.stage_names)"
        )
    )

    overlap = intersect(keys(a.transition_values), keys(b.transition_values))
    isempty(overlap) || throw(
        ArgumentError(
            "Transition names overlap: $(collect(overlap)). " *
                "Use distinct names or map_values to modify existing transitions."
        )
    )

    T = promote_type(Ta, Tb)

    merged_tv = Dict{Symbol, Vector{Pair{Pair{Symbol, Symbol}, T}}}()
    for (k, v) in a.transition_values
        merged_tv[k] = [((e.first.first => e.first.second) => convert(T, e.second)) for e in v]
    end
    for (k, v) in b.transition_values
        merged_tv[k] = [((e.first.first => e.first.second) => convert(T, e.second)) for e in v]
    end

    stages = copy(a.stage_names)
    net = _build_valued_net(stages, merged_tv)

    return ValuedProjectionNet{T}(net, stages, merged_tv)
end

"""
    merge(a::ValuedProjectionNet, b::ValuedProjectionNet)

Combine two `ValuedProjectionNet`s that share the **same stage names** (same order)
but have **disjoint transition names** into a single net containing all transitions.

This lets you build complex models from small, readable pieces:

```julia
surv = ValuedProjectionNet([:egg, :larva, :adult],
    :survival => [(:egg => :larva) => 0.5, (:larva => :adult) => 0.3])
fec  = ValuedProjectionNet([:egg, :larva, :adult],
    :fecundity => [(:adult => :egg) => 10.0])
full = merge(surv, fec)          # contains both :survival and :fecundity
to_matrix(full) == to_matrix(surv) + to_matrix(fec)  # true
```

Errors if the stage names differ or if any transition name appears in both nets.
Supports variadic calls: `merge(a, b, c, ...)`.
"""
function Base.merge(a::ValuedProjectionNet{Ta}, b::ValuedProjectionNet{Tb}) where {Ta, Tb}
    return _merge_two(a, b)
end

function Base.merge(
        a::ValuedProjectionNet, b::ValuedProjectionNet,
        rest::ValuedProjectionNet...
    )
    return foldl(_merge_two, rest; init = _merge_two(a, b))
end

# ---------------------------------------------------------------------------
# map_values: transform transition entries selectively
# ---------------------------------------------------------------------------

"""
    map_values(f, vnet::ValuedProjectionNet, tname::Symbol)

Return a new `ValuedProjectionNet` where every entry `(from => to) => val`
in transition `tname` is replaced by `(from => to) => f((from, to), val)`.
All other transitions are unchanged.

Useful for applying genotype- or environment-specific modifiers without
rebuilding the whole net:

```julia
# Reduce larval survival by Bt mortality factor
vnet_bt = map_values(bollworm, :survival) do (from, to), val
    from == :larva ? val * (1 - μ_bt) : val
end
```
"""
function map_values(f, vnet::ValuedProjectionNet{T}, tname::Symbol) where {T}
    haskey(vnet.transition_values, tname) ||
        throw(ArgumentError("Unknown transition :$tname"))

    entries = vnet.transition_values[tname]
    new_entries = [(e.first => f(e.first, e.second)) for e in entries]

    # Determine new element type
    new_vals = [e.second for e in new_entries]
    S = isempty(new_vals) ? T : _valued_eltype(promote_type(T, map(typeof, new_vals)...))

    new_tv = Dict{Symbol, Vector{Pair{Pair{Symbol, Symbol}, S}}}()
    for (k, v) in vnet.transition_values
        if k == tname
            new_tv[k] = [((e.first.first => e.first.second) => convert(S, e.second)) for e in new_entries]
        else
            new_tv[k] = [((e.first.first => e.first.second) => convert(S, e.second)) for e in v]
        end
    end

    return ValuedProjectionNet{S}(vnet.net, copy(vnet.stage_names), new_tv)
end

"""
    map_values(f, vnet::ValuedProjectionNet)

Apply `f((from, to), val)` to **all** transitions. Returns a new net.

```julia
# Scale all transition values by 0.9
scaled = map_values(bollworm) do _, val
    0.9 * val
end
```
"""
function map_values(f, vnet::ValuedProjectionNet{T}) where {T}
    result = vnet
    for tname in keys(vnet.transition_values)
        result = map_values(f, result, tname)
    end
    return result
end

# ---------------------------------------------------------------------------
# Unicode operators
# ---------------------------------------------------------------------------

"""
    a ⊕ b

Direct sum (merge) of two `ValuedProjectionNet`s. Equivalent to `merge(a, b)`.

Type `\\oplus<TAB>` in the Julia REPL or a supporting editor.

```julia
full = survival_net ⊕ fecundity_net          # two pieces
full = survival_net ⊕ fecundity_net ⊕ aging   # left-associative chain
```
"""
⊕(a::ValuedProjectionNet, b::ValuedProjectionNet) = _merge_two(a, b)

"""
    vnet ⊘ (:transition_name => f)

Apply `map_values(f, vnet, :transition_name)`. Equivalent to:

```julia
map_values(f, vnet, :transition_name)
```

Type `\\oslash<TAB>` in the Julia REPL or a supporting editor.

```julia
# Halve larval survival
vnet_bt = bollworm ⊘ (:survival => ((from, _), val) -> from == :larva ? val * 0.5 : val)
```

For complex transformations, prefer the `map_values` do-block form instead.
"""
⊘(vnet::ValuedProjectionNet, p::Pair{Symbol, <:Function}) = map_values(p.second, vnet, p.first)
