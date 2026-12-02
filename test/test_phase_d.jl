# Phase D Wave 2 — Track A tests for CategoricalPopulationDynamics.jl:
# - D.2: End-to-end ForwardDiff & generic Dual compatibility (valued, stage_structure,
#        pullback_stratification, dominant_eigenvalue / lambda elasticities)
# - Bridge 2: Compositional spectral analysis, stratification & measure-weighted lumping
#             (lumping_bound, coarsen_with_bound, pf_coarsen, stratified_spectrum, kronecker_check)
# - Bridge 5: Explicit typed ManagementPort & IndicatorPort on OpenCommunity
#             (ManagedOpenCommunity, with_management_ports, compose_managed,
#              rollout_outcomes, discretize_rollout_kernels, derivation_ledger)

using Test
using LinearAlgebra
using Random
using Catlab
using CategoricalPopulationDynamics
using ForwardDiff
import ResilienceCore

# Minimal self-contained dual number (<: Real, NOT <: AbstractFloat) to verify generic AD
struct _InlineDual <: Real
    val::Float64
    der::Float64
end
_InlineDual(x::Real) = _InlineDual(Float64(x), 0.0)
_InlineDual(x::_InlineDual) = x
Base.convert(::Type{_InlineDual}, x::Real) = _InlineDual(x)
Base.convert(::Type{_InlineDual}, x::_InlineDual) = x
Base.promote_rule(::Type{_InlineDual}, ::Type{T}) where {T <: Real} = _InlineDual
Base.float(x::_InlineDual) = x
Base.zero(::Type{_InlineDual}) = _InlineDual(0.0, 0.0)
Base.one(::Type{_InlineDual}) = _InlineDual(1.0, 0.0)
Base.iszero(x::_InlineDual) = iszero(x.val) && iszero(x.der)
Base.abs(x::_InlineDual) = x.val >= 0 ? x : _InlineDual(-x.val, -x.der)
Base.:+(a::_InlineDual, b::_InlineDual) = _InlineDual(a.val + b.val, a.der + b.der)
Base.:-(a::_InlineDual, b::_InlineDual) = _InlineDual(a.val - b.val, a.der - b.der)
Base.:-(a::_InlineDual) = _InlineDual(-a.val, -a.der)
Base.:*(a::_InlineDual, b::_InlineDual) = _InlineDual(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_InlineDual, b::_InlineDual) = _InlineDual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.:<(a::_InlineDual, b::_InlineDual) = a.val < b.val
Base.:<=(a::_InlineDual, b::_InlineDual) = a.val <= b.val
Base.:(==)(a::_InlineDual, b::_InlineDual) = a.val == b.val

function _fd_gradient(f, x::AbstractVector{Float64}; h::Float64 = 1.0e-6)
    g = zeros(Float64, length(x))
    for i in eachindex(x)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2h)
    end
    return g
end

function _fd_jacobian(f, x::AbstractVector{Float64}; h::Float64 = 1.0e-6)
    y0 = f(x)
    J = zeros(Float64, length(y0), length(x))
    for i in eachindex(x)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        J[:, i] = (f(xp) .- f(xm)) ./ (2h)
    end
    return J
end

@testset "Phase D Wave 2 — Track A (CategoricalPopulationDynamics)" begin

    # -------------------------------------------------------------------------
    # D.2: End-to-end ForwardDiff & generic Dual elasticities
    # -------------------------------------------------------------------------
    @testset "D.2 End-to-end ForwardDiff compatibility" begin
        @testset "ValuedProjectionNet & map_values preserve Dual element types" begin
            d = ForwardDiff.Dual(0.5, 1.0)
            vn = ValuedProjectionNet(
                [:juv, :adult],
                :surv => [(:juv => :adult) => d, (:adult => :adult) => 0.7],
                :fec => [(:adult => :juv) => 3.0]
            )
            @test vn isa ValuedProjectionNet{typeof(d)}
            @test eltype(to_matrix(vn)) === typeof(d)

            # map_values promotes Float64 net to Dual when callback returns Dual
            vn_f = ValuedProjectionNet(
                [:juv, :adult],
                :surv => [(:juv => :adult) => 0.5, (:adult => :adult) => 0.7],
                :fec => [(:adult => :juv) => 3.0]
            )
            vn_d = map_values((_, val) -> val * ForwardDiff.Dual(0.8, 1.0), vn_f, :surv)
            @test vn_d isa ValuedProjectionNet{<:ForwardDiff.Dual}
            @test ForwardDiff.partials(to_matrix(vn_d)[2, 1], 1) ≈ 0.5 atol = 1.0e-14

            # Generic custom Dual (<: Real, NOT <: AbstractFloat)
            id = _InlineDual(0.4, 1.0)
            vn_id = ValuedProjectionNet(
                [:juv, :adult],
                :surv => [(:juv => :adult) => id, (:adult => :adult) => 0.6],
                :fec => [(:adult => :juv) => 4.0]
            )
            @test vn_id isa ValuedProjectionNet{_InlineDual}
            λ_id = lambda(expand_stage(vn_id, :juv, 2; ageing = 0.85))
            @test λ_id isa _InlineDual
            h = 1.0e-6
            f_scalar(s) = lambda(
                expand_stage(
                    ValuedProjectionNet(
                        [:juv, :adult],
                        :surv => [(:juv => :adult) => s, (:adult => :adult) => 0.6],
                        :fec => [(:adult => :juv) => 4.0]
                    ), :juv, 2; ageing = 0.85
                )
            )
            @test abs(λ_id.der - (f_scalar(0.4 + h) - f_scalar(0.4 - h)) / (2h)) < 1.0e-9
        end

        @testset "ForwardDiff elasticities of expand_stage & expand_stages (periodic and primitive)" begin
            # Primitive expanded Lefkovitch net: θ = [egg_ageing, hatch, adult_surv, fec]
            function build_expanded(θ)
                life = ValuedProjectionNet(
                    [:egg, :adult],
                    :hatching => [(:egg => :adult) => θ[2]],
                    :surviving => [(:adult => :adult) => θ[3]],
                    :laying => [(:adult => :egg) => θ[4]]
                )
                return expand_stage(life, :egg, 3; ageing = θ[1])
            end
            θ0 = [0.85, 0.45, 0.72, 6.5]
            f_λ(θ) = dominant_eigenvalue(to_matrix(build_expanded(θ)))
            f_λ_net(θ) = lambda(build_expanded(θ))

            g_ad = ForwardDiff.gradient(f_λ, θ0)
            g_net = ForwardDiff.gradient(f_λ_net, θ0)
            g_fd = _fd_gradient(f_λ, θ0)
            λ0 = f_λ(θ0)
            @test g_ad ≈ g_net atol = 1.0e-13
            @test maximum(abs, (θ0 ./ λ0) .* (g_ad .- g_fd)) < 1.0e-8

            # Periodic (imprimitive) 4-cycle from expand_stage: exact analytic λ = (a^2 * h * f)^(1/4)
            function build_periodic(θ)
                life = ValuedProjectionNet(
                    [:egg, :adult],
                    :hatching => [(:egg => :adult) => θ[2]],
                    :laying => [(:adult => :egg) => θ[3]]
                )
                return expand_stage(life, :egg, 3; ageing = θ[1])
            end
            θp = [0.9, 0.5, 10.0]
            g_per = ForwardDiff.gradient(θ -> dominant_eigenvalue(to_matrix(build_periodic(θ))), θp)
            λp = (θp[1]^2 * θp[2] * θp[3])^(1 / 4)
            elast_ad = (θp ./ λp) .* g_per
            # Exact analytical elasticities of (a^2 * h * f)^(1/4) are [0.5, 0.25, 0.25]
            @test elast_ad ≈ [0.5, 0.25, 0.25] atol = 1.0e-10

            # expand_stages with Float64 base and Dual ageing vector/dict
            base_f = ValuedProjectionNet(
                [:egg, :larva, :adult],
                :hatch => [(:egg => :larva) => 0.6],
                :mature => [(:larva => :adult) => 0.4],
                :surv => [(:adult => :adult) => 0.7],
                :lay => [(:adult => :egg) => 8.0]
            )
            f_es(θ) = lambda(
                expand_stages(
                    base_f, :egg => 2, :larva => 2;
                    ageing = Dict(:egg => θ[1], :larva => θ[2])
                )
            )
            θe = [0.85, 0.75]
            @test maximum(abs, ForwardDiff.gradient(f_es, θe) .- _fd_gradient(f_es, θe)) < 1.0e-8
        end

        @testset "ForwardDiff Jacobian & gradient of stratify(vnet, strata; coupling=...)" begin
            function build_strat(θ)
                # θ = [maturing, adult_surv, breeding, dispersal_m]
                vnet = ValuedProjectionNet(
                    [:juv, :adult],
                    :maturing => [(:juv => :adult) => θ[1]],
                    :surviving => [(:adult => :adult) => θ[2]],
                    :breeding => [(:adult => :juv) => θ[3]]
                )
                m = θ[4]
                D = [
                    one(m) - m   0.5 * m;
                    m            one(m) - 0.5 * m
                ]
                return stratify(vnet, [:north, :south]; coupling = Dict(:breeding => D))
            end
            θ0 = [0.35, 0.65, 3.2, 0.15]
            J_ad = ForwardDiff.jacobian(θ -> vec(to_matrix(build_strat(θ))), θ0)
            J_fd = _fd_jacobian(θ -> vec(to_matrix(build_strat(θ))), θ0)
            @test maximum(abs, J_ad .- J_fd) < 1.0e-8

            g_ad = ForwardDiff.gradient(θ -> lambda(build_strat(θ)), θ0)
            g_fd = _fd_gradient(θ -> lambda(build_strat(θ)), θ0)
            λ0 = lambda(build_strat(θ0))
            @test maximum(abs, (θ0 ./ λ0) .* (g_ad .- g_fd)) < 1.0e-8

            # Zero-primal nonzero-partial dispersal entry (m = 0.0) must NOT drop the derivative!
            θ_zero = [0.35, 0.65, 3.2, 0.0]
            J_zero = ForwardDiff.jacobian(θ -> vec(to_matrix(build_strat(θ))), θ_zero)
            # d/dm of north->south breeding entry (row 3 = juv_south, col 2 = adult_north) is breeding = 3.2
            A_idx = LinearIndices((4, 4))
            @test J_zero[A_idx[3, 2], 4] ≈ 3.2 atol = 1.0e-12
        end

        @testset "ForwardDiff Jacobian & gradient of pullback_stratify" begin
            B = LabelledProjectionNet([:stage], :surv => (:stage => :stage), :fec => (:stage => :stage))
            function build_pb(θ)
                # θ = [s_ja, s_aa, fec, disp]
                vn = ValuedProjectionNet(
                    [:juv, :adult],
                    :surv => [(:juv => :adult) => θ[1], (:adult => :adult) => θ[2]],
                    :fec => [(:adult => :juv) => θ[3]]
                )
                m = θ[4]
                D = [
                    one(m) - m  0.8 * m;
                    m           one(m) - 0.8 * m
                ]
                tpn_m = typed_projection_net(vn, B)
                tpn_p = patch_network([:p1, :p2], B; coupling = Dict(:fec => D))
                return pullback_stratify(tpn_m, tpn_p)
            end
            θ0 = [0.4, 0.7, 2.5, 0.2]
            J_ad = ForwardDiff.jacobian(θ -> vec(to_matrix(build_pb(θ))), θ0)
            J_fd = _fd_jacobian(θ -> vec(to_matrix(build_pb(θ))), θ0)
            @test maximum(abs, J_ad .- J_fd) < 1.0e-8

            g_ad = ForwardDiff.gradient(θ -> lambda(build_pb(θ)), θ0)
            g_fd = _fd_gradient(θ -> lambda(build_pb(θ)), θ0)
            λ0 = lambda(build_pb(θ0))
            @test maximum(abs, (θ0 ./ λ0) .* (g_ad .- g_fd)) < 1.0e-8
        end
    end

    # -------------------------------------------------------------------------
    # Bridge 2: Compositional Spectral, Stratification & Lumping Bridge
    # -------------------------------------------------------------------------
    @testset "Bridge 2 — Spectral, stratification & lumping bridge" begin
        @testset "lumping_bound & coarsen_with_bound on FinFunction, partitions & domains" begin
            # Strongly lumpable 4x4 column-stochastic Markov kernel: {1,2} and {3,4}
            P_lump = [
                0.3 0.4 0.1 0.2;
                0.4 0.3 0.2 0.1;
                0.2 0.1 0.5 0.4;
                0.1 0.2 0.2 0.3
            ]
            f = FinFunction([1, 1, 2, 2], 2)
            π = [0.3, 0.2, 0.35, 0.15]

            lb = lumping_bound(P_lump, f, π; p = 1)
            @test lb isa ResilienceCore.LumpingBound
            @test lb.coarse_matrix ≈ coarsen(P_lump, f, π) atol = 1.0e-14
            @test lb.kemeny_snell_defect < 1.0e-14
            @test lb.lambda_error < 1.0e-14

            # Non-lumpable 4x4 projection matrix
            A = [
                0.1 0.3 2.0 5.0;
                0.5 0.2 0.4 0.1;
                0.0 0.6 0.5 0.2;
                0.0 0.1 0.4 0.7
            ]
            cwb = coarsen_with_bound(A, f, π; fine_model = :stage4, coarse_model = :stage2, metric = :tv, p = 1)
            @test cwb.matrix ≈ coarsen(A, f, π) atol = 1.0e-14
            @test cwb.matrix ≈ cwb.lumping.coarse_matrix atol = 1.0e-14
            @test cwb.lumping isa ResilienceCore.LumpingBound
            @test cwb.bound isa ResilienceCore.CoarseningBound
            @test cwb.bound.fine_model === :stage4
            @test cwb.bound.coarse_model === :stage2
            @test cwb.bound.metric === :tv
            @test cwb.bound.error_bound ≈ 0.5 * cwb.lumping.kemeny_snell_defect atol = 1.0e-14
            @test cwb.lumping.kemeny_snell_defect > 0.0

            # Chain composition via ResilienceCore.compose_bounds (Bridge 3 seam)
            f2 = FinFunction([1, 1], 1)
            π_push = [π[1] + π[2], π[3] + π[4]]
            cwb2 = coarsen_with_bound(
                cwb.matrix, f2, π_push;
                fine_model = :stage2, coarse_model = :stage1, metric = :tv, p = 1
            )
            chained = ResilienceCore.compose_bounds(cwb.bound, cwb2.bound)
            @test chained.fine_model === :stage4
            @test chained.coarse_model === :stage1
            @test chained.error_bound ≈ cwb.bound.error_bound + cwb2.bound.error_bound atol = 1.0e-14
            led = ResilienceCore.derivation_ledger(chained)
            @test ResilienceCore.total_error_bound(led) ≈ chained.error_bound atol = 1.0e-14

            # Partition vector & ContinuousProjectionDomain dispatches agree identically
            lb_part = lumping_bound(A, [1, 1, 2, 2], π; p = 1)
            @test lb_part == cwb.lumping
            d_fine = ContinuousProjectionDomain(0.0, 1.0, 4)
            d_coarse = ContinuousProjectionDomain(0.0, 1.0, 2)
            cwb_dom = coarsen_with_bound(A, d_fine, d_coarse, π; metric = :spectral)
            @test cwb_dom.matrix ≈ cwb.matrix atol = 1.0e-14
            @test cwb_dom.bound.error_bound ≈ cwb_dom.lumping.lambda_error atol = 1.0e-14

            # Non-surjective FinFunction throws
            @test_throws ArgumentError lumping_bound(A, FinFunction([1, 1, 1, 1], 2), π)
        end

        @testset "pf_coarsen exact Perron–Frobenius spectral invariance" begin
            A = [
                0.0 0.5 3.5 8.0;
                0.4 0.3 0.1 0.0;
                0.0 0.5 0.5 0.2;
                0.0 0.0 0.4 0.75
            ]
            f = FinFunction([1, 1, 2, 2], 2)
            res = pf_coarsen(A, f; fine_model = :fine4, coarse_model = :coarse2, metric = :spectral)
            @test res.lumping.exact_pf_invariant == true
            @test res.lumping.lambda_error < 1.0e-12
            @test abs(res.lumping.coarse_lambda - res.lumping.fine_lambda) < 1.0e-12
            @test res.bound.error_bound < 1.0e-12
            @test sum(res.weights) ≈ 1.0 atol = 1.0e-14
            @test all(>=(0.0), res.weights)
            @test A * res.weights ≈ res.lumping.fine_lambda .* res.weights atol = 1.0e-12
            @test res.matrix ≈ coarsen(A, f, res.weights) atol = 1.0e-14

            # Unequal fibre sizes (4 -> 2 with {1,2,3} and {4}) still preserves λ exactly!
            res_uneq = pf_coarsen(A, [1, 1, 1, 2])
            @test res_uneq.lumping.exact_pf_invariant == true
            @test res_uneq.lumping.lambda_error < 1.0e-12
        end

        @testset "stratified_spectrum & kronecker_check" begin
            vnet = ValuedProjectionNet(
                [:seed, :juv, :adult],
                :surv => [(:seed => :juv) => 0.3, (:juv => :adult) => 0.5, (:adult => :adult) => 0.7],
                :fec => [(:adult => :seed) => 6.0, (:juv => :seed) => 0.4]
            )
            # Asymmetric 3-patch dispersal matrix (non-normal, complex eigenvalues possible)
            D = [
                0.75 0.15 0.05;
                0.2 0.7 0.25;
                0.05 0.15 0.7
            ]

            kc = kronecker_check(vnet, D; strata = [:north, :mid, :south])
            @test kc.passed == true
            @test kc.max_error < 1.0e-11
            @test kc.matrix_error < 1.0e-14
            @test kc.growth_rate_error < 1.0e-12
            @test kc.stratification isa StratificationResult

            sp_pb = stratified_spectrum(kc.stratification; continuous = false)
            sp_fact = stratified_spectrum(vnet, D; continuous = false)
            @test sp_pb.growth_rate ≈ sp_fact.growth_rate atol = 1.0e-12
            @test sp_pb.resilience ≈ sp_fact.resilience atol = 1.0e-12
            @test sp_pb.n_states == 9
            @test sp_pb.continuous == false

            # Continuous-time stratified_spectrum on generator-like net
            G_net = ValuedProjectionNet(
                [:a, :b],
                :flow => [
                    (:a => :a) => -0.6, (:a => :b) => 0.5,
                    (:b => :a) => 0.2, (:b => :b) => -0.4,
                ]
            )
            Q_disp = [-0.3 0.2; 0.3 -0.2]
            sp_cont = stratified_spectrum(G_net, Q_disp; continuous = true)
            G_full = kron(Q_disp, Matrix{Float64}(I, 2, 2)) + kron(Matrix{Float64}(I, 2, 2), to_matrix(G_net))
            @test sp_cont.growth_rate ≈ maximum(real, eigvals(G_full)) atol = 1.0e-12
            @test sp_cont.resilience ≈ -maximum(real, eigvals(G_full)) atol = 1.0e-12

            # Periodic net kronecker_check (complex eigenvalues on circle)
            cyc = ValuedProjectionNet(
                [:e1, :e2, :ad],
                :age => [(:e1 => :e2) => 0.8, (:e2 => :ad) => 0.5],
                :lay => [(:ad => :e1) => 4.0]
            )
            kc_cyc = kronecker_check(cyc, [0.85 0.2; 0.15 0.8])
            @test kc_cyc.passed == true
            @test kc_cyc.max_error < 1.0e-11
        end
    end

    # -------------------------------------------------------------------------
    # Bridge 5: Explicit Typed Management & Indicator Ports on OpenCommunity
    # -------------------------------------------------------------------------
    @testset "Bridge 5 — Explicit typed ManagementPort & IndicatorPort on OpenCommunity" begin
        # Two-species interacting community sharing a `:space` pool
        prey_base = ValuedProjectionNet(
            [:juv, :adult],
            :surv => [(:juv => :adult) => 0.5, (:adult => :adult) => 0.75],
            :fec => [(:adult => :juv) => 2.4]
        )
        prey_resp = respond(prey_base, :fec => ctx -> 1.0 / (1.0 + 0.005 * ctx.pool.space))
        prey = species(:prey, prey_resp; occupies = [:space => [:juv => 0.5, :adult => 1.0]])

        pred_base = ValuedProjectionNet(
            [:adult],
            :surv => [(:adult => :adult) => 0.6],
            :fec => [(:adult => :adult) => 0.5]
        )
        pred_resp = respond(pred_base, :fec => ctx -> ctx.pool.space / (20.0 + ctx.pool.space))
        pred = species(:pred, pred_resp; reads = [:space])

        @testset "Port construction, validation & composition" begin
            mp_harvest = ManagementPort(:harvest_adult, :harvest, :prey; target_stages = [:adult])
            mp_press = ManagementPort(:pred_press, :press, :pred)
            mp_stock = ManagementPort(
                :stock_juv, :custom, :prey, [:juv],
                (u, add_n) -> u .+ Float64(add_n)
            )
            @test mp_harvest.kind === :harvest
            @test mp_press.kind === :press
            @test mp_stock.kind === :custom
            @test_throws ArgumentError ManagementPort(:bad, :invalid_kind, :prey)
            @test_throws ArgumentError ManagementPort(:bad_custom, :custom, :prey)

            ip_prey = IndicatorPort(:prey_total, :prey)
            ip_status = IndicatorPort(
                :prey_status, :prey,
                snap -> sum(snap.species_state) >= 35.0 ? :abundant : :low
            )
            ip_space = IndicatorPort(:space_pool, :prey, (u, pools) -> pools.space)
            ip_pred = IndicatorPort(:pred_total, :pred)
            ip_yield = IndicatorPort(:harvest_yield, :community, snap -> sum(snap.removed))

            mc_prey = with_management_ports(prey, [mp_harvest, mp_stock], [ip_prey, ip_status, ip_space])
            mc_pred = with_management_ports(pred, [mp_press], [ip_pred])
            @test mc_prey isa ManagedOpenCommunity
            @test length(management_ports(mc_prey)) == 2
            @test length(indicator_ports(mc_prey)) == 3

            # Validation errors
            @test_throws ArgumentError with_management_ports(prey, [mp_press], IndicatorPort[])
            @test_throws ArgumentError with_management_ports(
                prey, [ManagementPort(:bad_st, :remove, :prey; target_stages = [:pupa])], IndicatorPort[]
            )
            @test_throws ArgumentError with_management_ports(
                prey, ManagementPort[], [IndicatorPort(:bad_sp, :ghost)]
            )

            # Compositional compose_managed by shared pool names
            mc_both = compose_managed(mc_prey, mc_pred; extra_indicators = [ip_yield])
            @test species_names(mc_both) == [:prey, :pred]
            @test pool_names(mc_both) == [:space]
            @test [p.name for p in management_ports(mc_both)] == [:harvest_adult, :stock_juv, :pred_press]
            @test [p.name for p in indicator_ports(mc_both)] ==
                [:prey_total, :prey_status, :space_pool, :pred_total, :harvest_yield]

            # Compositional compose_managed along explicit Catlab UWD
            d = @relation (space,) begin
                prey(space)
                pred(space)
            end
            mc_uwd = compose_managed(d, [mc_prey, mc_pred]; extra_indicators = [ip_yield])
            @test diagram(mc_uwd) == d
            @test [p.name for p in management_ports(mc_uwd)] == [:harvest_adult, :stock_juv, :pred_press]

            # Duplicate port detection & prefix_ports resolution
            mc_prey_dup = with_management_ports(prey, [ManagementPort(:cull, :remove, :prey)], IndicatorPort[])
            mc_pred_dup = with_management_ports(pred, [ManagementPort(:cull, :remove, :pred)], IndicatorPort[])
            @test_throws ArgumentError compose_managed(mc_prey_dup, mc_pred_dup)
            mc_prefixed = compose_managed(mc_prey_dup, mc_pred_dup; prefix_ports = true)
            @test [p.name for p in management_ports(mc_prefixed)] == [:cull, :pred_cull]
        end

        @testset "rollout_outcomes numerical oracle & provenance ledger" begin
            mp_harvest = ManagementPort(:harvest_adult, :harvest, :prey; target_stages = [:adult])
            mp_press = ManagementPort(:pred_press, :press, :pred)
            mp_stock = ManagementPort(
                :stock_juv, :custom, :prey, [:juv],
                (u, add_n) -> u .+ Float64(add_n)
            )
            ip_prey = IndicatorPort(:prey_total, :prey)
            ip_pred = IndicatorPort(:pred_total, :pred)
            ip_status = IndicatorPort(
                :prey_status, :prey,
                snap -> sum(snap.species_state) >= 35.0 ? :abundant : :low
            )
            ip_yield = IndicatorPort(:step_yield, :community, snap -> sum(snap.removed))

            mc = compose_managed(
                with_management_ports(prey, [mp_harvest, mp_stock], [ip_prey, ip_status]),
                with_management_ports(pred, [mp_press], [ip_pred]);
                extra_indicators = [ip_yield]
            )

            u0 = [:prey => [20.0, 30.0], :pred => [10.0]]
            actions = [
                :baseline => (;),
                :harvest_25 => (harvest_adult = 0.25,),
                :press_and_stock => (pred_press = 0.3, stock_juv = 5.0),
                :late_harvest => (harvest_adult = 0.25, steps = 3:5),
            ]
            ro = rollout_outcomes(mc, u0, actions; horizon = 5)
            @test ro.actions == [:baseline, :harvest_25, :press_and_stock, :late_harvest]
            @test ro.horizon == 5
            @test size(ro.trajectories.baseline) == (6, 3)

            # Hand-rolled oracle for :harvest_25
            u_hand = state_vector(mc.community, u0)
            rem_hand = zeros(6, 3)
            for t in 1:5
                u_hand = advance(mc.community, u_hand, nothing)
                r_ad = 0.25 * u_hand[2]
                u_hand[2] -= r_ad
                rem_hand[t + 1, 2] = r_ad
            end
            @test ro.trajectories.harvest_25[end, :] ≈ u_hand atol = 1.0e-12
            @test ro.removed.harvest_25 ≈ rem_hand atol = 1.0e-12
            @test ro.terminal_indicators.harvest_25.prey_total ≈ u_hand[1] + u_hand[2] atol = 1.0e-12
            @test ro.terminal_indicators.harvest_25.step_yield ≈ rem_hand[end, 2] atol = 1.0e-12
            @test length(ro.indicators.harvest_25.prey_status) == 6
            @test all(s -> s in (:abundant, :low), ro.indicators.harvest_25.prey_status)

            # :late_harvest matches :baseline for steps 0, 1, 2 and diverges at step 3
            @test ro.trajectories.late_harvest[1:3, :] ≈ ro.trajectories.baseline[1:3, :] atol = 1.0e-14
            @test !(ro.trajectories.late_harvest[4, :] ≈ ro.trajectories.baseline[4, :])

            # :press_and_stock reduces predator and supplements prey juveniles
            @test ro.terminal_indicators.press_and_stock.pred_total <
                ro.terminal_indicators.baseline.pred_total
            @test ro.terminal_indicators.press_and_stock.prey_total >
                ro.terminal_indicators.baseline.prey_total

            # Unknown management port in action throws ArgumentError
            @test_throws ArgumentError rollout_outcomes(mc, u0, [:bad => (unknown_port = 0.2,)])

            # Provenance ledger checks
            @test ro.ledger isa ResilienceCore.ModelLedger
            kinds = [e.kind for e in ro.ledger.events]
            @test :compose in kinds
            @test :intervene in kinds
            @test :rollout in kinds
            ld = ResilienceCore.ledger_dict(ro.ledger)
            @test ld["schema"] == ResilienceCore.DERIVATION_LEDGER_SCHEMA
        end

        @testset "discretize_rollout_kernels (Catlab-free Markov kernels & reward tables)" begin
            mp_harvest = ManagementPort(:harvest_adult, :harvest, :prey; target_stages = [:adult])
            ip_prey = IndicatorPort(:prey_total, :prey)
            mc = compose_managed(
                with_management_ports(prey, [mp_harvest], [ip_prey]),
                pred
            )

            # Multi-sample bins -> genuine stochastic column-stochastic transition matrices
            state_bins = [
                :low => [[4.0, 6.0, 5.0], [8.0, 10.0, 6.0], [12.0, 14.0, 5.0]],
                :mid => [[18.0, 22.0, 8.0], [22.0, 28.0, 8.0], [26.0, 32.0, 9.0]],
                :high => [[45.0, 60.0, 10.0], [55.0, 70.0, 12.0], [65.0, 80.0, 14.0]],
            ]
            actions = [:none => (;), :moderate => (harvest_adult = 0.2,), :heavy => (harvest_adult = 0.6,)]
            clf = u -> begin
                tot = u[1] + u[2]
                tot < 30.0 ? :low : (tot < 85.0 ? :mid : :high)
            end

            dk = discretize_rollout_kernels(
                mc, state_bins, actions;
                horizon = 2, classify = clf,
                reward_indicator = :prey_total
            )
            @test dk.states == [:low, :mid, :high]
            @test dk.actions == [:none, :moderate, :heavy]
            @test dk.horizon == 2
            @test size(dk.rewards) == (3, 3)
            for a in dk.actions
                P = dk.transitions[a]
                @test P isa Matrix{Float64}
                @test size(P) == (3, 3)
                @test all(>=(0.0), P)
                @test all(isapprox.(vec(sum(P; dims = 1)), 1.0; atol = 1.0e-14))
            end
            # Heavier harvest reduces terminal prey abundance rewards
            @test all(dk.rewards[3, :] .< dk.rewards[1, :])
            @test dk.ledger isa ResilienceCore.ModelLedger
            @test any(e -> e.kind === :coarsen, dk.ledger.events)

            # Voronoi default classifier (no `classify` kwarg) also works cleanly
            dk_vor = discretize_rollout_kernels(
                mc,
                [:low => [5.0, 8.0, 5.0], :high => [50.0, 70.0, 10.0]],
                [:none => (;), :heavy => (harvest_adult = 0.5,)];
                horizon = 1
            )
            @test dk_vor.states == [:low, :high]
            @test all(isapprox.(vec(sum(dk_vor.transitions.none; dims = 1)), 1.0; atol = 1.0e-14))
        end
    end

    @testset "Method ambiguities" begin
        @test isempty(Test.detect_ambiguities(CategoricalPopulationDynamics))
    end
end
