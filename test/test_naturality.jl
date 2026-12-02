using ResilienceCore: DerivationEvent, ModelLedger, NaturalityCase, NaturalityStep,
    NaturalityReport, naturality_steps, check_naturality, record_event,
    total_error_bound, verification_summary, ledger_dict, ledger_markdown,
    DERIVATION_LEDGER_SCHEMA
using StructuredPopulationCore: TimeLagStructure, expand_lag_matrix, Demographic

@testset "Provenance Ledger & Naturality Suite (Phase B.2 & B.3)" begin

    # -----------------------------------------------------------------------
    # Phase B.2: Compositional Provenance Ledger
    # -----------------------------------------------------------------------
    @testset "Provenance ledger: ValuedProjectionNet" begin
        vnet = ValuedProjectionNet(
            [:seed, :small, :large],
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:small => :small) => 0.3, (:large => :large) => 0.7,
            ],
            :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0]
        )

        evs = derivation_events(vnet; name = :herb)
        @test length(evs) == 1
        @test evs[1] isa DerivationEvent
        @test evs[1].kind === :build
        @test evs[1].target === :herb
        @test evs[1].inputs == [:fecundity, :survival]
        @test evs[1].verification === :checked_runtime
        @test evs[1].witness[:stages] == [:seed, :small, :large]
        @test evs[1].witness[:transitions] == [:fecundity, :survival]
        @test evs[1].witness[:n_entries] == 6

        led = derivation_ledger(vnet; name = :herb)
        @test led isa ModelLedger
        @test led.model_name === :herb
        @test led.metadata[:type] === :ValuedProjectionNet
        @test led.metadata[:n_stages] == 3
        @test led.metadata[:n_transitions] == 2
        # Timestamp-free equality & deterministic dict serialisation
        @test derivation_ledger(vnet; name = :herb) == led
        d = ledger_dict(led)
        @test d["schema"] == DERIVATION_LEDGER_SCHEMA
        @test d["model_name"] == "herb"
        @test d["total_error_bound"] == 0.0
        @test length(d["events"]) == 1
        @test d["events"][1]["kind"] == "build"
        @test d["events"][1]["witness"]["stages"] == ["seed", "small", "large"]

        md = ledger_markdown(led)
        @test occursin("# Derivation Ledger: `herb`", md)
        @test occursin("`:build`", md)
    end

    @testset "Provenance ledger: ResponsiveProjectionNet (respond, inflow, after_step, stratify)" begin
        base = ValuedProjectionNet(
            [:juv, :adult],
            :maturing => [(:juv => :adult) => 0.4],
            :persisting => [(:adult => :adult) => 0.7],
            :breeding => [(:adult => :juv) => 2.5]
        )

        rnet = births(
            after_step(
                inflow(
                    respond(base, :breeding => ctx -> max(0.0, 1.0 - ctx.n[:adult] / 500.0)),
                    :juv => ctx -> 2.0
                ),
                n -> max.(n, 0.0)
            ),
            :breeding
        )

        led_r = derivation_ledger(rnet; name = :local_pop)
        kinds_r = [e.kind for e in derivation_events(rnet; name = :local_pop)]
        @test kinds_r == [:build, :respond, :inflow, :after_step]
        @test led_r.metadata[:type] === :ResponsiveProjectionNet
        @test led_r.metadata[:n_responses] == 1
        @test led_r.metadata[:n_inflows] == 1
        @test led_r.metadata[:n_after] == 1
        @test led_r.metadata[:fecundity] == [:breeding]

        # Stratifying a responsive net records a :stratify witness in addition to :build/:respond/:inflow/:after_step
        strat = stratify(
            rnet, [:north, :south];
            coupling = Dict(:breeding => [0.9 0.1; 0.1 0.9]),
            inflow_strata = [:north, :south],
            scope = :stratum
        )
        led_s = derivation_ledger(strat; name = :metapop)
        evs_s = derivation_events(strat; name = :metapop)
        kinds_s = [e.kind for e in evs_s]
        @test :build in kinds_s
        @test :stratify in kinds_s
        @test :respond in kinds_s
        @test :inflow in kinds_s
        @test :after_step in kinds_s

        strat_ev = only(filter(e -> e.kind === :stratify, evs_s))
        @test strat_ev.witness[:stratum_scoped] == true
        @test strat_ev.witness[:refined_responses] == true
        @test :north in strat_ev.witness[:aggregate_groups]
        @test :south in strat_ev.witness[:aggregate_groups]
        @test :adult in strat_ev.witness[:aggregate_groups]

        d_s = ledger_dict(led_s)
        @test d_s["model_name"] == "metapop"
        @test length(d_s["events"]) == length(evs_s)
        md_s = ledger_markdown(led_s)
        @test occursin("`:stratify`", md_s)
        @test occursin("`:respond`", md_s)
    end

    @testset "Provenance ledger: OpenCommunity (leaf species & UWD composed community)" begin
        crowding(ctx) = max(0.0, 1.0 - ctx.pool.space / 1000.0)
        grass_net = ValuedProjectionNet(
            [:seedling, :adult],
            :establishing => [(:seedling => :adult) => 0.3],
            :persisting => [(:adult => :adult) => 0.5],
            :seeding => [(:adult => :seedling) => 6.0]
        )
        shrub_net = ValuedProjectionNet(
            [:seedling, :juvenile, :adult],
            :establishing => [(:seedling => :juvenile) => 0.3],
            :maturing => [(:juvenile => :adult) => 0.5],
            :persisting => [(:adult => :adult) => 0.95],
            :seeding => [(:adult => :seedling) => 3.0]
        )

        grass = species(
            :grass, births(respond(grass_net, :seeding => crowding), :seeding);
            occupies = [:space => [:seedling => 0.1, :adult => 1.0]]
        )
        shrub = species(
            :shrub, births(respond(shrub_net, :seeding => crowding), :seeding);
            occupies = [:space => [0.1, 1.0, 4.0]]
        )

        # Leaf species ledger
        led_g = derivation_ledger(grass)
        @test led_g.model_name === :grass
        @test led_g.metadata[:type] === :OpenCommunity
        @test led_g.metadata[:is_leaf] == true
        @test led_g.metadata[:exposed_pools] == [:space]
        kinds_g = [e.kind for e in led_g.events]
        @test kinds_g == [:build, :respond, :species]
        @test led_g.events[end].target === :grass
        @test led_g.events[end].witness[:occupied_pools] == [:space]

        # Composed community via `community`
        com = community(grass, shrub)
        led_c = derivation_ledger(com; name = :grass_shrub_community)
        @test led_c.model_name === :grass_shrub_community
        @test led_c.metadata[:is_leaf] == false
        @test led_c.metadata[:species] == [:grass, :shrub]
        @test led_c.metadata[:exposed_pools] == [:space]
        @test led_c.metadata[:n_boxes] == 2
        @test led_c.metadata[:n_junctions] == 1

        # Contains both children's :species events followed by the merging :compose event
        species_evs = filter(e -> e.kind === :species, led_c.events)
        @test [e.target for e in species_evs] == [:grass, :shrub]
        comp_ev = led_c.events[end]
        @test comp_ev.kind === :compose
        @test comp_ev.inputs == [:grass, :shrub]
        @test comp_ev.witness[:species] == [:grass, :shrub]
        @test comp_ev.witness[:exposed_pools] == [:space]
        @test isempty(comp_ev.witness[:internal_pools])
        @test comp_ev.witness[:uwd][:n_boxes] == 2
        @test comp_ev.witness[:uwd][:n_junctions] == 1
        @test comp_ev.witness[:uwd][:junction_variables] == [:space]

        # Closed UWD composition records internal pool cleanly
        closed_d = @relation () begin
            grass(space)
            shrub(space)
        end
        closed_com = compose(closed_d, [grass, shrub])
        led_closed = derivation_ledger(closed_com; name = :closed_com)
        @test isempty(led_closed.events[end].witness[:exposed_pools])
        @test length(led_closed.events[end].witness[:internal_pools]) == 1

        # JSON dict & Markdown rendering
        d_c = ledger_dict(led_c)
        @test d_c["schema"] == DERIVATION_LEDGER_SCHEMA
        @test d_c["model_name"] == "grass_shrub_community"
        @test d_c["events"][end]["kind"] == "compose"
        @test d_c["events"][end]["witness"]["uwd"]["n_junctions"] == 1
        md_c = ledger_markdown(led_c)
        @test occursin("# Derivation Ledger: `grass_shrub_community`", md_c)
        @test occursin("`:species`", md_c)
        @test occursin("`:compose`", md_c)

        # PooledProjectionSystem ledger
        led_sys = derivation_ledger(system(com); name = :flat_sys)
        @test led_sys.metadata[:type] === :PooledProjectionSystem
        @test led_sys.events[end].kind === :compose
        @test led_sys.events[end].inputs == [:grass, :shrub]
    end

    # -----------------------------------------------------------------------
    # Phase B.3 (1): lag_stratify vs. stratify-then-lag naturality square
    # -----------------------------------------------------------------------
    @testset "Naturality: lag_stratify vs. stratify-then-lag (lossy dispersal ρ(D) < 1)" begin
        function perm_patch_lag(p::Int, n_lags::Int, m::Int)
            N = p * n_lags * m
            P = zeros(Float64, N, N)
            for s in 1:p, k in 0:(n_lags - 1), i in 1:m
                old_idx = ((s - 1) * n_lags + k) * m + i
                new_idx = (k * p + (s - 1)) * m + i
                P[new_idx, old_idx] = 1.0
            end
            return P
        end

        U = [0.0 0.0; 0.5 0.3]
        F = [0.0 2.0; 0.0 0.0]
        # Lossy dispersal matrix with ρ(D) = 0.6 < 1
        D = [0.5 0.1; 0.2 0.4]
        @test maximum(abs.(eigvals(D))) < 1.0

        lag_struct = TimeLagStructure(1)
        A_ls = lag_stratify([U, F], D, lag_struct)
        A_sl = expand_lag_matrix([stratify(U, D), stratify(F, D)], lag_struct)
        P = perm_patch_lag(2, 2, 2)
        α(x) = P * x

        steps = [Symbol("step_", k) => (x -> A_ls * x, y -> A_sl * y) for k in 1:4]
        ncase = NaturalityCase("lag_stratify_lossy_D", steps, α; tolerance = 1.0e-12)
        x0 = [12.0, 5.0, 8.0, 3.0, 4.0, 9.0, 2.0, 6.0]

        rep_local = check_naturality(ncase, x0; cumulative = false)
        @test rep_local isa NaturalityReport
        @test rep_local.passed
        @test rep_local.max_defect <= 1.0e-12
        @test all(s -> s.passed && s.defect <= 1.0e-12, rep_local.steps)
        @test rep_local.event.kind === :naturality_check
        @test rep_local.event.verification === :checked_runtime

        rep_cum = check_naturality(ncase, x0; cumulative = true)
        @test rep_cum.passed
        @test rep_cum.max_defect <= 1.0e-12

        # Multi-lag L = 2, 3-patch lossy dispersal
        D3 = [0.5 0.1 0.0; 0.2 0.4 0.1; 0.0 0.1 0.6]
        @test maximum(abs.(eigvals(D3))) < 1.0
        F2 = [0.0 1.2; 0.0 0.0]
        lag2 = TimeLagStructure(2)
        A_ls2 = lag_stratify([U, F, F2], D3, lag2)
        A_sl2 = expand_lag_matrix([stratify(U, D3), stratify(F, D3), stratify(F2, D3)], lag2)
        P3 = perm_patch_lag(3, 3, 2)
        x0_3 = collect(1.0:18.0)
        rep3 = check_naturality(
            "lag_stratify_L2_3patch", x -> A_ls2 * x, y -> A_sl2 * y,
            x -> P3 * x, x0_3; tolerance = 1.0e-12
        )
        @test rep3.passed
        @test rep3.max_defect <= 1.0e-12

        # Attach naturality certificate event to a ModelLedger
        vnet_demo = ValuedProjectionNet(
            [:juv, :adult],
            :survival => [(:juv => :adult) => 0.5, (:adult => :adult) => 0.3],
            :fecundity => [(:adult => :juv) => 2.0]
        )
        audited = record_event(derivation_ledger(vnet_demo; name = :lag_model), rep_local.event)
        @test length(audited.events) == 2
        @test total_error_bound(audited) <= 1.0e-12
        @test verification_summary(audited)[:checked_runtime] == 2
    end

    # -----------------------------------------------------------------------
    # Phase B.3 (2): Measure-weighted coarsen(A, f, π) naturality & localization
    # -----------------------------------------------------------------------
    @testset "Naturality: measure-weighted coarsen(A, f, π) exact vs. non-lumpable step" begin
        # Partition 4 fine stages -> 2 coarse classes: {1, 2} -> 1, {3, 4} -> 2
        f = [1, 1, 2, 2]
        P_f = [
            1.0 1.0 0.0 0.0;
            0.0 0.0 1.0 1.0
        ]
        α(x) = P_f * x
        π = [0.35, 0.15, 0.3, 0.2]

        # Exact lumpable matrix: columns in each fibre share identical coarse column sums
        A_lump = [
            0.2 0.1 0.8 1.2;
            0.1 0.2 1.2 0.8;
            0.3 0.2 0.4 0.3;
            0.2 0.3 0.3 0.4
        ]
        A_lump_c = coarsen(A_lump, f, π)

        x0 = [100.0, 10.0, 40.0, 5.0]  # deliberately NOT proportional to π!
        steps_exact = [Symbol("t_", k) => (x -> A_lump * x, y -> A_lump_c * y) for k in 1:4]
        rep_exact = check_naturality(
            NaturalityCase("coarsen_exact_lumpable", steps_exact, α; tolerance = 1.0e-12),
            x0; cumulative = true
        )
        @test rep_exact.passed
        @test rep_exact.max_defect <= 1.0e-12

        # Multi-step lifecycle with ONE non-lumpable step (:growth) between two lumpable steps
        A_surv = Diagonal([0.8, 0.8, 0.9, 0.9]) |> Matrix  # lumpable: fibre 1 -> 0.8, fibre 2 -> 0.9
        A_grow = [
            0.9 0.1 0.0 0.0;                         # NON-lumpable: col 1 stays 0.9 in class 1,
            0.0 0.0 0.0 0.0;                         # col 2 moves 0.9 to class 2!
            0.1 0.9 1.0 0.0;
            0.0 0.0 0.0 1.0
        ]
        A_repr = [
            1.0 0.5 1.5 1.0;                         # lumpable: fibre 1 -> (1.0, 0.0),
            0.0 0.5 0.5 1.0;                         # fibre 2 -> (2.0, 1.0)
            0.0 0.0 0.6 0.3;
            0.0 0.0 0.4 0.7
        ]

        A_surv_c = coarsen(A_surv, f, π)
        A_grow_c = coarsen(A_grow, f, π)
        A_repr_c = coarsen(A_repr, f, π)

        lifecycle_case = NaturalityCase(
            "coarsen_multistep_localization",
            [
                :survival => (x -> A_surv * x, y -> A_surv_c * y),
                :growth => (x -> A_grow * x, y -> A_grow_c * y),
                :reproduction => (x -> A_repr * x, y -> A_repr_c * y),
            ],
            α;
            tolerance = 1.0e-10
        )

        loc_steps = naturality_steps(lifecycle_case, x0; cumulative = false)
        @test length(loc_steps) == 3
        @test loc_steps[1].name === :survival && loc_steps[1].passed && loc_steps[1].defect <= 1.0e-12
        @test loc_steps[2].name === :growth && !loc_steps[2].passed && loc_steps[2].defect > 1.0
        @test loc_steps[3].name === :reproduction && loc_steps[3].passed && loc_steps[3].defect <= 1.0e-12

        rep_loc = check_naturality(lifecycle_case, x0; cumulative = false)
        @test !rep_loc.passed
        @test rep_loc.worst_step === :growth
        @test rep_loc.max_defect == loc_steps[2].defect
        @test rep_loc.event.verification === :heuristic
        @test rep_loc.event.error_bound == rep_loc.max_defect
    end

    # -----------------------------------------------------------------------
    # Phase B.3 (3): Cross-backend ODE vs. mean(CTMC) / mean(IBM) naturality
    # -----------------------------------------------------------------------
    @testset "Naturality: cross-backend ODE vs. mean(CTMC) and IBM with diagonal mortality" begin
        # 2-stage net with diagonal mortality (Phase A mortality lowering fix)
        vnet = ValuedProjectionNet(
            [:juv, :adult],
            :maturation => [(:juv => :adult) => 0.4],
            :fecundity => [(:adult => :juv) => 0.6],
            :mortality => [(:juv => :juv) => -0.15, (:adult => :adult) => -0.25]
        )

        # ODE lowering with inter-stage outflow balance (preserving births and diagonal mortality)
        U, F = survival_fecundity_matrices(vnet; fecundity = [:fecundity])
        Q_off = U - Diagonal(diag(U))
        ode_prob = lower(
            vnet, FiniteStateDynamicsTarget(;
                u0 = [200.0, 100.0],
                tspan = (0.0, 1.5),
                generator_transform = G -> G - Diagonal(vec(sum(Q_off; dims = 1)))
            )
        )
        G_ode = ode_prob.generator
        @test G_ode ≈ [-0.55 0.6; 0.4 -0.25]

        # Verify lowered ODE RHS matches G_ode * u
        ode_sciml = FiniteStatePopulationDynamics.to_ode_problem(ode_prob)
        du = zeros(2)
        ode_sciml.f(du, ode_sciml.u0, ode_sciml.p, 0.0)
        @test du ≈ G_ode * [200.0, 100.0]

        Δt = 0.5
        E_step = exp(G_ode .* Δt)
        rel_metric(u, v) = maximum(abs.(u .- v) ./ max.(abs.(v), 1.0))

        # --- (a) CTMC ensemble mean vs. ODE ---
        n0_ctmc = [200, 100]
        reps = 1500
        rng_ctmc = Random.Xoshiro(202601)
        ctmc_prob = lower(vnet, DemographicFiniteStateTarget(n0_ctmc, (0.0, 1.5); fecundity = [:fecundity]))
        grid = [0.5, 1.0, 1.5]
        # Collect ensemble trajectories over the 3 checkpoints
        ens_at = [zeros(2) for _ in 1:3]
        for _ in 1:reps
            sol = solve(ctmc_prob, Demographic(); rng = rng_ctmc, saveat = grid)
            for k in 1:3
                ens_at[k] .+= sol.u[k]
            end
        end
        ctmc_means = [acc ./ reps for acc in ens_at]

        ctmc_steps = [
            Symbol("t_", k) => ((_ -> ctmc_means[k]), (u -> E_step * u))
                for k in 1:3
        ]
        ctmc_case = NaturalityCase(
            "ode_vs_ctmc_mortality", ctmc_steps, identity;
            metric = rel_metric, tolerance = 0.05
        )
        rep_ctmc = check_naturality(ctmc_case, Float64.(n0_ctmc); cumulative = true)
        @test rep_ctmc.passed
        @test rep_ctmc.max_defect <= 0.05
        @test rep_ctmc.event.verification === :checked_runtime

        # --- (b) IBM (death = nothing, extracting diagonal mortality from vnet) vs. ODE ---
        ibm_n0 = [8000, 4000]
        w = lower(vnet, IBMStageTarget(ibm_n0; fecundity = [:fecundity], rng = Random.Xoshiro(202602)))
        ibm_steps = [
            Symbol("t_", k) => (
                (
                    state -> begin
                        world, _ = state
                        t0 = (k - 1) * Δt
                        t1 = k * Δt
                        res = ibm_run_stage!(world, (t0, t1); dt = 0.01, saveat = t1, n_stages = 2)
                        return (world, Float64.(res.counts[end]))
                    end
                ),
                (u -> E_step * u),
            )
                for k in 1:3
        ]
        ibm_case = NaturalityCase(
            "ode_vs_ibm_mortality", ibm_steps, last;
            source_to_target = last, metric = rel_metric, tolerance = 0.05
        )
        rep_ibm = check_naturality(ibm_case, (w, Float64.(ibm_n0)); cumulative = true)
        @test rep_ibm.passed
        @test rep_ibm.max_defect <= 0.05
        @test rep_ibm.event.verification === :checked_runtime

        # Negative control: if diagonal mortality were omitted (pre-Phase-A bug), naturality FAILS
        G_no_mort = [-0.4 0.6; 0.4 0.0]
        E_bad = exp(G_no_mort .* Δt)
        bad_steps = [Symbol("t_", k) => ((_ -> ctmc_means[k]), (u -> E_bad * u)) for k in 1:3]
        bad_case = NaturalityCase(
            "ode_no_mortality_bug", bad_steps, identity;
            metric = rel_metric, tolerance = 0.05
        )
        rep_bad = check_naturality(bad_case, Float64.(n0_ctmc); cumulative = true)
        @test !rep_bad.passed
        @test rep_bad.max_defect > 0.15
    end

end
