using ResilienceCore: DerivationEvent, ModelLedger, NaturalityCase, NaturalityReport,
    check_naturality, ledger_dict, ledger_markdown, DERIVATION_LEDGER_SCHEMA
using StructuredPopulationCore: TimeLagStructure, expand_lag_matrix

@testset "Pullback Stratification (Phase C.1)" begin

    # Helper for Catlab 0.17 ACSetCategory composition
    _comp(f, g) = Catlab.compose[infer_acset_cat(dom(f))](f, g)

    # -----------------------------------------------------------------------
    # 1. Real multi-stage, multi-transition ValuedProjectionNet.net
    # -----------------------------------------------------------------------
    @testset "ValuedProjectionNet real multi-stage, multi-transition topology" begin
        stages = [:seed, :small, :large]
        surv = ValuedProjectionNet(
            stages,
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:small => :small) => 0.3, (:large => :large) => 0.7,
            ]
        )
        fec = ValuedProjectionNet(
            stages,
            :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0]
        )

        @test n_states(surv.net) == 3
        @test sname(surv.net) == stages
        @test n_transitions(surv.net) == 4
        @test n_states(fec.net) == 3
        @test n_transitions(fec.net) == 2

        # merge / ⊕ produces the full multi-stage, multi-transition ACSet
        full = surv ⊕ fec
        @test n_states(full.net) == 3
        @test sname(full.net) == stages
        @test n_transitions(full.net) == 6
        @test tname(full.net) == [:fecundity, :fecundity, :survival, :survival, :survival, :survival]
        @test [
            (sname(full.net, only(sources(full.net, t))) => sname(full.net, only(targets(full.net, t))))
                for t in 1:6
        ] == [
            :large => :seed, :small => :seed,
            :seed => :small, :small => :large, :small => :small, :large => :large,
        ]
        @test full.net == merge(surv, fec).net

        # map_values preserves exact ACSet topology
        scaled = map_values((_, v) -> 0.5 * v, full, :survival)
        @test scaled.net == full.net
        @test n_states(scaled.net) == 3
        @test n_transitions(scaled.net) == 6

        # expand_stage builds real expanded ACSet
        life = ValuedProjectionNet(
            [:egg, :adult],
            :hatching => [(:egg => :adult) => 0.5],
            :laying => [(:adult => :egg) => 10.0]
        )
        daily = expand_stage(life, :egg, 3; ageing = 0.9)
        @test n_states(daily.net) == 4
        @test sname(daily.net) == [:egg1, :egg2, :egg3, :adult]
        # 2 ageing transitions + 1 hatching + 1 laying = 4 elementary transitions
        @test n_transitions(daily.net) == 4

        # stratify(vnet, strata) builds real stratified ACSet
        strat_v = stratify(
            life, [:north, :south];
            coupling = Dict(:laying => [0.9 0.1; 0.1 0.9])
        )
        @test n_states(strat_v.net) == 4
        @test sname(strat_v.net) == [:egg_north, :adult_north, :egg_south, :adult_south]
        # 2 local hatching + 4 dispersing laying = 6 elementary transitions
        @test n_transitions(strat_v.net) == 6

        # Empty transition vectors add 0 :T parts while preserving key in transition_values
        empty_t = ValuedProjectionNet(
            [:a, :b],
            :active => [(:a => :b) => 0.5],
            :inactive => Pair{Pair{Symbol, Symbol}, Float64}[]
        )
        @test n_states(empty_t.net) == 2
        @test n_transitions(empty_t.net) == 1
        @test haskey(empty_t.transition_values, :inactive)
        @test isempty(empty_t.transition_values[:inactive])

        # unlabel strips attributes while preserving all incidence structure
        u = unlabel(full.net)
        @test u isa ProjectionNet
        @test n_states(u) == 3
        @test n_transitions(u) == 6
        @test [only(sources(u, t)) => only(targets(u, t)) for t in 1:6] == [
            3 => 1, 2 => 1, 1 => 2, 2 => 3, 2 => 2, 3 => 3,
        ]
    end

    # -----------------------------------------------------------------------
    # 2. TypedProjectionNet validation, pullback commutativity & universal property
    # -----------------------------------------------------------------------
    @testset "TypedProjectionNet validation & Catlab pullback universal property" begin
        type_net = LabelledProjectionNet(
            [:pop],
            :survival => (:pop => :pop),
            :fecundity => (:pop => :pop)
        )

        vnet = ValuedProjectionNet(
            [:juv, :adult],
            :survival => [(:juv => :adult) => 0.4, (:adult => :adult) => 0.7],
            :fecundity => [(:adult => :juv) => 3.0]
        )

        stage_typed = typed_projection_net(vnet, type_net)
        @test stage_typed isa TypedProjectionNet{Float64}
        @test is_natural(stage_typed.type_map)
        @test dom(stage_typed.type_map) == unlabel(vnet.net)
        @test codom(stage_typed.type_map) == unlabel(type_net)
        @test stage_names(stage_typed) == [:juv, :adult]
        @test to_matrix(stage_typed) ≈ to_matrix(vnet)

        # Validation errors: wrong source/target state types in a multi-type schema
        two_type = LabelledProjectionNet(
            [:host, :env],
            :shedding => (:host => :env)
        )
        bad_dir = LabelledProjectionNet(
            [:h, :e],
            :shedding => (:e => :h)
        )
        @test_throws ArgumentError typed_projection_net(
            bad_dir, two_type;
            state_types = Dict(:h => :host, :e => :env)
        )

        # Validation error: non-natural ACSetTransformation rejected by inner constructor
        u_bad = unlabel(bad_dir)
        u_two = unlabel(two_type)
        non_nat = ACSetTransformation(u_bad, u_two; S = [1, 2], T = [1], Src = [1], Tgt = [1])
        @test !is_natural(non_nat)
        @test_throws ArgumentError TypedProjectionNet(bad_dir, two_type, non_nat, [1.0], [:shedding])

        # Validation error: incompatible type nets in pullback_stratify
        other_type = LabelledProjectionNet([:pop], :survival => (:pop => :pop))
        other_typed = patch_network([:p1, :p2], other_type)
        @test_throws ArgumentError pullback_stratify(stage_typed, other_typed)

        # Pullback square commutativity & universal property
        D = [0.8 0.2; 0.1 0.9]
        patch_typed = patch_network(
            [:north, :south], type_net;
            coupling = Dict(:fecundity => D)
        )
        res = pullback_stratify(stage_typed, patch_typed; name_a = :stage, name_b = :patch)

        @test res isa StratificationResult{Float64}
        @test is_natural(res.proj1)
        @test is_natural(res.proj2)
        @test is_natural(res.typed.type_map)

        # Commuting pullback square: proj1 ⋅ f1 == proj2 ⋅ f2 == τ_P
        c1 = force(_comp(res.proj1, stage_typed.type_map))
        c2 = force(_comp(res.proj2, patch_typed.type_map))
        @test c1 == c2
        @test c1 == force(res.typed.type_map)

        # Universal property: build an arbitrary test cone (X, g1, g2) over (f1, f2)
        # X has 2 states and 1 :fecundity transition from state 1 -> state 2
        X_lab = LabelledProjectionNet([:x1, :x2], :fecundity => (:x1 => :x2))
        X = unlabel(X_lab)
        # Map x1 -> :adult (2 in stage_typed), x2 -> :juv (1 in stage_typed), T1 -> T1 (:fecundity)
        u_stage = unlabel(stage_typed.net)
        u_patch = unlabel(patch_typed.net)
        # Find the :fecundity transition in patch_typed moving :north (1) -> :south (2)
        t_patch_fec = only(
            [
                t for t in 1:n_transitions(patch_typed.net)
                    if tname(patch_typed.net, t) === :fecundity &&
                    only(sources(patch_typed.net, t)) == 1 &&
                    only(targets(patch_typed.net, t)) == 2
            ]
        )
        src_patch_fec = only(incident(u_patch, t_patch_fec, :src_t))
        tgt_patch_fec = only(incident(u_patch, t_patch_fec, :tgt_t))

        # In stage_typed, sorted process names put :fecundity first (transition 1: :adult (2) -> :juv (1))
        @test tname(stage_typed.net, 1) === :fecundity
        g1 = ACSetTransformation(X, u_stage; S = [2, 1], T = [1], Src = [1], Tgt = [1])
        g2 = ACSetTransformation(
            X, u_patch; S = [1, 2], T = [t_patch_fec],
            Src = [src_patch_fec], Tgt = [tgt_patch_fec]
        )
        @test is_natural(g1)
        @test is_natural(g2)
        @test force(_comp(g1, stage_typed.type_map)) == force(_comp(g2, patch_typed.type_map))

        # Catlab's universal mediating morphism u_raw : X -> apex(pullback_cone)
        cat = infer_acset_cat(X)
        π1_raw, π2_raw = legs(res.pullback_cone)
        u_raw = universal[cat](res.pullback_cone, Multispan(X, [g1, g2]))
        @test is_natural(u_raw)
        @test force(_comp(u_raw, π1_raw)) == force(g1)
        @test force(_comp(u_raw, π2_raw)) == force(g2)

        # Uniqueness on the canonical pullback net: there is a unique S-map and T-map
        # making h ⋅ res.proj1 == g1 and h ⋅ res.proj2 == g2
        u_P = unlabel(res.typed.net)
        s_matches_1 = [
            s for s in 1:nparts(u_P, :S)
                if res.proj1[:S](s) == g1[:S](1) && res.proj2[:S](s) == g2[:S](1)
        ]
        s_matches_2 = [
            s for s in 1:nparts(u_P, :S)
                if res.proj1[:S](s) == g1[:S](2) && res.proj2[:S](s) == g2[:S](2)
        ]
        t_matches = [
            t for t in 1:nparts(u_P, :T)
                if res.proj1[:T](t) == g1[:T](1) && res.proj2[:T](t) == g2[:T](1)
        ]
        @test length(s_matches_1) == 1
        @test length(s_matches_2) == 1
        @test length(t_matches) == 1
        t_u = only(t_matches)
        h = ACSetTransformation(
            X, u_P;
            S = [only(s_matches_1), only(s_matches_2)],
            T = [t_u],
            Src = [only(incident(u_P, t_u, :src_t))],
            Tgt = [only(incident(u_P, t_u, :tgt_t))]
        )
        @test is_natural(h)
        @test force(_comp(h, res.proj1)) == force(g1)
        @test force(_comp(h, res.proj2)) == force(g2)
    end

    # -----------------------------------------------------------------------
    # 3. Exact agreement with stratify(A, D) (homogeneous & process-specific)
    # -----------------------------------------------------------------------
    @testset "Exact agreement with stratify(A, D) and ValuedProjectionNet stratify" begin
        vnet = ValuedProjectionNet(
            [:seed, :small, :large],
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:small => :small) => 0.3, (:large => :large) => 0.7,
            ],
            :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0]
        )
        U = transition_matrix(vnet, :survival)
        F = transition_matrix(vnet, :fecundity)
        A = to_matrix(vnet)

        D = [
            0.75 0.15 0.05;
            0.15 0.7 0.2;
            0.05 0.1 0.7
        ]
        patches = [:north, :central, :south]

        # (a) Homogeneous dispersal (both processes share dispersal D)
        type_1 = LabelledProjectionNet([:pop], :demographic => (:pop => :pop))
        stage_hom = typed_projection_net(
            vnet, type_1;
            transition_types = Dict(:survival => :demographic, :fecundity => :demographic)
        )
        patch_hom = patch_network(patches, type_1; coupling = Dict(:demographic => D))
        res_hom = stratify(stage_hom, patch_hom)

        @test to_matrix(res_hom) ≈ stratify(A, D) atol = 1.0e-14
        @test to_matrix(res_hom.typed) ≈ to_matrix(res_hom.valued) atol = 1.0e-14
        @test stage_names(res_hom) == [stratum_stage(s, p) for p in patches for s in stage_names(vnet)]

        # (b) Process-specific coupling: survival local (I_3), fecundity dispersing (D)
        type_2 = LabelledProjectionNet(
            [:pop],
            :survival => (:pop => :pop),
            :fecundity => (:pop => :pop)
        )
        stage_proc = typed_projection_net(vnet, type_2)
        patch_proc = patch_network(patches, type_2; coupling = Dict(:fecundity => D))
        res_proc = pullback_stratify(stage_proc, patch_proc)

        M_expected = stratify(U, Matrix{Float64}(I, 3, 3)) + stratify(F, D)
        @test to_matrix(res_proc) ≈ M_expected atol = 1.0e-14

        # Exact agreement with stage_structure's stratify(vnet, patches; coupling=...)
        vnet_strat = stratify(vnet, patches; coupling = Dict(:fecundity => D))
        @test stage_names(res_proc) == stage_names(vnet_strat)
        @test sort(transition_names(res_proc)) == sort(transition_names(vnet_strat))
        @test to_matrix(res_proc) ≈ to_matrix(vnet_strat) atol = 1.0e-14

        # Seamless integration with ResponsiveProjectionNet and lowering
        rnet = respond(res_proc.valued, :fecundity_north => ctx -> 0.5)
        ctx = context(rnet, ones(9), (;), nothing)
        A_resp = to_matrix(evaluate(rnet, ctx))
        @test size(A_resp) == (9, 9)
        @test A_resp[1, 3] ≈ 0.5 * M_expected[1, 3]
        mpm = lower(res_proc.valued, MPMTarget())
        @test mpm.A ≈ M_expected atol = 1.0e-14

        # Custom state_namer and transition_namer
        res_custom = pullback_stratify(
            stage_proc, patch_proc;
            state_namer = (s, p) -> Symbol(p, :__, s),
            transition_namer = (t1, t2) -> Symbol(t1, :_via_, t2)
        )
        @test stage_names(res_custom)[1] === :north__seed
        @test to_matrix(res_custom) ≈ M_expected atol = 1.0e-14
    end

    # -----------------------------------------------------------------------
    # 4. Three-way Stage ×_B Patch ×_B Season iterated pullback & associativity
    # -----------------------------------------------------------------------
    @testset "Three-way Stage ×_B Patch ×_B Season iterated pullback & associativity" begin
        type_net = LabelledProjectionNet(
            [:pop],
            :survival => (:pop => :pop),
            :fecundity => (:pop => :pop)
        )

        vnet = ValuedProjectionNet(
            [:juv, :adult],
            :survival => [(:juv => :adult) => 0.4, (:adult => :adult) => 0.8],
            :fecundity => [(:adult => :juv) => 6.0]
        )
        U = transition_matrix(vnet, :survival)
        F = transition_matrix(vnet, :fecundity)

        D = [0.85 0.15; 0.1 0.9]
        patches = [:north, :south]
        seasons = [:spring, :summer, :autumn, :winter]
        surv_season_w = [0.95, 0.9, 0.8, 0.6]

        stage_t = typed_projection_net(vnet, type_net)
        patch_t = patch_network(patches, type_net; coupling = Dict(:fecundity => D))
        season_t = season_cycle(
            seasons, type_net;
            active = Dict(:fecundity => [:spring]),
            weights = Dict(:survival => surv_season_w, :fecundity => Dict(:spring => 1.25))
        )

        # Left-associated: (Stage ×_B Patch) ×_B Season
        sp = pullback_stratify(stage_t, patch_t; name_a = :stage, name_b = :patch)
        sps_left = pullback_stratify(sp, season_t; name_b = :season)

        # Right-associated: Stage ×_B (Patch ×_B Season)
        ps = pullback_stratify(patch_t, season_t; name_a = :patch, name_b = :season)
        sps_right = pullback_stratify(stage_t, ps; name_a = :stage)

        @test n_states(sps_left) == 2 * 2 * 4
        @test n_states(sps_right) == 16
        @test is_natural(sps_left.typed.type_map)
        @test is_natural(sps_right.typed.type_map)

        M_left = to_matrix(sps_left)
        M_right = to_matrix(sps_right)

        # Associativity: exact match in stratum-major order and identical full spectrum
        _sort_eigs(M) = sort(
            eigvals(M);
            by = z -> (round(real(z); digits = 9) + 0.0, round(imag(z); digits = 9) + 0.0)
        )
        @test M_left ≈ M_right atol = 1.0e-14
        ev_left = _sort_eigs(M_left)
        ev_right = _sort_eigs(M_right)
        @test ev_left ≈ ev_right atol = 1.0e-11

        # Verify seasonal restriction: fecundity ONLY active on :spring -> :summer!
        # State order is (season, patch, stage), 4 states per season block:
        #   block 1 (1:4)   = spring, block 2 (5:8) = summer,
        #   block 3 (9:12)  = autumn, block 4 (13:16) = winter
        # Spring -> Summer block (rows 5:8, cols 1:4) has survival (w=0.95) + fecundity (w=1.25)
        expected_spring_to_summer = surv_season_w[1] * stratify(U, Matrix{Float64}(I, 2, 2)) +
            1.25 * stratify(F, D)
        @test M_left[5:8, 1:4] ≈ expected_spring_to_summer atol = 1.0e-14
        # Summer -> Autumn (rows 9:12, cols 5:8): survival ONLY, NO fecundity
        @test M_left[9:12, 5:8] ≈ surv_season_w[2] * stratify(U, Matrix{Float64}(I, 2, 2)) atol = 1.0e-14
        # Autumn -> Winter (rows 13:16, cols 9:12): survival ONLY
        @test M_left[13:16, 9:12] ≈ surv_season_w[3] * stratify(U, Matrix{Float64}(I, 2, 2)) atol = 1.0e-14
        # Winter -> Spring (rows 1:4, cols 13:16): survival ONLY
        @test M_left[1:4, 13:16] ≈ surv_season_w[4] * stratify(U, Matrix{Float64}(I, 2, 2)) atol = 1.0e-14
        # All non-cyclic blocks are identically zero
        @test all(iszero, M_left[1:4, 1:4])
        @test all(iszero, M_left[9:12, 1:4])
        @test all(iszero, M_left[13:16, 1:4])

        # Factor-order symmetry: (Stage ×_B Season) ×_B Patch is permutation-similar to (Stage ×_B Patch) ×_B Season
        ss = stratify(stage_t, season_t; name_a = :stage, name_b = :season)
        ssp = stratify(ss, patch_t; name_b = :patch)
        M_swapped = to_matrix(ssp)

        # Build canonical swap permutation P mapping (season, patch, stage) -> (patch, season, stage)
        P_swap = zeros(Float64, 16, 16)
        for t_s in 0:3, p in 0:1, i in 1:2
            old_idx = (t_s * 2 + p) * 2 + i
            new_idx = (p * 4 + t_s) * 2 + i
            P_swap[new_idx, old_idx] = 1.0
        end
        @test P_swap * M_left * P_swap' ≈ M_swapped atol = 1.0e-14
        ev_swap = _sort_eigs(M_swapped)
        @test ev_left ≈ ev_swap atol = 1.0e-11

        # Empty active set disables a process cleanly across all seasons
        season_no_fec = season_cycle(
            seasons, type_net;
            active = Dict(:fecundity => Symbol[]),
            weights = Dict(:survival => 0.9)
        )
        res_no_fec = pullback_stratify(stage_t, season_no_fec)
        M_nf = to_matrix(res_no_fec)
        @test M_nf[3:4, 1:2] ≈ 0.9 * U atol = 1.0e-14
        @test M_nf[1:2, 7:8] ≈ 0.9 * U atol = 1.0e-14
    end

    # -----------------------------------------------------------------------
    # 5. Non-Cartesian multi-type pullback (:host + :env with shared pool)
    # -----------------------------------------------------------------------
    @testset "Non-Cartesian multi-type pullback (:host + :env shared pool)" begin
        # Host stages replicate across patches, while the single environmental pool is shared
        eco_type = LabelledProjectionNet(
            [:host, :env],
            :survival => (:host => :host),
            :fecundity => (:host => :host),
            :shedding => (:host => :env),
            :uptake => (:env => :host),
            :decay => (:env => :env)
        )

        host_env_vnet = ValuedProjectionNet(
            [:juv, :adult, :spores],
            :survival => [(:juv => :adult) => 0.4, (:adult => :adult) => 0.7],
            :fecundity => [(:adult => :juv) => 2.0],
            :shedding => [(:adult => :spores) => 0.6],
            :uptake => [(:spores => :juv) => 0.15],
            :decay => [(:spores => :spores) => 0.5]
        )

        model_typed = typed_projection_net(
            host_env_vnet, eco_type;
            state_types = Dict(:juv => :host, :adult => :host, :spores => :env)
        )
        @test is_natural(model_typed.type_map)

        D_host = [0.9 0.1; 0.2 0.8]
        spatial_typed = patch_network(
            [:north, :south], eco_type;
            coupling = Dict(:fecundity => D_host),
            state_type = :host,
            extra_states = [:pool => :env]
        )
        @test is_natural(spatial_typed.type_map)

        res = pullback_stratify(
            model_typed, spatial_typed;
            name_a = :host_env, name_b = :patches
        )

        # Non-Cartesian state count: 2 host stages × 2 patches + 1 shared env pool = 5 (NOT 3 × 2 = 6!)
        @test n_states(res) == 5
        @test stage_names(res) == [:juv_north, :adult_north, :juv_south, :adult_south, :spores_pool]

        M = to_matrix(res)
        @test size(M) == (5, 5)
        # Host survival local in each patch
        @test M[2, 1] ≈ 0.4 && M[2, 2] ≈ 0.7
        @test M[4, 3] ≈ 0.4 && M[4, 4] ≈ 0.7
        # Host fecundity dispersed by D_host
        @test M[1, 2] ≈ 0.9 * 2.0 && M[3, 2] ≈ 0.2 * 2.0
        @test M[1, 4] ≈ 0.1 * 2.0 && M[3, 4] ≈ 0.8 * 2.0
        # Both patches shed into the SINGLE shared environmental pool (row 5)
        @test M[5, 2] ≈ 0.6 && M[5, 4] ≈ 0.6
        # The SINGLE shared pool delivers uptake to both patches (col 5 -> rows 1 and 3)
        @test M[1, 5] ≈ 0.15 && M[3, 5] ≈ 0.15
        # Shared pool decays once (not duplicated!)
        @test M[5, 5] ≈ 0.5

        # Test collapse_identical=true when shared pool carries the same name :spores
        spatial_same = stratum_network(
            [:north, :south, :spores], eco_type;
            coupling = Dict(:fecundity => D_host),
            state_types = Dict(:north => :host, :south => :host, :spores => :env)
        )
        res_collapsed = pullback_stratify(model_typed, spatial_same; collapse_identical = true)
        @test stage_names(res_collapsed) == [:juv_north, :adult_north, :juv_south, :adult_south, :spores]
        @test to_matrix(res_collapsed) ≈ M atol = 1.0e-14

        # Iterated non-Cartesian pullback with season_cycle keeping shared pool non-seasonal
        season_eco = season_cycle(
            [:wet, :dry], eco_type;
            active = Dict(:fecundity => [:wet]),
            state_type = :host,
            extra_states = [:pool => :env]
        )
        res_3way = pullback_stratify(res, season_eco; name_b = :season)
        # 2 stages × 2 patches × 2 seasons + 1 shared pool = 9 states!
        @test n_states(res_3way) == 9
        @test is_natural(res_3way.typed.type_map)
        M3 = to_matrix(res_3way)
        @test M3[9, 9] ≈ 0.5  # single shared pool still decays once!
    end

    # -----------------------------------------------------------------------
    # 6. Time-lag pullback commutativity (lag_expand_typed × patch_network)
    # -----------------------------------------------------------------------
    @testset "Time-lag pullback commutativity (lag_expand_typed & check_naturality)" begin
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

        vnet = ValuedProjectionNet(
            [:juv, :adult],
            :survival => [(:juv => :adult) => 0.5, (:adult => :adult) => 0.3],
            :fecundity => [(:adult => :juv) => 2.0]
        )
        U = transition_matrix(vnet, :survival)
        F = transition_matrix(vnet, :fecundity)

        # Lossy dispersal matrix with ρ(D) < 1 (catches any double-dispersal bug!)
        D_lossy = [0.5 0.1; 0.2 0.4]
        @test maximum(abs.(eigvals(D_lossy))) < 1.0
        patches = [:p1, :p2]

        # Path 1: lag_expand_typed, then pullback_stratify with patch_network
        lag_typed = lag_expand_typed(vnet, Dict(:fecundity => 1))
        @test Set(tname(lag_typed.type_net)) == Set([:demographic, :memory_shift])
        patch_lag = patch_network(
            patches, lag_typed.type_net;
            coupling = Dict(:demographic => D_lossy)
        )
        res_lag_then_strat = pullback_stratify(
            lag_typed, patch_lag;
            name_a = :lagged_stage, name_b = :patches
        )
        A_pb = to_matrix(res_lag_then_strat)

        # Exact match with lag_stratify (no double-dispersal on memory shifts!)
        A_ref = lag_stratify([U, F], D_lossy, TimeLagStructure(1))
        @test A_pb ≈ A_ref atol = 1.0e-13

        # Path 2: pullback_stratify first, then lag_expand
        demo_type = LabelledProjectionNet([:stage], :demographic => (:stage => :stage))
        vnet_typed = typed_projection_net(
            vnet, demo_type;
            transition_types = Dict(:survival => :demographic, :fecundity => :demographic)
        )
        patch_demo = patch_network(
            patches, demo_type;
            coupling = Dict(:demographic => D_lossy)
        )
        res_strat = pullback_stratify(vnet_typed, patch_demo)
        strat_lags = Dict(
            tn => (startswith(String(tn), "fecundity") ? 1 : 0)
                for tn in transition_names(res_strat.valued)
        )
        vnet_strat_then_lag = lag_expand(res_strat.valued, strat_lags)
        A_sl = to_matrix(vnet_strat_then_lag)
        @test A_sl ≈ expand_lag_matrix([stratify(U, D_lossy), stratify(F, D_lossy)], TimeLagStructure(1)) atol = 1.0e-13

        # Canonical swap permutation Π: (patch, lag, stage) -> (lag, patch, stage)
        Π = perm_patch_lag(2, 2, 2)
        @test Π * A_pb * Π' ≈ A_sl atol = 1.0e-13

        # Verify multi-step naturality via ResilienceCore.check_naturality
        x0 = [12.0, 5.0, 8.0, 3.0, 4.0, 9.0, 2.0, 6.0]
        steps = [Symbol("step_", k) => (x -> A_pb * x, y -> A_sl * y) for k in 1:4]
        ncase = NaturalityCase("pullback_lag_stratify_lossy_D", steps, x -> Π * x; tolerance = 1.0e-12)
        rep = check_naturality(ncase, x0; cumulative = true)
        @test rep isa NaturalityReport
        @test rep.passed
        @test rep.max_defect <= 1.0e-12

        # Multi-lag L = 2 with 3-patch lossy dispersal
        vnet_L2 = ValuedProjectionNet(
            [:juv, :adult],
            :survival => [(:juv => :adult) => 0.5, (:adult => :adult) => 0.3],
            :fec1 => [(:adult => :juv) => 2.0],
            :fec2 => [(:adult => :juv) => 1.2]
        )
        D3 = [0.5 0.1 0.0; 0.2 0.4 0.1; 0.0 0.1 0.6]
        @test maximum(abs.(eigvals(D3))) < 1.0
        lag2_typed = lag_expand_typed(vnet_L2, Dict(:fec1 => 1, :fec2 => 2))
        patch3 = patch_network(
            [:p1, :p2, :p3], lag2_typed.type_net;
            coupling = Dict(:demographic => D3)
        )
        res_L2 = pullback_stratify(lag2_typed, patch3)
        A_pb_L2 = to_matrix(res_L2)
        A_ref_L2 = lag_stratify(
            [
                transition_matrix(vnet_L2, :survival),
                transition_matrix(vnet_L2, :fec1),
                transition_matrix(vnet_L2, :fec2),
            ],
            D3, TimeLagStructure(2)
        )
        @test A_pb_L2 ≈ A_ref_L2 atol = 1.0e-13

        Π3 = perm_patch_lag(3, 3, 2)
        A_sl_L2 = expand_lag_matrix(
            [
                stratify(transition_matrix(vnet_L2, :survival), D3),
                stratify(transition_matrix(vnet_L2, :fec1), D3),
                stratify(transition_matrix(vnet_L2, :fec2), D3),
            ],
            TimeLagStructure(2)
        )
        rep3 = check_naturality(
            "pullback_lag_L2_3patch", x -> A_pb_L2 * x, y -> A_sl_L2 * y,
            x -> Π3 * x, collect(1.0:18.0); tolerance = 1.0e-12
        )
        @test rep3.passed
        @test rep3.max_defect <= 1.0e-12
    end

    # -----------------------------------------------------------------------
    # 7. Provenance integration (ResilienceCore.derivation_ledger & ledger_markdown)
    # -----------------------------------------------------------------------
    @testset "Provenance ledger for TypedProjectionNet and StratificationResult" begin
        type_net = LabelledProjectionNet(
            [:pop],
            :survival => (:pop => :pop),
            :fecundity => (:pop => :pop)
        )
        vnet = ValuedProjectionNet(
            [:seed, :small, :large],
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:large => :large) => 0.7,
            ],
            :fecundity => [(:large => :seed) => 5.0]
        )

        stage_t = typed_projection_net(vnet, type_net)
        patch_t = patch_network(
            [:north, :south], type_net;
            coupling = Dict(:fecundity => [0.8 0.2; 0.2 0.8])
        )

        # TypedProjectionNet ledger
        led_t = derivation_ledger(stage_t; name = :herb_typed)
        @test led_t isa ModelLedger
        @test led_t.model_name === :herb_typed
        @test led_t.metadata[:type] === :TypedProjectionNet
        @test led_t.metadata[:n_states] == 3
        @test led_t.metadata[:n_transitions] == 4
        evs_t = derivation_events(stage_t; name = :herb_typed)
        @test length(evs_t) == 1
        @test evs_t[1].kind === :type
        @test evs_t[1].verification === :checked_runtime
        @test evs_t[1].witness[:natural] == true
        @test evs_t[1].witness[:type_states] == [:pop]
        @test evs_t[1].witness[:type_transitions] == [:survival, :fecundity]
        @test derivation_ledger(stage_t; name = :herb_typed) == led_t

        md_t = ledger_markdown(led_t)
        @test occursin("# Derivation Ledger: `herb_typed`", md_t)
        @test occursin("`:type`", md_t)

        # StratificationResult ledger
        res = pullback_stratify(stage_t, patch_t; name_a = :herb, name_b = :patches)
        led_s = derivation_ledger(res; name = :herb_metapop)
        @test led_s isa ModelLedger
        @test led_s.model_name === :herb_metapop
        @test led_s.metadata[:type] === :StratificationResult
        @test derivation_ledger(res; name = :herb_metapop) == led_s

        evs_s = derivation_events(res; name = :herb_metapop)
        @test length(evs_s) == 1
        ev = evs_s[1]
        @test ev isa DerivationEvent
        @test ev.kind === :stratify
        @test ev.target === :herb_metapop
        @test ev.inputs == [:herb, :patches]
        @test ev.verification === :checked_runtime
        @test ev.witness[:factors] == (:herb, :patches)
        @test ev.witness[:n_states_1] == 3
        @test ev.witness[:n_states_2] == 2
        @test ev.witness[:n_states_pullback] == 6
        @test ev.witness[:n_transitions_pullback] == n_transitions(res.typed)
        @test ev.witness[:type_states] == [:pop]
        @test ev.witness[:type_transitions] == [:survival, :fecundity]
        @test ev.witness[:commutes] == true

        d_s = ledger_dict(led_s)
        @test d_s["schema"] == DERIVATION_LEDGER_SCHEMA
        @test d_s["model_name"] == "herb_metapop"
        @test d_s["events"][1]["kind"] == "stratify"
        @test d_s["events"][1]["witness"]["commutes"] == true
        @test d_s["events"][1]["witness"]["factors"] == ["herb", "patches"]

        md_s = ledger_markdown(led_s)
        @test occursin("# Derivation Ledger: `herb_metapop`", md_s)
        @test occursin("`:stratify`", md_s)
        @test occursin("herb", md_s)
        @test occursin("patches", md_s)
    end

end
