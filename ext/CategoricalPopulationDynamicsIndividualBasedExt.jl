module CategoricalPopulationDynamicsIndividualBasedExt

using CategoricalPopulationDynamics
using IndividualBasedPopulationDynamics
using LinearAlgebra: Diagonal, diag
import Random

"""
    lower(vnet::ValuedProjectionNet, target::IBMStageTarget)

Lower a stage-structured valued net to an individual-based (Ark ECS)
stage-structured continuous-time realization. Off-diagonal non-`fecundity`
transition rates become inter-stage movements (`Qtrans`), `fecundity`-tagged
rates become the birth matrix (`B = F`), negative diagonal entries of `U`
(loss/mortality transitions) are added to the per-stage mortality vector `death`,
and positive diagonal entries of `U` are added to `birth` so diagonal rates are
never silently dropped and `E[IBM] = E[CTMC] = ODE`. Returns an Ark `World`;
advance it with `ibm_run_stage!` / `ibm_step_stage!`.
"""
function CategoricalPopulationDynamics.lower(
        vnet::CategoricalPopulationDynamics.ValuedProjectionNet,
        target::CategoricalPopulationDynamics.IBMStageTarget
    )
    U, F = CategoricalPopulationDynamics.survival_fecundity_matrices(
        vnet;
        fecundity = target.fecundity
    )
    n = size(U, 1)
    length(target.stages0) == n || throw(
        DimensionMismatch(
            "stages0 has length $(length(target.stages0)); expected $n stages"
        )
    )
    dU = diag(U)
    Qtrans = U - Diagonal(dU)              # off-diagonal inter-stage movement rates
    all(>=(0), Qtrans) || throw(
        ArgumentError(
            "off-diagonal non-fecundity movement rates must be non-negative"
        )
    )
    all(>=(0), F) || throw(
        ArgumentError(
            "fecundity birth rates must be non-negative"
        )
    )
    base_death = target.death === nothing ? zeros(n) : collect(float.(target.death))
    length(base_death) == n || throw(
        DimensionMismatch(
            "death has length $(length(base_death)); expected $n stages"
        )
    )
    all(>=(0), base_death) || throw(ArgumentError("death rates must be non-negative"))
    # Preserve diagonal loss/mortality (-U[i,i] for U[i,i] < 0) and diagonal self-birth
    # (+U[i,i] for U[i,i] > 0) so diagonal transitions are never silently dropped.
    death = [base_death[i] + (dU[i] < 0 ? -dU[i] : 0.0) for i in 1:n]
    birth = copy(F)
    for i in 1:n
        if dU[i] > 0
            birth[i, i] += dU[i]
        end
    end
    stages0 = Int[]
    for (s, c) in enumerate(target.stages0)
        c > 0 && append!(stages0, fill(s, Int(c)))
    end
    rng = target.rng === nothing ? Random.default_rng() : target.rng
    return IndividualBasedPopulationDynamics.ibm_world_stage(
        Qtrans, death, birth;
        rng = rng, stages0 = stages0
    )
end

end # module
