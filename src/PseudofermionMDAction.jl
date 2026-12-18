import Gaugefields:
    back_prop!,
    calc_smearedU,
    clear_U!,
    Traceless_antihermitian_add!,
    md_action_workspace,
    md_force!,
    md_potential
import Gaugefields.Temporalfields_module: get_temp, unused!
using LinearAlgebra: mul!

# For a two-flavor Wilson heatbath, phi = D' * eta. At the sampled links
# phi' * inv(D' * D) * phi = eta' * eta. Never retain the reusable noise.
struct _InitialWilsonPotential
    value::Union{Float32,Float64}
    fields::Tuple
    epochs::NTuple{5,UInt64}
    parameters::Tuple
end

"""
    PseudofermionMDAction(action, pseudofermion[, smearing])

Adapt an LDO pseudofermion `action` with a fixed `pseudofermion` field to the
Gaugefields molecular-dynamics action-provider interface.  The
pseudofermion field is held fixed during an MD trajectory; refresh it between
trajectories with [`refresh_pseudofermion!`](@ref).

When `action` was constructed with `FermiAction(...; covneuralnet=smearing)`,
the two-argument constructor automatically uses that smearing.  An explicit
third argument overrides this choice.  Refresh, potential evaluation, and
force evaluation then all use the smeared links, and the force is pulled back
to the thin links before it is returned to the MD driver.

The provider can be passed directly to `Gaugefields.md_driver`, or combined
with gauge and other pseudofermion actions using `Gaugefields.MDActionSet`.
"""
struct PseudofermionMDAction{A,P,S}
    action::A
    pseudofermion::P
    smearing::S
    initial::Base.RefValue{Union{Nothing,_InitialWilsonPotential}}
end

PseudofermionMDAction{A,P,S}(action, phi, smearing) where {A,P,S} =
    PseudofermionMDAction{A,P,S}(action, phi, smearing, Ref{Union{Nothing,_InitialWilsonPotential}}(nothing))
PseudofermionMDAction(action::A, phi::P, smearing::S) where {A,P,S} =
    PseudofermionMDAction{A,P,S}(action, phi, smearing)

function _initial_parameters(provider::PseudofermionMDAction)
    provider.action isa Dirac_operators.WilsonFermiAction{4} || return nothing
    D = provider.action.diracoperator
    D isa Dirac_operators.Wilson_Dirac_operator_improved && D.method_CG == "cg" || return nothing
    clover = Dirac_operators._is_lm_clover(D)
    clover || D.D isa LatticeMatrices.WilsonDiracOperator4D || return nothing
    return (D.κ, D.factor, clover ? D.D.cSW : nothing, Tuple(D.boundarycondition))
end

_initial_fields(phi, U) = (U[1].U, U[2].U, U[3].U, U[4].U, phi.f)
_initial_epochs(fields) = map(f -> LatticeMatrices.halo_epochs(f).core, fields)

function _remember_initial!(provider, U, noise)
    isnothing(provider.smearing) && provider.pseudofermion isa WilsonFermion_4D_MPILattice &&
        noise isa WilsonFermion_4D_MPILattice && length(U) == 4 &&
        first(U) isa Gaugefields.AbstractGaugefields_module.Gaugefields_4D_MPILattice || return
    parameters = _initial_parameters(provider)
    isnothing(parameters) && return
    fields = _initial_fields(provider.pseudofermion, U)
    value = real(LinearAlgebra.dot(noise, noise))
    provider.initial[] = _InitialWilsonPotential(value, fields, _initial_epochs(fields), parameters)
end

function _take_initial!(provider, U)
    saved = provider.initial[]
    isnothing(saved) && return nothing
    provider.initial[] = nothing
    valid = length(U) == 4 && first(U) isa Gaugefields.AbstractGaugefields_module.Gaugefields_4D_MPILattice &&
        saved.fields === _initial_fields(provider.pseudofermion, U) &&
        saved.epochs == _initial_epochs(saved.fields) && saved.parameters == _initial_parameters(provider)
    # A point update on just one rank invalidates the shortcut everywhere.
    comm = provider.pseudofermion.f.comm
    invalid = Gaugefields.Communication.allreduce_sum(Int(!valid), comm)
    return iszero(invalid) ? saved.value : nothing
end

@inline function _action_smearing(action)
    return hasproperty(action, :covneuralnet) ?
           getproperty(action, :covneuralnet) : nothing
end

PseudofermionMDAction(action, pseudofermion) = PseudofermionMDAction(
    action,
    pseudofermion,
    _action_smearing(action),
)

function _clear_temporary_field!(field)
    if applicable(clear_fermion!, field)
        clear_fermion!(field)
    elseif applicable(clear_U!, field)
        clear_U!(field)
    else
        throw(ArgumentError(
            "cannot clear temporary field of type $(typeof(field))",
        ))
    end
    return field
end

function _clear_temporary_pool!(pool)
    fields, tokens = get_temp(pool, length(pool))
    try
        foreach(_clear_temporary_field!, fields)
    finally
        unused!(pool, tokens)
    end
    return pool
end

function _clear_temporary_pool!(pool::AbstractVector)
    foreach(_clear_temporary_field!, pool)
    return pool
end

const _TRAJECTORY_WORKSPACE_CHILDREN = (
    :diracoperator,
    :dirac,
    :parent,
    :D5DW,
    :D5DW_PV,
    :wilsonoperator,
)

function _clear_trajectory_workspaces!(object)
    for name in fieldnames(typeof(object))
        value = getfield(object, name)
        if startswith(String(name), "_temporary")
            _clear_temporary_pool!(value)
        elseif name in _TRAJECTORY_WORKSPACE_CHILDREN
            _clear_trajectory_workspaces!(value)
        end
    end
    return object
end

"""
    reset_trajectory_state!(provider::PseudofermionMDAction)

Reset action- and Dirac-operator-owned chronological solver guesses before a
new pseudofermion trajectory. The pseudofermion itself is left unchanged.
Applications that restart at trajectory boundaries can call this hook before
[`refresh_pseudofermion!`](@ref), ensuring that a continuous run and a newly
constructed runtime begin their next fermion solve from the same state.

Temporary-field layout remains an LDO implementation detail; callers do not
need to inspect action fields or Gaugefields temporary pools.
"""
function reset_trajectory_state!(provider::PseudofermionMDAction)
    provider.initial[] = nothing
    _clear_trajectory_workspaces!(provider.action)
    return provider
end

struct PseudofermionMDWorkspace{D}
    derivative::D
end

struct SmearedPseudofermionMDWorkspace{R,S,T,C}
    raw_derivative::R
    smeared_derivative::S
    thin_derivative::T
    conversion::C
end

"""
    refresh_pseudofermion!(provider, U, noise; reuse_noise=true, kwargs...)

Draw the action-specific Gaussian `noise` and use it to refresh the
pseudofermion field owned by `provider`. Standard LatticeMatrices fields
accept `seed`, `sweep`, `direction`, `color`, `subgroup`, and `rng_algorithm`
keywords. Explicit stream identifiers give backend- and MPI-decomposition-
independent noise. Random-number policy remains outside the deterministic
Gaugefields MD driver.

For unsmeared two-flavor Wilson and Wilson-Clover CG with LatticeMatrices
fields, the first potential after refresh uses the Gaussian norm squared.
Use `reuse_noise=false` to recompute it by inversion. If modifying raw
storage, mark the corresponding lattice dirty with `mark_halo_dirty!`.
"""
function refresh_pseudofermion!(
    provider::PseudofermionMDAction{A,P,Nothing},
    U,
    noise;
    reuse_noise::Bool=true,
    kwargs...,
) where {A,P}
    provider.initial[] = nothing
    clear_fermion!(noise)
    clear_fermion!(provider.pseudofermion)
    gauss_sampling_in_action!(noise, U, provider.action; kwargs...)
    sample_pseudofermions!(
        provider.pseudofermion,
        U,
        provider.action,
        noise,
    )
    reuse_noise && _remember_initial!(provider, U, noise)
    return provider
end

function refresh_pseudofermion!(
    provider::PseudofermionMDAction{A,P,S},
    U,
    noise;
    reuse_noise::Bool=true,
    kwargs...,
) where {A,P,S}
    smeared_links, _, _ = calc_smearedU(U, provider.smearing)
    clear_fermion!(noise)
    clear_fermion!(provider.pseudofermion)
    gauss_sampling_in_action!(
        noise,
        smeared_links,
        provider.action;
        kwargs...,
    )
    sample_pseudofermions!(
        provider.pseudofermion,
        smeared_links,
        provider.action,
        noise,
    )
    return provider
end

function _check_pseudofermion_directions(U)
    isempty(U) && throw(ArgumentError(
        "a pseudofermion MD action requires at least one gauge direction",
    ))
    return nothing
end

function md_action_workspace(
    provider::PseudofermionMDAction{A,P,Nothing},
    U,
) where {A,P}
    _check_pseudofermion_directions(U)
    return PseudofermionMDWorkspace(map(similar, U))
end

function md_action_workspace(provider::PseudofermionMDAction, U)
    _check_pseudofermion_directions(U)
    return SmearedPseudofermionMDWorkspace(
        map(similar, U),
        map(similar, U),
        map(similar, U),
        similar(first(U)),
    )
end

function md_potential(
    provider::PseudofermionMDAction{A,P,Nothing},
    U,
    workspace::PseudofermionMDWorkspace,
) where {A,P}
    initial = _take_initial!(provider, U)
    isnothing(initial) || return initial
    return real(evaluate_FermiAction(
        provider.action,
        U,
        provider.pseudofermion,
    ))
end

function md_potential(
    provider::PseudofermionMDAction,
    U,
    workspace::SmearedPseudofermionMDWorkspace,
)
    smeared_links, _, _ = calc_smearedU(U, provider.smearing)
    return real(evaluate_FermiAction(
        provider.action,
        smeared_links,
        provider.pseudofermion,
    ))
end

_md_derivative!(out, action, U, phi) = calc_UdSfdU!(out, action, U, phi)

# The unsmeared MD projection reads only local sites. Keep the public
# derivative and the smearing pullback on the complete-halo path.
function _md_derivative!(out, action::Dirac_operators.WilsonFermiAction, U, phi)
    return Dirac_operators._wilson_action_force!(out, action, U, phi; complete_halo=false)
end

function md_force!(
    force,
    provider::PseudofermionMDAction{A,P,Nothing},
    U,
    workspace::PseudofermionMDWorkspace,
) where {A,P}
    provider.initial[] = nothing
    length(force) == length(U) || throw(ArgumentError(
        "force and U must have the same number of directions",
    ))
    length(workspace.derivative) == length(U) || throw(ArgumentError(
        "the pseudofermion MD workspace has the wrong number of directions",
    ))

    _md_derivative!(
        workspace.derivative,
        provider.action,
        U,
        provider.pseudofermion,
    )
    return _project_md_derivative!(force, workspace.derivative)
end

function _project_md_derivative!(force, derivative)
    for direction in eachindex(force, derivative)
        clear_U!(force[direction])
        Traceless_antihermitian_add!(force[direction], -1, derivative[direction])
    end
    return nothing
end

function md_force!(
    force,
    provider::PseudofermionMDAction,
    U,
    workspace::SmearedPseudofermionMDWorkspace,
)
    length(force) == length(U) || throw(ArgumentError(
        "force and U must have the same number of directions",
    ))
    length(workspace.raw_derivative) == length(U) || throw(ArgumentError(
        "the pseudofermion MD workspace has the wrong number of directions",
    ))

    smeared_links, link_history, _ = calc_smearedU(U, provider.smearing)
    calc_UdSfdU!(
        workspace.raw_derivative,
        provider.action,
        smeared_links,
        provider.pseudofermion,
    )
    for direction in eachindex(U)
        mul!(
            workspace.smeared_derivative[direction],
            smeared_links[direction]',
            workspace.raw_derivative[direction],
        )
    end
    back_prop!(
        workspace.thin_derivative,
        workspace.smeared_derivative,
        provider.smearing,
        link_history,
        U,
    )

    for direction in eachindex(U)
        clear_U!(force[direction])
        mul!(
            workspace.conversion,
            U[direction],
            workspace.thin_derivative[direction],
        )
        Traceless_antihermitian_add!(
            force[direction],
            -1,
            workspace.conversion,
        )
    end
    return nothing
end
