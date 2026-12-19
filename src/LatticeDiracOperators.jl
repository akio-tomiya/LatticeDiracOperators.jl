module LatticeDiracOperators
import LinearAlgebra
using Wilsonloop
using Gaugefields
using Requires
using AlgRemez_jll
using JACC
using LatticeMatrices

include("communication.jl")

import LatticeMatrices: SerialCommunicator
export SerialCommunicator

import Gaugefields: add_U!
import Gaugefields: Abstractfields, clear_U!
import Gaugefields:
    println_verbose_level1, println_verbose_level2, println_verbose_level3, Verbose_print

import Gaugefields.Temporalfields_module: get_temp
using PreallocatedArrays
Gaugefields.Temporalfields_module.get_temp(a::PreallocatedArray) = get_block(a)
Gaugefields.Temporalfields_module.get_temp(a::PreallocatedArray, i) = get_block(a, i)


# Write your package code here.
include("./rhmc/AlgRemez.jl")
include("./rhmc/rhmc.jl")
#include("./cgmethods.jl")


import LatticeMatrices: γ1, γ2, γ3, γ4, mul_AshiftB!, mul_shiftAshiftB!,
    Enzyme_derivative!
export γ1, γ2, γ3, γ4
export mul_AshiftB!, mul_shiftAshiftB!
export Enzyme_derivative!



include("Diracoperators.jl")
import .Dirac_operators: set_parameters!, set_solver_parameters!
export set_parameters!, set_solver_parameters!
import .Dirac_operators: OverlapDiracOperator, overlap_lowmodes, apply_sign!, set_lowmodes!, set_rational_parameters!
export OverlapDiracOperator, overlap_lowmodes
import .Dirac_operators: TopologyFixingAction
export TopologyFixingAction
include("./SakuraiSugiura/SSmodule.jl")


import .Dirac_operators:
    Initialize_pseudofermion_fields,
    Dirac_operator,
    gauss_distribution_fermion!,
    Initialize_WilsonFermion,
    Initialize_4DWilsonFermion,
    WilsonFermion_4D_MPILattice,
    WilsonFermion_4D_Bridge, StaggeredFermion_4D_Bridge, bridge_fermion, bridge_buffer, to_bridge, from_bridge,
    StaggeredFermion_4D_MPILattice,
    DdagD_operator,
    solve_DinvX!,
    SolverDiagnostics,
    FermiAction,
    StaggeredFermiAction,
    shift_fermion,
    cg,
    bicg,
    bicgstab,
    sample_pseudofermions!,
    gauss_sampling_in_action!,
    evaluate_FermiAction,
    calc_UdSfdU,
    calc_UdSfdU!,
    bicgstab,
    gmres,
    #pregmres,
    Z2_distribution_fermion!,
    Wilson_Dirac_operator_evenodd,
    calc_p_UdSfdU!,
    Wilson_GeneralDirac_operator,
    set_wing_fermion!,
    eigensystem,
    eigensystem_old,
    construct_sparsematrix,
    initialize_Adjoint_fermion,
    calc_dSfdU!,
    Wilson_Dirac_operator_faster,
    Dx!,
    Ddagx!,
    setvalue_fermion!,
    setindex_global!,
    uniform_distribution_fermion!,
    γ5D,
    convert_to_normalvector,
    save_fermionfield,
    load_fermionfield!,
    substitute_fermion!,
    apply_F_5D!, apply_δF_5D!, D4x_5D!,
    Z4_distribution_fermi!,
    clear_fermion!,
    add_fermion!,
    dSFdU!,
    GeneralFermion,
    DdagDgeneral,
    GeneralFermionAction,
    DomainwallFermion_5D_MPILattice,
    MobiusDomainwallFermion_5D_MPILattice,
    import_domainwall_physical_source!,
    solve_domainwall_physical_propagator!,
    domainwall_physical_point_propagators,
    domainwall_residual_mass_correlator,
    domainwall_residual_mass_gradient,
    Renew,
    WilsonFermion_4D_wing

include("./action/NHYPSmearedFermiAction.jl")

export GeneralFermion, DdagDgeneral
export WilsonFermion_4D_MPILattice, StaggeredFermion_4D_MPILattice
export WilsonFermion_4D_Bridge, StaggeredFermion_4D_Bridge, bridge_fermion, bridge_buffer, to_bridge, from_bridge
export BridgeContext, BridgeNativeGaugefield, BridgeNativeFermion, to_bridge_native, bridge_handle, copy_bridge!
include("BridgePP/build.jl")
include("BridgePP/capi.jl")
include("BridgePP/wallfields.jl")
include("BridgePP/fermionfields.jl")
include("BridgePP/transfer.jl")
include("BridgePP/solvers.jl")
include("BridgePP/operators.jl")
include("BridgePP/chiral.jl")
export DomainwallFermion_5D_MPILattice,
    MobiusDomainwallFermion_5D_MPILattice
export import_domainwall_physical_source!, solve_domainwall_physical_propagator!
export domainwall_physical_point_propagators, domainwall_residual_mass_correlator
export domainwall_residual_mass_gradient
export Renew
export dSFdU!
export apply_F_5D!, apply_δF_5D!, D4x_5D!, Z4_distribution_fermi!

export substitute_fermion!

export Initialize_pseudofermion_fields,
    Dirac_operator, gauss_distribution_fermion!, cg, bicg
export Initialize_WilsonFermion, Initialize_4DWilsonFermion
export DdagD_operator,
    solve_DinvX!,
    SolverDiagnostics,
    FermiAction,
    StaggeredFermiAction,
    GeneralFermionAction
export shift_fermion
# Deprecated concrete field retained as a v1 compatibility export.
export WilsonFermion_4D_wing
export sample_pseudofermions!,
    gauss_sampling_in_action!,
    evaluate_FermiAction,
    calc_UdSfdU,
    calc_UdSfdU!,
    bicgstab,
    calc_p_UdSfdU!
export Wilson_Dirac_operator_evenodd, Wilson_GeneralDirac_operator, set_wing_fermion!
export println_verbose_level1, println_verbose_level2, println_verbose_level3, Verbose_print
export bicg, bicgstab
export eigensystem, calc_dSfdU!, eigensystem_old
export construct_sparsematrix, initialize_Adjoint_fermion, Z2_distribution_fermion!
export Wilson_Dirac_operator_faster
export setvalue_fermion!
export setindex_global!
export uniform_distribution_fermion!, γ5D
export convert_to_normalvector
export save_fermionfield, load_fermionfield!
export clear_fermion!, add_fermion!
export NHYPSmearedFermiAction, refresh_nhyp_pseudofermions!
export SmearedFermiAction, refresh_smeared_pseudofermions!

include("PseudofermionMDAction.jl")
include("BridgePP/rational.jl")
include("BridgePP/actions.jl")
include("BridgePP/smearing.jl")
include("BridgePP/pseudofermion.jl")

export PseudofermionMDAction, BridgePseudofermionMDAction, refresh_pseudofermion!, reset_trajectory_state!

end
