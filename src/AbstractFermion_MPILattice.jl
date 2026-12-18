"""
    Initialize_pseudofermion_fields(gauge_link, family; L5=2, kwargs...)

Create the standard fermion field associated with one link from a Gaugefields
v1 configuration. For a `Gaugefields_4D_MPILattice`, `family` may be
`"Wilson"`, `"Overlap"`, `"staggered"`, `"Domainwall"`, `"MobiusDomainwall"`, or
`"GeneralizedDomainwall"`.

The returned Wilson, staggered, or domain-wall field uses LatticeMatrices
storage and inherits the gauge link's lattice geometry, halo width, process
grid, communicator, precision and storage layout. For domain-wall fields,
inherited even-odd storage keeps the gauge parity on each fifth-dimensional
slice. Override storage with e.g. `layout=LatticeMatrices.BlockedLayout{8}()`
or pass `layout=nothing` for native storage. Use `similar(x; layout)` to allocate
another layout and `LatticeMatrices.reorder!(y, x)` to copy into it.
Pass `L5` for a domain-wall family.
For Wilson fields, pass `boundarycondition=[1, 1, 1, 1]` for fully periodic
boundaries; the default is `[1, 1, 1, -1]`. Wilson/Clover operator boundary
conditions must match these field phases. Omitting the operator's
`"boundarycondition"` parameter inherits the phases from the field.
With LatticeMatrices zero-phase support, `[1, 1, 1, 0]` suppresses hopping
across the temporal boundary in both directions without modifying gauge links.
"""
function Initialize_pseudofermion_fields(
    u::Gaugefields_4D_MPILattice{NC,NX,NY,NZ,NT,T,AT,NDW},
    Dirac_operator::String;
    L5=2,
    nowing=true, kwargs...
) where {NC,NX,NY,NZ,NT,T,AT,NDW}

    if Dirac_operator == "staggered"
        return Initialize_StaggeredFermion(u; nowing, kwargs...)
    elseif Dirac_operator in ("Wilson", "Overlap")
        return Initialize_WilsonFermion(u; nowing, kwargs...)
    elseif Dirac_operator == "Domainwall"
        return Initialize_DomainwallFermion(u, L5; nowing, kwargs...)
    elseif Dirac_operator == "MobiusDomainwall"
        return Initialize_MobiusDomainwallFermion(u, L5; nowing, kwargs...)
    elseif Dirac_operator == "GeneralizedDomainwall"
        return Initialize_GeneralizedDomainwallFermion(u, L5; nowing, kwargs...)
    end
    error("Dirac_operator = $Dirac_operator is not supported")
end
