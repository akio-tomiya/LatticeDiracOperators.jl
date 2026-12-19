

using LinearAlgebra
#import Gaugefields:Verbose_level,Verbose_3,Verbose_2,Verbose_1,println_verbose_level3
import Gaugefields.Verboseprint_mpi:
    Verbose_print, println_verbose_level1, println_verbose_level2, println_verbose_level3

#export bicg,bicgstag,shiftedcg,bicgstab_evenodd,reducedshiftedcg,cg

"""
Diagnostics returned by a successful iterative solve.

`recursive_residual_squared` is the residual maintained by the algorithm.  A
caller that needs a convergence gate should independently recompute the true
residual from the returned solution.  `restart_count` records shadow-residual
restarts, and `convergence_branch` is one of `:initial_residual`,
`:intermediate_residual`, or `:updated_residual`.
"""
struct SolverDiagnostics
    method::Symbol
    iterations::Int
    recursive_residual_squared::Float64
    initial_residual_squared::Float64
    target_residual_squared::Float64
    maximum_iterations::Int
    restart_count::Int
    convergence_branch::Symbol
end


# Operators may defer halo updates during a solve while retaining the same
# recurrences and returning a field ready for external use.
_solver_copy!(A, Y, X) = substitute_fermion!(Y, X)
_solver_axpby!(A, a, X, b, Y) = LinearAlgebra.axpby!(a, X, b, Y)
_solver_mul!(Y, A, X) = mul!(Y, A, X)
_solver_finish!(A, x) = nothing

# Contour solves and shifted CG update vectors that need no stencil in the recurrence.
# Field backends may defer their halos until an operator application or return.
_ss_axpby!(a, X, b, Y) = LinearAlgebra.axpby!(a, X, b, Y)
_ss_axpy!(a, X, Y) = LinearAlgebra.axpy!(a, X, Y)
_ss_prepare!(X) = nothing


function add!(b, Y, a, X) #b*Y + a*X -> Y
    LinearAlgebra.axpby!(a, X, b, Y) #X*a + Y*b -> Y
end

function add!(Y, a, X) #Y + a*X -> Y
    LinearAlgebra.axpby!(a, X, 1, Y) #X*a + Y -> Y
end


function add!(b, Y, a, X, iseven::Bool) #b*Y + a*X -> Y
    LinearAlgebra.axpby!(a, X, b, Y, iseven) #X*a + Y*b -> Y
end

function add!(Y, a, X, iseven::Bool) #Y + a*X -> Y
    LinearAlgebra.axpby!(a, X, 1, Y, iseven) #X*a + Y -> Y
end



function bicg(x, A, b; eps=1e-10, maxsteps=1000, verbose=Verbose_print(2)) #Ax=b
    #println_verbose_level3()
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "bicg method")
    #=
    res = deepcopy(b)
    temp1 = similar(x)
    p = similar(x)
    q = similar(x)
    s = similar(x)

    mul!(temp1,A,x)
    add!(res,-1,temp1)
    =#


    temps = get_temporaryvectors_forCG(A)
    it_res = nothing
    it_temp1 = nothing
    it_p = nothing
    it_q = nothing
    it_s = nothing
    try
        #res = temps[1]
        res, it_res = get_temp(temps)
        _solver_copy!(A, res, b)
        temp1, it_temp1 = get_temp(temps)
        #temp1 = temps[2]
        _solver_mul!(temp1, A, x)
        _solver_axpby!(A, -1, temp1, 1, res)
        p, it_p = get_temp(temps)
        q, it_q = get_temp(temps)
        s, it_s = get_temp(temps)
        #p = temps[4]
        #q = temps[5]
        #s = temps[6]
        rnorm = real(res ⋅ res)
        initial_rnorm = rnorm
        if rnorm < eps
            _solver_finish!(A, x)
            return SolverDiagnostics(
                :bicg,
                0,
                rnorm,
                initial_rnorm,
                eps,
                maxsteps,
                0,
                :initial_residual,
            )
        end
        #println(rnorm)

        _solver_mul!(p, A', res)
        c1 = p ⋅ p

        for i = 1:maxsteps
            _solver_mul!(q, A, p)
            #! ...  c2 = < q | q >
            c2 = q ⋅ q

            alpha = c1 / c2
            #! ...  x   = x   + alpha * p
            _solver_axpby!(A, alpha, p, 1, x)
            #...  res = res - alpha * q
            _solver_axpby!(A, -alpha, q, 1, res)
            rnorm = real(res ⋅ res)
            println_verbose_level3(verbose, "$i-th eps: $rnorm")

            if rnorm < eps
                println_verbose_level3(
                    verbose,
                    "Converged at $i-th step. eps: $rnorm",
                )
                println_verbose_level3(verbose, "--------------------------------------")
                _solver_finish!(A, x)
                return SolverDiagnostics(
                    :bicg,
                    i,
                    rnorm,
                    initial_rnorm,
                    eps,
                    maxsteps,
                    0,
                    :updated_residual,
                )
            end

            _solver_mul!(s, A', res)

            #c3 = s * s
            c3 = s ⋅ s

            beta = c3 / c1
            c1 = c3

            _solver_axpby!(A, 1, s, beta, p) #p = beta*p + s
        end

        error("""
        The BICG is not converged! with maxsteps = $(maxsteps)
        residual is $rnorm
        maxsteps should be larger.""")
    finally
        it_res === nothing || unused!(temps, it_res)
        it_temp1 === nothing || unused!(temps, it_temp1)
        it_p === nothing || unused!(temps, it_p)
        it_q === nothing || unused!(temps, it_q)
        it_s === nothing || unused!(temps, it_s)
    end
end

function bicgstab(x, A, b; eps=1e-10, maxsteps=1000, verbose=Verbose_print(2)) #Ax=b
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "bicg-stab method")

    #=
    r = deepcopy(b)
    temp1 = similar(x)
    mul!(temp1,A,x)
    add!(r,-1,temp1)

    rs = deepcopy(r)
    p = deepcopy(r)
    Ap = similar(r)
    s = similar(r)
    t = similar(r)
    =#



    temps = get_temporaryvectors_forCG(A)
    it_r = nothing
    it_temp1 = nothing
    it_rs = nothing
    it_p = nothing
    it_Ap = nothing
    it_s = nothing
    it_t = nothing
    try
        r, it_r = get_temp(temps)
        #r = temps[1]
        _solver_copy!(A, r, b)
        temp1, it_temp1 = get_temp(temps)
        #temp1 = temps[2]
        _solver_mul!(temp1, A, x)
        _solver_axpby!(A, -1, temp1, 1, r)

        rs, it_rs = get_temp(temps)
        #rs = temps[3]
        _solver_copy!(A, rs, r)
        p, it_p = get_temp(temps)
        #p = temps[4]
        _solver_copy!(A, p, r)
        Ap, it_Ap = get_temp(temps)
        #Ap = temps[5]
        s, it_s = get_temp(temps)
        #s = temps[6]
        t, it_t = get_temp(temps)
        #t = temps[7]
        rnorm = real(r ⋅ r)
        initial_rnorm = rnorm
        # rs changes only on a restart and r ⋅ r is rnorm, so the restart test and
        # the next c1 = rs ⋅ r reuse the products already computed.
        rsnorm = rnorm
        c1 = dot(rs, r)

        if rnorm < eps
            _solver_finish!(A, x)
            return SolverDiagnostics(
                :bicgstab,
                0,
                rnorm,
                initial_rnorm,
                eps,
                maxsteps,
                0,
                :initial_residual,
            )
        end

        restart_count = 0
        for i = 1:maxsteps
            rho_scale = sqrt(rsnorm * rnorm)
            if abs(c1) <= Base.eps(Float64) * rho_scale
                _solver_copy!(A, rs, r)
                _solver_copy!(A, p, r)
                c1 = rs ⋅ r
                rsnorm = real(rs ⋅ rs)
                restart_count += 1
                println_verbose_level3(
                    verbose,
                    "Restarted BiCGStab shadow residual at $i-th step",
                )
            end
            _solver_mul!(Ap, A, p)
            c2 = dot(rs, Ap)
            α = c1 / c2
            #s = r - α*A*p
            _solver_axpby!(A, 1, r, 0, s)
            _solver_axpby!(A, -α, Ap, 1, s)
            snorm = real(s ⋅ s)
            if snorm < eps
                _solver_axpby!(A, α, p, 1, x)
                println_verbose_level3(
                    verbose,
                    "Converged at $i-th step. eps: $snorm",
                )
                println_verbose_level3(verbose, "--------------------------------------")
                _solver_finish!(A, x)
                return SolverDiagnostics(
                    :bicgstab,
                    i,
                    snorm,
                    initial_rnorm,
                    eps,
                    maxsteps,
                    restart_count,
                    :intermediate_residual,
                )
            end
            _solver_mul!(t, A, s)
            d1 = dot(t, s)
            d2 = dot(t, t)
            ω = d1 / d2

            #r = (1-ω A)s
            _solver_axpby!(A, 1, s, 0, r)
            _solver_axpby!(A, -ω, t, 1, r)

            #x = x + ωs+ αp
            _solver_axpby!(A, ω, s, 1, x)
            _solver_axpby!(A, α, p, 1, x)

            rnorm = real(r ⋅ r)
            println_verbose_level3(verbose, "$i-th eps: $rnorm")

            if rnorm < eps
                println_verbose_level3(
                    verbose,
                    "Converged at $i-th step. eps: $rnorm",
                )
                println_verbose_level3(verbose, "--------------------------------------")
                _solver_finish!(A, x)
                return SolverDiagnostics(
                    :bicgstab,
                    i,
                    rnorm,
                    initial_rnorm,
                    eps,
                    maxsteps,
                    restart_count,
                    :updated_residual,
                )
            end

            c1_next = dot(rs, r)
            β = (c1_next / c1) * (α / ω)
            c1 = c1_next

            #p = r + β*(1-ωA)*p
            _solver_axpby!(A, 1, r, β, p)
            _solver_axpby!(A, -ω * β, Ap, 1, p)
        end

        error("""
        The BICGstab is not converged! with maxsteps = $(maxsteps)
        residual is $rnorm
        maxsteps should be larger.""")
    finally
        it_r === nothing || unused!(temps, it_r)
        it_temp1 === nothing || unused!(temps, it_temp1)
        it_rs === nothing || unused!(temps, it_rs)
        it_p === nothing || unused!(temps, it_p)
        it_Ap === nothing || unused!(temps, it_Ap)
        it_s === nothing || unused!(temps, it_s)
        it_t === nothing || unused!(temps, it_t)
    end
end

function bicgstab_3(x, A, b; eps=1e-10, maxsteps=1000, verbose=Verbose_print(2)) #Ax=b
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "bicg-stab method")
    r = deepcopy(b)
    temp1 = similar(x)
    mul!(temp1, A, x)
    add!(r, -1, temp1)

    rnorm = real(r ⋅ r)

    if rnorm < eps
        return
    end

    #function test()

    rs = deepcopy(r)
    #rs = deepcopy(b)
    p = deepcopy(r)
    s = similar(r)
    t = similar(r)
    α = 0
    Ap = similar(p)
    As = similar(p)
    ω = 0

    for i = 0:maxsteps
        mul!(Ap, A, p)
        c1 = dot(r, rs)
        α = c1 / dot(Ap, rs)
        #s = r - alpha*v
        add!(0, s, 1, r)
        add!(s, -α, Ap)

        mul!(As, A, s)
        ω = dot(As, s) / dot(As, As)
        add!(x, α, p)
        add!(x, ω, s)

        add!(0, r, 1, s) # r = a*r + b*s (a = 0,b = 1)
        add!(r, -ω, t)

        β = (dot(r, rs) / c1) * α / ω

        #p = r + β*(p - ωm*vm)
        add!(β, p, 1, r)
        add!(p, -ω * β, Ap)


        rnorm = real(r ⋅ r)
        println_verbose_level3(verbose, "$i-th eps: $rnorm")

        if rnorm < eps
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $rnorm")
            println_verbose_level3(verbose, "--------------------------------------")
            return
        end
    end
    #end


    #= other
    rs = deepcopy(r)
    ρm = 1
    α = 1
    ωm = 1
    vm = similar(x)
    p = similar(x)
    s = similar(x)
    t = similar(x)

    println("rr ",dot(r,r))
    println("rsrs ",dot(rs,rs))
    println("rsr ",dot(rs,r))

    for i=1:maxsteps
        ρ = dot(rs,r)
        println(ρ    )
        β =(ρ/ρm)*(α/ωm)   
        #p = r + β*(p - ωm*vm)
        add!(β,p,1,r)
        add!(p,-ωm*β,vm)

        mul!(vm,A,p)
        α = ρ/dot(rs,vm)

        #s = r - alpha*v
        add!(0,s,1,r)
        add!(s,-α,vm)

        mul!(t,A,s)
        ωm = dot(t,s)/dot(r,r)

        add!(x,α,p)
        add!(x,ωm,s)

        add!(0,r,1,s) # r = a*r + b*s (a = 0,b = 1)
        add!(r,-ωm,t)

        rnorm = real(r ⋅ r) 
        println_verbose_level3(verbose,"$i-th eps: $rnorm")

        if rnorm < eps
            println_verbose_level3(verbose,"Converged at $i-th step. eps: $rnorm")
            println_verbose_level3(verbose,"--------------------------------------")
            return
        end
    end

    =#

    #= text book
    p = deepcopy(r)
    s = similar(r)
    v = similar(x)
    t = similar(x)
    β = 0.0im    
    ω = 0.0im
    ρ2 = 0.0im
    α = 0.0im

    for i=0:maxsteps
        ρ = dot(rs,r)
        if i != 0
            β = α*ρ/(ω*ρ2)

            add!(β,p,1,r)
            add!(p,-ω*β,v) #p = r + beta*(p -omega*v)
        end
        mul!(v,A,p)
        c2 = dot(rs,v) 
        α = ρ/c2

        #s = r - α*v
        add!(0,s,1,r)
        add!(s,-α,v)

        rnorm = real(dot(s,s))
        if rnorm < eps
            add!(x,α,p)
            println_verbose_level3(verbose,"Converged at $i-th step. eps: $rnorm")
            println_verbose_level3(verbose,"--------------------------------------")

            return
        end
        mul!(t,A,s)

        ω = dot(t,s)/dot(t,t)
        #r = s - ω*t
        add!(0,r,1,s) # r = a*r + b*s (a = 0,b = 1)
        add!(s,-ω,t)

        add!(x,α,p)
        add!(x,ω,s)
        ρ2 = ρ

    end



    =#
    error("""
    The BICGstab is not converged! with maxsteps = $(maxsteps)
    residual is $rnorm
    maxsteps should be larger.""")


end

function bicgstab_YN(x, A, b; eps=1e-10, maxsteps=1000, verbose=Verbose_print(2)) #Ax=b
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "bicg-stab method")
    r = deepcopy(b)
    temp1 = similar(x)
    mul!(temp1, A, x)
    add!(r, -1, temp1)

    rnorm = real(r ⋅ r)

    if rnorm < eps
        return
    end
    rs = deepcopy(r)
    p = deepcopy(r)
    s = similar(r)
    Ap = similar(x)
    As = similar(x)
    β = 0.0im
    ω = 0.0im

    for i = 0:maxsteps
        if i != 0
            add!(β, p, 1, r)
            add!(p, -ω * β, Ap)
        end
        c1 = dot(rs, r)
        mul!(Ap, A, p)
        c2 = dot(rs, Ap)
        α = c1 / c2
        add!(0, s, 1, r)
        add!(s, -α, Ap)
        mul!(As, A, s)
        s1 = dot(As, s)
        s2 = dot(As, As)

        ω = s1 / s2
        add!(x, α, p)
        add!(x, ω, s)
        add!(0, r, 1, s)
        add!(r, -ω, As)

        rnorm = real(r ⋅ r)
        println_verbose_level3(verbose, "$i-th eps: $rnorm")

        if rnorm < eps
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $rnorm")
            println_verbose_level3(verbose, "--------------------------------------")
            return
        end

        β = (α / ω) * dot(rs, r) / c1

    end




    error("""
    The BICG is not converged! with maxsteps = $(maxsteps)
    residual is $rnorm
    maxsteps should be larger.""")


end

function bicgstab_evenodd(
    x,
    A,
    b,
    iseven;
    eps=1e-10,
    maxsteps=1000,
    verbose=Verbose_print(2),
) #Ax=b
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "bicg-stab even-odd method")
    r = deepcopy(b)
    temp1 = similar(x)
    mul!(temp1, A, x)
    #println(dot(temp1,temp1,iseven))
    add!(r, -1, temp1, iseven)

    rnorm = real(dot(r, r, iseven))
    initial_rnorm = rnorm


    if rnorm < eps
        return SolverDiagnostics(
            :preconditiond_bicgstab,
            0,
            rnorm,
            initial_rnorm,
            eps,
            maxsteps,
            0,
            :initial_residual,
        )
    end

    rs = deepcopy(r)
    p = deepcopy(r)
    Ap = similar(r)
    s = similar(r)
    t = similar(r)


    restart_count = 0
    for i = 1:maxsteps
        c1 = dot(rs, r, iseven)
        rho_scale =
            sqrt(real(dot(rs, rs, iseven)) * real(dot(r, r, iseven)))
        if abs(c1) <= Base.eps(Float64) * rho_scale
            add!(0, rs, 1, r, iseven)
            add!(0, p, 1, r, iseven)
            c1 = dot(rs, r, iseven)
            restart_count += 1
            println_verbose_level3(
                verbose,
                "Restarted BiCGStab shadow residual at $i-th step",
            )
        end
        mul!(Ap, A, p)
        c2 = dot(rs, Ap, iseven)
        println_verbose_level3(verbose, "$i-th c1: $c1 c2: $c2")
        α = c1 / c2
        #s = r - α*A*p
        add!(0, s, 1, r, iseven)
        add!(s, -α, Ap, iseven)
        snorm = real(dot(s, s, iseven))
        if snorm < eps
            add!(x, α, p, iseven)
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $snorm")
            println_verbose_level3(verbose, "--------------------------------------")
            return SolverDiagnostics(
                :preconditiond_bicgstab,
                i,
                snorm,
                initial_rnorm,
                eps,
                maxsteps,
                restart_count,
                :intermediate_residual,
            )
        end
        mul!(t, A, s)
        d1 = dot(t, s, iseven)
        d2 = dot(t, t, iseven)
        println_verbose_level3(verbose, "$i-th snorm: $snorm d1: $d1 d2: $d2")
        ω = d1 / d2

        #r = (1-ω A)s
        add!(0, r, 1, s, iseven)
        add!(r, -ω, t, iseven)

        #x = x + ωs+ αp
        add!(x, ω, s, iseven)
        add!(x, α, p, iseven)

        rnorm = real(dot(r, r, iseven))
        println_verbose_level3(verbose, "$i-th eps: $rnorm")

        if rnorm < eps
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $rnorm")
            println_verbose_level3(verbose, "--------------------------------------")
            return SolverDiagnostics(
                :preconditiond_bicgstab,
                i,
                rnorm,
                initial_rnorm,
                eps,
                maxsteps,
                restart_count,
                :updated_residual,
            )
        end

        β = (dot(rs, r, iseven) / c1) * (α / ω)
        println_verbose_level3(verbose, "$i-th alpha: $α omega: $ω beta: $β")

        #p = r + β*(1-ωA)*p
        add!(β, p, 1, r, iseven)
        add!(p, -ω * β, Ap, iseven)



    end



    error("""
    The BICGstab is not converged! with maxsteps = $(maxsteps)
    residual is $rnorm
    maxsteps should be larger.""")


end

function bicgstab_evenodd_YN(
    x,
    A,
    b,
    iseven;
    eps=1e-10,
    maxsteps=1000,
    verbose=Verbose_print(2),
) #Ax=b
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "bicg-stab even-odd method")

    r = deepcopy(b)
    temp1 = similar(x)
    mul!(temp1, A, x)
    println(dot(temp1, temp1, iseven))
    add!(r, -1, temp1, iseven)
    rs = deepcopy(r)
    p = deepcopy(r)
    s = similar(r)
    Ap = similar(x)
    As = similar(x)
    β = 0.0im
    ω = 0.0im




    rnorm = real(dot(r, r, iseven))
    if rnorm < eps
        return
    end




    for i = 0:maxsteps

        #=
        if i != 0
            add!(β,p,1,r,iseven)
            add!(p,-ω*β,Ap,iseven)
        end
        =#
        c1 = dot(rs, r, iseven)
        mul!(Ap, A, p)
        c2 = dot(rs, Ap, iseven)
        α = c1 / c2
        add!(0, s, 1, r, iseven)
        add!(s, -α, Ap, iseven)
        mul!(As, A, s)
        s1 = dot(As, s, iseven)
        s2 = dot(As, As, iseven)

        ω = s1 / s2
        add!(x, α, p, iseven)
        add!(x, ω, s, iseven)
        add!(0, r, 1, s, iseven)
        add!(r, -ω, As, iseven)

        rnorm = real(dot(r, r, iseven))
        println_verbose_level3(verbose, "$i-th eps: $rnorm")

        if rnorm < eps
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $rnorm")
            println_verbose_level3(verbose, "--------------------------------------")
            return
        end

        β = (α / ω) * dot(rs, r, iseven) / c1

        #if i != 0
        add!(β, p, 1, r, iseven)
        add!(p, -ω * β, Ap, iseven)
        #end
    end




    error("""
    The BICG is not converged! with maxsteps = $(maxsteps)
    residual is $rnorm
    maxsteps should be larger.""")


end

# A backend may specialize the inner loop while sharing convergence checks,
# scratch ownership, initial guesses and error handling with generic CG.
_cg_workspace(A, x) = nothing
function _cg_initial!(::Nothing, res, p, tmp, q, A, x, b)
    substitute_fermion!(res, b)
    mul!(tmp, A, x)
    add!(res, -1, tmp)
    substitute_fermion!(p, res)
end
_cg_product!(::Nothing, q, A, p, tmp) = mul!(q, A, p)
_cg_dot(::Nothing, p, q) = dot(p, q)
function _cg_update!(::Nothing, x, res, p, q, α)
    add!(x, α, p)
    add!(res, -α, q)
    return dot(res, res)
end
_cg_direction!(::Nothing, p, res, β) = add!(β, p, 1, res)
_cg_finish!(::Nothing, x) = nothing

function cg(x, A, b; eps=1e-10, maxsteps=1000, verbose=Verbose_print(2))
    temps = get_temporaryvectors_forCG(A)
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "cg method")
    it_res = it_temp1 = it_q = it_p = nothing
    try
        res, it_res = get_temp(temps)
        temp1, it_temp1 = get_temp(temps)
        q, it_q = get_temp(temps)
        p, it_p = get_temp(temps)
        work = _cg_workspace(A, x)
        _cg_initial!(work, res, p, temp1, q, A, x, b)
        c1 = _cg_dot(work, res, res)
        rnorm = real(c1)
        rnorm < eps && return

        for i in 1:maxsteps
            _cg_product!(work, q, A, p, temp1)
            α = c1 / _cg_dot(work, p, q)
            c3 = _cg_update!(work, x, res, p, q, α)
            rnorm = real(c3)
            println_verbose_level3(verbose, "$i-th eps: $rnorm")
            if rnorm < eps
                println_verbose_level3(verbose, "Converged at $i-th step. eps: $rnorm")
                println_verbose_level3(verbose, "--------------------------------------")
                _cg_finish!(work, x)
                return
            end
            _cg_direction!(work, p, res, c3 / c1)
            c1 = c3
        end
        error("""
        The CG is not converged! with maxsteps = $(maxsteps)
        residual is $rnorm
        maxsteps should be larger.""")
    finally
        # Also release partial acquisitions and failed operator applications.
        it_p === nothing || unused!(temps, it_p)
        it_q === nothing || unused!(temps, it_q)
        it_temp1 === nothing || unused!(temps, it_temp1)
        it_res === nothing || unused!(temps, it_res)
    end
end

function Base.:*(x::Array{T,1}, y::Array{T,1}) where {T<:Number}
    return x' * y
end



_shiftedcg_copy!(y, x) = substitute_fermion!(y, x)
_shiftedcg_copy!(y::AbstractArray, x::AbstractArray) = copyto!(y, x)

function _shiftedcg_mul!(y, A, x, shift)
    mul!(y, A, x)
    iszero(shift) || add!(y, shift, x)
    return y
end

# Use the Wilson reduction workspace only for compatible fields with real
# coefficients. Other operators retain their usual vector operations.
_shiftedcg_workspace(A, b, shifts, seed, x, r, p, q, xs, ps) = nothing

_shiftedcg_product!(::Nothing, q, A, p) = mul!(q, A, p)

function _shiftedcg_dot!(::Nothing, p, q, shift)
    iszero(shift) || add!(q, shift, p)
    return real(dot(p, q))
end

function _shiftedcg_pair!(::Nothing, x, p, r, a, b, c)
    _ss_axpby!(a, p, 1, x)
    _ss_axpby!(c, r, b, p)
    return nothing
end

function _shiftedcg_residual!(r, A, x, b, shift)
    _shiftedcg_mul!(r, A, x, shift)
    add!(-1, r, 1, b)
    return real(dot(r, r))
end

# Correct recurrence drift using the actual residual of one shifted system.
# This path is only used when the shared recurrence fails its true-residual check.
function _shiftedcg_refine!(x, A, b, shift, eps, maxsteps, r, p, q)
    rr = _shiftedcg_residual!(r, A, x, b, shift)
    rr <= eps && return rr
    # Complex shifts retain the shared recurrence, but their non-Hermitian
    # systems cannot be corrected with ordinary CG. Report a failed check.
    isreal(shift) || return rr
    _shiftedcg_copy!(p, r)
    for _ in 1:maxsteps
        _shiftedcg_mul!(q, A, p, shift)
        pAp = real(dot(p, q))
        isfinite(pAp) && pAp > 0 && isfinite(rr) || break
        alpha = rr / pAp
        add!(x, alpha, p)
        add!(r, -alpha, q)
        next_rr = real(dot(r, r))
        if next_rr <= eps
            next_rr = _shiftedcg_residual!(r, A, x, b, shift)
            next_rr <= eps && return next_rr
            _shiftedcg_copy!(p, r)
        else
            add!(next_rr / rr, p, 1, r)
        end
        rr = next_rr
    end
    return _shiftedcg_residual!(r, A, x, b, shift)
end

"""
    shiftedcg(vec_x, shifts, x, A, b; seed_shift=0, eps=1e-10, maxsteps=1000, verbose=Verbose_print(2))
    shiftedcg(vec_x, shifts, A, b; kwargs...)

Solve `(A + shifts[j]) * vec_x[j] = b` with a shared CG recurrence.
`eps` bounds the squared, absolute true residual of every returned solution.
The operator must be Hermitian; the seed and real-shifted systems must be
positive definite. The five-argument form also accepts complex shifts through
the shared recurrence, with a true-residual check but no ordinary CG correction.
Outputs are initialized to zero, independently of their previous contents.

The five-argument form also returns `(A + seed_shift)^(-1) * b` in `x`.
Its default `seed_shift=0` preserves the unshifted solution contract. If `A`
has zero modes and only shifted solutions are needed, use the four-argument
form, which seeds with `minimum(shifts)`, or explicitly set `seed_shift`.
RHMC uses the smallest shift so a positive shift regularizes zero modes of A.

Shifts equal to the seed reuse its solution. Other real shifts stop updating
once their estimated squared residual reaches `eps`. True residuals are
checked before return. If roundoff has spoiled the shared
recurrence, each affected solution gets at most `maxsteps` CG correction
iterations, in addition to the shared recurrence's `maxsteps` limit.
"""
function shiftedcg(vec_x, shifts, A, b; kwargs...)
    isempty(shifts) && throw(ArgumentError("shifted CG requires at least one shift"))
    all(s -> s isa Real && isfinite(s), shifts) || throw(ArgumentError(
        "automatic seed selection requires finite real shifts; use the five-argument form for complex shifts"))
    return shiftedcg(vec_x, shifts, similar(b), A, b;
        seed_shift=minimum(shifts), kwargs...)
end

function shiftedcg(
    vec_x, vec_β, x, A, b;
    eps=1e-10, maxsteps=1000, verbose=Verbose_print(2), seed_shift=0,
    workspace=nothing,
)
    N = length(vec_β)
    N > 0 && length(vec_x) == N || throw(ArgumentError("one output is required for each shift"))
    all(s -> s isa Number && isfinite(s), vec_β) ||
        throw(ArgumentError("shifted CG requires finite shifts"))
    seed_shift isa Real && isfinite(seed_shift) ||
        throw(ArgumentError("seed_shift must be finite and real"))
    isfinite(eps) && eps > 0 || throw(ArgumentError("eps must be finite and positive"))
    maxsteps isa Integer && maxsteps > 0 || throw(ArgumentError("maxsteps must be a positive integer"))
    println_verbose_level3(verbose, "shifted CG with seed shift $seed_shift")
    # The overlap operator calls this recurrence at every outer iteration.
    # Reuse the search directions and the three vectors for residual checks.
    if isnothing(workspace)
        r, p, q = similar(b), similar(b), similar(b)
        vec_p = [s == seed_shift ? p : similar(b) for s in vec_β]
    else
        r, p, q, vec_p = workspace
        length(vec_p) == N || throw(DimensionMismatch("incorrect shifted CG workspace size"))
    end
    _shiftedcg_copy!(r, b)
    _shiftedcg_copy!(p, b)
    rr = real(dot(r, r))
    isfinite(rr) || throw(ArgumentError("shifted CG requires a finite right-hand side"))
    _shiftedcg_copy!(x, b)
    add!(0, x, 0, b)
    active = [s != seed_shift for s in vec_β]
    for j in 1:N
        if active[j]
            _shiftedcg_copy!(vec_x[j], b)
            add!(0, vec_x[j], 0, b)
            _shiftedcg_copy!(vec_p[j], b)
        elseif rr <= eps && vec_x[j] !== x
            _shiftedcg_copy!(vec_x[j], x)
        end
    end
    rr <= eps && return nothing
    work = _shiftedcg_workspace(A, b, vec_β, seed_shift, x, r, p, q, vec_x, vec_p)
    Tρ = eltype(vec_β) <: Real ? Float64 : ComplexF64
    ρm, ρ0, ρp = ones(Tρ, N), ones(Tρ, N), ones(Tρ, N)
    αm, βm = 1.0, 0.0
    for _ in 1:maxsteps
        _shiftedcg_product!(work, q, A, p)
        pAp = _shiftedcg_dot!(work, p, q, seed_shift)
        isfinite(pAp) && pAp > 0 && isfinite(rr) || break
        αk = rr / pAp
        next_rr = real(_cg_update!(work, x, r, p, q, αk))
        βk = next_rr / rr
        _cg_direction!(work, p, r, βk)
        # Only continuing real Wilson systems need to read the same residual.
        # Pair consecutive active entries even when retired shifts leave gaps.
        pending = 0
        for j in 1:N
            active[j] || continue
            ρp[j] = ρ0[j] * ρm[j] * αm /
                (ρm[j] * αm * (1 + αk * (vec_β[j] - seed_shift)) +
                 αk * βm * (ρm[j] - ρ0[j]))
            ratio = ρp[j] / ρ0[j]
            # Complex systems have no CG correction path. Keep updating them
            # until global convergence unless their coefficient underflows.
            if iszero(ρp[j]) || (isreal(vec_β[j]) && next_rr * abs2(ρp[j]) <= eps)
                _ss_axpby!(ratio * αk, vec_p[j], 1, vec_x[j])
                active[j] = false
                ρp[j] = 0
            elseif isnothing(work)
                _shiftedcg_pair!(work, vec_x[j], vec_p[j], r, ratio * αk, ratio^2 * βk, ρp[j])
            elseif iszero(pending)
                pending = j
            else
                k = pending
                prev = ρp[k] / ρ0[k]
                _shiftedcg_shared!(work, r,
                    vec_x[k], vec_p[k], prev * αk, prev^2 * βk, ρp[k],
                    vec_x[j], vec_p[j], ratio * αk, ratio^2 * βk, ρp[j])
                pending = 0
            end
        end
        if !iszero(pending)
            k = pending
            ratio = ρp[k] / ρ0[k]
            _shiftedcg_pair!(work, vec_x[k], vec_p[k], r, ratio * αk, ratio^2 * βk, ρp[k])
        end
        ρm .= ρ0
        ρ0 .= ρp
        αm, βm, rr = αk, βk, next_rr
        residual = rr * max(1, maximum(abs2, ρp))
        if !isfinite(residual) || residual <= eps
            break
        end
    end
    # Never report convergence from recurrence estimates alone, including x.
    _cg_finish!(work, x)
    for j in 0:N
        solution = j == 0 ? x : vec_x[j]
        shift = j == 0 ? seed_shift : vec_β[j]
        if j != 0 && shift == seed_shift
            # The seed has already passed the check, including any correction.
            solution === x && continue
            _shiftedcg_copy!(solution, x)
        elseif j != 0
            _ss_prepare!(solution)
        end
        residual = _shiftedcg_refine!(solution, A, b, shift, eps, maxsteps, r, p, q)
        isfinite(residual) && residual <= eps || error(
            "Shifted CG failed the true-residual check for shift=$shift: " *
            "residual_squared=$residual, target=$eps, maxsteps=$maxsteps. " *
            "The seed system must be positive definite. If A has zero modes " *
            "and only positive-shift solutions are needed, use the four-argument " *
            "shiftedcg(vec_x, shifts, A, b) or seed_shift=minimum(shifts).")
    end
    return nothing
end

function shiftedbicg(
    vec_x,
    vec_β,
    x,
    A,
    b;
    eps=1e-10,
    maxsteps=1000,
    verbose=Verbose_print(2),
) #Ax=b

    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "shifted cg method")
    N = length(vec_β)
    temp1 = similar(b)
    r = deepcopy(b)
    p = deepcopy(b)
    q = similar(b)
    s = similar(b)


    vec_r = Array{typeof(r),1}(undef, N)
    vec_p = Array{typeof(p),1}(undef, N)
    for j = 1:N
        vec_r[j] = deepcopy(b)
        vec_p[j] = deepcopy(b)
    end

    αm = 1.0
    βm = 0.0

    ρm = ones(ComplexF64, N)
    ρ0 = ones(ComplexF64, N)
    ρp = ones(ComplexF64, N)
    residual = 0

    mul!(p, A', r)
    c1 = p ⋅ p


    for i = 1:maxsteps
        mul!(q, A, p)
        c2 = q ⋅ q
        alpha = c1 / c2
        rr = dot(r, r)
        #! ...  x   = x   + alpha * p  
        add!(x, alpha, p)
        #...  res = res - alpha * q 
        add!(r, -alpha, q)


        mul!(s, A', r)

        #c3 = s * s
        c3 = s ⋅ s

        beta = c3 / c1
        c1 = c3

        add!(beta, p, 1, s) #p = beta*p + s

        αk = alpha
        βk = beta


        for j = 1:N
            ρkj = ρ0[j]
            if abs(ρkj) < eps
                continue
            end
            ρkmj = ρm[j]
            ρp[j] =
                ρkj * ρkmj * αm /
                (ρkmj * αm * (1.0 + αk * vec_β[j]) + αk * βm * (ρkmj - ρkj))
            αkj = (ρp[j] / ρkj) * αk

            add!(vec_x[j], αkj, vec_p[j])
            βkj = (ρp[j] / ρkj)^2 * βk
            #add!(βkj,vec_p[j],ρp[j],r) 
            add!(βkj, vec_p[j], ρp[j], s)

        end

        ρm[:] = ρ0[:]
        ρ0[:] = ρp[:]
        αm = αk
        βm = βk


        ρMAX = maximum(abs.(ρp))^2
        residual = abs(rr * ρMAX)
        println_verbose_level3(verbose, "$i-th eps: $residual")

        if abs(residual) < eps
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $residual")
            println_verbose_level3(verbose, "--------------------------------------")
            return
        end


    end


    error("""
    The shifted CG is not converged! with maxsteps = $(maxsteps)
    residual is $residual
    maxsteps should be larger.""")


end


function reducedshiftedcg(
    leftvec,
    vec_β,
    x,
    A,
    b;
    eps=1e-10,
    maxsteps=1000,
    verbose=Verbose_print(2),
) #Ax=b
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "shifted cg method")
    N = length(vec_β)
    temp1 = similar(b)
    r = deepcopy(b)
    p = deepcopy(b)
    q = similar(b)

    #=
    vec_r = Array{typeof(r),1}(undef,N)
    vec_p = Array{typeof(p),1}(undef,N)
    for j=1:N
        vec_r[j] = deepcopy(b)
        vec_p[j] = deepcopy(b)
    end
    =#

    Σ = leftvec ⋅ b

    θ = zeros(ComplexF64, N)
    Π = ones(ComplexF64, N) .* Σ


    αm = 1.0
    βm = 0.0

    ρm = ones(ComplexF64, N)
    ρ0 = ones(ComplexF64, N)
    ρp = ones(ComplexF64, N)
    residual = 0


    for i = 1:maxsteps
        mul!(q, A, p)

        pAp = p ⋅ q
        rr = r * r
        αk = rr / pAp

        #! ...  x   = x   + alpha * p   
        add!(x, αk, p)

        #...  r = r - alpha * q 
        add!(r, -αk, q)

        βk = (r * r) / rr
        add!(βk, p, 1, r) #p = beta*p + r

        Σ = leftvec ⋅ r

        for j = 1:N
            ρkj = ρ0[j]
            if abs(ρkj) < eps
                continue
            end
            ρkmj = ρm[j]
            ρp[j] =
                ρkj * ρkmj * αm /
                (ρkmj * αm * (1.0 + αk * vec_β[j]) + αk * βm * (ρkmj - ρkj))
            αkj = (ρp[j] / ρkj) * αk
            θ[j] += αkj * Π[j]

            #add!(vec_x[j],αkj,vec_p[j])
            βkj = (ρp[j] / ρkj)^2 * βk
            Π[j] = βkj * Π[j] + ρp[j] * Σ

            #mul!(Π,ρp[j],Σ,1,βkj)
            #Π[:] = 
            #add!(βkj,vec_p[j],ρp[j],r) 

        end

        ρm[:] = ρ0[:]
        ρ0[:] = ρp[:]
        αm = αk
        βm = βk


        ρMAX = maximum(abs.(ρp))^2
        residual = abs(rr * ρMAX)
        println_verbose_level3(verbose, "$i-th eps: $residual")

        if abs(residual) < eps
            println_verbose_level3(verbose, "Converged at $i-th step. eps: $residual")
            println_verbose_level3(verbose, "--------------------------------------")
            return θ
        end


    end


    error("""
    The shifted CG is not converged! with maxsteps = $(maxsteps)
    residual is $residual
    maxsteps should be larger.""")


end

"""
    shiftedbicg_2003(shifts, A, b; maxsteps=3000, eps=1e-15,
                     verboselevel=2, seed_shift=nothing)

Solve `(A + shifts[k]*I)x[k] = b` with shifted BiCG. By default, the first
requested shift seeds the recurrence; `seed_shift` can select another seed.
Using a contour system as the seed avoids an unrelated unshifted system
converging before the contour systems in Sakurai–Sugiura calculations.
`eps` bounds the absolute squared residual of every returned solution.
"""
function shiftedbicg_2003(σ, A, b; maxsteps=3000, eps=1e-15, verboselevel=2,
    seed_shift=nothing)
    return _shiftedbicg_2003(σ, A, b, true; maxsteps, eps, verboselevel, seed_shift)
end

function _shiftedbicg_2003(σ, A, b, refine; maxsteps, eps, verboselevel,
    seed_shift=nothing)
    isfinite(eps) && eps > 0 || throw(ArgumentError("eps must be finite and positive"))
    maxsteps >= 0 || throw(ArgumentError("maxsteps must be nonnegative"))
    all(isfinite, σ) || throw(ArgumentError("shifts must be finite"))
    N = length(σ)
    vec_x = [zero(b) for _ in 1:N]
    N == 0 && return vec_x
    seed = isnothing(seed_shift) ? first(σ) : seed_shift
    isfinite(seed) || throw(ArgumentError("seed_shift must be finite"))
    shifts = σ .- seed
    q = zero(b)
    r = zero(b)
    rt = zero(b)
    _ss_axpby!(1, b, 0, r)
    _ss_axpby!(1, b, 0, rt)
    u = zero(b)
    ut = zero(b)
    vec_u = [zero(b) for _ in 1:N]
    πkold = ones(ComplexF64, N)
    πk = ones(ComplexF64, N)
    πknew = ones(ComplexF64, N)
    ρold = 1
    αold = 1
    residual = real(dot(r, r))
    isfinite(residual) || throw(ArgumentError("source norm must be finite"))
    if residual < eps
        foreach(_ss_prepare!, vec_x)
        return vec_x
    end

    # q is scratch only: checking true residuals must not change the recurrence.
    function true_residual()
        worst = 0.0
        for k in 1:N
            _ss_prepare!(vec_x[k])
            mul!(q, A, vec_x[k])
            _ss_axpy!(σ[k], vec_x[k], q)
            _ss_axpy!(-1, b, q)
            worst = max(worst, real(dot(q, q)))
        end
        return worst
    end
    function finish(step, reason)
        actual = true_residual()
        actual < eps && return vec_x
        # Recursive residuals can lose accuracy before the solutions do. Correct
        # only unconverged systems with their true residual as a fresh source.
        # The correction uses independent BiCG, with no nested refinement.
        if refine && step < maxsteps
            rhs = zero(b)
            for k in 1:N
                _ss_prepare!(vec_x[k])
                mul!(rhs, A, vec_x[k])
                _ss_axpy!(σ[k], vec_x[k], rhs)
                _ss_axpby!(1, b, -1, rhs)
                if real(dot(rhs, rhs)) >= eps
                    correction = _shiftedbicg_2003([σ[k]], A, rhs, false;
                        maxsteps=maxsteps-step, eps=eps/4, verboselevel=0)
                    _ss_axpy!(1, correction[1], vec_x[k])
                end
            end
            actual = true_residual()
            actual < eps && return vec_x
        end
        error("shifted BiCG $reason at step $step; maximum squared true residual = $actual")
    end
    breakdown(step, quantity) = finish(step, "breakdown ($quantity)")

    for i = 1:maxsteps
        ρ = dot(rt, r)
        isfinite(ρ) && !iszero(ρ) || return breakdown(i, "rho")
        β = -ρ / ρold
        isfinite(β) || return breakdown(i, "beta")
        _ss_axpby!(1, r, -β, u)
        _ss_axpby!(1, rt, -conj(β), ut)
        _ss_prepare!(u)
        mul!(q, A, u)
        _ss_axpy!(seed, u, q)
        qrt = dot(rt, q)
        isfinite(qrt) && !iszero(qrt) || return breakdown(i, "seed denominator")
        α = ρ / qrt
        isfinite(α) && !iszero(α) || return breakdown(i, "alpha")

        # Check all scalar recurrences before modifying any shifted solution.
        for k in 1:N
            πknew[k] = (1 + α * shifts[k]) * πk[k] + (α * β / αold) * (πkold[k] - πk[k])
            isfinite(πknew[k]) && !iszero(πknew[k]) || return breakdown(i, "shift denominator")
        end
        for k in 1:N
            βk = (πkold[k] / πk[k])^2 * β
            αk = (πk[k] / πknew[k]) * α
            isfinite(βk) && isfinite(αk) || return breakdown(i, "shift coefficients")
            _ss_axpby!(1 / πk[k], r, -βk, vec_u[k])
            _ss_axpy!(αk, vec_u[k], vec_x[k])
        end

        _ss_axpy!(-α, q, r)
        _ss_prepare!(ut)
        mul!(q, A', ut)
        _ss_axpy!(conj(seed), ut, q)
        _ss_axpy!(-conj(α), q, rt)
        αold = α
        ρold = ρ
        residual = real(dot(r, r)) * maximum(abs2, 1 ./ πknew)
        isfinite(residual) || return breakdown(i, "residual estimate")
        verboselevel == 3 && println("$i-th step: ", residual)
        if residual < eps
            actual = true_residual()
            if actual < eps
                verboselevel >= 2 && println("Converged at $i-th step. Maximum squared true residual: $actual")
                return vec_x
            end
            refine && return finish(i, "residual refinement failed")
        end
        copyto!(πkold, πk)
        copyto!(πk, πknew)
    end
    return finish(maxsteps, "did not converge")
end


function gmres(x, A, b; eps = 1e-5, maxsteps = 1000, restart = 50, verbose = Verbose_print(2))
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "GMRES method")

    temps = get_temporaryvectors_forCG(A)
    r, it_r = get_temp(temps)
    Ax, it_Ax = get_temp(temps)
    w, it_w = get_temp(temps)

    substitute_fermion!(r, b)
    mul!(Ax, A, x)
    add!(r, -1, Ax)

    beta =norm(r)
    # println(norm(r)-beta)
    if beta < eps
        unused!(temps, it_r)
        unused!(temps, it_Ax)
        unused!(temps, it_w)
        return
    end

    V = [similar(x) for _ in 1:(restart + 1)]
    H = zeros(ComplexF64, restart + 1, restart)
    y = zeros(eltype(dot(x, x)), restart)

    for iter_outer = 1:maxsteps
        V[1] = deepcopy(r)
        add!(0, V[1], 1 / beta, V[1])

        s = zeros(Float64, restart + 1)
        s[1] = beta

        for j = 1:restart
            mul!(w, A, V[j])

            for i = 1:j
                H[i, j] = dot(V[i], w)
                add!(w, -H[i, j], V[i])
            end

            H[j+1, j] = norm(w)
            if H[j+1, j] != 0
                V[j+1] = similar(w)
                add!(0, V[j+1], 1.0 / H[j+1, j], w)
            end

            y = H[1:j+1, 1:j] \ s[1:j+1]
            rnorm = norm(s[1:j+1] - H[1:j+1, 1:j] * y)



            if rnorm < eps
                temp_x = similar(x)
                for k = 1:j
                    add!(temp_x, y[k], V[k])
                end
                add!(x, 1, temp_x)

                println("Converged at $(iter_outer)-$(j)-th step. eps: $(rnorm)")
                unused!(temps, it_r)
                unused!(temps, it_Ax)
                unused!(temps, it_w)
                return
            end
        end

        temp_x = similar(x)
        for k = 1:restart
            add!(temp_x, y[k], V[k])
        end
        add!(x, 1, temp_x)

        mul!(Ax, A, x)
        substitute_fermion!(r, b)
        add!(r, -1, Ax)
        beta = norm(r)
        println("restart at :",beta)
        if beta < eps
            unused!(temps, it_r)
            unused!(temps, it_Ax)
            unused!(temps, it_w)
            return
        end
    end

    unused!(temps, it_r)
    unused!(temps, it_Ax)
    unused!(temps, it_w)

    println("""
    GMRES did not converge within maxsteps=$(maxsteps).
    Residual: $(beta^2)
    Consider increasing maxsteps or adjusting restart parameter.""")
end







function fgmres(x, A, b, M; eps = 1e-5, maxsteps = 1000, restart=50, verbose = Verbose_print(2))
    println_verbose_level3(verbose, "--------------------------------------")
    println_verbose_level3(verbose, "Flexible GMRES method")

    temps = get_temporaryvectors_forCG(A)
    r, it_r = get_temp(temps)
    Ax, it_Ax = get_temp(temps)
    w, it_w = get_temp(temps)

    substitute_fermion!(r, b)
    mul!(Ax, A, x)
    add!(r, -1, Ax)


    beta = norm(r)
    if beta < eps
        unused!(temps, it_r)
        unused!(temps, it_Ax)
        unused!(temps, it_w)
        return
    end

    V = [similar(x) for _ in 1:(restart + 1)]
    Z = [similar(x) for _ in 1:restart]  # z_j = M(v_j)
    H = zeros(ComplexF64, restart + 1, restart)
    y = zeros(eltype(dot(x, x)), restart)

    for iter_outer = 1:maxsteps
        V[1] = deepcopy(r)
        add!(0, V[1], 1 / beta, V[1])  # V[1] = r / beta

        s = zeros(Float64, restart + 1)
        s[1] = beta

        for j = 1:restart
            Z[j] = M(V[j])        # z_j = M(v_j)
            mul!(w, A, Z[j])        # w = A * z_j

            for i = 1:j
                H[i, j] = dot(V[i], w)
                add!(w, -H[i, j], V[i])
            end

            H[j+1, j] = norm(w)
            if H[j+1, j] != 0
                V[j+1] = similar(w)
                add!(0, V[j+1], 1.0 / H[j+1, j], w)
            end

            y = H[1:j+1, 1:j] \ s[1:j+1]
            rnorm = norm(s[1:j+1] - H[1:j+1, 1:j] * y)
            # println(rnorm)
            # println("x: ", norm(x))

            if rnorm < eps
                temp_x = similar(x)
                for k = 1:j
                    add!(temp_x, y[k], Z[k])  # x += y_k * z_k
                end
                add!(x, 1, temp_x)

                println("Converged at $(iter_outer)-$(j)-th step. eps: $(rnorm)")
                unused!(temps, it_r)
                unused!(temps, it_Ax)
                unused!(temps, it_w)
                return
            end
        end

        temp_x = similar(x)
        for k = 1:restart
            add!(temp_x, y[k], Z[k])
        end
        add!(x, 1, temp_x)

        # r = b - A*x
        mul!(Ax, A, x)
        substitute_fermion!(r, b)
        add!(r, -1, Ax)
        beta = norm(r)
        println("restart at :",beta)

        if beta < eps
            unused!(temps, it_r)
            unused!(temps, it_Ax)
            unused!(temps, it_w)
            return
        end
    end

    unused!(temps, it_r)
    unused!(temps, it_Ax)
    unused!(temps, it_w)

    println("""
    FGMRES did not converge within maxsteps=$(maxsteps).
    Residual: $(beta^2)
    Consider increasing maxsteps or adjusting restart parameter.""")
end
