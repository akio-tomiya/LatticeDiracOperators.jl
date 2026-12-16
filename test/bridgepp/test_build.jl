# Opt-in compiler test. Pass a build directory or a Bridge++ source tree.
using Test, Gaugefields, LatticeDiracOperators
using Libdl: dlopen, dlsym, RTLD_LAZY, RTLD_LOCAL, RTLD_NODELETE

@testset "Build Bridge++ wrappers" begin
    path = abspath(ARGS[1])
    backend = Symbol(get(ARGS, 2, "cpu"))
    cxx = get(ARGS, 3, nothing)
    cxxflags = get(ARGS, 4, nothing)
    mktempdir() do root
        build = if isfile(joinpath(path, "libbridge.a"))
            isnothing(cxx) || error("compiler options require a source tree")
            path
        else
            @test_throws ArgumentError Gaugefields.build_bridge(path; cxx=joinpath(root, "missing"))
            @test_throws ArgumentError Gaugefields.build_bridge(path; cxxflags="-O3\n-fopenmp")
            Gaugefields.build_bridge(path; backend, build_root=root, cxx, cxxflags)
        end
        inputs = [joinpath(build, f) for f in ("make.inc", "libbridge.a")]
        before = stat.(inputs)
        config = read(inputs[1], String)
        if !isnothing(cxx)
            @test match(r"(?m)^CXX\s*=\s*(.*)$", config)[1] == abspath(Sys.which(cxx))
        end
        if !isnothing(cxxflags)
            flags = split(cxxflags)
            "-fPIC" in flags || push!(flags, "-fPIC")
            @test split(match(r"(?m)^CXXFLAGS\s*=\s*(.*)$", config)[1]) == flags
        end
        for (pkg, name, symbol, abi) in (
            (Gaugefields, "libbridge_c.so", :bridge_abi_version, 2),
            (LatticeDiracOperators, "libbridge_ldo.so", :bridge_fermion_abi_version, 1),
        )
            lib = pkg.build_bridge_wrapper(build; backend, build_root=root)
            @test lib == realpath(joinpath(root, string(backend), name))
            dlopen(lib, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE) do handle
                @test ccall(dlsym(handle, symbol), Cint, ()) == abi
                if pkg === LatticeDiracOperators
                    @test dlsym(handle, :bridge_fermion_force_udiv) != C_NULL
                    @test dlsym(handle, :bridge_staggered_rational_udiv) != C_NULL
                end
            end
        end
        @test mtime.(inputs) == getproperty.(before, :mtime)
        @test_throws ArgumentError Gaugefields.build_bridge_wrapper(joinpath(root, "missing"))
    end
end
