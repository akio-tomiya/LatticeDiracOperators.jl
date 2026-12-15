# Opt-in compiler test. Pass a build directory or a Bridge++ source tree.
using Test, Gaugefields, LatticeDiracOperators
using Libdl: dlopen, dlsym, RTLD_LAZY, RTLD_LOCAL, RTLD_NODELETE

@testset "Build Bridge++ wrappers" begin
    path = abspath(ARGS[1])
    backend = Symbol(get(ARGS, 2, "cpu"))
    mktempdir() do root
        build = if isfile(joinpath(path, "libbridge.a"))
            path
        else
            Gaugefields.build_bridge(path; backend, build_root=root)
        end
        inputs = [joinpath(build, f) for f in ("make.inc", "libbridge.a")]
        before = stat.(inputs)
        for (pkg, name, symbol, abi) in (
            (Gaugefields, "libbridge_c.so", :bridge_abi_version, 2),
            (LatticeDiracOperators, "libbridge_ldo.so", :bridge_fermion_abi_version, 1),
        )
            lib = pkg.build_bridge_wrapper(build; backend, build_root=root)
            @test lib == realpath(joinpath(root, string(backend), name))
            dlopen(lib, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE) do handle
                @test ccall(dlsym(handle, symbol), Cint, ()) == abi
            end
        end
        @test mtime.(inputs) == getproperty.(before, :mtime)
        @test_throws ArgumentError Gaugefields.build_bridge_wrapper(joinpath(root, "missing"))
    end
end
