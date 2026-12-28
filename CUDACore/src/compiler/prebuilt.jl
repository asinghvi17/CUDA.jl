# kernels of programs that `juliac --trim` builds: GPUCompiler compiles the kernels that
# `cufunction` looks up with `prebuilt_kernel` while building, with `prebuilt_image`

# options that can't be type parameters are represented by their type, which is refused
struct PrebuiltOptions{K} end
prebuilt_options(kw::NamedTuple) =
    all(x -> isbits(x) || x isa Symbol, kw) ? PrebuiltOptions{kw} : PrebuiltOptions{typeof(kw)}

# (defined before `lookup_prebuilt`, whose generator calls it)
function prebuilt_branches(bools, values)
    if isempty(bools)
        fixed = Expr(:tuple, Expr(:parameters, values...))
        return :(GPUCompiler.prebuilt_kernel(F, tt, prebuilt_options(merge(kw, $fixed))))
    end
    name, rest = bools[1], bools[2:end]
    if name === :rdc
        # one entry for all kernels (an error when launching, as `rdc=false` is compiled too)
        return :(kw.rdc ? GPUCompiler.prebuilt_kernel(Nothing, Tuple{}, RDCRefusal) :
                          $(prebuilt_branches(rest, [values; Expr(:kw, :rdc, false)])))
    end
    return :(kw.$name ? $(prebuilt_branches(rest, [values; Expr(:kw, name, true)])) :
                        $(prebuilt_branches(rest, [values; Expr(:kw, name, false)])))
end

# `nothing` in a session. Booleans that are only known at run time (e.g. `fastmath` of the
# KernelAbstractions back-end) are branched on, so that the build compiles both values.
@generated function lookup_prebuilt(::Type{F}, tt::Type,
                                     kw::NamedTuple{names,types}) where {F,names,types}
    bools = [names[i] for i in 1:length(names) if fieldtype(types, i) === Bool]
    sort!(bools; by=!=(:rdc))   # `rdc` first, so that its entry is looked up in one place
    return Expr(:block, Expr(:meta, :inline), prebuilt_branches(bools, Expr[]))
end

const rdc_refusal = "trimmed programs don't support relocatable device code"

# the entry that every launch with `rdc=true` looks up
struct RDCRefusal end
GPUCompiler.prebuilt_image(::Type{RDCRefusal}, ::Type{Nothing}, ::Type{Tuple{}}) = rdc_refusal

# there is no device, so target the oldest that CUDA 13 supports, with the PTX ISA of CUDA
# 12.0; the driver compiles the PTX for the actual device
const prebuilt_target = (; arch=sm"75", ptx=v"8.0")

function GPUCompiler.prebuilt_image(::Type{PrebuiltOptions{kw}}, ft::Type,
                                    tt::Type) where {kw}
    kw isa NamedTuple ||
        throw(ArgumentError("the compiler options of a kernel in a trimmed program must be numbers, booleans or symbols, not $(fieldtypes(kw))"))
    # (values of `rdc` that aren't a `Bool`, which `lookup_prebuilt` doesn't branch on)
    get(kw, :rdc, false) == false || return rdc_refusal
    # without line information, which is most of the PTX (an image can pass the 4 GiB that
    # Julia loads) and holds the paths of the build. An explicit `debug_level` of 1 or 2, or
    # a build at `-g2` (which the process that compiles the kernels inherits), keeps it; at
    # level 0 there is none. The debug level stays, so that a device exception still reports
    # its name and reason.
    debuginfo = haskey(kw, :debug_level) || Base.JLOptions().debug_level >= 2
    config = _compiler_config(nothing; prebuilt_target..., debuginfo, kw...)
    ptx = emit_ptx(CompilerJob(methodinstance(ft, tt), config))
    ptx.needs_cudadevrt &&
        throw(ArgumentError("trimmed programs don't support the CUDA device runtime"))
    ptx.hostcall_targets === nothing ||
        throw(ArgumentError("trimmed programs don't support kernels that call host functions"))

    res = CUDACompilerResults()
    res.image = Vector{UInt8}(ptx.asm * '\0')
    res.entry = ptx.entry
    res.relocations = ptx.relocations
    res.exception_sites = ptx.exception_sites
    plan = ptx.param_spill
    res.param_spill = plan === nothing || isempty(plan.spilled) ? nothing : plan
    return res
end
