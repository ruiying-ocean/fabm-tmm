# Monthly OTMB transport matrices from the climatology.py output.
# Usage: julia --project=scripts/access_otmb scripts/access_otmb/build.jl CLIM_DIR OUT_DIR
# Writes OUT_DIR/T_MM.nc: T (s^-1, dc/dt = -T c, OTMB order) as 1-based (i, j, v) triplets, and Lwet.

using NetCDF
using OceanTransportMatrixBuilder
using SparseArrays

# OTMB reads _FillValue from `.properties`, as YAXArrays provides; NetCDF.jl keeps attributes in `.atts`.
struct WithProps{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
    properties::Dict{Any, Any}
end
Base.size(a::WithProps) = size(a.data)
Base.getindex(a::WithProps, I::Int...) = a.data[I...]

load(path, name) = NetCDF.open(path) do nc
    WithProps(NetCDF.readvar(nc[name]), nc[name].atts)
end

function main(clim, out)
    mkpath(out)
    grid = joinpath(clim, "volcello.nc")
    gridmetrics = makegridmetrics(;
        areacello = load(joinpath(clim, "areacello.nc"), "areacello"),
        volcello = load(grid, "volcello"),
        lon = ncread(grid, "longitude"), lat = ncread(grid, "latitude"), lev = ncread(grid, "lev"),
        lon_vertices = ncread(grid, "vertices_longitude"), lat_vertices = ncread(grid, "vertices_latitude"),
    )
    indices = makeindices(gridmetrics.v3D)
    (; Lwet, N) = indices
    nx, ny, nz = size(gridmetrics.v3D)
    vol = gridmetrics.v3D[Lwet]
    @info "grid" nx ny nz N
    for m in 1:12
        t0 = time()
        f = joinpath(clim, "transport_$(lpad(m, 2, '0')).nc")
        ϕ = facefluxesfrommasstransport(; umo = load(f, "umo"), vmo = load(f, "vmo"), gridmetrics, indices)
        (; T) = transportmatrix(; ϕ, mlotst = ncread(f, "mlotst"), gridmetrics, indices, ρ = 1035.0)
        # tracer mass conservation: vol' T = 0 column by column, relative to that column's |T| scale
        residual, scale = T' * vol, abs.(T)' * vol
        worst = maximum(abs.(residual) ./ max.(scale, floatmin()))
        @assert all(abs.(residual) .<= 1e-10 .* scale) "month $m: vol' T is not zero (worst column $worst)"
        # surface freshwater stays in T (no virtual flux): T 1 is its divergence, nonzero only at the surface
        div = T * ones(N)
        surface = Lwet .<= nx * ny
        freshwater_max = maximum(abs, div)
        freshwater_mean = sum(vol[surface] .* abs.(div[surface])) / sum(vol[surface])
        i, j, v = findnz(T)
        nnzdim, wetdim = NcDim("nnz", length(v)), NcDim("N", N)
        vars = [
            NcVar("i", nnzdim; t = Int64, compress = 1),
            NcVar("j", nnzdim; t = Int64, compress = 1),
            NcVar("v", nnzdim; t = Float64, compress = 1, atts = Dict("units" => "s-1")),
            NcVar("Lwet", wetdim; t = Int64, compress = 1),
        ]
        gatts = Dict("nx" => nx, "ny" => ny, "nz" => nz, "otmb_version" => string(pkgversion(OceanTransportMatrixBuilder)))
        path = joinpath(out, "T_$(lpad(m, 2, '0')).nc")
        NetCDF.create(path, vars; gatts) do nc
            NetCDF.putvar(nc["i"], i)
            NetCDF.putvar(nc["j"], j)
            NetCDF.putvar(nc["v"], v)
            NetCDF.putvar(nc["Lwet"], Lwet)
        end
        @info "month $m" N nnz = length(v) global_residual = sum(residual) / sum(scale) worst_column = worst freshwater_max freshwater_mean seconds = round(time() - t0; digits = 1)
    end
end

length(ARGS) == 2 || error("usage: build.jl CLIM_DIR OUT_DIR")
main(ARGS...)
