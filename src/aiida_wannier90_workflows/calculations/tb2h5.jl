# Write the tight-binding model of prefix_tb.dat (and prefix_wsvec.dat) as the HDF5
# file out_prefix_tb.h5: the Hamiltonian and the Berry connection on the R-vectors,
# with the MDRS replicas of wsvec.dat expanded, every element in Float64, so that it
# reads back as the same model, bit for bit.
#
#   julia --project=scripts -e 'using Pkg; Pkg.instantiate()'    # once
#   julia --project=scripts scripts/tb2h5.jl <prefix> [<out_prefix>]
#
# out_prefix defaults to prefix. For a smaller file that keeps about 7 digits per
# element, drop the keywords of write_operator (Float32, elements below 1e-6 dropped).
# Read the file back with
#
#   using Wannier, HDF5
#   tb = TightBindingModel(read_operator("out_prefix_tb.h5"))
#
# (the Wannier centers come back from the Berry connection at R = 0, as for tb.dat).
using Wannier, HDF5

length(ARGS) in (1, 2) || error("usage: tb2h5.jl <prefix> [<out_prefix>]")
prefix = ARGS[1]
out_file = get(ARGS, 2, prefix) * "_tb.h5"

tb = read_w90_tb(prefix)
write_operator(out_file, OperatorPack(tb); atol = 0.0, value_type = ComplexF64)
println("$out_file: $(round(filesize(out_file) / 1e6; digits = 1)) MB")
