The `localize` folder holds the outputs of the `wannier` command line of Wannier.jl for Cu2P2Zr with spin-orbit coupling
(72 irreducible k-points of a 10x10x6 mesh, 70 symmetry-adapted Wannier functions), for the commands

    wannier localize aiida --symmetric --max-iter 4000
    wannier spread aiida wjl_u_ibz.mat --symmetric
    wannier tb aiida wjl_u_ibz.mat --symmetric
    wannier band-structure wjl --win-file aiida.win

`wjl_band.dat` is truncated to the first 4 of the 70 bands.
