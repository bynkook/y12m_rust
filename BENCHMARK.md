# Sparse FEM verification

Run `cargo test --locked --all-targets` in debug and release modes. The example
tests include a fixed-free axial bar with unit tip load and an indefinite
shift K - 2I with three independent loads. The pivot tests reconstruct the
factors for 576 independent row and column permutations.

Run `cargo run --release --locked --example fem_bench -- path/to/bcsstk06.mtx`.
Input must be real coordinate Matrix Market, square, with unique coordinates.
Symmetric inputs must store just one triangle. Use the SuiteSparse Matrix
Collection HB group for bcsstk01, 04, 06 and 14. Inputs are not bundled.
The executable also runs synthetic bars unless NO_BARS is set.

The CSV records one row per trial after one warm-up. REPS defaults to 5 and
NRHS to 8. Each trial factors once. The solve column averages sequential solves
over the RHS batch. Cloning inputs and computing errors are outside the timers.
Forward error, relative residual and normwise backward error are maxima over
the batch, using infinity norms and deterministic manufactured displacements.
The backward denominator is ||A|| ||x|| + ||b||. Stored entries include U pivots
and exclude the unit diagonal of L. Set DUMP_DIR to save the first trial's
load index, DOF, manufactured solution, RHS and computed solution as TSV.

Full LU is the default. DROP=legacy selects the previous 1e-12 threshold
for new fill only. Small multipliers are retained. REFINE=1 requests componentwise
backward error checks and iterative correction. The configured relative pivot
limit and growth limit now take effect. A rejected pivot can signal poor scaling.
The Markowitz option uses minimum active row degree with a row maximum pivot.
DiagonalOnly remains unsupported. These are linear solves, not eigenpair tests.
