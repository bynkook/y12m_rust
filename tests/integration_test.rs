use y12m_rust::{RawMatrix, SolverConfig, PivotStrategy};

#[test]
fn test_full_pipeline_4x4_system() {
// ========================================================================
// 1. Setup Configuration
// ========================================================================
let mut config = SolverConfig::default();
config.drop_tolerance = 1.0e-12;
config.pivot_strategy = PivotStrategy::Markowitz;

// ========================================================================
// 2. Build Raw Matrix (Triplets)
// A is a 4x4 sparse matrix.
// ========================================================================
let n = 4;
let mut matrix = RawMatrix::new(n, n);

// Row 0: [10, 1, 0, 2]
matrix.push(0, 0, 10.0);
matrix.push(0, 1, 1.0);
matrix.push(0, 3, 2.0);

// Row 1: [1, 10, 4, 0]
matrix.push(1, 0, 1.0);
matrix.push(1, 1, 10.0);
matrix.push(1, 2, 4.0);

// Row 2: [0, 2, 10, 3]
matrix.push(2, 1, 2.0);
matrix.push(2, 2, 10.0);
matrix.push(2, 3, 3.0);

// Row 3: [1, 0, 1, 10]
matrix.push(3, 0, 1.0);
matrix.push(3, 2, 1.0);
matrix.push(3, 3, 10.0);

// Define RHS corresponding to true solution x = [1, 2, 3, 4]
let b_original = vec![20.0, 33.0, 46.0, 44.0];

// ========================================================================
// 3. Symbolic Analysis Phase
// ========================================================================
// Important: `analyze` consumes the RawMatrix (moves ownership).
// But we need the original matrix later for Iterative Refinement.
// So we pass a CLONE to analyze.
let symbolic = matrix.clone().analyze(&config).expect("Analysis failed");

println!("Analysis Complete: NNZ={}, Rows={}", symbolic.nnz, symbolic.nrows);

// ========================================================================
// 4. Numerical Factorization Phase
// ========================================================================
let lu = symbolic.factorize(&config).expect("Factorization failed");

// Check pivots (Singularity check)
assert!(lu.diag_pivots.iter().all(|&p| p.abs() > 1e-12));

// ========================================================================
// 5. Solve Phase A: Standard Solve (Y12MDE equivalent)
// ========================================================================
// We pass `None` for original_matrix to indicate standard solve.

let mut b_standard = b_original.clone();

lu.solve(&mut b_standard, None, &config)
.expect("Standard Solve failed");

println!("Solution (Standard): {:?}", b_standard);

// Verify Standard Solution
let expected_x = vec![1.0, 2.0, 3.0, 4.0];
let tolerance: f64 = 1.0e-10;

for (i, (&val, &truth)) in b_standard.iter().zip(expected_x.iter()).enumerate() {
assert!((val - truth).abs() < tolerance, "Std Index {}: got {}, expected {}", i, val, truth);
}

// ========================================================================
// 6. Solve Phase B: Iterative Refinement (Y12MFE equivalent)
// ========================================================================
// We pass `Some(&matrix)` to trigger the refinement logic.
// Note: The solution is updated in-place in `b_refined`.

let mut b_refined = b_original.clone(); // Start with fresh RHS

lu.solve(&mut b_refined, Some(&matrix), &config)
.expect("Refinement Solve failed");

println!("Solution (Refined): {:?}", b_refined);

// Verify Refined Solution
for (i, (&val, &truth)) in b_refined.iter().zip(expected_x.iter()).enumerate() {
assert!((val - truth).abs() < tolerance, "Refined Index {}: got {}, expected {}", i, val, truth);
}
}

#[test]
fn test_singular_matrix_detection() {
let config = SolverConfig::default();
let mut matrix = RawMatrix::new(2, 2);

// Singular matrix [1, 1; 1, 1]
matrix.push(0, 0, 1.0);
matrix.push(0, 1, 1.0);
matrix.push(1, 0, 1.0);
matrix.push(1, 1, 1.0);

// Analyze consumes matrix, so we use it directly here since we don't need it later.
let symbolic = matrix.analyze(&config).unwrap();

// Factorization should fail
let result = symbolic.factorize(&config);

assert!(result.is_err(), "Should detect singularity");
println!("Caught expected error: {:?}", result.err());
}