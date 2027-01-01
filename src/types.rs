use std::fmt;
use std::error::Error;

// ============================================================================
// 1. Solver Configuration
// ============================================================================

/// Pivot strategy for Gaussian elimination.
/// Maps to `IFLAG(3)` in Y12M.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PivotStrategy {
    /// No pivoting. Use diagonal elements only. (IFLAG(3) = 0 or 2)
    /// Warning: Can be unstable for general matrices.
    DiagonalOnly,
    /// Minimum row degree with row-maximum pivoting (legacy option name). (IFLAG(3) = 1)
    /// Recommended for general sparse matrices.
    Markowitz,
}

/// Configuration parameters for the Y12M solver.
/// Replaces the legacy `AFLAG` (real) and `IFLAG` (integer) parameter arrays.
#[derive(Debug, Clone)]
pub struct SolverConfig {
    /// Stability factor.
    /// Elements are chosen as pivots only if `|element| >= |max_row_element| / stability_factor`.
    /// Maps to `AFLAG(1)`. Recommended: 4.0 to 16.0.
    pub stability_factor: f64,

    /// Drop tolerance.
    /// Absolute threshold for new fill only. Multipliers are always retained.
    /// Zero (default) disables approximate dropping.
    pub drop_tolerance: f64,

    /// Growth limit factor.
    /// Computation stops if the growth factor exceeds this value.
    /// Maps to `AFLAG(3)`. Recommended: 1.0e6.
    pub growth_limit: f64,

    /// Absolute pivot tolerance.
    /// Computation stops if a pivot is smaller than `abs_pivot_tol * max_element`.
    /// Maps to `AFLAG(4)`. Recommended: 1.0e-12.
    pub abs_pivot_tol: f64,

    /// Pivoting strategy.
    /// Maps to `IFLAG(3)`.
    pub pivot_strategy: PivotStrategy,

    /// Maximum iterations for iterative refinement.
    /// Maps to `IFLAG(11)`.
    pub max_refinement_steps: usize,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            stability_factor: 16.0, // Conservative default from Y12MA
            drop_tolerance: 0.0, // Full LU
            growth_limit: 1.0e6,
            abs_pivot_tol: 1.0e-12,
            pivot_strategy: PivotStrategy::Markowitz,
            max_refinement_steps: 16,
        }
    }
}

// ============================================================================
// 2. Error Handling
// ============================================================================

/// Comprehensive error types for the solver.
/// Maps `IFAIL` codes from the legacy documentation to meaningful variants.
#[derive(Debug, Clone, PartialEq)]
pub enum SolverError {
    NonFinite,
    InvalidConfig,
    DimensionMismatch,
    /// Matrix dimension N < 2. (Maps to IFAIL=12)
    InvalidProblemSize(usize),

    /// Number of non-zeros Z <= 0. (Maps to IFAIL=13)
    EmptyMatrix,

    /// Call sequence violation (e.g., calling solve before factorize).
    /// (Maps to IFAIL=1, 2). In Rust, this is largely prevented by the Type-State pattern,
    /// but kept for runtime checks if needed.
    InvalidStateSequence,

    /// Numerical singularity detected (Pivot too small).
    /// (Maps to IFAIL=3)
    SingularMatrix { pivot_row: usize, value: f64 },

    /// Unstable computations: Growth factor exceeded the limit.
    /// (Maps to IFAIL=4)
    UnstableComputations { growth_factor: f64 },

    /// Structural singularity: A row is completely zero.
    /// (Maps to IFAIL=7, 17)
    ZeroRowDetected(usize),

    /// Structural singularity: A column is completely zero.
    /// (Maps to IFAIL=8, 18)
    ZeroColumnDetected(usize),

    /// Duplicate entry found at (row, col).
    /// (Maps to IFAIL=11)
    DuplicateEntry(usize, usize),

    /// Iterative refinement failed to converge.
    /// (Maps to IFAIL=23 or general divergence)
    RefinementDiverged,
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverError::NonFinite => write!(f, "Non-finite input or arithmetic result"),
            SolverError::InvalidConfig => write!(f, "Invalid pivoting or tolerance configuration"),
            SolverError::DimensionMismatch => write!(f, "Expected matching square dimensions and indices"),
            SolverError::InvalidProblemSize(n) => write!(f, "Invalid problem size: N={} (must be >= 2)", n),
            SolverError::EmptyMatrix => write!(f, "Matrix contains no non-zero elements"),
            SolverError::InvalidStateSequence => write!(f, "Invalid method call sequence"),
            SolverError::SingularMatrix { pivot_row, value } => write!(f, "Matrix is numerically singular at row {}. Pivot value: {:e}", pivot_row, value),
            SolverError::UnstableComputations { growth_factor } => write!(f, "Computation unstable: Growth factor {:e} exceeded limit", growth_factor),
            SolverError::ZeroRowDetected(idx) => write!(f, "Structural singularity: Row {} is empty", idx),
            SolverError::ZeroColumnDetected(idx) => write!(f, "Structural singularity: Column {} is empty", idx),
            SolverError::DuplicateEntry(r, c) => write!(f, "Duplicate entry detected at ({}, {})", r, c),
            SolverError::RefinementDiverged => write!(f, "Iterative refinement failed to converge"),
        }
    }
}

impl Error for SolverError {}

// ============================================================================
// 3. Raw Matrix Input (Triplet Format)
// ============================================================================

/// Represents a single non-zero entry in the matrix.
#[derive(Debug, Clone, Copy)]
pub struct MatrixEntry {
    pub row: usize,
    pub col: usize,
    pub val: f64,
}

/// The initial input format for sparse matrices.
/// Stores data as a collection of (row, column, value) triplets.
///
/// This struct allows users to build the matrix easily before
/// passing it to the analyzer.
#[derive(Debug, Clone)]
pub struct RawMatrix {
    /// Number of rows (N)
    pub nrows: usize,
    /// Number of columns (N)
    pub ncols: usize,
    /// The collection of non-zero entries.
    pub entries: Vec<MatrixEntry>,
}

impl RawMatrix {
    /// Creates a new empty matrix with given dimensions.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            entries: Vec::new(),
        }
    }

    /// Adds an entry to the matrix.
    /// Note: Input indices are expected to be 0-based.
    pub fn push(&mut self, row: usize, col: usize, val: f64) {
        self.entries.push(MatrixEntry { row, col, val });
    }
}

// ============================================================================
// 4. Permutation Handling
// ============================================================================

/// Represents a permutation vector for row (P) or column (Q) swaps.
/// `apply_to_slice` scatters: out[indices[i]] = in[i].
/// `apply_inverse_to_slice` gathers: out[i] = in[indices[i]].
/// LU stores indices[pivot_position] = original_index for both axes.
#[derive(Debug, Clone)]
pub struct Permutation {
    /// The permutation mapping.
    pub indices: Vec<usize>,
}

impl Permutation {
    /// Creates an identity permutation of size n.
    pub fn identity(n: usize) -> Self {
        Self {
            indices: (0..n).collect(),
        }
    }

    /// Creates a permutation from a raw vector.
    pub fn new(indices: Vec<usize>) -> Self {
        // In a real implementation, we should validate that this is a valid permutation.
        Self { indices }
    }

    /// Inverts the permutation.
    /// If `P` maps `i -> P[i]`, then `Inverse(P)` maps `P[i] -> i`.
    pub fn inverse(&self) -> Self {
        let n = self.indices.len();
        let mut inv = vec![0; n];
        for (original_pos, &new_pos) in self.indices.iter().enumerate() {
            inv[new_pos] = original_pos;
        }
        Self { indices: inv }
    }

    /// Applies the permutation to a slice of values (Forward).
    /// `target[new_pos] = source[old_pos]`
    /// This allocates a temporary buffer to ensure safety against cycles.
    pub fn apply_to_slice<T: Clone>(&self, data: &mut [T]) {
        assert_eq!(data.len(), self.indices.len(), "Permutation size mismatch");
        let temp = data.to_vec();
        for (old_pos, &new_pos) in self.indices.iter().enumerate() {
            data[new_pos] = temp[old_pos].clone();
        }
    }

    /// Applies the inverse permutation to a slice.
    /// `target[old_pos] = source[new_pos]`
    pub fn apply_inverse_to_slice<T: Clone>(&self, data: &mut [T]) {
        assert_eq!(data.len(), self.indices.len(), "Permutation size mismatch");
        let temp = data.to_vec();
        for (old_pos, &new_pos) in self.indices.iter().enumerate() {
            data[old_pos] = temp[new_pos].clone();
        }
    }
}