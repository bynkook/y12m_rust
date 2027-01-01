use crate::types::{RawMatrix, SolverError, SolverConfig};

// ============================================================================
// Symbolic Structure Definition
// ============================================================================

/// Represents the analyzed structure of the sparse matrix.
///
/// This struct holds the topology information required for the factorization phase.
/// Unlike the legacy code which mixed L/U data in a single array, we explicitly
/// store the necessary structures for both row-based (U) and column-based (pivoting) access.
#[derive(Debug, Clone)]
pub struct SymbolicStructure {
    /// Number of rows (N).
    pub nrows: usize,
    /// Number of columns (N).
    pub ncols: usize,
    /// Number of non-zeros (Z).
    pub nnz: usize,

    // --- CSR Format (Row-Major) ---
    // Used primarily for U-matrix construction and row-based operations.
    // Maps to the sorted `A` and `SNR` arrays in Y12MB.

    /// The values sorted by row.
    pub csr_values: Vec<f64>,
    /// The column indices corresponding to `csr_values`.
    pub csr_col_indices: Vec<usize>,
    /// Row pointers. `row_ptr[i]` is the start index of row `i`.
    /// `row_ptr[i+1]` is the end index. Length is N+1.
    /// Maps to `HA(:,1)` and `HA(:,3)` logic.
    pub row_ptr: Vec<usize>,

    // --- CSC Format (Column-Major) ---
    // Used primarily for Minimum Degree pivoting (finding columns with few non-zeros).
    // Maps to `RNR` array in Y12MB.

    /// Row indices sorted by column.
    /// This is critical for the Markowitz search.
    pub csc_row_indices: Vec<usize>,
    /// Column pointers for CSC format.
    /// Maps to `HA(:,4)` and `HA(:,6)` logic.
    pub col_ptr: Vec<usize>,
}

impl SymbolicStructure {
    /// Returns the number of non-zeros in a specific row.
    pub fn row_degree(&self, row: usize) -> usize {
        self.row_ptr[row + 1] - self.row_ptr[row]
    }

    /// Returns the number of non-zeros in a specific column.
    pub fn col_degree(&self, col: usize) -> usize {
        self.col_ptr[col + 1] - self.col_ptr[col]
    }
}

// ============================================================================
// Logic Implementation: y12mbe replacement
// ============================================================================

impl RawMatrix {
    /// Analyzes the raw matrix structure and prepares it for factorization.
    ///
    /// This function replaces the `y12mbe` subroutine.
    ///
    /// # Logic Change from FORTRAN
    /// - **No In-place Shuffling:** The original code moved elements to the end of the array
    ///   (`A(Z+i)`) to sort them in-place. We simply create new vectors, which is safer and
    ///   comparably efficient in Rust due to optimized memory allocators.
    /// - **Dual Structure:** We build both CSR and CSC structures simultaneously.
    /// - **Validation:** Checks for duplicate entries and invalid indices.
    pub fn analyze(self, _config: &SolverConfig) -> Result<SymbolicStructure, SolverError> {
        let n = self.nrows;
        if self.ncols != n { return Err(SolverError::DimensionMismatch); }
        let z = self.entries.len();

        // 1. Basic Validation (Maps to IFAIL=12, 13)
        if n < 2 {
            return Err(SolverError::InvalidProblemSize(n));
        }
        if z == 0 {
            return Err(SolverError::EmptyMatrix);
        }
        // Note: IFAIL=14 check (N > Z) is not strictly an error in general sparse solvers,
        // but Y12M flags it. We can optionally warn, but we'll proceed if valid.

        // 2. Prepare CSR Construction
        // We use a vector of tuples to sort.
        // This consumes the `RawMatrix` to avoid copying `self.entries` if possible.
        let mut entries = self.entries;

        // Convert 1-based indices to 0-based if they aren't already.
        // (Assuming the Input might come from a Fortran-like source, but our API docs say 0-based.
        //  We'll enforce bounds checking here.)
        for entry in &entries {
            if !entry.val.is_finite() { return Err(SolverError::NonFinite); }
            if entry.row >= n || entry.col >= n {
                // Map to IFAIL=24, 25
                return Err(SolverError::InvalidProblemSize(n)); // Or a more specific BoundsError
            }
        }

        // Sort by Row, then Column (Lexicographical sort)
        // This effectively does the "Row Ordering" step of Y12MB.
        entries.sort_by(|a, b| {
            a.row.cmp(&b.row).then_with(|| a.col.cmp(&b.col))
        });

        // Check for duplicates (IFAIL=11)
        for i in 1..entries.len() {
            if entries[i].row == entries[i-1].row && entries[i].col == entries[i-1].col {
                return Err(SolverError::DuplicateEntry(entries[i].row, entries[i].col));
            }
        }

        // Build CSR Vectors
        let mut csr_values = Vec::with_capacity(z);
        let mut csr_col_indices = Vec::with_capacity(z);
        let mut row_ptr = vec![0; n + 1];

        // Fill CSR data
        for entry in &entries {
            csr_values.push(entry.val);
            csr_col_indices.push(entry.col);
            // Count entries per row first
            row_ptr[entry.row + 1] += 1;
        }

        // Cumulate row pointers (Prefix Sum)
        for i in 0..n {
            row_ptr[i + 1] += row_ptr[i];
        }

        // 3. Prepare CSC Construction (Logic for RNR array)
        // We need column-ordered access for pivoting.
        // Instead of a full sort, we can use a "Bucket Sort" approach since we know the counts.

        let mut col_counts = vec![0; n];
        for entry in &entries {
            col_counts[entry.col] += 1;
        }

        let mut col_ptr = vec![0; n + 1];
        for i in 0..n {
            col_ptr[i + 1] = col_ptr[i] + col_counts[i];
        }

        // `csc_row_indices` will hold the row indices sorted by column.
        let mut csc_row_indices = vec![0; z];
        let mut current_col_pos = col_ptr.clone(); // Running pointers for bucket fill

        // Iterate through the *Row-Sorted* entries to fill the *Column-Buckets*.
        // Since we iterate row-by-row, the row indices within each column bucket
        // will naturally be sorted (or at least stable relative to input).
        for entry in &entries {
            let col = entry.col;
            let pos = current_col_pos[col];
            csc_row_indices[pos] = entry.row;
            current_col_pos[col] += 1;
        }

        // 4. Structural Singularity Check (IFAIL=17, 18)
        // Check for empty rows or columns.
        for i in 0..n {
            if row_ptr[i+1] == row_ptr[i] {
                // If config.drop_tolerance is used later, this might change,
                // but for symbolic analysis, an empty row is a structural singularity.
                return Err(SolverError::ZeroRowDetected(i));
            }
            if col_ptr[i+1] == col_ptr[i] {
                return Err(SolverError::ZeroColumnDetected(i));
            }
        }

        Ok(SymbolicStructure {
            nrows: n,
            ncols: n,
            nnz: z,
            csr_values,
            csr_col_indices,
            row_ptr,
            csc_row_indices,
            col_ptr,
        })
    }
}