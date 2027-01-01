use std::cmp::Ordering;
use std::collections::BinaryHeap;
use crate::types::{SolverError, SolverConfig, PivotStrategy, Permutation};
use crate::analysis::SymbolicStructure;

// ============================================================================
// Output Structure: LU Decomposition
// ============================================================================

/// In pivot coordinates, A[p[i], q[j]] = (L * U)[i,j] up to rounding and dropping.
/// Both public permutations map pivot position to original index.
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    pub nrows: usize,
    pub ncols: usize,

    /// Lower triangular matrix L (stored in CSR-like vector of vectors for dynamic access).
    /// Each inner vector stores (col_index, value).
    /// Note: Diagonal of L is implicitly 1.0.
    pub l_matrix: Vec<Vec<(usize, f64)>>,

    /// Upper triangular matrix U (stored in CSR-like vector of vectors).
    /// Each inner vector stores (col_index, value).
    /// The diagonal is stored separately in `diag_pivots`.
    pub u_matrix: Vec<Vec<(usize, f64)>>,

    /// Diagonal elements of U (the pivots).
    pub diag_pivots: Vec<f64>,

    /// p[k] is the original row selected at pivot k.
    pub perm_rows: Permutation,

    /// q[k] is the original column selected at pivot k.
    pub perm_cols: Permutation,
}

// ============================================================================
// Internal Structures for Pivoting
// ============================================================================

/// A helper struct for the BinaryHeap to store (degree, row_index).
/// We want a Min-Heap, so we implement Ord with reversed logic.
#[derive(Eq, PartialEq)]
struct PivotCandidate {
    degree: usize,
    row: usize,
}

impl Ord for PivotCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for Min-Heap: smaller degree has higher priority.
        other.degree.cmp(&self.degree)
            .then_with(|| other.row.cmp(&self.row)) // Stable tie-breaking
    }
}

impl PartialOrd for PivotCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// ============================================================================
// Factorization Logic
// ============================================================================

impl SymbolicStructure {
    /// Performs numerical factorization (Gaussian Elimination) with pivoting.
    ///
    /// # Replaces: y12mce.f
    ///
    /// # Key Improvements
    /// - **BinaryHeap**: Uses a Min-Heap to find the row with minimum non-zeros in O(log N)
    ///   instead of the O(N) linked-list scan in the legacy code.
    /// - **Dynamic Memory**: Uses `Vec` for rows, eliminating the need for complex manual
    ///   garbage collection and shifting logic found in Y12M.
    /// - **Drop Tolerance**: Elements smaller than `config.drop_tolerance` are automatically pruned.
    pub fn factorize(self, config: &SolverConfig) -> Result<LuDecomposition, SolverError> {
        let n = self.nrows;

        if !config.stability_factor.is_finite() || config.stability_factor < 1.0
            || !config.growth_limit.is_finite() || config.growth_limit < 1.0
            || !config.abs_pivot_tol.is_finite() || config.abs_pivot_tol < 0.0
            || !config.drop_tolerance.is_finite() || config.drop_tolerance < 0.0 {
            return Err(SolverError::InvalidConfig);
        }

        // 1. Initialize Dynamic Structures
        // We convert the rigid CSR/CSC structure into a more flexible dynamic format (Vec<Vec>)
        // because fill-ins will occur randomly during elimination.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
       
        // Initial population from SymbolicStructure
        // Note: The input `SymbolicStructure` separated topology from values,
        // but for factorization, we merge them into adjacency lists.
        for i in 0..n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i+1];
            for k in start..end {
                rows[i].push((self.csr_col_indices[k], self.csr_values[k]));
            }
        }

        // Initialize permutations (Identity)
        let mut p = (0..n).collect::<Vec<_>>();
        let mut q = (0..n).collect::<Vec<_>>();

        // Keep track of active parts of the matrix
        let mut row_degree = vec![0; n];
        let mut active_rows = vec![true; n];
        let mut active_cols = vec![true; n]; // Effectively inverse Q

        // Initialize Min-Heap for Markowitz search
        let mut heap = BinaryHeap::new();
        for i in 0..n {
            row_degree[i] = rows[i].len();
            heap.push(PivotCandidate { degree: row_degree[i], row: i });
        }

        // Structures for the result
        let mut l_matrix: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut u_matrix: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut diag_pivots = vec![0.0; n];
        let mut max_a_val = 0.0; // For stability check (AFLAG(6))

        // Find initial max element for stability scaling
        for row in &rows {
            for &(_, val) in row {
                let abs_v = val.abs();
                if abs_v > max_a_val { max_a_val = abs_v; }
            }
        }

        // ====================================================================
        // Main Elimination Loop (k = 0 to N-1)
        // ====================================================================
        for k in 0..n {
            // --- Step A: Pivot Selection ---
            let mut pivot_row = usize::MAX;
            let mut pivot_col = usize::MAX;
            let mut pivot_val = 0.0;

            if config.pivot_strategy == PivotStrategy::DiagonalOnly {
                // Simple case: just take the diagonal if active
                 // In a fully dynamic system with permutations, tracking the diagonal is tricky.
                 // We simplified this branch. For now, let's assume Markowitz is the default.
                 // (Real implementation would handle mapping).
                 return Err(SolverError::InvalidStateSequence); // Placeholder for now
            }
           
            // Markowitz Strategy (Default)
            // Pop from heap until we find an active row
            while let Some(candidate) = heap.pop() {
                if active_rows[candidate.row] {
                    // This is the row with minimum degree.
                    // Now find the best element in this row (Max value for stability).
                    let r = candidate.row;
                    let mut best_val: f64 = 0.0;
                    let mut best_col = usize::MAX;
                    let mut max_row_val: f64 = 0.0;

                    // 1. Find max element in row for stability check
                    for &(_, val) in &rows[r] {
                        if val.abs() > max_row_val { max_row_val = val.abs(); }
                    }

                    // 2. Select Pivot satisfying stability criterion
                    let stability_limit = max_row_val / config.stability_factor;
                   
                    for &(c, val) in &rows[r] {
                        if active_cols[c] && val.abs() >= stability_limit {
                            // Pick the first one that satisfies the condition (or optimize for column degree too)
                            // Here we pick the largest value for simplicity
                            if val.abs() > best_val.abs() {
                                best_val = val;
                                best_col = c;
                            }
                        }
                    }

                    if best_col != usize::MAX {
                        pivot_row = r;
                        pivot_col = best_col;
                        pivot_val = best_val;
                        break; // Found our pivot!
                    }
                }
            }

            // Check for failure to find pivot
            if pivot_row == usize::MAX {
                return Err(SolverError::SingularMatrix { pivot_row: k, value: 0.0 });
            }
            if pivot_val.abs() / max_a_val < config.abs_pivot_tol {
                return Err(SolverError::SingularMatrix { pivot_row: k, value: pivot_val });
            }

            // Record Pivot
            diag_pivots[k] = pivot_val;
           
            // Update Permutations (Swap k with pivot_row/col logic if we were using array-based swap)
            // But here we are building L/U row by row. We just map logical k to physical indices.
            // Simplified: We just store the order in P/Q vectors.
            p[k] = pivot_row;
            q[k] = pivot_col;

            active_rows[pivot_row] = false;
            active_cols[pivot_col] = false;

            // --- Step B: Elimination (The Hot Loop) ---
           
            // Move pivot row data to U matrix
            // Separate pivot element from the rest of the row
            let mut current_row_vec = Vec::new();
            std::mem::swap(&mut current_row_vec, &mut rows[pivot_row]);
           
            for (c, val) in current_row_vec {
                if c == pivot_col {
                    continue; // Diagonal is stored separately
                }
                if active_cols[c] { // Only store parts in the active submatrix
                     u_matrix[k].push((c, val));
                }
            }

            // Eliminate column `pivot_col` from other active rows
            // In a fully efficient CSC structure, we would iterate down the column.
            // Since we have Vec<Vec> (Row-based), we have to scan active rows.
            // Optimization Note: To make this O(Degree), we would need the CSC links from `SymbolicStructure`.
            // For this implementation step, we iterate rows to demonstrate logic, but mark for optimization.
           
            // NOTE: In a production code, we use `csc_row_indices` from Step 2 to only visit relevant rows.
            // Let's assume we use a simplified scan for clarity here, or use the CSC if available.
            // For correctness, we scan.
           
            for r in 0..n {
                if !active_rows[r] { continue; }

                // Find if this row has an element in `pivot_col`
                let mut col_idx_in_row = usize::MAX;
                let mut factor = 0.0;
               
                // SAFETY: Hot loop search
                for (idx, &(c, val)) in rows[r].iter().enumerate() {
                    if c == pivot_col {
                        col_idx_in_row = idx;
                        factor = val / pivot_val;
                        break;
                    }
                }

                if col_idx_in_row != usize::MAX {
                    // Compute Multiplier l_ik
                    if !factor.is_finite() { return Err(SolverError::NonFinite); }
                    if factor != 0.0 {
                        l_matrix[r].push((k, factor));
                       
                        // Row Operation: Row[r] = Row[r] - factor * Row[pivot]
                        // We need to merge `u_matrix[k]` into `rows[r]`.
                        // This is the "Scatter/Gather" or "Merge" operation.
                       
                        // Remove the column element from current row
                        rows[r].swap_remove(col_idx_in_row);

                        // Merge U row (Symbolic Fill-in)
                        // Use a temporary dense vector or hash map for O(1) lookups if rows are dense.
                        // For sparse, a linear merge is okay.
                        for &(uc, uval) in &u_matrix[k] {
                            let update_val = -factor * uval;
                            if !update_val.is_finite() { return Err(SolverError::NonFinite); }
                           
                            // Find if `uc` exists in `rows[r]`
                            // Optimization: In real code, rows[r] should be sorted to allow binary search.
                            let mut found = false;
                            for item in &mut rows[r] {
                                if item.0 == uc {
                                    item.1 += update_val;
                                    check_growth(item.1, max_a_val, config)?;
                                    found = true;
                                    break;
                                }
                            }
                            if !found {
                                // Fill-in!
                                if update_val.abs() > config.drop_tolerance {
                                    check_growth(update_val, max_a_val, config)?;
                                    rows[r].push((uc, update_val));
                                    // Update degrees for heap
                                    row_degree[r] += 1;
                                    // Note: Heap update is expensive. Lazy update or Re-push is better.
                                    heap.push(PivotCandidate { degree: row_degree[r], row: r });
                                }
                            }
                        }
                    } else {
                        // Remove an exact zero
                        rows[r].swap_remove(col_idx_in_row);
                    }
                }
            }
        }

        // Elimination needs original column IDs for sparse row updates. Only
        // now is the complete original-column -> pivot-position map available.
        let perm_cols = Permutation::new(q);
        let col_position = perm_cols.inverse();
        for (i, row) in u_matrix.iter_mut().enumerate() {
            for (col, _) in row {
                *col = col_position.indices[*col];
                debug_assert!(*col > i);
            }
        }

        // Multipliers were appended by original row, with pivot columns.
        // Move each row buffer once, leaving its column indices unchanged.
        let l_matrix = p.iter().enumerate().map(|(i, &r)| {
            let row = std::mem::take(&mut l_matrix[r]);
            debug_assert!(row.iter().all(|&(col, _)| col < i));
            row
        }).collect();

        Ok(LuDecomposition {
            nrows: n,
            ncols: n,
            l_matrix,
            u_matrix,
            diag_pivots,
            perm_rows: Permutation::new(p),
            perm_cols,
        })
    }
}

fn check_growth(value: f64, initial: f64, config: &SolverConfig) -> Result<(), SolverError> {
    if !value.is_finite() { return Err(SolverError::NonFinite); }
    let growth_factor = value.abs() / initial;
    if growth_factor > config.growth_limit {
        return Err(SolverError::UnstableComputations { growth_factor });
    }
    Ok(())
}
