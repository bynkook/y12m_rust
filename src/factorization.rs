use crate::analysis::SymbolicStructure;
use crate::types::{Permutation, PivotStrategy, SolverConfig, SolverError};
use std::collections::{BTreeMap, BTreeSet};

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
// Sparse numerical elimination
// ============================================================================

impl SymbolicStructure {
    /// Maintain sorted, bidirectional active adjacency. Choose a minimum-degree
    /// row and its largest magnitude entry, breaking ties by original index.
    /// This is a row-degree heuristic, not a full Markowitz product search.
    pub fn factorize(self, config: &SolverConfig) -> Result<LuDecomposition, SolverError> {
        let n = self.nrows;

        if !config.stability_factor.is_finite()
            || config.stability_factor < 1.0
            || !config.growth_limit.is_finite()
            || config.growth_limit < 1.0
            || !config.abs_pivot_tol.is_finite()
            || config.abs_pivot_tol < 0.0
            || !config.drop_tolerance.is_finite()
            || config.drop_tolerance < 0.0
        {
            return Err(SolverError::InvalidConfig);
        }

        if config.pivot_strategy == PivotStrategy::DiagonalOnly {
            return Err(SolverError::InvalidStateSequence);
        }
        let mut rows = vec![BTreeMap::new(); n];
        let mut columns = vec![BTreeSet::new(); n];
        let mut degrees = BTreeSet::new();
        let mut max_a_val = 0.0_f64;
        for (r, row) in rows.iter_mut().enumerate() {
            for t in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.csr_col_indices[t];
                let v = self.csr_values[t];
                if !v.is_finite() {
                    return Err(SolverError::NonFinite);
                }
                if v != 0.0 {
                    row.insert(c, v);
                    columns[c].insert(r);
                    max_a_val = max_a_val.max(v.abs());
                }
            }
            degrees.insert((row.len(), r));
        }

        let mut p = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        let mut l_matrix = vec![Vec::new(); n];
        let mut u_matrix = Vec::with_capacity(n);
        let mut diag_pivots = Vec::with_capacity(n);
        for k in 0..n {
            let (_, r) = degrees
                .pop_first()
                .ok_or(SolverError::InvalidStateSequence)?;
            let mut row = std::mem::take(&mut rows[r]);
            // The row maximum always satisfies the configured stability threshold.
            let (&c, &pivot) = row
                .iter()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()).then_with(|| b.0.cmp(a.0)))
                .ok_or(SolverError::SingularMatrix {
                    pivot_row: k,
                    value: 0.0,
                })?;
            if pivot.abs() / max_a_val < config.abs_pivot_tol {
                return Err(SolverError::SingularMatrix {
                    pivot_row: k,
                    value: pivot,
                });
            }
            p.push(r);
            q.push(c);
            diag_pivots.push(pivot);
            for &j in row.keys() {
                columns[j].remove(&r);
            }
            row.remove(&c);
            let upper: Vec<_> = row.into_iter().collect();

            // Consume only the pivot column. Keep both directions in sync on
            // every fill and exact cancellation, including degree changes.
            for i in std::mem::take(&mut columns[c]) {
                let target = &mut rows[i];
                degrees.remove(&(target.len(), i));
                let factor = target.remove(&c).ok_or(SolverError::InvalidStateSequence)? / pivot;
                if !factor.is_finite() || factor == 0.0 {
                    return Err(SolverError::UnstableComputations {
                        growth_factor: f64::INFINITY,
                    });
                }
                l_matrix[i].push((k, factor));
                for &(j, u) in &upper {
                    let old = target.get(&j).copied();
                    let value = old.unwrap_or(0.0) - factor * u;
                    check_growth(value, max_a_val, config)?;
                    if value == 0.0 {
                        target.remove(&j);
                        columns[j].remove(&i);
                    } else if old.is_some() || value.abs() > config.drop_tolerance {
                        target.insert(j, value);
                        if old.is_none() {
                            columns[j].insert(i);
                        }
                    }
                }
                degrees.insert((target.len(), i));
            }
            u_matrix.push(upper);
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
        let l_matrix = p
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let row = std::mem::take(&mut l_matrix[r]);
                debug_assert!(row.iter().all(|&(col, _)| col < i));
                row
            })
            .collect();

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
    if !value.is_finite() {
        return Err(SolverError::NonFinite);
    }
    let growth_factor = value.abs() / initial;
    if growth_factor > config.growth_limit {
        return Err(SolverError::UnstableComputations { growth_factor });
    }
    Ok(())
}
