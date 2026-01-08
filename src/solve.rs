use crate::factorization::LuDecomposition;
use crate::types::{SolverError, RawMatrix, SolverConfig};

impl LuDecomposition {
    /// Solves the linear system Ax = b.
    ///
    /// This is the unified entry point for solving. It automatically selects
    /// between a standard solver (equivalent to Y12MDE) and an iterative
    /// refinement solver (equivalent to Y12MFE) based on the presence of
    /// `original_matrix`.
    ///
    /// # Equivalence to FORTRAN
    /// - Passing `original_matrix: None` -> Behaves exactly like `Y12MDE`.
    /// - Passing `original_matrix: Some(...)` -> Behaves exactly like `Y12MFE`.
    ///
    /// # Efficiency
    /// The logic is split into `solve_basic` and `perform_refinement` to avoid
    /// code duplication. This mirrors the FORTRAN design where `Y12MFE` calls `Y12MDE`.
    /// The overhead of this abstraction is zero cost.
    pub fn solve(
        &self,
        rhs: &mut [f64],
        original_matrix: Option<&RawMatrix>,
        config: &SolverConfig,
    ) -> Result<(), SolverError> {
        let n = self.nrows;

        // 1. Validation
        if rhs.len() != n {
            return Err(SolverError::InvalidProblemSize(rhs.len()));
        }

        // 2. Prepare for Refinement (if requested)
        // If refinement is enabled, we need a copy of the original RHS (b)
        // because `solve_basic` overwrites `rhs` with the solution `x`.
        // This copy logic corresponds to `y12mfe` preserving `B`.
        let b_original = if config.max_refinement_steps > 0 && original_matrix.is_some() {
            Some(rhs.to_vec())
        } else {
            None
        };

        // 3. Initial Standard Solve (x_0)
        // Corresponds to the first call to `Y12MDE`.
        self.solve_basic(rhs)?;

        // 4. Iterative Refinement Loop (Optional)
        // Corresponds to the logic inside `Y12MFE`.
        if let (Some(raw_mat), Some(b_true)) = (original_matrix, b_original) {
            self.perform_refinement(rhs, &b_true, raw_mat, config)?;
        }

        Ok(())
    }

    // ========================================================================
    // Internal Helper: Standard LU Solve Pipeline
    // Corresponds strictly to subroutine `Y12MDE` in FORTRAN.
    // ========================================================================
    fn solve_basic(&self, rhs: &mut [f64]) -> Result<(), SolverError> {
        let n = self.nrows;

        // --- Step A: Apply Row Permutation (P) ---
        // b' = P * b
        self.perm_rows.apply_to_slice(rhs);

        // --- Step B: Forward Substitution ---
        // Solve L * z = b'
        // L is unit lower triangular.
        for i in 0..n {
            // Safety Check: Guaranteed by factorization logic
            assert!(i < self.l_matrix.len());
           
            let row_vec = &self.l_matrix[i];
            let mut sum: f64 = 0.0;

            // SAFETY: `l_matrix` column indices are strictly < i.
            // Using `get_unchecked` provides C/Fortran-like performance.
            unsafe {
                for &(col, val) in row_vec {
                    let prev_val = *rhs.get_unchecked(col);
                    sum += val * prev_val;
                }
               
                let b_val = rhs.get_unchecked_mut(i);
                *b_val -= sum;
            }
        }

        // --- Step C: Back Substitution ---
        // Solve U * y = z
        // U has explicit diagonal pivots.
        for i in (0..n).rev() {
            assert!(i < self.u_matrix.len());
           
            let row_vec = &self.u_matrix[i];
            let pivot = self.diag_pivots[i];

            if pivot == 0.0 {
                return Err(SolverError::SingularMatrix { pivot_row: i, value: 0.0 });
            }

            let mut sum: f64 = 0.0;

            // SAFETY: `u_matrix` column indices are strictly > i.
            unsafe {
                for &(col, val) in row_vec {
                    let prev_val = *rhs.get_unchecked(col);
                    sum += val * prev_val;
                }

                let b_val = rhs.get_unchecked_mut(i);
                *b_val = (*b_val - sum) / pivot;
            }
        }

        // --- Step D: Apply Column Permutation (Q) ---
        // x = Q^T * y (Inverse Permutation)
        self.perm_cols.apply_inverse_to_slice(rhs);

        Ok(())
    }

    // ========================================================================
    // Internal Helper: Iterative Refinement Logic
    // Corresponds strictly to the loop inside `Y12MFE`.
    // ========================================================================
    fn perform_refinement(
        &self,
        x: &mut [f64],
        b_original: &[f64],
        raw_mat: &RawMatrix,
        config: &SolverConfig,
    ) -> Result<(), SolverError> {
        let n = self.nrows;
        let mut r = vec![0.0; n];  // Residual vector
        let mut dx = vec![0.0; n]; // Correction vector

        for step in 0..config.max_refinement_steps {
            // 1. Compute Residual: r = b - A * x
            // CRITICAL: Must use the *Original* matrix and f64 accumulation.
            // This loop corresponds to the residual loop in Y12MFE.
           
            // Reset r to b
            r.copy_from_slice(b_original);

            // Subtract A*x using Triplet format (O(NNZ) complexity)
            // Even if unsorted, the accumulation is mathematically correct.
            for entry in &raw_mat.entries {
                let r_idx = entry.row;
                let c_idx = entry.col;
                let val = entry.val;

                if r_idx < n && c_idx < n {
                    // r[row] -= val * x[col]
                    // This mirrors FORTRAN's accumulation logic.
                    r[r_idx] -= val * x[c_idx];
                }
            }

            // 2. Check Convergence (Infinity Norm)
            let norm_r = r.iter().fold(0.0f64, |max, v| max.max(v.abs()));
            let norm_x = x.iter().fold(0.0f64, |max, v| max.max(v.abs()));

            // Convergence criteria: Relative residual is very small
            if norm_r <= 1e-14 * norm_x + 1e-20 {
                return Ok(()); // Converged successfully
            }

            // 3. Solve for Correction: A * dx = r
            // Reuse the cached LU factors via solve_basic.
            // This is exactly `CALL Y12MDE` inside the FORTRAN loop.
            dx.copy_from_slice(&r);
            self.solve_basic(&mut dx)?;

            // 4. Update Solution: x = x + dx
            let mut max_correction: f64 = 0.0;
            for i in 0..n {
                x[i] += dx[i];
                max_correction = max_correction.max(dx[i].abs());
            }

            // Divergence Safeguard
            if step > 2 && max_correction > norm_x {
                return Err(SolverError::RefinementDiverged);
            }
        }

        Ok(())
    }
}