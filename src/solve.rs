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

        if !rhs.iter().all(|v| v.is_finite()) { return Err(SolverError::NonFinite); }
        if let Some(a) = original_matrix {
            if a.nrows != n || a.ncols != n || a.entries.iter().any(|e| e.row >= n || e.col >= n) {
                return Err(SolverError::DimensionMismatch);
            }
            if a.entries.iter().any(|e| !e.val.is_finite()) { return Err(SolverError::NonFinite); }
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

        // p and q map pivot positions to original indices. Gather b[p[i]].
        self.perm_rows.apply_inverse_to_slice(rhs);

        // Unit lower triangular solve in pivot order. Factors have public
        // fields, so never use unchecked indices supplied by a caller.
        for i in 0..n {
            let mut sum = 0.0;
            for &(col, val) in &self.l_matrix[i] {
                if col >= i {
                    return Err(SolverError::InvalidStateSequence);
                }
                sum += val * rhs[col];
            }
            rhs[i] -= sum;
        }

        for i in (0..n).rev() {
            let pivot = self.diag_pivots[i];
            if pivot == 0.0 {
                return Err(SolverError::SingularMatrix { pivot_row: i, value: 0.0 });
            }
            let mut sum = 0.0;
            for &(col, val) in &self.u_matrix[i] {
                if col <= i || col >= n {
                    return Err(SolverError::InvalidStateSequence);
                }
                sum += val * rhs[col];
            }
            rhs[i] = (rhs[i] - sum) / pivot;
        }

        if !rhs.iter().all(|v| v.is_finite()) { return Err(SolverError::NonFinite); }
        // Scatter the solution back to original coordinates: x[q[i]] = y[i].
        self.perm_cols.apply_to_slice(rhs);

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
        let mut r = vec![0.0; n];
        let mut scale = vec![0.0; n];
        // Rowwise backward error. The existing relative target is now
        // dimensionless. Check once more after the last allowed correction.
        for step in 0..=config.max_refinement_steps {
            r.copy_from_slice(b_original);
            for (s, b) in scale.iter_mut().zip(b_original) { *s = b.abs(); }
            for e in &raw_mat.entries {
                let ax = e.val * x[e.col];
                r[e.row] -= ax;
                scale[e.row] += ax.abs();
            }
            if r.iter().chain(&scale).any(|v| !v.is_finite()) {
                return Err(SolverError::NonFinite);
            }
            if r.iter().zip(&scale).all(|(v, s)| v.abs() <= 1e-14 * s) {
                return Ok(());
            }
            if step == config.max_refinement_steps { break; }
            self.solve_basic(&mut r)?;
            for (xi, delta) in x.iter_mut().zip(&r) {
                *xi += delta;
                if !xi.is_finite() { return Err(SolverError::NonFinite); }
            }
        }
        Err(SolverError::RefinementDiverged)
    }
}
