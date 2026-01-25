use crate::types::{RawMatrix, SolverConfig};

impl LuDecomposition {
    /// Solves the linear system with Iterative Refinement.
    ///
    /// # Replaces: y12mfe.f
    ///
    /// # Algorithm
    /// 1. Compute initial solution $ x_0 $ using standard LU solve.
    /// 2. Loop for k = 0 to max_steps:
    ///    a. Compute Residual: $ r = b - A x_k $.
    ///       **CRITICAL**: This is done using the *original* `RawMatrix` to avoid
    ///       errors introduced by fill-ins or dropping small elements in L/U.
    ///       Accumulation is performed in `f64` (even if storage were f32) to minimize cancellation error.
    ///    b. Check convergence.
    ///    c. Solve for correction: $ A \delta x = r $ (using cached LU factors).
    ///    d. Update: $ x_{k+1} = x_k + \delta x $.
    ///
    /// # Arguments
    /// * `original_matrix`: The immutable `RawMatrix` (A) provided by the user.
    /// * `rhs`: The right-hand side vector (b).
    /// * `config`: Solver configuration for max steps and tolerances.
    pub fn solve_with_refinement(
        &self,
        original_matrix: &RawMatrix,
        rhs: &[f64],
        config: &SolverConfig,
    ) -> Result<Vec<f64>, SolverError> {
        let n = self.nrows;
        if rhs.len() != n || original_matrix.nrows != n || original_matrix.ncols != n {
             return Err(SolverError::InvalidProblemSize(n));
        }

        // 1. Initial Guess (x_0)
        // We clone rhs into x because `solve` modifies in-place.
        let mut x = rhs.to_vec();
        self.solve(&mut x)?;

        let mut r = vec![0.0; n];       // Residual vector
        let mut dx = vec![0.0; n];      // Correction vector (delta x)

        // Iteration Loop
        for step in 0..config.max_refinement_steps {
            // ================================================================
            // Step A: Calculate Residual r = b - A * x
            // Precision: STRICTLY use f64 accumulation.
            // ================================================================
           
            // Initialize r = b
            r.copy_from_slice(rhs);

            // Subtract A * x from r.
            // Since RawMatrix is a list of triplets, we can iterate linearly.
            // This is efficient and uses the exact original values.
            // r[i] -= val * x[j]
            for entry in &original_matrix.entries {
                // SAFETY: RawMatrix indices are validated during `analyze`.
                // If the user modified RawMatrix unsafely after analysis, this could panic.
                // In production, use `get` or re-validate. Here assuming safe pipeline.
                let val = entry.val;
                let row = entry.row;
                let col = entry.col;
               
                // Using exact f64 arithmetic
                r[row] -= val * x[col];
            }

            // ================================================================
            // Step B: Check Convergence
            // ================================================================
           
            // Compute Infinity Norms (Max absolute value)
            let norm_r = r.iter().fold(0.0f64, |max, &v| max.max(v.abs()));
            let norm_x = x.iter().fold(0.0f64, |max, &v| max.max(v.abs()));

            // Y12M convergence check logic (simplified):
            // If relative residual is small enough, stop.
            // A common heuristic is machine epsilon or user tolerance.
            // Here we check if the correction would likely be negligible.
           
            // If the residual is effectively zero relative to the solution
            if norm_r <= 1e-14 * norm_x + 1e-20 {
                // Converged!
                return Ok(x);
            }

            // ================================================================
            // Step C: Solve for Correction A * dx = r
            // ================================================================
           
            // We use `solve` which modifies `r` in-place to become `dx`.
            // So we copy `r` to `dx` first.
            dx.copy_from_slice(&r);
           
            // This uses the cached L/U factors. Cheap operation.
            self.solve(&mut dx)?;

            // ================================================================
            // Step D: Update Solution x = x + dx
            // ================================================================
            let mut max_correction = 0.0;
            for i in 0..n {
                x[i] += dx[i];
                max_correction = max_correction.max(dx[i].abs());
            }

            // Check if correction is diminishing
            // If correction is huge relative to x, we might be diverging.
            if step > 2 && max_correction > norm_x {
                return Err(SolverError::RefinementDiverged);
            }
        }

        // If loop finishes without early return, we return the best effort.
        Ok(x)
    }
}