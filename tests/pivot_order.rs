use y12m_rust::{RawMatrix, SolverConfig, factorization::LuDecomposition, types::Permutation};

fn raw<const N: usize>(a: &[[f64; N]; N]) -> RawMatrix {
    let mut m = RawMatrix::new(N, N);
    for (i, row) in a.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                m.push(i, j, v);
            }
        }
    }
    m
}
fn factor<const N: usize>(a: &[[f64; N]; N]) -> LuDecomposition {
    let c = SolverConfig::default();
    raw(a).analyze(&c).unwrap().factorize(&c).unwrap()
}
fn check_solve<const N: usize>(lu: &LuDecomposition, a: &[[f64; N]; N], x: [f64; N], refine: bool) {
    let b = a.map(|r| r.iter().zip(x).map(|(v, t)| v * t).sum::<f64>());
    let mut y = b;
    let m = raw(a);
    lu.solve(&mut y, refine.then_some(&m), &SolverConfig::default())
        .unwrap();
    let r: [f64; N] =
        std::array::from_fn(|i| b[i] - a[i].iter().zip(y).map(|(v, t)| v * t).sum::<f64>());
    // Small, well-scaled integer systems. Bound is solely a regression assertion.
    let bound = 128.0 * N as f64 * f64::EPSILON;
    assert!(
        y.iter().zip(x).all(|(v, t)| (v - t).abs() <= bound)
            && r.iter().all(|v| v.abs() <= 32.0 * bound),
        "p={:?} q={:?} b={b:?} expected={x:?} got={y:?} b-Ax={r:?}",
        lu.perm_rows.indices,
        lu.perm_cols.indices
    );
}

#[test]
fn permutation_api_is_scatter_then_gather() {
    let p = Permutation::new(vec![1, 2, 0]);
    let mut a = [10, 20, 30];
    p.apply_to_slice(&mut a);
    assert_eq!(a, [30, 10, 20]);
    p.apply_inverse_to_slice(&mut a);
    assert_eq!(a, [10, 20, 30]);
    assert_eq!(p.inverse().indices, [2, 0, 1]);
}

#[test]
fn u_only_column_swap() {
    let a = [[1., 4.], [2., 1.]];
    let lu = factor(&a);
    assert_eq!(lu.perm_rows.indices, [0, 1]);
    assert_eq!(lu.perm_cols.indices, [1, 0]);
    println!("U={:?}", lu.u_matrix);
    check_solve(&lu, &a, [1., 2.], false);
    assert_eq!(lu.u_matrix[0], [(1, 1.)]);
}

#[test]
fn l_only_row_swap() {
    let a = [[1., 2.], [4., 0.]];
    let lu = factor(&a);
    assert_eq!(lu.perm_rows.indices, [1, 0]);
    assert_eq!(lu.perm_cols.indices, [0, 1]);
    println!("L={:?}", lu.l_matrix);
    check_solve(&lu, &a, [1., 2.], false);
    assert_eq!(lu.l_matrix[1], [(0, 0.25)]);
}

#[test]
fn column_cycle_without_triangular_entries() {
    let a = [[0., 2., 0.], [0., 0., 3.], [4., 0., 0.]];
    let lu = factor(&a);
    assert_eq!(lu.perm_rows.indices, [0, 1, 2]);
    assert_eq!(lu.perm_cols.indices, [1, 2, 0]);
    check_solve(&lu, &a, [1., 2., 3.], false);
}

#[test]
fn row_cycle_isolated_from_pivot_selection() {
    // A[p,:] = diag(2,3,4). Construct factors directly to isolate RHS gathering.
    let a = [[0., 0., 4.], [2., 0., 0.], [0., 3., 0.]];
    let lu = LuDecomposition {
        nrows: 3,
        ncols: 3,
        l_matrix: vec![vec![]; 3],
        u_matrix: vec![vec![]; 3],
        diag_pivots: vec![2., 3., 4.],
        perm_rows: Permutation::new(vec![1, 2, 0]),
        perm_cols: Permutation::identity(3),
    };
    check_solve(&lu, &a, [1., 2., 3.], false);
}

#[test]
fn actual_row_cycle_reused_lu_with_and_without_refinement() {
    let a = [[2., 1., 4.], [4., 0., 0.], [0., 3., 0.]];
    let lu = factor(&a);
    assert_eq!(lu.perm_rows.indices, [1, 2, 0]);
    assert_eq!(lu.perm_cols.indices, [0, 1, 2]);
    for x in [[1., 2., 3.], [-2., 4., -1.]] {
        for refine in [false, true] {
            check_solve(&lu, &a, x, refine);
        }
    }
}

fn orders() -> Vec<[usize; 4]> {
    let mut v = vec![];
    for i in 0..256usize {
        let p = std::array::from_fn(|k| (i >> (2 * k)) & 3);
        let mut s = p;
        s.sort_unstable();
        if s == [0, 1, 2, 3] {
            v.push(p);
        }
    }
    assert_eq!(v.len(), 24);
    v
}

#[test]
fn independent_permutations_factor_identity_and_solution() {
    let base = [
        [8., 1., 0., 2.],
        [1., 9., -1., 0.],
        [0., -1., 7., 0.],
        [2., 0., 0., 6.],
    ];
    let orders = orders();
    let mut bad_tri = 0;
    let mut bad_lu = 0;
    let mut bad_x = 0;
    for r in &orders {
        for c in &orders {
            let a = r.map(|i| c.map(|j| base[i][j]));
            let lu = factor(&a);
            let (p, q) = (&lu.perm_rows.indices, &lu.perm_cols.indices);
            let mut l = [[0.; 4]; 4];
            let mut u = l;
            let mut tri = true;
            for i in 0..4 {
                l[i][i] = 1.;
                u[i][i] = lu.diag_pivots[i];
                for &(j, v) in &lu.l_matrix[i] {
                    tri &= j < i;
                    l[i][j] += v;
                }
                for &(j, v) in &lu.u_matrix[i] {
                    tri &= j > i;
                    u[i][j] += v;
                }
            }
            let tol = 512. * f64::EPSILON;
            let mut identity = true;
            for i in 0..4 {
                for j in 0..4 {
                    let v = (0..4).map(|k| l[i][k] * u[k][j]).sum::<f64>();
                    identity &= (v - a[p[i]][q[j]]).abs() <= tol;
                }
            }
            let x = [1., -2., 3., -4.];
            let mut b = a.map(|row| row.iter().zip(x).map(|(v, t)| v * t).sum::<f64>());
            lu.solve(&mut b, None, &SolverConfig::default()).unwrap();
            bad_tri += usize::from(!tri);
            bad_lu += usize::from(!identity);
            bad_x += usize::from(!b.iter().zip(x).all(|(v, t)| (v - t).abs() <= tol));
        }
    }
    println!("576 cases: bad_triangle={bad_tri}, bad_LU={bad_lu}, bad_solution={bad_x}");
    assert_eq!((bad_tri, bad_lu, bad_x), (0, 0, 0));
}
