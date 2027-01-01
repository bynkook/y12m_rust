use y12m_rust::{RawMatrix, SolverConfig, SolverError};
fn matrix(vals: [f64; 4]) -> RawMatrix {
    let mut a = RawMatrix::new(2, 2);
    for (k, x) in vals.into_iter().enumerate() {
        if x != 0. {
            a.push(k / 2, k % 2, x);
        }
    }
    a
}
#[test]
fn scale_and_multiplier() {
    let a = matrix([1e14, 1., 1., 1.]);
    let mut c = SolverConfig::default();
    assert!(matches!(
        a.clone().analyze(&c).unwrap().factorize(&c),
        Err(SolverError::SingularMatrix { .. })
    ));
    // Deliberately permit the small relative pivot in this high-contrast system.
    c.abs_pivot_tol = 0.;
    c.drop_tolerance = 1e-12;
    let lu = a.analyze(&c).unwrap().factorize(&c).unwrap();
    let mut b = [1e14 + 2., 3.];
    lu.solve(&mut b, None, &c).unwrap();
    assert_eq!(b, [1., 2.]);
}
#[test]
fn invalid_input() {
    let mut c = SolverConfig::default();
    assert_eq!(
        RawMatrix::new(2, 3).analyze(&c).unwrap_err(),
        SolverError::DimensionMismatch
    );
    assert_eq!(
        matrix([1., f64::NAN, 0., 1.]).analyze(&c).unwrap_err(),
        SolverError::NonFinite
    );
    c.drop_tolerance = -1.;
    assert_eq!(
        matrix([1., 0., 0., 1.])
            .analyze(&c)
            .unwrap()
            .factorize(&c)
            .unwrap_err(),
        SolverError::InvalidConfig
    );
}
#[test]
fn growth() {
    let c = SolverConfig {
        growth_limit: 1.,
        ..Default::default()
    };
    assert!(matches!(
        matrix([1., 1., 1., -1.]).analyze(&c).unwrap().factorize(&c),
        Err(SolverError::UnstableComputations { .. })
    ));
}
#[test]
fn refinement_status() {
    let c = SolverConfig {
        max_refinement_steps: 1,
        ..Default::default()
    };
    let a = matrix([1., 0., 0., 1.]);
    let mut lu = a.clone().analyze(&c).unwrap().factorize(&c).unwrap();
    lu.diag_pivots[0] = 2.;
    assert_eq!(
        lu.solve(&mut [1., 2.], Some(&a), &c),
        Err(SolverError::RefinementDiverged)
    );
    assert_eq!(
        lu.solve(&mut [f64::INFINITY, 2.], None, &c),
        Err(SolverError::NonFinite)
    );
    assert_eq!(
        lu.solve(&mut [1., 2.], Some(&RawMatrix::new(2, 3)), &c),
        Err(SolverError::DimensionMismatch)
    );
}
