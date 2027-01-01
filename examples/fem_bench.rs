//! Standalone Rust f64 benchmark. No numerical library or benchmark framework.
//! cargo run --release --locked --example fem_bench -- [bcsstk01.mtx ...]
//! REPS=5, NRHS=8, DROP=default|legacy, DUMP_DIR=path (optional), NO_BARS=1 (optional)
//! REFINE=1 enables the original solver refinement routine.
use std::{
    env, fs,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use y12m_rust::{RawMatrix, SolverConfig};

fn market(path: &Path) -> RawMatrix {
    let data = fs::read_to_string(path).expect("read Matrix Market");
    let mut it = data.lines();
    let header = it.next().unwrap().to_ascii_lowercase();
    let symmetric = match header.trim() {
        "%%matrixmarket matrix coordinate real symmetric" => true,
        "%%matrixmarket matrix coordinate real general" => false,
        _ => panic!("expected real coordinate symmetric/general"),
    };
    let mut rows = it
        .map(str::trim)
        .filter(|s| !s.starts_with('%') && !s.is_empty());
    let dims: Vec<usize> = rows
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(dims.len(), 3);
    let n = dims[0];
    assert_eq!(n, dims[1]);
    let mut a = RawMatrix::new(n, n);
    for _ in 0..dims[2] {
        let mut parts = rows.next().unwrap().split_whitespace();
        let mut index = || {
            let k = parts.next().unwrap().parse::<usize>().unwrap();
            assert!((1..=n).contains(&k));
            k - 1
        };
        let (i, j) = (index(), index());
        let val = parts.next().unwrap().parse::<f64>().unwrap();
        assert!(val.is_finite() && parts.next().is_none());
        a.push(i, j, val);
        if symmetric && i != j {
            a.push(j, i, val);
        }
    }
    assert!(rows.next().is_none());
    a.entries.sort_by_key(|v| (v.row, v.col));
    a
}

// n unit axial elements, left end fixed. EA/h=1. Unit nodal masses M=I.
// sigma=2 puts the shift inside the spectrum; the last diagonal is -1.
fn bar(n: usize, sigma: f64) -> RawMatrix {
    let mut a = RawMatrix::new(n, n);
    for i in 0..n {
        if i > 0 {
            a.push(i, i - 1, -1.);
        }
        let d = if i + 1 == n { 1. } else { 2. } - sigma;
        if d != 0. {
            a.push(i, i, d);
        }
        if i + 1 < n {
            a.push(i, i + 1, -1.);
        }
    }
    a
}
fn mv(a: &RawMatrix, x: &[f64]) -> Vec<f64> {
    let mut b = vec![0.; a.nrows];
    for e in &a.entries {
        b[e.row] += e.val * x[e.col];
    }
    b
}
fn norm(x: &[f64]) -> f64 {
    x.iter()
        .map(|v| {
            if v.is_finite() {
                v.abs()
            } else {
                f64::INFINITY
            }
        })
        .fold(0., f64::max)
}
fn dist(x: &[f64], y: &[f64]) -> f64 {
    norm(&x.iter().zip(y).map(|(u, v)| u - v).collect::<Vec<_>>())
}
fn bench(name: &str, a: RawMatrix, reps: usize, nrhs: usize, c: &SolverConfig) {
    assert!(!name.contains([',', '\n', '\r']));
    let n = a.nrows;
    let mut rows = vec![0.; n];
    for e in &a.entries {
        rows[e.row] += e.val.abs();
    }
    let an = norm(&rows);
    let exact: Vec<Vec<f64>> = (0..nrhs)
        .map(|k| {
            (0..n)
                .map(|i| {
                    let t = ((i + 1) * (17 + 2 * k) + k * k + 3 * k) % 101;
                    (t as f64 - 50.) / 32.
                })
                .collect()
        })
        .collect();
    let loads: Vec<_> = exact.iter().map(|x| mv(&a, x)).collect();
    assert!(loads.iter().all(|b| norm(b) > 0. && norm(b).is_finite()));
    let refine = env::var("REFINE").as_deref() == Ok("1");
    for trial in 0..=reps {
        let input = a.clone();
        let start = Instant::now();
        let symbolic = input.analyze(c).expect("analyze");
        let ta = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let lu = symbolic.factorize(c).expect("factorize");
        let tf = start.elapsed().as_secs_f64() * 1e3;
        let mut sol = loads.clone();
        let start = Instant::now();
        for x in &mut sol {
            lu.solve(x, refine.then_some(&a), c).expect("solve");
        }
        let ts = start.elapsed().as_secs_f64() * 1e6 / nrhs as f64;
        if trial == 0 {
            continue;
        }
        let off = lu
            .perm_rows
            .indices
            .iter()
            .zip(&lu.perm_cols.indices)
            .filter(|(p, q)| p != q)
            .count();
        let stored = n + lu
            .l_matrix
            .iter()
            .chain(&lu.u_matrix)
            .map(Vec::len)
            .sum::<usize>();
        let mut err = 0f64;
        let mut eta = 0f64;
        let mut rel = 0f64;
        for ((x, b), truth) in sol.iter().zip(&loads).zip(&exact) {
            let rn = dist(&mv(&a, x), b);
            let denom = an * norm(x) + norm(b);
            err = err.max(dist(x, truth) / norm(truth));
            eta = eta.max(if denom.is_finite() {
                rn / denom
            } else {
                f64::INFINITY
            });
            rel = rel.max(rn / norm(b));
        }
        if let Some(dir) = env::var_os("DUMP_DIR").filter(|_| trial == 1) {
            fs::create_dir_all(&dir).unwrap();
            let mut out = BufWriter::new(
                fs::File::create(Path::new(&dir).join(format!("{name}.tsv"))).unwrap(),
            );
            for k in 0..nrhs {
                for i in 0..n {
                    writeln!(
                        out,
                        "{k}\t{i}\t{:.17e}\t{:.17e}\t{:.17e}",
                        exact[k][i], loads[k][i], sol[k][i]
                    )
                    .unwrap();
                }
            }
            out.flush().unwrap();
        }
        let nnz = a.entries.len();
        let fill = stored as f64 / nnz as f64;
        println!(
            "{name},{n},{nnz},{off},{stored},{fill:.5},{:e},{trial},{nrhs},{ta:.6},{tf:.6},{ts:.6},{err:.9e},{rel:.9e},{eta:.9e},{refine}",
            c.drop_tolerance
        );
    }
}
fn main() {
    let reps = env::var("REPS").unwrap_or("5".into()).parse().unwrap();
    let count = env::var("NRHS").unwrap_or("8".into()).parse().unwrap();
    assert!(reps > 0 && count > 0);
    let mut c = SolverConfig::default();
    match env::var("DROP").as_deref() {
        Ok("legacy") => c.drop_tolerance = 1e-12,
        Ok("default") | Err(_) => (),
        _ => panic!("DROP=default or legacy"),
    }
    println!(
        "case,n,nnz,off_diagonal,stored,fill,drop,trial,nrhs,analysis_ms,factor_ms,solve_us_per_rhs,forward_inf,relative_residual_inf,backward_inf,refine"
    );
    if env::var_os("NO_BARS").is_none() {
        for n in [256, 512, 1024, 2048, 4096] {
            bench(&format!("bar_{n}"), bar(n, 0.), reps, count, &c);
        }
        bench("shift_256", bar(256, 2.), reps, count, &c);
    }
    for arg in env::args_os().skip(1) {
        let path = Path::new(&arg);
        bench(
            path.file_stem().unwrap().to_str().unwrap(),
            market(path),
            reps,
            count,
            &c,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cantilever_unit_tip_force() {
        let c = SolverConfig::default();
        let a = bar(64, 0.);
        let lu = a.clone().analyze(&c).unwrap().factorize(&c).unwrap();
        let mut x = vec![0.; 64];
        x[63] = 1.;
        lu.solve(&mut x, None, &c).unwrap();
        // Exact solution x_i=i+1. Infinity condition number <= 4*n*(n+1)/2.
        let bound = 4. * 64. * 65. / 2. * f64::EPSILON;
        for (i, v) in x.iter().enumerate() {
            assert!((v / (i + 1) as f64 - 1.).abs() <= bound);
        }
    }
    #[test]
    fn indefinite_shift_multiple_loads() {
        let c = SolverConfig::default();
        let a = bar(256, 2.);
        let lu = a.clone().analyze(&c).unwrap().factorize(&c).unwrap();
        for k in [0, 127, 255] {
            let mut b = vec![0.; 256];
            b[k] = 1.;
            let mut x = b.clone();
            lu.solve(&mut x, None, &c).unwrap();
            assert_eq!(mv(&a, &x), b);
        }
    }
}
