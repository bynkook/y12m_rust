// Re-export modules to be accessible publicly
pub mod types;
pub mod analysis;
pub mod factorization;
pub mod solve;

// Re-export primary structs for easier access
pub use types::{RawMatrix, SolverConfig, SolverError, PivotStrategy};