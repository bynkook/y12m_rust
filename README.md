# Y12M-Rust: Modernizing a Legacy Sparse Linear Solver

> **A high-performance, memory-safe port of the classic FORTRAN Y12M library to Rust.**

## 1. Project Overview

**Y12M-Rust** is a direct port of the **Y12M** package, originally written in FORTRAN at the Regional Computing Centre at the University of Copenhagen. This library solves **Large and Sparse Systems of Linear Algebraic Equations** ($Ax = b$) using Gaussian elimination with Markowitz pivoting and Iterative Refinement.

* **Original Source:** [Netlib Y12M (y12m.tgz)](https://www.netlib.org/y12m/)
* **Primary Algorithm:** Gaussian Elimination with sparse matrix techniques.
* **Key Feature:** Iterative Refinement (`y12mfe`) is applied to minimize numerical error and improve solution accuracy.

This project aims to preserve the numerical stability of the original 1980s algorithm while leveraging Rust's **Type Safety**, **Zero-Cost Abstractions**, and **Modern Memory Management**.

---

## 2. Technical & Mathematical Philosophy

Converting 40-year-old FORTRAN code to Rust is not a line-by-line translation. It requires a fundamental paradigm shift.

### 🏗️ Architectural Transformation
| Feature | Original FORTRAN (Legacy) | Modern Rust (Y12M-Rust) |
| :--- | :--- | :--- |
| **Memory Model** | "God Arrays" (A, SNR, HA) managed manually. Complex in-place shuffling. | **Strict Ownership & Structs.** CSR/CSC formats are encapsulated in clear Types (`RawMatrix`, `Symbolic`, `LU`). |
| **Flow Control** | Heavy use of `GOTO` and `COMPUTED GOTO`. | **Structured Control Flow.** `Result<T, E>` for errors, `loop/break` for logic, `Iterators` for loops. |
| **Error Handling** | Integer flags (`IFAIL`, `IFLAG`). | **Rich Enum (`SolverError`).** Compile-time safety via `Result` propagation. |
| **Pivoting** | Manual doubly-linked lists inside integer arrays. | **`std::collections::BinaryHeap`.** Efficient $O(\log N)$ Markowitz pivot search. |

### ⚡ Performance & Optimization
* **Unsafe Optimization:** Critical "Hot Loops" (e.g., SpMV, Gaussian elimination) utilize `unsafe { get_unchecked }` to bypass bounds checking, achieving C/Fortran-level performance, but are strictly encapsulated within safe APIs with pre-loop assertions.
* **Mixed Precision:** Following the original `y12mfe` design, the **Iterative Refinement** step performs residual accumulation ($r = b - Ax$) using **`f64` precision** to prevent cancellation errors, even if storage strategies change.
* **Fill-in Management:** Replaced manual "Garbage Collection" (array compression) logic with Rust's dynamic `Vec` allocation, simplifying the codebase drastically while maintaining cache locality.

---

## 3. Project Structure

The project follows a **Type-State** architecture, where the output of one phase becomes the strict input of the next, preventing invalid state sequences at compile time.
```
src/
├── lib.rs              # Library exports and module management
├── types.rs            # [Foundation] Config, Error Enums, RawMatrix (Triplets)
├── analysis.rs         # [Phase 1: y12mbe] Symbolic Analysis (CSR/CSC construction)
├── factorization.rs    # [Phase 2: y12mce] Numeric Factorization (Gaussian Elim + Pivoting)
└── solve.rs            # [Phase 3: y12mde/mfe] Solving & Iterative Refinement
```

## 4. The Porting Journey: Dialog with Gemini

This project is a case study in LLM-Assisted Legacy Code Migration. The development process involved a structured dialogue to "build up" the optimal context before writing a single line of code.

Step 1: Concept & Strategy Alignment

    Q: "Compare FORTRAN vs. Rust variables and memory management."

    A: Established the strategy of mapping COMMON BLOCKS to Structs and replacing IMPLICIT types with explicit f64/usize.

    Q: "How to handle GOTO spaghetti code?"

    A: Decided to refactor state jumps into State Machines or simplified control flows, using match and loop.

Step 2: Architecture Design

    Q: "Analyze doc.txt and define the struct philosophy."

    A: We derived the Type-State Pattern:

        RawMatrix (Input) → analyze() → SymbolicStructure

        SymbolicStructure → factorize() → LuDecomposition

        LuDecomposition → solve()

Step 3: Iterative Prompt Engineering

    We analyzed each FORTRAN source file (y12mbe.f, y12mce.f, etc.) individually.

    We identified specific legacy patterns (e.g., "In-place array shifting") and defined explicit "Rust Action Items" (e.g., "Use Vec::sort instead").

    This culminated in the creation of Master Prompt v1.0.

Step 4: Implementation & Integration

    Generated code module by module.

    Refined the solve API to unify Standard Solve and Iterative Refinement into a single, elegant interface using Option<&RawMatrix>.

    Finalized with an integration test replicating a known 4x4 system scenario.

## 5. The Master Prompt (v1.0)

This is the actual prompt used to generate the core logic of this library. It encapsulates all the architectural decisions and constraints derived during the analysis phase.
```
# Role Definition
You are a Principal Rust Engineer and Numerical Analyst specializing in High-Performance Computing (HPC). Your mission is to port the legacy FORTRAN "Y12M" Sparse Linear Solver package into a production-grade, safe, and highly optimized Rust library.

# Core Philosophy: "Safety, Speed, and Explicit Semantics"
We transform FORTRAN's "God Arrays" (in-place mutation, implicit logic) into Rust's **Type-State Pattern** (strict ownership, explicit lifecycle). The goal is to surpass the original performance using `Vec` and `Unsafe` optimizations while guaranteeing memory safety.

# Technical Guidelines (STRICTLY FOLLOW)

## 1. Project Architecture (Type-State Pipeline)
Implement the following structs to enforce the logical flow:
1.  **`SolverConfig`**: Holds immutable parameters (`drop_tolerance`, `stability_factor`, `max_refinement_steps`). Maps from `AFLAG`/`IFLAG`.
2.  **`RawMatrix`**: Stores the initial `(row, col, val)` triplets. Must support `.clone()` for iterative refinement.
3.  **`SymbolicStructure`**: Output of `analyze()`. Holds CSR/CSC topology and permutations ($P, Q$).
4.  **`LuDecomposition`**: Output of `factorize()`. Holds $L$ and $U$ matrices. Provides `solve()`.
5.  **`SolverError`**: Rich enum mapping all `IFAIL` codes (e.g., `SingularMatrix`, `Diverged`).

## 2. Memory & Algorithm Strategy
- **Data Structures**:
  - Replace manual linked-lists in arrays (`HA`) with **Rust `Vec`** and **`BinaryHeap`** (for Markowitz pivot search).
  - Use **CSR (Compressed Sparse Row)** format for efficient arithmetic.
- **Garbage Collection**:
  - **DELETE** all manual "garbage collection" loops found in `y12mce`. Rely entirely on `Vec::push` and `Vec::reserve` for dynamic fill-ins.
- **Iterative Refinement (`y12mfe` logic)**:
  - Implement a method `solve_with_refinement(&self, rhs: &[f64], original_matrix: &RawMatrix)`.
  - **Precision Rule**: Even if the solver uses `f32`, the residual calculation $r = b - Ax$ **MUST** use `f64` accumulation to prevent cancellation errors, as per the original documentation.

## 3. Implementation Details
- **Hot Loops (Optimization)**:
  - Inside factorization and substitution loops, use `unsafe { get_unchecked }` *only after* asserting bounds at the loop start.
  - Mark these blocks clearly with `// SAFETY: ...` comments.
- **Indices**: strictly convert 1-based Fortran indices to 0-based Rust indices at the API boundary.
- **Permutations**: Implement explicit `apply_p` and `apply_q` methods for row/column swaps.

## 4. Output Requirements
Generate the code in the following order:
1.  **Module `types`**: `SolverConfig`, `SolverError`, and basic structs.
2.  **Module `analysis`**: `RawMatrix::analyze` logic (replaces `y12mbe`).
3.  **Module `factorization`**: `SymbolicStructure::factorize` logic (replaces `y12mce`).
4.  **Module `solve`**: `LuDecomposition::solve` and refinement logic (replaces `y12mde` & `y12mfe`).

# Input Context
I have provided the full source code of Y12M (y12mbe, y12mce, y12mde, y12mfe).
```
💡 Why this prompt works?

    Role Definition: Sets the persona ("Principal Rust Engineer"), ensuring idiomatic code output.

    Explicit Mappings: Clearly maps FORTRAN concepts (HA, IFAIL) to Rust equivalents (Vec, Result), reducing hallucination.

    Forbidden Patterns: Explicitly bans "manual garbage collection" and "linked-lists in arrays," preventing the LLM from simply translating bad legacy patterns.

    Performance Constraints: Mandates f64 accumulation and unsafe optimizations where necessary.

## 6. How to Run
    
    cargo build --release

Test: Run the integration suite to verify the solver against a known system.

    cargo test -- --nocapture
