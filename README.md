# Quentangled

[![CI](https://github.com/rbudhrani/quentangled/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rbudhrani/quentangled/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/quentangled.svg?cacheSeconds=300)](https://crates.io/crates/quentangled)
[![Documentation](https://docs.rs/quentangled/badge.svg)](https://docs.rs/quentangled)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**A Quantum Circuit Simulator.**

Quentangled is a quantum circuit simulator capable of constructing quantum circuits, and executing them using a high-performance mathematical backend.
Instead of using vector matrix multiplications, `quentangled` uses a system of 2 vectors. The vectors contain the probability amplitudes of the quantum state.
A 6 qubit quantum state is represented with a $2^6 = 64$ length vector, for example.
The gates execute their logic and replace the probability amplitude in the affected locations using a second buffer vector.
This results in a simulator with a smaller memory footprint than a vector/matrix simulator.

## 📊 Benchmarks

### Memory profile
Using `dhat` and the example script `examples/twenty_qubits.rs`, the memory footprint of creating a quantum circuit with 20 qubits is 32 MiB.
Each probability amplitude is represented using 16 bytes (8 bytes for the real part and 8 for the imaginery).
20 qubits result in 1,048,576 states.
Therefore 20 qubits take up $1,048,576 * 16$ bytes = 16,777,216 bytes.
Quentangled uses a buffer vector as well, which takes up another 16,777,216 bytes.
In total, 20 qubits take up 33,554,432 bytes = 32 MiB
This can be generalised for `n` qubits:

$m = 16 * 2 * 2^n = 2^{(n + 5)}$

Of course the simulator itself has overhead, but the memory footprint is dicated by the number of qubits.

### Speed
The benchmarks in `benches` can be run using
```zsh
cargo bench
```
Each bench serves a different purpose:
- `threads_bench`: Creates a circuit to make the GHZ state. The simulator is then swept from 10 to 20 qubits. For each of those runs, it does a sequential run and parallel run. The sweep compares the parallel and sequential run to figure out when it is more beneficial to switch to parallelism.
- `chunk_bench`: Runs the simulator using parallelism enabled for 20 qubits. It sweeps for the chunk size that is passed to each thread.
- `speed_bench`: Measures circuit execution and compares probability extraction with and without readout error on a completed 20-qubit GHZ result.

## 🚀 Installation

Quentangled is a Rust library and does not provide a standalone executable. New GitHub releases are published to crates.io by the release workflow. For versions not yet available there, add the Git dependency to your `Cargo.toml`:

```toml
[dependencies]
quentangled = { git = "https://github.com/rbudhrani/quentangled"}
```

GitHub provides source archives for each [release](../../releases). To build the library locally, clone the repository and run:

```sh
git clone https://github.com/rbudhrani/quentangled.git
cd quentangled
cargo build --release -p quentangled
```

## 💻 Usage
Quentangled allows the user to setup certain configuration parameters. These fall under 3 categories:
1. Engine related parameters
2. Gate related parameters
3. State preparation error probabilities

These parameters can be provided in a TOML file called `quentangled.toml`. An example file is shown below:
```toml
[engine]
parallel_threshold = 16384

[gates.x]
time_ns = 25.0
rot_angle_err_rad = 0.2

[gates.cnot]
time_ns = 150.0
```

For each configured gate, choose one error model: the existing `rot_angle_err_rad`
setting, or an explicit unitary `error_matrix`. Do not set both. For example, an
explicit single-qubit error matrix can be configured as:

```toml
[gates.x]
error_matrix = [
  [1.0, 0.0], [0.0, 0.0],
  [0.0, 0.0], [-1.0, 0.0],
]
```

Each pair is `[real, imaginary]`; elements are flattened in row-major order. A
single-qubit matrix has 4 complex elements. Two-qubit gates (`cnot`, `cz`, and
`swap`) accept a full 4x4 error matrix containing 16 complex elements. For a
two-qubit gate, matrix basis order is `|q_first q_second>`, following the order
of the gate's qubit operands. For example, a SWAP error after CNOT can be
specified with:

```toml
[gates.cnot]
error_matrix = [
  [1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
  [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0],
  [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0],
  [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0],
]
```

The configured error matrix is applied after the ideal gate, so the effective operation is `error_matrix * gate_matrix`. Configuration loading rejects matrices of the wrong size, non-finite or non-unitary matrices, and settings that specify both error models. These matrices model coherent unitary errors; stochastic noise channels are not represented. A configured matrix under `[gates.unitary]` is applied after each custom single-qubit unitary operation.
The optional error matrix passed to `Circuit::unitary` remains available; if both are supplied, the simulator-configured matrix is applied last. An angle error is undefined for an arbitrary custom unitary and is rejected.

Load the configuration into a simulator instance. Settings belong to that instance, so separate simulators can use different configurations without affecting one another:

```rust
use quentangled::{Circuit, Simulator, SimulatorConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let config = SimulatorConfig::from_file("quentangled.toml")?;
  let simulator = Simulator::new(config).expect("valid simulator config");

  let mut circuit = Circuit::new(2);
  circuit.h(0)?.cnot(0, 1)?;
  let results = simulator.execute(&circuit, None)?;

  println!("{:?}", results[0].probabilities());
  Ok(())
}
```

`Simulator::execute` returns a `Vec<SimulationResult>` with one unaveraged
result for each non-zero-probability state preparation error assignment. With
the default probabilities, that is one result with no errors. Each result
provides amplitude and probability accessors; the state-vector backend remains
an implementation detail.
Missing settings use the defaults defined by `quentangled`.
Unknown configuration keys are rejected during TOML parsing.
Gate names in TOML are case-insensitive; unknown names are rejected during configuration loading.

To start from independent single-qubit states, pass one pair of complex
amplitudes `(amplitude_0, amplitude_1)` per qubit:

```rust
use quentangled::{Circuit, Complex64, Simulator};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let simulator = Simulator::default();

    let plus = Complex64::new(1.0 / 2.0_f64.sqrt(), 0.0);
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let input = [(plus, plus), (one, zero)];

    let mut circuit = Circuit::new(2);
    circuit.cnot(0, 1)?;
    let results = simulator.execute(&circuit, Some(&input))?;
    let state = &results[0];

    println!("Amplitudes: {:?}", state.amplitudes());
    println!("Probabilities: {:?}", state.probabilities());
    Ok(())
}
```

Each pair must be normalised. This input format describes product states, not
entangled states. Use `None` to start in the default `|0...0>` state.

### State preparation errors

State preparation errors can be enumerated independently for each qubit. Set default probabilities for no error, an X error, and a Z error in the simulator configuration; they must be finite probabilities in `[0, 1]` and sum to `1`. Use `qubits` tables to override the probabilities for a zero-based qubit index. Qubits without an override use the defaults:

```toml
[state_prep_error]
p = 0.8
p_x = 0.1
p_z = 0.1

[state_prep_error.qubits."0"]
p = 0.7
p_x = 0.2
p_z = 0.1

[state_prep_error.qubits."1"]
p = 0.7
p_x = 0.2
p_z = 0.1
```

`execute` runs the circuit once for every non-zero-probability assignment.
Each returned `SimulationResult` contains one unaveraged outcome, its per-qubit assignment via `state_prep_errors()`, and the assignment probability via `state_prep_error_probability()`.
With the two-qubit settings above, each qubit has three nonzero choices, so the simulator returns `3 × 3 = 9` results.
This Bell circuit prints each error assignment, its weight, and its amplitude vector:

```rust
use quentangled::{Circuit, Simulator, SimulatorConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = SimulatorConfig::from_file("quentangled.toml")?;
    let simulator = Simulator::new(config)?;
    let mut circuit = Circuit::new(2);
    circuit.h(0)?.cnot(0, 1)?;

    let results = simulator.execute(&circuit, None)?;
    assert_eq!(results.len(), 9);

    for result in results {
        println!(
            "Errors: {:?}, assignment probability: {}",
            result.state_prep_errors(),
            result.state_prep_error_probability()
        );
        println!("Amplitudes: {:?}", result.amplitudes());
    }

    Ok(())
}
```

### Readout errors

Use `SimulationResult::readout_probabilities(&model)` to compute the fulldistribution of recorded bitstrings after a circuit run. 
The model applies independent assignment errors to each qubit. 
Set `p_0_to_1` for the probability of reporting a `1` when the ideal outcome is `0`, and `p_1_to_0` for the reverse.
Both rates must be finite and in `[0, 1]`.

Pass a `ReadoutErrorModel` when you request observed probabilities. 
Qubits use the default rates unless you supply an override for their zero-based index.
The output uses the same ordering as `probabilities()`, with qubit 0 as the least significant bit.

```rust
use quentangled::{Circuit, ReadoutErrorModel, ReadoutErrorRates, Simulator};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut circuit = Circuit::new(2);
    circuit.h(0)?.cnot(0, 1)?;
    let results = Simulator::default().execute(&circuit, None)?;

    let mut model = ReadoutErrorModel {
        default_rates: ReadoutErrorRates {
            p_0_to_1: 0.02,
            p_1_to_0: 0.08,
        },
        ..ReadoutErrorModel::default()
    };
    model.qubits.insert(
        1,
        ReadoutErrorRates {
            p_0_to_1: 0.04,
            p_1_to_0: 0.10,
        },
    );

    let result = &results[0];
    println!("Before readout error {:?}", result.probabilities());
    println!("Observed {:?}", result.readout_probabilities(&model)?);
    Ok(())
}
```

With state preparation errors enabled, each observed distribution is conditional on its result's preparation assignment. 
To combine branches, sum their observed distributions weighted by `state_prep_error_probability()`.

To compare the cost of extracting probabilities before and after readout error, run the two benchmarks on a precomputed 20-qubit GHZ result.

```sh
cargo bench --bench speed_bench -- ghz_20_qubits_probabilities
```

### Engine parameters
The 2 parameters that can be set here are:
1. `parallel_threshold`: The minimum number of state-vector elements before single-qubit gates use parallel execution.
2. `chunk_size`: The number of state-vector elements grouped into each parallel task.

You may run the benchmarks in `benches` to tune them for your machine.

### Gate related parameters
The parameters that can be set here are:
1. `rot_angle_err_rad`: The rotation angle error of a quantum gate in radians.
2. `error_matrix`: An optional row-major unitary error matrix, with each complex element given as `[real, imaginary]`. It replaces `rot_angle_err_rad`; the two error settings are mutually exclusive.
3. `time_ns`: The time taken for a gate to execute in nanoseconds.

Gate error settings can be set for each supported gate. Single-qubit gates use
2x2 error matrices; two-qubit gates use full 4x4 matrices.

## 🛠️ Contributing
To contribute to this project, please open an issue and then create a pull request from it. To trigger the automated release job of the pipeline, the commits in the `main` branch must follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). `release-please` parses commits using this specification and then decides whether the MAJOR, MINOR or PATCH version should be updated and updates the `CHANGELOG` using the commits as descriptions, so the commit message is very important. Before merging the PR ensure that the squashed commit message follows the conventional commit convention. `release-please` opens up a release pull request that is updated with the latest commits in `main`. Once this pull request is merged, a new tag is created along with a corresponding GitHub release.

The release workflow publishes each newly created release to crates.io. Configure the repository secret `CARGO_REGISTRY_TOKEN` with a crates.io API token that has permission to publish this crate.

The following commits will result in a version bump:
1. **fix:** a commit of the _type_ `fix` patches a bug in your codebase (this correlates with [`PATCH`](http://semver.org/#summary) in Semantic Versioning).
2. **feat:** a commit of the _type_ `feat` introduces a new feature to the codebase (this correlates with [`MINOR`](http://semver.org/#summary) in Semantic Versioning).
3. **BREAKING CHANGE:** a commit that has a footer `BREAKING CHANGE:`, or appends a `!` after the type/scope, introduces a breaking API change (correlating with [`MAJOR`](http://semver.org/#summary) in Semantic Versioning).
A BREAKING CHANGE can be part of commits of any _type_.
4. _types_ other than `fix:` and `feat:` are allowed, for example [@commitlint/config-conventional](https://github.com/conventional-changelog/commitlint/tree/master/%40commitlint/config-conventional) (based on the [Angular convention](https://github.com/angular/angular/blob/22b96b9/CONTRIBUTING.md#-commit-message-guidelines)) recommends `build:`, `chore:`,
  `ci:`, `docs:`, `style:`, `refactor:`, `perf:`, `test:`, and others..
5. _footers_ other than `BREAKING CHANGE: <description>` may be provided and follow a convention similar to
  [git trailer format](https://git-scm.com/docs/git-interpret-trailers).

Additional types are not mandated by the Conventional Commits specification, and have no implicit effect in Semantic Versioning (unless they include a BREAKING CHANGE).