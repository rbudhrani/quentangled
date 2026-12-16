use criterion::{Criterion, criterion_group, criterion_main};
use quentangled::{
    Circuit, GatePropsConfig, ReadoutErrorModel, ReadoutErrorRates, Simulator, SimulatorConfig,
};
use std::hint::black_box;
use std::time::Duration;

fn bench_speed(c: &mut Criterion) {
    let simulator = Simulator::default();
    let mut group = c.benchmark_group("quentangled_speed");

    // Lower sample size and measurement time to prevent 20-qubit
    // simulations from stalling your CI/CD pipeline.
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));

    // ---------------------------------------------------------
    // 1. The Baseline (10 Qubits, GHZ State)
    // Fits entirely in L1 CPU Cache. Tests Rust loop overhead.
    // ---------------------------------------------------------
    let mut circ_10 = Circuit::new(10);
    circ_10.h(0).unwrap();
    for i in 0..9 {
        circ_10.cnot(i, i + 1).unwrap();
    }
    group.bench_function("ghz_10_qubits_baseline", |b| {
        b.iter(|| simulator.execute(black_box(&circ_10), None).unwrap())
    });

    // ---------------------------------------------------------
    // 2. The Bandwidth Test (20 Qubits, GHZ State)
    // Exceeds CPU cache (~33 MB). Tests RAM memory throughput.
    // ---------------------------------------------------------
    let mut circ_20 = Circuit::new(20);
    circ_20.h(0).unwrap();
    for i in 0..19 {
        circ_20.cnot(i, i + 1).unwrap();
    }
    group.bench_function("ghz_20_qubits_bandwidth", |b| {
        b.iter(|| simulator.execute(black_box(&circ_20), None).unwrap())
    });

    // ---------------------------------------------------------
    // 3. Adjacent CNOT (20 Qubits)
    // Best-case cache locality for a 2-qubit bitwise operation.
    // ---------------------------------------------------------
    let mut circ_adj = Circuit::new(20);
    circ_adj.h(0).unwrap();
    circ_adj.cnot(0, 1).unwrap();
    group.bench_function("cnot_20_qubits_adjacent", |b| {
        b.iter(|| simulator.execute(black_box(&circ_adj), None).unwrap())
    });

    // ---------------------------------------------------------
    // 4. Distant CNOT (20 Qubits)
    // Worst-case cache locality. Forces massive memory strides.
    // ---------------------------------------------------------
    let mut circ_dist = Circuit::new(20);
    circ_dist.h(0).unwrap();
    circ_dist.cnot(0, 19).unwrap();
    group.bench_function("cnot_20_qubits_distant", |b| {
        b.iter(|| simulator.execute(black_box(&circ_dist), None).unwrap())
    });

    // Measure the cost of a configured Z error after each X gate, as in issue #17.
    let mut error_config = SimulatorConfig::default();
    error_config.engine.parallel_threshold = usize::MAX;
    error_config.gates.insert(
        "x".to_string(),
        GatePropsConfig {
            error_matrix: Some(vec![[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-1.0, 0.0]]),
            ..GatePropsConfig::default()
        },
    );
    let simulator_with_error = Simulator::new(error_config).unwrap();
    let mut circuit_with_error = Circuit::new(20);
    for qubit in 0..17 {
        circuit_with_error.x(qubit).unwrap();
    }
    group.bench_function("x_20_qubits_with_z_error", |b| {
        b.iter(|| {
            simulator_with_error
                .execute(black_box(&circuit_with_error), None)
                .unwrap()
        })
    });

    // Measure probability extraction after circuit execution with and without readout.
    let ghz_result = simulator.execute(&circ_20, None).unwrap().remove(0);
    let readout = ReadoutErrorModel {
        default_rates: ReadoutErrorRates {
            p_0_to_1: 0.02,
            p_1_to_0: 0.08,
        },
        ..ReadoutErrorModel::default()
    };
    group.bench_function("ghz_20_qubits_probabilities", |b| {
        b.iter(|| black_box(&ghz_result).probabilities())
    });
    group.bench_function("ghz_20_qubits_probabilities_with_readout", |b| {
        b.iter(|| {
            black_box(&ghz_result)
                .readout_probabilities(black_box(&readout))
                .unwrap()
        })
    });

    // Signal to Criterion that the group configuration is complete
    group.finish();
}

criterion_group!(benches, bench_speed);
criterion_main!(benches);
