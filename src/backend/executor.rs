//! Executes quantum circuits by mapping abstract gates to physical matrices.
//!
//! The executor acts as the bridge between the logical representation of a quantum
//! circuit (defined in the core crate) and the mathematical simulation engine.
//! It translates instructions into linear algebra operations.

use super::readout::{self, ReadoutError, ReadoutErrorModel};
use super::state_vector::StateVector;
use crate::backend::gate_matrices::GateMatrixRegistry;
use crate::core::circuit::Circuit;
use crate::core::config::{ConfigError, SimulatorConfig, StatePrepErrorProbabilities};
use crate::core::gate::Gate;
use crate::core::operation::Operation;
use num_complex::Complex64;

/// Public output from a circuit simulation, without exposing backend storage.
#[derive(Debug, Clone)]
pub struct SimulationResult {
    num_qubits: usize,
    pub(crate) amplitudes: Vec<Complex64>,
    state_prep_errors: Vec<StatePrepError>,
    state_prep_error_probability: f64,
}

impl SimulationResult {
    /// Converts the internal state vector into the public simulation result.
    ///
    /// # Arguments
    /// * `state` - The completed backend state produced by executing a circuit.
    /// * `state_prep_errors` - One preparation error choice per qubit, ordered by qubit index.
    /// * `state_prep_error_probability` - The probability of this error assignment.
    ///
    /// # Returns
    /// The final state amplitudes, qubit count, and state preparation metadata.
    ///
    /// # Errors
    /// Returns [`SimulationError::AllocationFailed`] if storage for the per-qubit
    /// preparation errors cannot be reserved.
    fn from_state_vector(
        state: StateVector,
        state_prep_errors: &[StatePrepError],
        state_prep_error_probability: f64,
    ) -> Result<Self, SimulationError> {
        let (num_qubits, amplitudes) = state.into_parts();
        let mut errors = Vec::new();
        errors
            .try_reserve_exact(state_prep_errors.len())
            .map_err(|_| SimulationError::AllocationFailed { num_qubits })?;
        errors.extend_from_slice(state_prep_errors);
        Ok(Self {
            num_qubits,
            amplitudes,
            state_prep_errors: errors,
            state_prep_error_probability,
        })
    }

    /// Returns the number of qubits represented by this result.
    ///
    /// # Returns
    /// The number of qubits in the simulated circuit.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the complex amplitude for each computational-basis state.
    ///
    /// Amplitude at index `i` corresponds to basis state `|i>` under the simulator's
    /// little-endian qubit-index convention.
    ///
    /// # Returns
    /// A slice containing one complex amplitude for each computational-basis state.
    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amplitudes
    }

    /// Returns the probability of measuring each computational-basis state.
    ///
    /// Each value is the squared magnitude of the corresponding amplitude.
    ///
    /// # Returns
    /// A vector whose element at each index is the probability of measuring that basis state.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amplitudes
            .iter()
            .map(|amplitude| amplitude.norm_sqr())
            .collect()
    }

    /// Returns the full distribution of recorded outcomes after terminal readout error.
    ///
    /// Readout errors act independently on the qubits, using the same little-endian
    /// indices as [`Self::probabilities`]. The distribution is conditional on this
    /// result's state preparation assignment.
    ///
    /// ```
    /// use quentangled::{Circuit, ReadoutErrorModel, ReadoutErrorRates, Simulator};
    ///
    /// let results = Simulator::default().execute(&Circuit::new(1), None)?;
    /// let model = ReadoutErrorModel {
    ///     default_rates: ReadoutErrorRates {
    ///         p_0_to_1: 0.02,
    ///         p_1_to_0: 0.08,
    ///     },
    ///     ..ReadoutErrorModel::default()
    /// };
    /// assert_eq!(results[0].readout_probabilities(&model)?, [0.98, 0.02]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// Returns a [`ReadoutError`] for invalid rates or an out-of-range override.
    pub fn readout_probabilities(
        &self,
        model: &ReadoutErrorModel,
    ) -> Result<Vec<f64>, ReadoutError> {
        let passes = model.passes(self.num_qubits)?;
        let mut probabilities = self.probabilities();
        readout::apply(&mut probabilities, &passes);
        Ok(probabilities)
    }

    /// Returns the probability of measuring one computational-basis state.
    ///
    /// The probability is the squared magnitude of that state's amplitude. Basis-state
    /// indices use the simulator's little-endian qubit-index convention.
    ///
    /// # Arguments
    /// * `basis_state` - The integer index of the computational-basis state.
    ///
    /// # Returns
    /// `Some(probability)` if `basis_state` is in the range `0..2^num_qubits`, or
    /// `None` if the index is outside the result's state space.
    pub fn probability(&self, basis_state: usize) -> Option<f64> {
        self.amplitudes
            .get(basis_state)
            .map(|amplitude| amplitude.norm_sqr())
    }

    /// Returns the per-qubit state preparation errors for this result.
    ///
    /// The slice contains one entry for each qubit in the circuit.
    pub fn state_prep_errors(&self) -> &[StatePrepError] {
        &self.state_prep_errors
    }

    /// Returns the probability of this state preparation error assignment.
    pub fn state_prep_error_probability(&self) -> f64 {
        self.state_prep_error_probability
    }
}

/// A state preparation operation selected for one qubit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatePrepError {
    /// Prepare the qubit without an error.
    NoError,
    /// Apply a Pauli-X error before circuit execution.
    X,
    /// Apply a Pauli-Z error before circuit execution.
    Z,
}

/// An error encountered while preparing or executing a circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimulationError {
    /// The number of per-qubit input states does not match the circuit width.
    InitialStateQubitCountMismatch {
        /// The number of input states required by the circuit.
        expected: usize,
        /// The number of input states supplied.
        actual: usize,
    },
    /// An input qubit state contains non-finite amplitudes or is not normalised.
    InvalidInitialQubitState {
        /// The index of the invalid qubit state.
        qubit: usize,
    },
    /// The circuit's state vector exceeds the platform's allocation limits.
    StateVectorSizeOverflow {
        /// The number of qubits requested.
        num_qubits: usize,
    },
    /// Memory for simulation state or results could not be reserved.
    AllocationFailed {
        /// The number of qubits requested.
        num_qubits: usize,
    },
    /// The number of state preparation error permutations overflows `usize`.
    StatePrepPermutationCountOverflow,
    /// A state preparation override references a qubit outside the circuit.
    StatePrepErrorQubitOutOfRange {
        /// The configured qubit index.
        qubit: usize,
        /// The number of qubits in the circuit.
        num_qubits: usize,
    },
}

impl std::fmt::Display for SimulationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InitialStateQubitCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} single-qubit initial states, got {actual}"
            ),
            Self::InvalidInitialQubitState { qubit } => write!(
                formatter,
                "initial state for qubit {qubit} must have finite, normalised amplitudes"
            ),
            Self::StateVectorSizeOverflow { num_qubits } => write!(
                formatter,
                "the state vector for a {num_qubits}-qubit circuit exceeds the platform's size limits"
            ),
            Self::AllocationFailed { num_qubits } => write!(
                formatter,
                "could not reserve memory for a {num_qubits}-qubit simulation"
            ),
            Self::StatePrepPermutationCountOverflow => write!(
                formatter,
                "state preparation error permutation count overflows the platform size"
            ),
            Self::StatePrepErrorQubitOutOfRange { qubit, num_qubits } => write!(
                formatter,
                "state preparation error configuration references qubit {qubit}, but the circuit has {num_qubits} qubits"
            ),
        }
    }
}

impl std::error::Error for SimulationError {}

/// A quantum circuit simulator with configuration isolated to this instance.
#[derive(Debug, Clone)]
pub struct Simulator {
    config: SimulatorConfig,
    gates: GateMatrixRegistry,
}

impl Simulator {
    /// Creates a simulator using the supplied configuration.
    ///
    /// # Arguments
    /// * `config` - Per-instance engine and gate settings.
    ///
    /// # Returns
    /// A simulator initialised with the validated configuration.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any engine or gate setting is invalid.
    pub fn new(config: SimulatorConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let gates = GateMatrixRegistry::from_config(&config);
        Ok(Self { config, gates })
    }

    /// Returns this simulator's immutable configuration.
    ///
    /// # Returns
    /// A shared reference to this simulator's configuration.
    pub fn config(&self) -> &SimulatorConfig {
        &self.config
    }

    /// Executes the circuit once for every possible state preparation error assignment.
    ///
    /// Each qubit independently receives no error, an X error, or a Z error
    /// according to its configured probabilities, falling back to the default
    /// [`SimulatorConfig::state_prep_error`] probabilities when no qubit override
    /// is present. Zero-probability choices are omitted. Results are returned
    /// separately and are not averaged; each result includes its error assignment
    /// and the assignment's probability.
    ///
    /// If `initial_state` is provided, each pair contains the `|0>` and `|1>`
    /// amplitudes for one qubit, ordered by qubit index, with qubit 0 least
    /// significant. The pairs must describe normalised single-qubit states; their
    /// tensor product is used as the input state. This form cannot represent
    /// entangled input states. If `initial_state` is `None`, the circuit starts
    /// in `|0...0>`.
    ///
    /// # Arguments
    /// * `circuit` - The validated sequence of gates to execute.
    /// * `initial_state` - Optional per-qubit `(amplitude_0, amplitude_1)` pairs.
    ///
    /// # Returns
    /// One result per possible non-zero-probability error assignment.
    ///
    /// # Errors
    /// Returns [`SimulationError::InitialStateQubitCountMismatch`] if the number
    /// of pairs does not match the circuit width,
    /// [`SimulationError::InvalidInitialQubitState`] if a pair is non-finite or
    /// not normalised, [`SimulationError::StatePrepErrorQubitOutOfRange`] if a
    /// configured qubit is outside the circuit, or
    /// [`SimulationError::StatePrepPermutationCountOverflow`] if the number of
    /// assignments cannot be represented.
    /// Returns [`SimulationError::StateVectorSizeOverflow`] if the state vector
    /// exceeds platform limits or [`SimulationError::AllocationFailed`] if
    /// memory for simulation state or results cannot be reserved.
    pub fn execute(
        &self,
        circuit: &Circuit,
        initial_state: Option<&[(Complex64, Complex64)]>,
    ) -> Result<Vec<SimulationResult>, SimulationError> {
        let config = &self.config.state_prep_error;
        let num_qubits = circuit.num_qubits();
        StateVector::checked_len(num_qubits)?;
        if let Some(&qubit) = config.qubits.keys().find(|&&qubit| qubit >= num_qubits) {
            return Err(SimulationError::StatePrepErrorQubitOutOfRange { qubit, num_qubits });
        }

        let choices: Vec<[(StatePrepError, f64); 3]> = (0..num_qubits)
            .map(|qubit| {
                let probabilities =
                    config
                        .qubits
                        .get(&qubit)
                        .copied()
                        .unwrap_or(StatePrepErrorProbabilities {
                            p: config.p,
                            p_x: config.p_x,
                            p_z: config.p_z,
                        });
                [
                    (StatePrepError::NoError, probabilities.p),
                    (StatePrepError::X, probabilities.p_x),
                    (StatePrepError::Z, probabilities.p_z),
                ]
            })
            .collect();
        let permutation_count = choices
            .iter()
            .try_fold(1usize, |count, qubit_choices| {
                let active_choices = qubit_choices
                    .iter()
                    .filter(|(_, probability)| *probability > 0.0)
                    .count();
                count.checked_mul(active_choices)
            })
            .ok_or(SimulationError::StatePrepPermutationCountOverflow)?;

        let mut results = Vec::new();
        results
            .try_reserve_exact(permutation_count)
            .map_err(|_| SimulationError::AllocationFailed { num_qubits })?;
        visit_state_prep_assignments(
            &choices,
            &mut Vec::with_capacity(num_qubits),
            1.0,
            &mut |errors, probability| {
                results.push(self.execute_assignment(
                    circuit,
                    initial_state,
                    errors,
                    probability,
                )?);
                Ok(())
            },
        )?;
        Ok(results)
    }

    /// Runs one state preparation error assignment through the circuit.
    ///
    /// Initialises the input state, applies each qubit's assigned error, then
    /// executes the circuit and records the assignment and its probability.
    ///
    /// # Arguments
    /// * `circuit` - The validated sequence of gates to execute.
    /// * `initial_state` - Optional per-qubit `(amplitude_0, amplitude_1)` pairs.
    /// * `state_prep_errors` - One error choice per qubit, ordered by qubit index.
    /// * `state_prep_error_probability` - Probability weight for this assignment.
    ///
    /// # Returns
    /// The final state for this assignment and the probability of the assignment.
    ///
    /// # Errors
    /// Returns an initial-state validation error if the supplied states do not
    /// match the circuit width or contain invalid amplitudes. Returns an error
    /// if the state vector or result data cannot be allocated.
    fn execute_assignment(
        &self,
        circuit: &Circuit,
        initial_state: Option<&[(Complex64, Complex64)]>,
        state_prep_errors: &[StatePrepError],
        state_prep_error_probability: f64,
    ) -> Result<SimulationResult, SimulationError> {
        let gates = &self.gates;
        let engine = self.config.engine;
        assert!(engine.chunk_size > 0, "chunk_size must be greater than 0");
        let num_qubits = circuit.num_qubits();
        let mut state = match initial_state {
            Some(states) => {
                if states.len() != num_qubits {
                    return Err(SimulationError::InitialStateQubitCountMismatch {
                        expected: num_qubits,
                        actual: states.len(),
                    });
                }

                for (qubit, (amplitude_0, amplitude_1)) in states.iter().enumerate() {
                    let norm = amplitude_0.norm_sqr() + amplitude_1.norm_sqr();
                    if !amplitude_0.re.is_finite()
                        || !amplitude_0.im.is_finite()
                        || !amplitude_1.re.is_finite()
                        || !amplitude_1.im.is_finite()
                        || !norm.is_finite()
                        || (norm - 1.0).abs() > 1e-10
                    {
                        return Err(SimulationError::InvalidInitialQubitState { qubit });
                    }
                }

                StateVector::with_initial_state(states)?
            }
            None => StateVector::new(num_qubits)?,
        };

        // For the state preparation errors, we apply the corresponding Pauli matrices to the qubits that have errors.
        // We do not use the gate matrices from the config as they may have been configured with rotation errors, which we do not want to apply here.
        let pauli_x = [
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        let pauli_z = [
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 0.0),
        ];
        for (qubit, error) in state_prep_errors.iter().enumerate() {
            match error {
                StatePrepError::NoError => {}
                StatePrepError::X => state.apply_single_qubit_gate(qubit, pauli_x, engine),
                StatePrepError::Z => state.apply_single_qubit_gate(qubit, pauli_z, engine),
            }
        }

        for op in circuit.operations() {
            match op {
                Operation::ApplyGate { gate, qubits, .. } => {
                    match gate {
                        // --- Two-Qubit Gates ---
                        Gate::CNOT => {
                            state.apply_controlled_gate(qubits[0], qubits[1], gates.cnot, engine);
                            if let Some(error) = gates.cnot_error_matrix {
                                state.apply_two_qubit_gate(qubits[0], qubits[1], error, engine);
                            }
                        }
                        Gate::CZ => {
                            state.apply_controlled_gate(qubits[0], qubits[1], gates.cz, engine);
                            if let Some(error) = gates.cz_error_matrix {
                                state.apply_two_qubit_gate(qubits[0], qubits[1], error, engine);
                            }
                        }
                        Gate::SWAP => {
                            state.apply_swap(qubits[0], qubits[1], gates.swap, engine);
                            if let Some(error) = gates.swap_error_matrix {
                                state.apply_two_qubit_gate(qubits[0], qubits[1], error, engine);
                            }
                        }

                        // --- Single-Qubit Gates ---
                        Gate::PauliX => {
                            state.apply_single_qubit_gate(qubits[0], gates.x, engine);
                        }
                        Gate::PauliY => {
                            state.apply_single_qubit_gate(qubits[0], gates.y, engine);
                        }
                        Gate::PauliZ => {
                            state.apply_single_qubit_gate(qubits[0], gates.z, engine);
                        }
                        Gate::Hadamard => {
                            state.apply_single_qubit_gate(qubits[0], gates.h, engine);
                        }
                        Gate::Phase(theta) => {
                            let matrix = gates.phase(*theta);
                            state.apply_single_qubit_gate(qubits[0], matrix, engine);
                            if let Some(error) = gates.phase_error_matrix {
                                state.apply_single_qubit_gate(qubits[0], error, engine);
                            }
                        }
                        Gate::Unitary2x2(matrix) => {
                            state.apply_single_qubit_gate(qubits[0], *matrix, engine);
                            if let Some(error) = gates.unitary_error_matrix {
                                state.apply_single_qubit_gate(qubits[0], error, engine);
                            }
                        }
                    }
                }
            }
        }

        SimulationResult::from_state_vector(state, state_prep_errors, state_prep_error_probability)
    }

    /// Estimates total circuit duration by summing configured gate durations.
    ///
    /// This is a gate-time estimate; it does not include scheduling or simulator runtime.
    ///
    /// # Arguments
    /// * `circuit` - The circuit whose configured gate durations are summed.
    ///
    /// # Returns
    /// The estimated total duration in nanoseconds.
    pub fn estimated_duration_ns(&self, circuit: &Circuit) -> f64 {
        circuit.estimated_duration_ns(&self.config)
    }
}

/// Visits each non-zero-probability state preparation assignment.
///
/// Errors in each assignment are ordered by qubit index, and assignments follow
/// the order of `choices`. Each probability is the product of the selected
/// per-qubit probabilities.
///
/// # Arguments
/// * `choices` - Available errors and their probabilities, in output order.
/// * `current` - The partially constructed assignment used during recursion.
/// * `probability` - Product of the probabilities selected so far.
/// * `visit` - Executes each complete assignment with its probability.
///
/// # Returns
/// `Ok(())` once all assignments in the current branch have been visited.
///
/// # Errors
/// Stops traversal and propagates the first [`SimulationError`] returned by `visit`.
fn visit_state_prep_assignments(
    choices: &[[(StatePrepError, f64); 3]],
    current: &mut Vec<StatePrepError>,
    probability: f64,
    visit: &mut impl FnMut(&[StatePrepError], f64) -> Result<(), SimulationError>,
) -> Result<(), SimulationError> {
    if current.len() == choices.len() {
        return visit(current, probability);
    }

    for (error, choice_probability) in &choices[current.len()] {
        if *choice_probability == 0.0 {
            continue;
        }

        current.push(*error);
        visit_state_prep_assignments(choices, current, probability * *choice_probability, visit)?;
        current.pop();
    }
    Ok(())
}

impl Default for Simulator {
    fn default() -> Self {
        Self::new(SimulatorConfig::default()).expect("default simulator config is valid")
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the executor module.

    use crate::core::config::{EngineConfig, GatePropsConfig, SimulatorConfig};

    use super::*;
    use num_complex::Complex64;
    use std::f64::consts::FRAC_1_SQRT_2;
    use std::f64::consts::PI;
    use std::sync::LazyLock;

    static ERR_GATE_MATRIX_REGISTRY: LazyLock<GateMatrixRegistry> = LazyLock::new(|| {
        let mut config = SimulatorConfig::default();
        for name in ["x", "y", "z", "h", "phase"] {
            config.gates.insert(
                name.to_string(),
                GatePropsConfig {
                    time_ns: Some(0.0),
                    rot_angle_err_rad: Some(PI),
                    error_matrix: None,
                },
            );
        }
        GateMatrixRegistry::from_config(&config)
    });

    /// Helper to compare complex amplitudes within a small margin of error.
    fn approx_eq(a: Complex64, b: Complex64) -> bool {
        (a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10
    }

    fn simulator_with_gates(gates: GateMatrixRegistry, engine: EngineConfig) -> Simulator {
        Simulator {
            config: SimulatorConfig {
                engine,
                ..SimulatorConfig::default()
            },
            gates,
        }
    }

    #[test]
    fn test_execute_uses_per_qubit_initial_state() {
        let mut circuit = Circuit::new(2);
        circuit.x(0).unwrap();
        let plus = Complex64::new(FRAC_1_SQRT_2, 0.0);
        let initial_state = [
            (Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)),
            (plus, plus),
        ];

        let state = Simulator::default()
            .execute(&circuit, Some(&initial_state))
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], plus));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[2], plus));
        assert!(approx_eq(state.amplitudes[3], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_preserves_complex_initial_amplitudes() {
        let mut circuit = Circuit::new(1);
        circuit.z(0).unwrap();
        let amplitude = FRAC_1_SQRT_2;
        let initial_state = [(
            Complex64::new(amplitude, 0.0),
            Complex64::new(0.0, amplitude),
        )];

        let state = Simulator::default()
            .execute(&circuit, Some(&initial_state))
            .unwrap()
            .remove(0);

        assert!(approx_eq(
            state.amplitudes[0],
            Complex64::new(amplitude, 0.0)
        ));
        assert!(approx_eq(
            state.amplitudes[1],
            Complex64::new(0.0, -amplitude)
        ));
    }

    #[test]
    fn test_execute_rejects_invalid_initial_state() {
        let circuit = Circuit::new(2);
        let simulator = Simulator::default();
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);

        assert_eq!(
            simulator
                .execute(&circuit, Some(&[(one, zero)]))
                .unwrap_err(),
            SimulationError::InitialStateQubitCountMismatch {
                expected: 2,
                actual: 1,
            }
        );

        let non_normalised = [(one, one), (one, zero)];
        assert_eq!(
            simulator
                .execute(&circuit, Some(&non_normalised))
                .unwrap_err(),
            SimulationError::InvalidInitialQubitState { qubit: 0 }
        );

        let non_finite = [(Complex64::new(f64::NAN, 0.0), zero), (one, zero)];
        assert_eq!(
            simulator.execute(&circuit, Some(&non_finite)).unwrap_err(),
            SimulationError::InvalidInitialQubitState { qubit: 0 }
        );
    }

    #[test]
    fn test_execute_rejects_oversized_state_vectors() {
        let simulator = Simulator::default();
        let max_amplitudes = isize::MAX as usize / std::mem::size_of::<Complex64>();
        let capacity_overflow_width = max_amplitudes.ilog2() as usize + 1;

        for num_qubits in [capacity_overflow_width, usize::BITS as usize] {
            let circuit = Circuit::new(num_qubits);
            let input = vec![(Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)); num_qubits];

            for initial_state in [None, Some(input.as_slice())] {
                assert_eq!(
                    simulator.execute(&circuit, initial_state).unwrap_err(),
                    SimulationError::StateVectorSizeOverflow { num_qubits }
                );
            }
        }

        assert_eq!(
            simulator
                .execute(&Circuit::new(usize::MAX), None)
                .unwrap_err(),
            SimulationError::StateVectorSizeOverflow {
                num_qubits: usize::MAX
            }
        );
    }

    #[test]
    fn test_execute_rejects_oversized_state_prep_results() {
        let config: SimulatorConfig =
            toml::from_str("[state_prep_error]\np = 0.5\np_x = 0.5\n").unwrap();
        let simulator = Simulator::new(config).unwrap();
        // Two choices per qubit make the result list exceed Vec's byte limit.
        let max_results = isize::MAX as usize / std::mem::size_of::<SimulationResult>();
        let num_qubits = max_results.ilog2() as usize + 1;

        assert_eq!(
            simulator
                .execute(&Circuit::new(num_qubits), None)
                .unwrap_err(),
            SimulationError::AllocationFailed { num_qubits }
        );
    }

    #[test]
    fn test_execute_enumerates_state_prep_error_assignments_without_averaging() {
        let config: SimulatorConfig =
            toml::from_str("[state_prep_error]\np = 0.25\np_x = 0.5\np_z = 0.25\n").unwrap();
        let simulator = Simulator::new(config).unwrap();
        let circuit = Circuit::new(1);
        let plus = Complex64::new(FRAC_1_SQRT_2, 0.0);
        let initial_state = [(plus, plus)];

        let results = simulator.execute(&circuit, Some(&initial_state)).unwrap();

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].state_prep_errors(), &[StatePrepError::NoError]);
        assert_eq!(results[1].state_prep_errors(), &[StatePrepError::X]);
        assert_eq!(results[2].state_prep_errors(), &[StatePrepError::Z]);
        assert!((results[0].state_prep_error_probability() - 0.25).abs() < 1e-10);
        assert!((results[1].state_prep_error_probability() - 0.5).abs() < 1e-10);
        assert!((results[2].state_prep_error_probability() - 0.25).abs() < 1e-10);

        assert!(approx_eq(results[0].amplitudes()[0], plus));
        assert!(approx_eq(results[0].amplitudes()[1], plus));
        assert!(approx_eq(results[1].amplitudes()[0], plus));
        assert!(approx_eq(results[1].amplitudes()[1], plus));
        assert!(approx_eq(results[2].amplitudes()[0], plus));
        assert!(approx_eq(results[2].amplitudes()[1], -plus));
    }

    #[test]
    fn test_execute_enumerates_independent_error_choices_for_each_qubit() {
        let config: SimulatorConfig =
            toml::from_str("[state_prep_error]\np = 0.5\np_x = 0.25\np_z = 0.25\n").unwrap();
        let simulator = Simulator::new(config).unwrap();
        let circuit = Circuit::new(2);

        let results = simulator.execute(&circuit, None).unwrap();

        assert_eq!(results.len(), 9);
        assert_eq!(
            results[0].state_prep_errors(),
            &[StatePrepError::NoError, StatePrepError::NoError]
        );
        assert_eq!(
            results[4].state_prep_errors(),
            &[StatePrepError::X, StatePrepError::X]
        );
        assert_eq!(
            results[8].state_prep_errors(),
            &[StatePrepError::Z, StatePrepError::Z]
        );
        let total_probability: f64 = results
            .iter()
            .map(SimulationResult::state_prep_error_probability)
            .sum();
        assert!((total_probability - 1.0).abs() < 1e-10);
        assert!(approx_eq(
            results[3].amplitudes()[1],
            Complex64::new(1.0, 0.0)
        ));
        assert!(approx_eq(
            results[1].amplitudes()[2],
            Complex64::new(1.0, 0.0)
        ));
    }

    #[test]
    fn test_execute_uses_per_qubit_state_prep_error_probabilities() {
        let config: SimulatorConfig = toml::from_str(
            "[state_prep_error]\np = 1.0\n\
             [state_prep_error.qubits.\"0\"]\np = 0.5\np_x = 0.5\np_z = 0.0\n\
             [state_prep_error.qubits.\"1\"]\np = 0.0\np_x = 0.0\np_z = 1.0\n",
        )
        .unwrap();
        let simulator = Simulator::new(config).unwrap();
        let circuit = Circuit::new(3);

        let results = simulator.execute(&circuit, None).unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].state_prep_errors(),
            &[
                StatePrepError::NoError,
                StatePrepError::Z,
                StatePrepError::NoError
            ]
        );
        assert_eq!(
            results[1].state_prep_errors(),
            &[
                StatePrepError::X,
                StatePrepError::Z,
                StatePrepError::NoError
            ]
        );
        assert!((results[0].state_prep_error_probability() - 0.5).abs() < 1e-10);
        assert!((results[1].state_prep_error_probability() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_execute_rejects_per_qubit_override_outside_circuit_width() {
        let config: SimulatorConfig =
            toml::from_str("[state_prep_error.qubits.\"1\"]\np = 1.0\n").unwrap();
        let simulator = Simulator::new(config).unwrap();

        assert_eq!(
            simulator.execute(&Circuit::new(1), None).unwrap_err(),
            SimulationError::StatePrepErrorQubitOutOfRange {
                qubit: 1,
                num_qubits: 1,
            }
        );
    }

    #[test]
    fn test_execute_uses_default_no_error_probability() {
        let simulator = Simulator::default();
        let circuit = Circuit::new(2);

        let results = simulator.execute(&circuit, None).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].state_prep_errors(),
            &[StatePrepError::NoError, StatePrepError::NoError]
        );
        assert_eq!(results[0].state_prep_error_probability(), 1.0);
    }

    struct SingleQubitErrorCase {
        name: &'static str,
        expected: [Complex64; 2],
        apply_gate: fn(&mut Circuit),
    }

    struct TwoQubitErrorCase {
        name: &'static str,
        expected_index: usize,
        apply_gate: fn(&mut Circuit),
    }

    #[test]
    fn test_execute_empty_circuit_state_unchanged() {
        let circuit = Circuit::new(2);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(1.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[2], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[3], Complex64::new(0.0, 0.0)));
    }

    #[test]
    #[should_panic(expected = "chunk_size must be greater than 0")]
    fn test_execute_rejects_zero_chunk_size() {
        let circuit = Circuit::new(1);
        let gates = GateMatrixRegistry::default();
        let engine = EngineConfig {
            parallel_threshold: 0,
            chunk_size: 0,
        };

        simulator_with_gates(gates, engine)
            .execute(&circuit, None)
            .unwrap();
    }

    #[test]
    fn test_simulator_rejects_invalid_config() {
        let config = SimulatorConfig {
            engine: EngineConfig {
                chunk_size: 0,
                ..EngineConfig::default()
            },
            ..SimulatorConfig::default()
        };

        assert_eq!(
            Simulator::new(config).unwrap_err(),
            ConfigError::InvalidChunkSize
        );
    }

    #[test]
    fn test_execute_pauli_x_flips_qubit() {
        let mut circuit = Circuit::new(1);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        circuit.x(0).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(1.0, 0.0)));
    }

    #[test]
    fn test_execute_hadamard_circuit_results_in_superposition() {
        let mut circuit = Circuit::new(1);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        circuit.h(0).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(
            state.amplitudes[0],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
        assert!(approx_eq(
            state.amplitudes[1],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
    }

    #[test]
    fn test_execute_pauli_y_flips_and_adds_phase_to_qubit() {
        let mut circuit = Circuit::new(1);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        circuit.y(0).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 1.0)));
    }

    #[test]
    fn test_execute_pauli_z_adds_phase_to_qubit() {
        let mut circuit = Circuit::new(1);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        // start with state |1> so the Z gate can apply the phase
        circuit.x(0).unwrap().z(0).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(-1.0, 0.0)));
    }

    #[test]
    fn test_execute_phase_adds_phase_to_qubit() {
        let mut circuit = Circuit::new(1);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        // Put qubit into superposition: |0> -> (|0> + |1>) / sqrt(2)
        circuit.h(0).unwrap();

        // Apply a 90-degree (PI/2) Phase shift
        // This multiplies the |1> amplitude by e^(i * PI/2) = i
        circuit.phase(0, PI / 2.0).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        // Due to floating-point math, we use a small tolerance for assertions
        let tolerance = 1e-10;
        let expected_mag = std::f64::consts::FRAC_1_SQRT_2; // 1 / sqrt(2)

        // Amplitude of |0> should remain real: (1/sqrt(2)) + 0i
        assert!((state.amplitudes[0].re - expected_mag).abs() < tolerance);
        assert!((state.amplitudes[0].im - 0.0).abs() < tolerance);

        // Amplitude of |1> should now be purely imaginary: 0 + (1/sqrt(2))i
        assert!((state.amplitudes[1].re - 0.0).abs() < tolerance);
        assert!((state.amplitudes[1].im - expected_mag).abs() < tolerance);
    }

    #[test]
    fn test_execute_phase_composes_large_finite_angles() {
        let config: SimulatorConfig =
            toml::from_str("[gates.phase]\nrot_angle_err_rad = 1.7976931348623157e308\n").unwrap();
        let simulator = Simulator::new(config).unwrap();
        let largest_phase = Complex64::new(f64::MAX.cos(), f64::MAX.sin());

        for (theta, expected_phase) in [
            (f64::MAX, largest_phase * largest_phase),
            (-f64::MAX, Complex64::new(1.0, 0.0)),
            (PI / 2.0, Complex64::new(0.0, 1.0) * largest_phase),
        ] {
            let mut circuit = Circuit::new(1);
            circuit.h(0).unwrap().phase(0, theta).unwrap();
            let results = simulator.execute(&circuit, None).unwrap();
            let state = &results[0];

            let expected = expected_phase * FRAC_1_SQRT_2;
            assert!(
                approx_eq(state.amplitudes()[1], expected),
                "expected {expected} for theta {theta:e}, got {}",
                state.amplitudes()[1]
            );
            let total_probability: f64 = state.probabilities().iter().sum();
            assert!((total_probability - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_unitary2x2_gate_as_x_gate_flips_qubit() {
        let mut circuit = Circuit::new(1);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();

        // Manually define the Pauli-X (NOT) matrix:
        // [0, 1]
        // [1, 0]
        let custom_x_matrix = [
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];

        circuit.unitary(0, custom_x_matrix, None, 0.0).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(1.0, 0.0)));
    }

    #[test]
    fn test_unitary_applies_optional_error_after_requested_gate() {
        let mut circuit = Circuit::new(1);
        let gates = GateMatrixRegistry::default();
        let x = [
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        let z = [
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 0.0),
        ];

        circuit.unitary(0, x, Some(z), 0.0).unwrap();

        let state = simulator_with_gates(gates, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(-1.0, 0.0)));
    }

    #[test]
    fn test_configured_single_qubit_error_matrix_is_applied_after_gate() {
        let config: SimulatorConfig = toml::from_str(
            "[gates.x]\nerror_matrix = [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-1.0, 0.0]]",
        )
        .unwrap();
        let simulator = Simulator::new(config).unwrap();
        let mut circuit = Circuit::new(1);
        circuit.x(0).unwrap();

        let state = simulator.execute(&circuit, None).unwrap().remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(-1.0, 0.0)));
    }

    #[test]
    fn test_configured_single_qubit_error_matrices_are_applied_after_gates() {
        let error_matrix = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]];
        let mut config = SimulatorConfig::default();
        for name in ["y", "z", "h", "phase"] {
            config.gates.insert(
                name.to_string(),
                GatePropsConfig {
                    time_ns: None,
                    rot_angle_err_rad: None,
                    error_matrix: Some(error_matrix.clone()),
                },
            );
        }
        let simulator = Simulator::new(config).unwrap();

        let cases = [
            SingleQubitErrorCase {
                name: "y",
                expected: [Complex64::new(0.0, 0.0), Complex64::new(0.0, -1.0)],
                apply_gate: |circuit| {
                    circuit.y(0).unwrap();
                },
            },
            SingleQubitErrorCase {
                name: "z",
                expected: [Complex64::new(-1.0, 0.0), Complex64::new(0.0, 0.0)],
                apply_gate: |circuit| {
                    circuit.z(0).unwrap();
                },
            },
            SingleQubitErrorCase {
                name: "h",
                expected: [
                    Complex64::new(-FRAC_1_SQRT_2, 0.0),
                    Complex64::new(FRAC_1_SQRT_2, 0.0),
                ],
                apply_gate: |circuit| {
                    circuit.h(0).unwrap();
                },
            },
            SingleQubitErrorCase {
                name: "phase",
                expected: [Complex64::new(0.0, 1.0), Complex64::new(0.0, 0.0)],
                apply_gate: |circuit| {
                    circuit.phase(0, PI / 2.0).unwrap();
                },
            },
        ];
        for SingleQubitErrorCase {
            name,
            expected,
            apply_gate,
        } in cases
        {
            let mut circuit = Circuit::new(1);
            circuit.x(0).unwrap();
            apply_gate(&mut circuit);

            let state = simulator.execute(&circuit, None).unwrap().remove(0);
            for (actual, expected) in state.amplitudes.iter().zip(expected) {
                assert!(
                    approx_eq(*actual, expected),
                    "{name}: expected {expected:?}, got {actual:?}"
                );
            }
        }
    }

    #[test]
    fn test_configured_error_matrix_applies_after_custom_unitary() {
        let config: SimulatorConfig = toml::from_str(
            "[gates.unitary]\n\
             error_matrix = [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-1.0, 0.0]]",
        )
        .unwrap();
        let simulator = Simulator::new(config).unwrap();
        let mut circuit = Circuit::new(1);
        let x = [
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        circuit.unitary(0, x, None, 0.0).unwrap();

        let state = simulator.execute(&circuit, None).unwrap().remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(-1.0, 0.0)));
    }

    #[test]
    fn test_configured_two_qubit_error_matrix_is_applied_after_gate() {
        let config: SimulatorConfig = toml::from_str(
            "[gates.cnot]\n\
             error_matrix = [\
               [1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],\
               [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0],\
               [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0],\
               [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]\
             ]",
        )
        .unwrap();
        let simulator = Simulator::new(config).unwrap();
        let mut circuit = Circuit::new(2);
        circuit.x(1).unwrap().cnot(0, 1).unwrap();

        let state = simulator.execute(&circuit, None).unwrap().remove(0);

        assert!(approx_eq(state.amplitudes[1], Complex64::new(1.0, 0.0)));
        assert!(state.amplitudes.iter().enumerate().all(
            |(index, amplitude)| index == 1 || approx_eq(*amplitude, Complex64::new(0.0, 0.0))
        ));
    }

    #[test]
    fn test_configured_cz_and_swap_error_matrices_are_applied_after_gates() {
        let error_matrix = vec![
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
        ];

        let cases = [
            TwoQubitErrorCase {
                name: "cz",
                expected_index: 1,
                apply_gate: |circuit| {
                    circuit.cz(0, 1).unwrap();
                },
            },
            TwoQubitErrorCase {
                name: "swap",
                expected_index: 2,
                apply_gate: |circuit| {
                    circuit.swap(0, 1).unwrap();
                },
            },
        ];
        for TwoQubitErrorCase {
            name,
            expected_index,
            apply_gate,
        } in cases
        {
            let mut config = SimulatorConfig::default();
            config.gates.insert(
                name.to_string(),
                GatePropsConfig {
                    time_ns: None,
                    rot_angle_err_rad: None,
                    error_matrix: Some(error_matrix.clone()),
                },
            );
            let simulator = Simulator::new(config).unwrap();
            let mut circuit = Circuit::new(2);
            circuit.x(1).unwrap();
            apply_gate(&mut circuit);

            let state = simulator.execute(&circuit, None).unwrap().remove(0);
            assert!(
                state
                    .amplitudes
                    .iter()
                    .enumerate()
                    .all(|(index, amplitude)| index == expected_index
                        && approx_eq(*amplitude, Complex64::new(1.0, 0.0))
                        || index != expected_index
                            && approx_eq(*amplitude, Complex64::new(0.0, 0.0)))
            );
        }
    }

    #[test]
    fn test_execute_cnot_flips_target_qubit() {
        let mut circuit = Circuit::new(2);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();
        // Put the first qubit in the state |1> so the CNOT can flip the second.
        circuit.x(0).unwrap().cnot(0, 1).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[3], Complex64::new(1.0, 0.0)));
    }

    #[test]
    fn test_execute_cnot_applies_configured_rotation_error() {
        let mut config = SimulatorConfig::default();
        config.gates.insert(
            "cnot".to_string(),
            GatePropsConfig {
                time_ns: None,
                rot_angle_err_rad: Some(PI / 2.0),
                error_matrix: None,
            },
        );
        let gates = GateMatrixRegistry::from_config(&config);

        let mut circuit = Circuit::new(2);
        circuit.x(0).unwrap().cnot(0, 1).unwrap();

        let state = simulator_with_gates(gates, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(
            state.amplitudes[1],
            Complex64::new(0.0, -FRAC_1_SQRT_2)
        ));
        assert!(approx_eq(state.amplitudes[2], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(
            state.amplitudes[3],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
    }

    #[test]
    fn test_execute_configured_cnot_leaves_control_zero_branch_unchanged() {
        let mut config = SimulatorConfig::default();
        config.gates.insert(
            "cnot".to_string(),
            GatePropsConfig {
                time_ns: None,
                rot_angle_err_rad: Some(PI / 2.0),
                error_matrix: None,
            },
        );
        let gates = GateMatrixRegistry::from_config(&config);

        let mut circuit = Circuit::new(2);
        circuit.h(1).unwrap().cnot(0, 1).unwrap();

        let state = simulator_with_gates(gates, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(
            state.amplitudes[0],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
        assert!(approx_eq(
            state.amplitudes[2],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[3], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_cz_adds_phase_to_target_qubit() {
        let mut circuit = Circuit::new(2);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();

        circuit.x(0).unwrap().x(1).unwrap().cz(0, 1).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[3], Complex64::new(-1.0, 0.0)));
    }

    #[test]
    fn test_execute_cz_applies_configured_rotation_error() {
        let mut config = SimulatorConfig::default();
        config.gates.insert(
            "cz".to_string(),
            GatePropsConfig {
                time_ns: None,
                rot_angle_err_rad: Some(PI / 2.0),
                error_matrix: None,
            },
        );
        let gates = GateMatrixRegistry::from_config(&config);

        let mut circuit = Circuit::new(2);
        circuit.x(0).unwrap().x(1).unwrap().cz(0, 1).unwrap();

        let state = simulator_with_gates(gates, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[2], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(
            state.amplitudes[3],
            Complex64::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2)
        ));
    }

    #[test]
    fn test_execute_swap_swaps_qubits() {
        let mut circuit = Circuit::new(2);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();

        circuit.x(0).unwrap().swap(0, 1).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[2], Complex64::new(1.0, 0.0)));
    }

    #[test]
    fn test_execute_swap_applies_configured_rotation_error() {
        let mut config = SimulatorConfig::default();
        config.gates.insert(
            "swap".to_string(),
            GatePropsConfig {
                time_ns: None,
                rot_angle_err_rad: Some(PI / 2.0),
                error_matrix: None,
            },
        );
        let gates = GateMatrixRegistry::from_config(&config);

        let mut circuit = Circuit::new(2);
        circuit.x(0).unwrap().swap(0, 1).unwrap();

        let state = simulator_with_gates(gates, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(
            state.amplitudes[1],
            Complex64::new(0.0, -FRAC_1_SQRT_2)
        ));
        assert!(approx_eq(
            state.amplitudes[2],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, 0.0)));
        assert!(approx_eq(state.amplitudes[3], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_bell_state_entanglement_entangles_qubits() {
        let mut circuit = Circuit::new(2);
        let gate_matrix_registry: GateMatrixRegistry = Default::default();

        // 1. Hadamard on Qubit 0
        circuit.h(0).unwrap();

        // 2. CNOT: Control = Qubit 0, Target = Qubit 1
        circuit.cnot(0, 1).unwrap();

        let state = simulator_with_gates(gate_matrix_registry, EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        // A Bell State creates a 50/50 superposition of |00> and |11>.
        // The states |01> and |10> should have exactly 0 probability.
        assert!(approx_eq(
            state.amplitudes[0],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        )); // |00>
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0))); // |01>
        assert!(approx_eq(state.amplitudes[2], Complex64::new(0.0, 0.0))); // |10>
        assert!(approx_eq(
            state.amplitudes[3],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        )); // |11>
    }

    #[test]
    fn test_execute_err_pauli_x_does_not_flip_qubit() {
        let mut circuit = Circuit::new(1);

        circuit.x(0).unwrap();

        let state = simulator_with_gates(ERR_GATE_MATRIX_REGISTRY.clone(), EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, -1.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_err_pauli_y_does_not_flip_qubit() {
        let mut circuit = Circuit::new(1);

        circuit.y(0).unwrap();

        let state = simulator_with_gates(ERR_GATE_MATRIX_REGISTRY.clone(), EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, -1.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_err_pauli_z() {
        let mut circuit = Circuit::new(1);

        circuit.z(0).unwrap();

        let state = simulator_with_gates(ERR_GATE_MATRIX_REGISTRY.clone(), EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, -1.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_err_hadamard_does_nothing() {
        let mut circuit = Circuit::new(1);

        circuit.h(0).unwrap();

        let state = simulator_with_gates(ERR_GATE_MATRIX_REGISTRY.clone(), EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(0.0, -1.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_execute_err_phase_gate_does_nothing() {
        let mut circuit = Circuit::new(1);

        circuit.phase(0, PI).unwrap();

        let state = simulator_with_gates(ERR_GATE_MATRIX_REGISTRY.clone(), EngineConfig::default())
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert!(approx_eq(state.amplitudes[0], Complex64::new(1.0, 0.0)));
        assert!(approx_eq(state.amplitudes[1], Complex64::new(0.0, 0.0)));
    }

    #[test]
    fn test_simulator_settings_are_isolated_per_instance() {
        let mut noisy_config = SimulatorConfig::default();
        noisy_config.engine.parallel_threshold = 0;
        noisy_config.engine.chunk_size = 1;
        noisy_config.gates.insert(
            "x".to_string(),
            GatePropsConfig {
                time_ns: Some(12.0),
                rot_angle_err_rad: Some(PI),
                error_matrix: None,
            },
        );

        let noisy_simulator = Simulator::new(noisy_config).unwrap();
        let ideal_simulator = Simulator::default();
        let mut circuit = Circuit::new(1);
        circuit.x(0).unwrap();

        let noisy_state = noisy_simulator.execute(&circuit, None).unwrap().remove(0);
        let ideal_state = ideal_simulator.execute(&circuit, None).unwrap().remove(0);

        assert!(approx_eq(
            noisy_state.amplitudes[0],
            Complex64::new(0.0, -1.0)
        ));
        assert!(approx_eq(
            noisy_state.amplitudes[1],
            Complex64::new(0.0, 0.0)
        ));
        assert!(approx_eq(
            ideal_state.amplitudes[0],
            Complex64::new(0.0, 0.0)
        ));
        assert!(approx_eq(
            ideal_state.amplitudes[1],
            Complex64::new(1.0, 0.0)
        ));
        assert_eq!(noisy_simulator.estimated_duration_ns(&circuit), 12.0);
        assert_eq!(ideal_simulator.estimated_duration_ns(&circuit), 0.0);
        assert_eq!(noisy_simulator.config().engine.parallel_threshold, 0);
        assert_eq!(noisy_simulator.config().engine.chunk_size, 1);
        assert_eq!(ideal_simulator.config().engine.parallel_threshold, 16_384);
    }

    #[test]
    fn test_simulation_result_exposes_amplitudes_and_probabilities() {
        let mut circuit = Circuit::new(1);
        circuit.h(0).unwrap();
        let result = Simulator::default()
            .execute(&circuit, None)
            .unwrap()
            .remove(0);

        assert_eq!(result.num_qubits(), 1);
        assert!(approx_eq(
            result.amplitudes()[0],
            Complex64::new(FRAC_1_SQRT_2, 0.0)
        ));
        assert!((result.probability(0).unwrap() - 0.5).abs() < 1e-10);
        assert!((result.probabilities()[1] - 0.5).abs() < 1e-10);
        assert_eq!(result.probability(2), None);
    }
}
