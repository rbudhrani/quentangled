//! Independent assignment errors for terminal computational-basis measurement.

use rayon::prelude::*;
use std::collections::HashMap;
use std::fmt;

const TILE_BITS: usize = 12;
const TILE_SIZE: usize = 1 << TILE_BITS;
const PARALLEL_THRESHOLD: usize = 16 * TILE_SIZE;

// Each pass holds a qubit index and a row-major matrix indexed by (recorded, ideal).
pub(super) type ReadoutPass = (usize, [f64; 4]);

/// An invalid terminal readout model for the simulation result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadoutError {
    /// A rate is outside the range `[0, 1]` or is not finite.
    InvalidRates {
        /// The overridden qubit, or `None` for the default rates.
        qubit: Option<usize>,
    },
    /// An override references a qubit outside the circuit.
    QubitOutOfRange {
        /// The configured qubit index.
        qubit: usize,
        /// The number of qubits in the circuit.
        num_qubits: usize,
    },
}

impl fmt::Display for ReadoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRates { qubit: Some(qubit) } => write!(
                formatter,
                "readout error rates for qubit {qubit} must be finite and in [0, 1]"
            ),
            Self::InvalidRates { qubit: None } => write!(
                formatter,
                "default readout error rates must be finite and in [0, 1]"
            ),
            Self::QubitOutOfRange { qubit, num_qubits } => write!(
                formatter,
                "readout error configuration references qubit {qubit}, but the circuit has {num_qubits} qubits"
            ),
        }
    }
}

impl std::error::Error for ReadoutError {}

/// The two probabilities of misreporting a measured qubit.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadoutErrorRates {
    /// Probability of recording one when the ideal outcome is zero.
    pub p_0_to_1: f64,
    /// Probability of recording zero when the ideal outcome is one.
    pub p_1_to_0: f64,
}

impl ReadoutErrorRates {
    /// Builds a row-major assignment matrix with recorded outcomes as rows and
    /// ideal outcomes as columns. Each column sums to one.
    ///
    /// # Errors
    /// Returns [`ReadoutError::InvalidRates`] if either rate is outside `[0, 1]`
    /// or is not finite. The error identifies the override qubit when supplied.
    fn assignment_matrix(self, qubit: Option<usize>) -> Result<[f64; 4], ReadoutError> {
        let Self { p_0_to_1, p_1_to_0 } = self;
        if !(0.0..=1.0).contains(&p_0_to_1) || !(0.0..=1.0).contains(&p_1_to_0) {
            return Err(ReadoutError::InvalidRates { qubit });
        }
        Ok([1.0 - p_0_to_1, p_1_to_0, p_0_to_1, 1.0 - p_1_to_0])
    }
}

/// Independent readout error rates for final computational-basis measurements.
#[derive(Debug, Clone, Default)]
pub struct ReadoutErrorModel {
    /// Rates used for qubits without an override. The default has no readout error.
    pub default_rates: ReadoutErrorRates,
    /// Per-qubit rates keyed by zero-based qubit index.
    pub qubits: HashMap<usize, ReadoutErrorRates>,
}

impl ReadoutErrorModel {
    /// Resolves the model into one pass per qubit with nonzero readout error.
    ///
    /// Qubit overrides take precedence over the shared defaults. Passes are
    /// ordered by ascending qubit index so the transform can group passes that
    /// operate within a tile.
    ///
    /// # Errors
    /// Returns an error for invalid rates or an override outside `0..num_qubits`.
    pub(super) fn passes(&self, num_qubits: usize) -> Result<Vec<ReadoutPass>, ReadoutError> {
        let default_matrix = self.default_rates.assignment_matrix(None)?;
        if let Some(&qubit) = self.qubits.keys().find(|&&qubit| qubit >= num_qubits) {
            return Err(ReadoutError::QubitOutOfRange { qubit, num_qubits });
        }

        let mut passes = Vec::new();
        for qubit in 0..num_qubits {
            let matrix = match self.qubits.get(&qubit) {
                Some(rates) => rates.assignment_matrix(Some(qubit))?,
                None => default_matrix,
            };
            let [_, p_1_to_0, p_0_to_1, _] = matrix;
            if p_0_to_1 != 0.0 || p_1_to_0 != 0.0 {
                passes.push((qubit, matrix));
            }
        }
        Ok(passes)
    }
}

/// Transforms a complete, little-endian computational-basis distribution
/// into recorded outcome probabilities in place.
///
/// The slice has one entry per basis state, and the passes must come from
/// [`ReadoutErrorModel::passes`] for the same qubit count. Small distributions
/// run serially. Larger ones apply low-bit passes within independent tiles and
/// split high-bit passes into disjoint pairs of tiles for parallel execution.
pub(super) fn apply(probabilities: &mut [f64], passes: &[ReadoutPass]) {
    if probabilities.len() < PARALLEL_THRESHOLD || passes.is_empty() {
        apply_serial(probabilities, passes);
        return;
    }

    // Apply all passes for low bits while each tile is still in cache.
    let split = passes.partition_point(|&(qubit, _)| qubit < TILE_BITS);
    let (within_tile, across_tiles) = passes.split_at(split);
    if !within_tile.is_empty() {
        probabilities
            .par_chunks_exact_mut(TILE_SIZE)
            .for_each(|tile| apply_serial(tile, within_tile));
    }

    for &(qubit, matrix) in across_tiles {
        let stride = 1 << qubit;
        probabilities
            .par_chunks_exact_mut(2 * stride)
            .for_each(|block| {
                let (zero, one) = block.split_at_mut(stride);
                // High bits can have only one block, so also split each half into tiles.
                zero.par_chunks_exact_mut(TILE_SIZE)
                    .zip(one.par_chunks_exact_mut(TILE_SIZE))
                    .for_each(|(zero, one)| mix_pairs(zero, one, matrix));
            });
    }
}

/// Applies the passes serially to a full distribution or an aligned tile.
///
/// For qubit `q`, each block of length `2 << q` has all bit-zero entries in its
/// first half and the corresponding bit-one entries in its second half. Each
/// pass must fit entirely inside the supplied slice.
fn apply_serial(probabilities: &mut [f64], passes: &[ReadoutPass]) {
    for &(qubit, matrix) in passes {
        let stride = 1 << qubit;
        for block in probabilities.chunks_exact_mut(2 * stride) {
            let (zero, one) = block.split_at_mut(stride);
            mix_pairs(zero, one, matrix);
        }
    }
}

/// Applies a single assignment matrix to matching entries in two equal-length
/// slices. Paired entries represent outcomes that differ only at the target bit.
///
/// Each update uses both original probabilities before writing either output.
fn mix_pairs(zero: &mut [f64], one: &mut [f64], [keep_0, flip_1, flip_0, keep_1]: [f64; 4]) {
    for (zero, one) in zero.iter_mut().zip(one) {
        let (p0, p1) = (*zero, *one);
        *zero = keep_0 * p0 + flip_1 * p1;
        *one = flip_0 * p0 + keep_1 * p1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Circuit, Simulator};

    #[test]
    fn asymmetric_readout_uses_the_ideal_bit_to_select_a_rate() {
        let model = ReadoutErrorModel {
            default_rates: ReadoutErrorRates {
                p_0_to_1: 0.02,
                p_1_to_0: 0.08,
            },
            ..ReadoutErrorModel::default()
        };
        let simulator = Simulator::default();
        let mut circuit = Circuit::new(1);
        let zero = simulator.execute(&circuit, None).unwrap().remove(0);
        circuit.x(0).unwrap();
        let one = simulator.execute(&circuit, None).unwrap().remove(0);

        assert_eq!(zero.readout_probabilities(&model).unwrap(), [0.98, 0.02]);
        assert_eq!(one.readout_probabilities(&model).unwrap(), [0.08, 0.92]);
        assert_eq!(
            zero.readout_probabilities(&ReadoutErrorModel::default())
                .unwrap(),
            zero.probabilities()
        );
    }

    #[test]
    fn tiled_readout_applies_overrides_and_preserves_probability() {
        let num_qubits = PARALLEL_THRESHOLD.trailing_zeros() as usize;
        let high_qubit = num_qubits - 1;
        let circuit = Circuit::new(num_qubits);
        let result = Simulator::default()
            .execute(&circuit, None)
            .unwrap()
            .remove(0);
        let model = ReadoutErrorModel {
            qubits: HashMap::from([
                (
                    0,
                    ReadoutErrorRates {
                        p_0_to_1: 0.25,
                        p_1_to_0: 0.0,
                    },
                ),
                (
                    high_qubit,
                    ReadoutErrorRates {
                        p_0_to_1: 0.5,
                        p_1_to_0: 0.0,
                    },
                ),
            ]),
            ..ReadoutErrorModel::default()
        };

        let probabilities = result.readout_probabilities(&model).unwrap();
        let high_bit = 1 << high_qubit;
        assert_eq!(probabilities[0], 0.375);
        assert_eq!(probabilities[1], 0.125);
        assert_eq!(probabilities[high_bit], 0.375);
        assert_eq!(probabilities[high_bit | 1], 0.125);
        assert_eq!(probabilities.iter().sum::<f64>(), 1.0);
    }

    #[test]
    fn invalid_readout_settings_are_rejected() {
        let circuit = Circuit::new(1);
        let result = Simulator::default()
            .execute(&circuit, None)
            .unwrap()
            .remove(0);
        let mut model = ReadoutErrorModel {
            default_rates: ReadoutErrorRates {
                p_0_to_1: f64::NAN,
                p_1_to_0: 0.0,
            },
            ..ReadoutErrorModel::default()
        };
        assert_eq!(
            result.readout_probabilities(&model),
            Err(ReadoutError::InvalidRates { qubit: None })
        );

        model.default_rates = ReadoutErrorRates::default();
        model.qubits.insert(
            0,
            ReadoutErrorRates {
                p_0_to_1: 0.0,
                p_1_to_0: 1.1,
            },
        );
        assert_eq!(
            result.readout_probabilities(&model),
            Err(ReadoutError::InvalidRates { qubit: Some(0) })
        );

        model.qubits.clear();
        model.qubits.insert(1, ReadoutErrorRates::default());
        assert_eq!(
            result.readout_probabilities(&model),
            Err(ReadoutError::QubitOutOfRange {
                qubit: 1,
                num_qubits: 1
            })
        );
    }
}
