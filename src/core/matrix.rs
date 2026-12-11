//! Shared operations on small complex matrices.

use num_complex::Complex64;

/// A 2x2 complex matrix stored in row-major order: `[m00, m01, m10, m11]`.
pub(crate) type Matrix2x2 = [Complex64; 4];

/// Multiplies two row-major 2x2 complex matrices.
///
/// # Arguments
/// * `lhs` - The left factor, applied second when acting on a state.
/// * `rhs` - The right factor, applied first when acting on a state.
///
/// # Returns
/// The product `lhs * rhs` in row-major order.
pub(crate) fn multiply_2x2(lhs: Matrix2x2, rhs: Matrix2x2) -> Matrix2x2 {
    [
        lhs[0] * rhs[0] + lhs[1] * rhs[2],
        lhs[0] * rhs[1] + lhs[1] * rhs[3],
        lhs[2] * rhs[0] + lhs[3] * rhs[2],
        lhs[2] * rhs[1] + lhs[3] * rhs[3],
    ]
}
