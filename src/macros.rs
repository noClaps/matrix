//! Declarative [`crate::matrix!`] macro for constructing [`Matrix`](crate::Matrix) and
//! [`SquareMatrix`](crate::SquareMatrix) values from nested array literals.

/// Internal helpers used by the [`crate::matrix!`] macro. Not part of the public API.
#[doc(hidden)]
#[allow(missing_docs)]
pub mod __macro_support {
    use crate::{Matrix, SquareMatrix};

    /// Constructs a [`Matrix<T>`] from a compile-time rectangular `[[T; C]; R]` array.
    #[inline]
    #[must_use]
    pub fn from_array<T, const R: usize, const C: usize>(rows: [[T; C]; R]) -> Matrix<T> {
        let mut data = Vec::with_capacity(R * C);
        for row in rows {
            data.extend(row);
        }
        Matrix::from_vec_unchecked(R, C, data)
    }

    /// Constructs a [`SquareMatrix<T>`] from a compile-time square `[[T; N]; N]` array.
    #[inline]
    #[must_use]
    pub fn from_square_array<T, const N: usize>(rows: [[T; N]; N]) -> SquareMatrix<T> {
        let mut data = Vec::with_capacity(N * N);
        for row in rows {
            data.extend(row);
        }
        SquareMatrix::from_matrix_unchecked(Matrix::from_vec_unchecked(N, N, data))
    }
}

/// Creates a [`Matrix`](crate::Matrix) or [`SquareMatrix`](crate::SquareMatrix) from an array of
/// arrays.
///
/// When the number of rows equals the number of columns (`rows == cols`), this macro evaluates to
/// a [`SquareMatrix<T>`](crate::SquareMatrix). Otherwise, it evaluates to a
/// [`Matrix<T>`](crate::Matrix).
///
/// Both `matrix![[...], [...]]` and `matrix!([[...], [...]])` forms are supported. Row lengths
/// are verified at compile time; passing ragged rows is a compile error.
///
/// # Examples
///
/// Square dimensions produce a [`SquareMatrix`](crate::SquareMatrix):
///
/// ```
/// use ::matrix::{SquareMatrix, matrix};
///
/// let sq: SquareMatrix<f64> = matrix![
///     [4.0, 2.0],
///     [2.0, 3.0],
/// ];
/// assert_eq!(sq.dim(), 2);
/// assert!((sq.det() - 8.0).abs() < 1e-12);
///
/// // Passing an explicit array-of-arrays literal also works:
/// let sq2: SquareMatrix<i32> = matrix!([[1, 2], [3, 4]]);
/// assert_eq!(sq2.trace(), 5);
/// ```
///
/// Rectangular dimensions produce a [`Matrix`](crate::Matrix):
///
/// ```
/// use ::matrix::{Matrix, matrix};
///
/// let rect: Matrix<i32> = matrix![
///     [1, 2, 3],
///     [4, 5, 6],
/// ];
/// assert_eq!(rect.shape(), (2, 3));
/// assert_eq!(rect[(1, 2)], 6);
///
/// let col: Matrix<i32> = matrix!([[1], [2], [3]]);
/// assert_eq!(col.shape(), (3, 1));
/// ```
///
/// Empty invocations produce an empty `0 × 0` [`SquareMatrix`](crate::SquareMatrix):
///
/// ```
/// use ::matrix::{SquareMatrix, matrix};
///
/// let empty: SquareMatrix<f64> = matrix![];
/// assert_eq!(empty.dim(), 0);
///
/// let empty2: SquareMatrix<f64> = matrix!([]);
/// assert_eq!(empty2.dim(), 0);
/// ```
///
/// Ragged rows fail to compile:
///
/// ```compile_fail
/// use matrix::matrix;
///
/// let _bad = matrix![[1, 2], [3, 4, 5]];
/// ```
#[macro_export]
macro_rules! matrix {
    // Internal: both row and column lists exhausted => rows == cols => SquareMatrix
    (@check_square () (); $array:expr) => {
        $crate::__macro_support::from_square_array($array)
    };
    // Internal: peel 4 rows and 4 columns at a time to support large literals within recursion_limit
    (@check_square
        ($r1:tt $r2:tt $r3:tt $r4:tt $($r_tail:tt)*)
        ($c1:expr, $c2:expr, $c3:expr, $c4:expr $(, $c_tail:expr)*);
        $array:expr
    ) => {
        $crate::matrix!(@check_square ($($r_tail)*) ($($c_tail),*); $array)
    };
    // Internal: peel 1 row and 1 column at a time
    (@check_square
        ($r_head:tt $($r_tail:tt)*)
        ($c_head:expr $(, $c_tail:expr)*);
        $array:expr
    ) => {
        $crate::matrix!(@check_square ($($r_tail)*) ($($c_tail),*); $array)
    };
    // Internal: one list exhausted before the other => rows != cols => Matrix
    (@check_square ($($r:tt)*) ($($c:expr),*); $array:expr) => {
        $crate::__macro_support::from_array($array)
    };

    // Internal: normalize row list and dispatch to @check_square
    (@rows [ $($first:expr),* $(,)? ] $(, [ $($rest:expr),* $(,)? ] )* $(,)?) => {
        $crate::matrix!(
            @check_square
            (_ $( [ $($rest),* ] )*)
            ($($first),*);
            [ [ $($first),* ] $(, [ $($rest),* ] )* ]
        )
    };

    // Empty 0×0 matrix (0 == 0 => SquareMatrix)
    () => {
        $crate::__macro_support::from_square_array::<_, 0>([])
    };
    ([]) => {
        $crate::__macro_support::from_square_array::<_, 0>([])
    };

    // Array-of-arrays literal: matrix!([[a, b], [c, d]])
    ([ $( [ $($elem:expr),* $(,)? ] ),+ $(,)? ]) => {
        $crate::matrix!(@rows $( [ $($elem),* ] ),+)
    };

    // Row-list syntax: matrix![[a, b], [c, d]]
    ($( [ $($elem:expr),* $(,)? ] ),+ $(,)?) => {
        $crate::matrix!(@rows $( [ $($elem),* ] ),+)
    };
}
