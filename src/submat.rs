//! Internal non-aliasing 2D strided submatrix views (`SubMatRef` / `SubMatMut`).
//!
//! Unlike 1D slice-backed views (`&mut [T]`), `SubMatRef` and `SubMatMut` track raw
//! provenance via `NonNull<T>` and never materialize flat 1D slices spanning across
//! non-contiguous rows. This enables 100% sound 2D row splits, column splits, 4-quadrant
//! splits, and disjoint parallel row/column chunking without overlapping `&[T]`/`&mut [T]`
//! aliasing UB.

use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::matrix::Matrix;
use crate::thread_pool::global_pool;
use crate::view::{MatrixView, MatrixViewMut};

/// Verifies that every `(r, c)` in `0..rows × 0..cols` maps to a strictly distinct
/// element offset `r * rs + c * cs`.
#[inline]
pub(crate) fn is_non_aliasing_strides(rows: usize, cols: usize, rs: usize, cs: usize) -> bool {
    if rows <= 1 && cols <= 1 {
        return true;
    }
    if rows == 0 || cols == 0 {
        return true;
    }
    if (rows > 1 && rs == 0) || (cols > 1 && cs == 0) {
        return false;
    }
    let row_major_ok =
        (cols <= 1 || cs >= 1) && (rows <= 1 || rs >= cols.saturating_mul(cs.max(1)));
    let col_major_ok =
        (rows <= 1 || rs >= 1) && (cols <= 1 || cs >= rows.saturating_mul(rs.max(1)));
    row_major_ok || col_major_ok
}

/// Read-only 2D strided submatrix view backed by `NonNull<T>`.
pub(crate) struct SubMatRef<'a, T> {
    ptr: NonNull<T>,
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
    _marker: PhantomData<&'a T>,
}

impl<T> Copy for SubMatRef<'_, T> {}
impl<T> Clone for SubMatRef<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

// SAFETY: `SubMatRef<'a, T>` provides read-only access to `T` elements valid for `'a`,
// mirroring `&'a [T]`'s `Send`/`Sync` bounds.
unsafe impl<T: Sync> Send for SubMatRef<'_, T> {}
unsafe impl<T: Sync> Sync for SubMatRef<'_, T> {}

impl<'a, T> SubMatRef<'a, T> {
    /// Constructs a `SubMatRef` from a validated [`MatrixView`].
    #[inline]
    pub(crate) fn from_view(view: &MatrixView<'a, T>) -> Self {
        let (rows, cols) = view.shape();
        if rows == 0 || cols == 0 {
            return Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs: view.row_stride(),
                cs: view.col_stride(),
                _marker: PhantomData,
            };
        }
        let ptr = NonNull::from_ref(view.data_from_offset()).cast::<T>();
        Self {
            ptr,
            rows,
            cols,
            rs: view.row_stride(),
            cs: view.col_stride(),
            _marker: PhantomData,
        }
    }

    /// Constructs a `SubMatRef` from a slice after verifying bounds.
    #[inline]
    pub(crate) fn from_slice(
        data: &'a [T],
        rows: usize,
        cols: usize,
        rs: usize,
        cs: usize,
    ) -> Self {
        if rows == 0 || cols == 0 {
            return Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs,
                cs,
                _marker: PhantomData,
            };
        }
        let max_idx = (rows - 1)
            .checked_mul(rs)
            .and_then(|v| v.checked_add((cols - 1).checked_mul(cs)?))
            .expect("SubMatRef stride overflow");
        assert!(max_idx < data.len(), "SubMatRef out of slice bounds");
        let ptr = NonNull::from_ref(data).cast::<T>();
        Self {
            ptr,
            rows,
            cols,
            rs,
            cs,
            _marker: PhantomData,
        }
    }

    /// Constructs a row-major `SubMatRef` (`cs == 1`) from a slice with leading dimension `ld`.
    #[inline]
    pub(crate) fn from_row_major(data: &'a [T], rows: usize, cols: usize, ld: usize) -> Self {
        Self::from_slice(data, rows, cols, ld, 1)
    }

    #[inline]
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub(crate) const fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub(crate) const fn row_stride(&self) -> usize {
        self.rs
    }

    #[inline]
    pub(crate) const fn col_stride(&self) -> usize {
        self.cs
    }

    /// Zero-copy transpose view.
    #[inline]
    pub(crate) const fn t(&self) -> Self {
        Self {
            ptr: self.ptr,
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
            _marker: PhantomData,
        }
    }

    /// Zero-copy submatrix view at `(r0..r0+rows, c0..c0+cols)`.
    #[inline]
    pub(crate) fn submatrix(&self, r0: usize, c0: usize, rows: usize, cols: usize) -> Self {
        assert!(
            r0.checked_add(rows).is_some_and(|e| e <= self.rows)
                && c0.checked_add(cols).is_some_and(|e| e <= self.cols)
        );
        if rows == 0 || cols == 0 {
            return Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            };
        }
        // SAFETY: `r0 < self.rows` and `c0 < self.cols`, so `(r0, c0)` is within the parent view.
        let ptr = unsafe { self.ptr.add(r0 * self.rs + c0 * self.cs) };
        Self {
            ptr,
            rows,
            cols,
            rs: self.rs,
            cs: self.cs,
            _marker: PhantomData,
        }
    }

    /// Splits vertically at row `mid` into `(top, bottom)`.
    #[inline]
    pub(crate) fn split_at_row(&self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.rows);
        (
            self.submatrix(0, 0, mid, self.cols),
            self.submatrix(mid, 0, self.rows - mid, self.cols),
        )
    }

    /// Splits horizontally at column `mid` into `(left, right)`.
    #[inline]
    pub(crate) fn split_at_col(&self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.cols);
        (
            self.submatrix(0, 0, self.rows, mid),
            self.submatrix(0, mid, self.rows, self.cols - mid),
        )
    }

    /// Reads element `(r, c)`.
    #[inline]
    pub(crate) fn get(&self, r: usize, c: usize) -> T
    where
        T: Copy,
    {
        assert!(r < self.rows && c < self.cols);
        // SAFETY: `(r, c)` is within bounds of this view.
        unsafe { *self.ptr.as_ptr().add(r * self.rs + c * self.cs) }
    }

    /// Returns row `r` as a contiguous slice of length `cols` (requires `col_stride == 1`).
    #[inline]
    pub(crate) fn row(&self, r: usize) -> &'a [T] {
        assert!(r < self.rows && self.cs == 1);
        if self.cols == 0 {
            return &[];
        }
        // SAFETY: `cs == 1` and `r < self.rows`, so `cols` contiguous elements starting at
        // `ptr + r * rs` are valid and readable for `'a`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(r * self.rs), self.cols) }
    }
}

/// Exclusive mutable 2D strided submatrix view backed by `NonNull<T>`.
///
/// Guarantees every addressable `(r, c)` in `0..rows × 0..cols` maps to a strictly distinct
/// memory location with exclusive mutable access for `'a`.
pub(crate) struct SubMatMut<'a, T> {
    ptr: NonNull<T>,
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
    _marker: PhantomData<&'a mut T>,
}

// SAFETY: `SubMatMut<'a, T>` holds exclusive mutable access to its disjoint 2D elements
// for `'a`, mirroring `&'a mut [T]`'s `Send`/`Sync` bounds.
unsafe impl<T: Send> Send for SubMatMut<'_, T> {}
unsafe impl<T: Sync> Sync for SubMatMut<'_, T> {}

impl<'a, T> SubMatMut<'a, T> {
    /// Constructs a `SubMatMut` covering an entire owned [`Matrix`].
    #[inline]
    pub(crate) fn from_matrix(m: &'a mut Matrix<T>) -> Self {
        let (rows, cols) = m.shape();
        Self::from_row_major(m.as_mut_slice(), rows, cols, cols)
    }

    /// Constructs a row-major `SubMatMut` (`cs == 1`) from a mutable slice with stride `ld`.
    #[inline]
    pub(crate) fn from_row_major(data: &'a mut [T], rows: usize, cols: usize, ld: usize) -> Self {
        if rows == 0 || cols == 0 {
            return Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs: ld,
                cs: 1,
                _marker: PhantomData,
            };
        }
        assert!(
            rows <= 1 || ld >= cols,
            "SubMatMut row stride aliases columns"
        );
        let max_idx = (rows - 1)
            .checked_mul(ld)
            .and_then(|v| v.checked_add(cols - 1))
            .expect("SubMatMut stride overflow");
        assert!(max_idx < data.len(), "SubMatMut out of slice bounds");
        let ptr = NonNull::from_mut(data).cast::<T>();
        Self {
            ptr,
            rows,
            cols,
            rs: ld,
            cs: 1,
            _marker: PhantomData,
        }
    }

    /// Constructs a `SubMatMut` from a [`MatrixViewMut`] if its strides are non-aliasing.
    #[inline]
    pub(crate) fn try_from_view_mut(view: &'a mut MatrixViewMut<'_, T>) -> Option<Self> {
        let (rows, cols) = view.shape();
        let rs = view.row_stride();
        let cs = view.col_stride();
        if !is_non_aliasing_strides(rows, cols, rs, cs) {
            return None;
        }
        if rows == 0 || cols == 0 {
            return Some(Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs,
                cs,
                _marker: PhantomData,
            });
        }
        let ptr = NonNull::from_mut(view.data_from_offset_mut()).cast::<T>();
        Some(Self {
            ptr,
            rows,
            cols,
            rs,
            cs,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub(crate) const fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub(crate) const fn row_stride(&self) -> usize {
        self.rs
    }

    #[inline]
    pub(crate) const fn col_stride(&self) -> usize {
        self.cs
    }

    /// Reborrows as a read-only [`SubMatRef`].
    #[inline]
    pub(crate) const fn as_ref(&self) -> SubMatRef<'_, T> {
        SubMatRef {
            ptr: self.ptr,
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
            _marker: PhantomData,
        }
    }

    /// Reborrows with a shorter mutable lifetime.
    #[inline]
    pub(crate) const fn rb_mut(&mut self) -> SubMatMut<'_, T> {
        SubMatMut {
            ptr: self.ptr,
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
            _marker: PhantomData,
        }
    }

    /// Consumes and returns a submatrix at `(r0..r0+rows, c0..c0+cols)`.
    #[inline]
    pub(crate) fn submatrix_mut(self, r0: usize, c0: usize, rows: usize, cols: usize) -> Self {
        assert!(
            r0.checked_add(rows).is_some_and(|e| e <= self.rows)
                && c0.checked_add(cols).is_some_and(|e| e <= self.cols)
        );
        if rows == 0 || cols == 0 {
            return Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            };
        }
        // SAFETY: Subrectangle lies within the exclusively owned parent view.
        let ptr = unsafe { self.ptr.add(r0 * self.rs + c0 * self.cs) };
        Self {
            ptr,
            rows,
            cols,
            rs: self.rs,
            cs: self.cs,
            _marker: PhantomData,
        }
    }

    /// Splits vertically at row `mid` into disjoint `(top, bottom)`.
    #[inline]
    pub(crate) fn split_at_row_mut(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.rows);
        let top = if mid == 0 || self.cols == 0 {
            Self {
                ptr: NonNull::dangling(),
                rows: mid,
                cols: self.cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        } else {
            Self {
                ptr: self.ptr,
                rows: mid,
                cols: self.cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        };
        let bot_rows = self.rows - mid;
        let bot = if bot_rows == 0 || self.cols == 0 {
            Self {
                ptr: NonNull::dangling(),
                rows: bot_rows,
                cols: self.cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        } else {
            // SAFETY: Non-aliasing parent view ensures rows `0..mid` and `mid..rows` are disjoint.
            let ptr = unsafe { self.ptr.add(mid * self.rs) };
            Self {
                ptr,
                rows: bot_rows,
                cols: self.cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        };
        (top, bot)
    }

    /// Splits horizontally at column `mid` into disjoint `(left, right)`.
    #[inline]
    pub(crate) fn split_at_col_mut(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.cols);
        let left = if self.rows == 0 || mid == 0 {
            Self {
                ptr: NonNull::dangling(),
                rows: self.rows,
                cols: mid,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        } else {
            Self {
                ptr: self.ptr,
                rows: self.rows,
                cols: mid,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        };
        let right_cols = self.cols - mid;
        let right = if self.rows == 0 || right_cols == 0 {
            Self {
                ptr: NonNull::dangling(),
                rows: self.rows,
                cols: right_cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        } else {
            // SAFETY: Non-aliasing parent view ensures cols `0..mid` and `mid..cols` are disjoint.
            let ptr = unsafe { self.ptr.add(mid * self.cs) };
            Self {
                ptr,
                rows: self.rows,
                cols: right_cols,
                rs: self.rs,
                cs: self.cs,
                _marker: PhantomData,
            }
        };
        (left, right)
    }

    /// Splits into 4 disjoint quadrants `(top_left, top_right, bot_left, bot_right)`.
    #[inline]
    pub(crate) fn split_at_mut(self, r: usize, c: usize) -> (Self, Self, Self, Self) {
        let (top, bot) = self.split_at_row_mut(r);
        let (tl, tr) = top.split_at_col_mut(c);
        let (bl, br) = bot.split_at_col_mut(c);
        (tl, tr, bl, br)
    }

    /// Reads element `(r, c)`.
    #[inline]
    pub(crate) fn get(&self, r: usize, c: usize) -> T
    where
        T: Copy,
    {
        self.as_ref().get(r, c)
    }

    /// Writes element `(r, c)`.
    #[inline]
    pub(crate) fn set(&mut self, r: usize, c: usize, val: T) {
        *self.get_mut(r, c) = val;
    }

    /// Returns a mutable reference to element `(r, c)`.
    #[inline]
    pub(crate) fn get_mut(&mut self, r: usize, c: usize) -> &mut T {
        assert!(r < self.rows && c < self.cols);
        // SAFETY: `(r, c)` is within bounds of this exclusively owned view.
        unsafe { &mut *self.ptr.as_ptr().add(r * self.rs + c * self.cs) }
    }

    /// Returns row `r` as an immutable contiguous slice of length `cols` (requires `cs == 1`).
    #[inline]
    pub(crate) fn row(&self, r: usize) -> &[T] {
        self.as_ref().row(r)
    }

    /// Returns row `r` as a mutable contiguous slice of length `cols` (requires `cs == 1`).
    #[inline]
    pub(crate) fn row_mut(&mut self, r: usize) -> &mut [T] {
        assert!(r < self.rows && self.cs == 1);
        if self.cols == 0 {
            return &mut [];
        }
        // SAFETY: `cs == 1` and `r < self.rows`; exclusive access guaranteed by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(r * self.rs), self.cols) }
    }

    /// Returns mutable slices for 4 consecutive rows `r..r+4` (requires `cs == 1`).
    #[inline]
    pub(crate) fn rows4_mut(&mut self, r: usize) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
        assert!(r.checked_add(4).is_some_and(|e| e <= self.rows) && self.cs == 1);
        if self.cols == 0 {
            return (&mut [], &mut [], &mut [], &mut []);
        }
        let p = self.ptr.as_ptr();
        let rs = self.rs;
        let cols = self.cols;
        // SAFETY: Non-aliasing view guarantees distinct rows `r..r+4` do not overlap.
        unsafe {
            (
                std::slice::from_raw_parts_mut(p.add(r * rs), cols),
                std::slice::from_raw_parts_mut(p.add((r + 1) * rs), cols),
                std::slice::from_raw_parts_mut(p.add((r + 2) * rs), cols),
                std::slice::from_raw_parts_mut(p.add((r + 3) * rs), cols),
            )
        }
    }

    /// Swaps rows `r1` and `r2` in place (requires `cs == 1`).
    #[inline]
    pub(crate) fn swap_rows(&mut self, r1: usize, r2: usize) {
        assert!(r1 < self.rows && r2 < self.rows && self.cs == 1);
        if r1 == r2 || self.cols == 0 {
            return;
        }
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        let (mut top, mut bot) = self.rb_mut().split_at_row_mut(hi);
        top.row_mut(lo).swap_with_slice(bot.row_mut(0));
    }

    /// Executes `T::gemm_microkernel_tile` on the in-bounds `(r0..r0+mr_eff, c0..c0+nr_eff)` tile.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_microkernel_at(
        &mut self,
        r0: usize,
        c0: usize,
        kc: usize,
        alpha: T,
        a_panel: &[T],
        b_panel: &[T],
        beta: T,
        mr_eff: usize,
        nr_eff: usize,
    ) where
        T: crate::traits::Ring,
    {
        let tile = MicroTileMut::from_submat(self.rb_mut().submatrix_mut(r0, c0, mr_eff, nr_eff));
        if mr_eff == 0 || nr_eff == 0 {
            return;
        }
        T::gemm_microkernel_tile(kc, alpha, a_panel, b_panel, beta, tile);
    }

    /// Executes `T::gemm_microkernel_tile_strided_b` on `(r0..r0+mr_eff, c0..c0+nr_eff)` reading
    /// directly from row-contiguous `b_block` (with `b_block.col_stride() == 1` and `c0_b + nr_eff <= b_block.cols()`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_microkernel_strided_b_at(
        &mut self,
        r0: usize,
        c0: usize,
        kc: usize,
        alpha: T,
        a_panel: &[T],
        b_block: SubMatRef<'_, T>,
        b_col: usize,
        beta: T,
        mr_eff: usize,
        nr_eff: usize,
    ) where
        T: crate::traits::Ring,
    {
        debug_assert_eq!(b_block.col_stride(), 1);
        debug_assert!(b_block.rows() >= kc && b_col + nr_eff <= b_block.cols());
        let tile = MicroTileMut::from_submat(self.rb_mut().submatrix_mut(r0, c0, mr_eff, nr_eff));
        if mr_eff == 0 || nr_eff == 0 || kc == 0 {
            return;
        }
        let b_tile = MicroTileRef::from_submat(b_block.submatrix(0, b_col, kc, nr_eff));
        T::gemm_microkernel_tile_strided_b(kc, alpha, a_panel, b_tile, beta, tile);
    }

    /// Dispatches disjoint row chunks of height `chunk_rows` in parallel across the global pool.
    pub(crate) fn par_for_row_chunks_mut<F>(&mut self, chunk_rows: usize, f: F)
    where
        T: Send,
        F: Fn(usize, SubMatMut<'_, T>) + Sync,
    {
        assert!(chunk_rows > 0);
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        let num_chunks = self.rows.div_ceil(chunk_rows);
        let mut rem = Some(self.rb_mut());
        let mut next_chunk = || {
            let cur = rem.take()?;
            if cur.rows > chunk_rows {
                let (head, tail) = cur.split_at_row_mut(chunk_rows);
                rem = Some(tail);
                Some(head)
            } else {
                Some(cur)
            }
        };
        dispatch_submat_chunks(num_chunks, &mut next_chunk, f);
    }

    /// Dispatches disjoint row chunks of height `chunk_rows` in reverse order
    /// (bottom-most rows first for longest-processing-time-first triangular load balancing).
    pub(crate) fn par_for_row_chunks_rev_mut<F>(&mut self, chunk_rows: usize, f: F)
    where
        T: Send,
        F: Fn(usize, SubMatMut<'_, T>) + Sync,
    {
        assert!(chunk_rows > 0);
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        let num_chunks = self.rows.div_ceil(chunk_rows);
        let mut rem = Some(self.rb_mut());
        let mut next_chunk = || {
            let cur = rem.take()?;
            if cur.rows > chunk_rows {
                let (head, tail) = cur.split_at_row_mut(chunk_rows);
                rem = Some(tail);
                Some(head)
            } else {
                Some(cur)
            }
        };
        dispatch_submat_chunks_rev(num_chunks, &mut next_chunk, f);
    }

    /// Dispatches disjoint 2D tiles for guided BLIS parallel GEMM:
    /// `big_tasks` full-width slabs of `big_rows` rows, followed by `tail_panels` row slabs
    /// of `tail_rows` rows each split into `tail_col_tiles` columns of width `tail_cols`.
    ///
    /// `with_ctx` wraps each participating thread's tile-stealing loop so per-thread state
    /// (such as Apple AMX context and A-pack scratch buffers) is acquired once per worker
    /// rather than once per tile.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn par_for_guided_tiles_capped_mut<S: ?Sized, C, F>(
        &mut self,
        max_threads: usize,
        big_tasks: usize,
        big_rows: usize,
        tail_panels: usize,
        tail_rows: usize,
        tail_col_tiles: usize,
        tail_cols: usize,
        with_ctx: C,
        f: F,
    ) where
        T: Send,
        C: Fn(&mut dyn FnMut(&mut S)) + Sync,
        F: Fn(&mut S, usize, SubMatMut<'_, T>) + Sync,
    {
        let total_tiles = big_tasks + tail_panels * tail_col_tiles;
        if total_tiles == 0 || self.rows == 0 || self.cols == 0 {
            return;
        }
        let mut rem_rows = Some(self.rb_mut());
        let mut cur_tail_row: Option<SubMatMut<'_, T>> = None;
        let mut produced_big = 0usize;
        let mut cur_col_idx = 0usize;
        let mut next_chunk = || -> Option<SubMatMut<'_, T>> {
            if produced_big < big_tasks {
                produced_big += 1;
                let cur = rem_rows.take()?;
                if cur.rows > big_rows {
                    let (head, tail) = cur.split_at_row_mut(big_rows);
                    rem_rows = Some(tail);
                    return Some(head);
                }
                return Some(cur);
            }
            if cur_tail_row.is_none() {
                let cur = rem_rows.take()?;
                if cur.rows > tail_rows {
                    let (head, tail) = cur.split_at_row_mut(tail_rows);
                    rem_rows = Some(tail);
                    cur_tail_row = Some(head);
                } else {
                    cur_tail_row = Some(cur);
                }
                cur_col_idx = 0;
            }
            let row_slab = cur_tail_row.take()?;
            cur_col_idx += 1;
            if cur_col_idx < tail_col_tiles && row_slab.cols > tail_cols {
                let (head, tail) = row_slab.split_at_col_mut(tail_cols);
                cur_tail_row = Some(tail);
                Some(head)
            } else {
                Some(row_slab)
            }
        };
        dispatch_submat_chunks_capped_with_ctx(
            max_threads,
            total_tiles,
            &mut next_chunk,
            with_ctx,
            f,
        );
    }

    /// Dispatches disjoint column chunks of width `chunk_cols` in parallel across the global pool.
    pub(crate) fn par_for_col_chunks_mut<F>(&mut self, chunk_cols: usize, f: F)
    where
        T: Send,
        F: Fn(usize, SubMatMut<'_, T>) + Sync,
    {
        assert!(chunk_cols > 0);
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        let num_chunks = self.cols.div_ceil(chunk_cols);
        let mut rem = Some(self.rb_mut());
        let mut next_chunk = || {
            let cur = rem.take()?;
            if cur.cols > chunk_cols {
                let (head, tail) = cur.split_at_col_mut(chunk_cols);
                rem = Some(tail);
                Some(head)
            } else {
                Some(cur)
            }
        };
        dispatch_submat_chunks(num_chunks, &mut next_chunk, f);
    }
}

/// Safe read-only 2D strided micro-tile handle passed to strided-B GEMM micro-kernels.
///
/// Tracks raw provenance via `NonNull<T>` without materializing a flat 1D `&[T]` slice across
/// inter-row gaps, preserving disjointness with sibling column-split `SubMatMut` views.
#[doc(hidden)]
pub struct MicroTileRef<'a, T> {
    ptr: NonNull<T>,
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
    _marker: PhantomData<&'a T>,
}

impl<T> Copy for MicroTileRef<'_, T> {}
impl<T> Clone for MicroTileRef<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> MicroTileRef<'a, T> {
    /// Wraps an already-validated [`SubMatRef`] tile.
    #[inline]
    pub(crate) const fn from_submat(sub: SubMatRef<'a, T>) -> Self {
        Self {
            ptr: sub.ptr,
            rows: sub.rows,
            cols: sub.cols,
            rs: sub.rs,
            cs: sub.cs,
            _marker: PhantomData,
        }
    }

    /// Constructs a row-major `MicroTileRef` (`col_stride == 1`) from a slice after verifying bounds.
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "macos")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) fn from_row_major_slice(data: &'a [T], rows: usize, cols: usize, rs: usize) -> Self {
        Self::from_submat(SubMatRef::from_row_major(data, rows, cols, rs))
    }

    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "macos")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "macos")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn cols(&self) -> usize {
        self.cols
    }

    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "macos")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn row_stride(&self) -> usize {
        self.rs
    }

    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "macos")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn col_stride(&self) -> usize {
        self.cs
    }

    /// Returns the raw base pointer for architecture-specific SIMD/AMX micro-kernels.
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "macos")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }
}

/// Safe mutable 2D strided micro-tile handle passed to GEMM micro-kernels.
///
/// Holds exclusive mutable access to every `(r, c)` in `0..rows × 0..cols` at offset
/// `r * row_stride + c * col_stride` without materializing an overlapping 1D `&mut [T]`
/// slice across non-contiguous rows.
#[doc(hidden)]
pub struct MicroTileMut<'a, T> {
    ptr: NonNull<T>,
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T> MicroTileMut<'a, T> {
    /// Wraps an already-validated [`SubMatMut`] tile, consuming it to transfer exclusive access.
    #[inline]
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) const fn from_submat(sub: SubMatMut<'a, T>) -> Self {
        Self {
            ptr: sub.ptr,
            rows: sub.rows,
            cols: sub.cols,
            rs: sub.rs,
            cs: sub.cs,
            _marker: PhantomData,
        }
    }

    /// Constructs a `MicroTileMut` from a mutable slice after verifying stride bounds.
    #[inline]
    pub(crate) fn from_strided_slice(
        data: &'a mut [T],
        rows: usize,
        cols: usize,
        rs: usize,
        cs: usize,
    ) -> Self {
        if rows == 0 || cols == 0 {
            return Self {
                ptr: NonNull::dangling(),
                rows,
                cols,
                rs,
                cs,
                _marker: PhantomData,
            };
        }
        let max_idx = (rows - 1)
            .checked_mul(rs)
            .and_then(|r| r.checked_add((cols - 1).checked_mul(cs)?))
            .expect("gemm_microkernel stride overflow");
        assert!(
            max_idx < data.len(),
            "gemm_microkernel output out of bounds"
        );
        Self {
            ptr: NonNull::from_mut(data).cast::<T>(),
            rows,
            cols,
            rs,
            cs,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub(crate) const fn cols(&self) -> usize {
        self.cols
    }

    #[cfg_attr(
        not(any(
            all(target_arch = "aarch64", target_os = "macos"),
            all(target_arch = "aarch64", target_feature = "neon")
        )),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn row_stride(&self) -> usize {
        self.rs
    }

    #[cfg_attr(
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_os = "macos"),
            all(target_arch = "aarch64", target_feature = "neon")
        )),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn col_stride(&self) -> usize {
        self.cs
    }

    /// Returns a mutable reference to element `(r, c)`.
    #[inline]
    pub(crate) fn get_mut(&mut self, r: usize, c: usize) -> &mut T {
        assert!(r < self.rows && c < self.cols);
        // SAFETY: `(r, c)` is within bounds of this exclusively borrowed tile, and `&mut self`
        // prevents creating aliasing mutable references even if strides repeat an element.
        unsafe { &mut *self.ptr.as_ptr().add(r * self.rs + c * self.cs) }
    }

    /// Returns row `r` as a mutable contiguous slice of length `cols` (requires `col_stride == 1`).
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_feature = "neon")),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) fn row_mut(&mut self, r: usize) -> &mut [T] {
        assert!(r < self.rows && self.cs == 1);
        if self.cols == 0 {
            return &mut [];
        }
        // SAFETY: `cs == 1` and `r < self.rows`, so `cols` contiguous elements starting at
        // `ptr + r * rs` lie within bounds, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(r * self.rs), self.cols) }
    }

    /// Returns the raw base pointer for architecture-specific SIMD micro-kernels.
    #[cfg_attr(
        not(any(
            all(target_arch = "aarch64", target_os = "macos"),
            all(target_arch = "aarch64", target_feature = "neon")
        )),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) const fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

/// Safe lock-contention-free dispatch of disjoint [`SubMatMut`] slabs across `global_pool()`:
/// each task `tid` takes its own dedicated `Mutex<Option<SubMatMut>>` slot.
fn dispatch_submat_chunks<'a, T, N, F>(num_chunks: usize, next_chunk: &mut N, f: F)
where
    T: Send + 'a,
    N: FnMut() -> Option<SubMatMut<'a, T>>,
    F: Fn(usize, SubMatMut<'_, T>) + Sync,
{
    dispatch_submat_chunks_capped(global_pool().num_threads(), num_chunks, next_chunk, f);
}

fn dispatch_submat_chunks_capped_with_ctx<'a, T, S: ?Sized, N, C, F>(
    max_threads: usize,
    num_chunks: usize,
    next_chunk: &mut N,
    with_ctx: C,
    f: F,
) where
    T: Send + 'a,
    N: FnMut() -> Option<SubMatMut<'a, T>>,
    C: Fn(&mut dyn FnMut(&mut S)) + Sync,
    F: Fn(&mut S, usize, SubMatMut<'_, T>) + Sync,
{
    let pool = global_pool();
    let eff_threads = max_threads.min(pool.num_threads()).min(num_chunks).max(1);
    let next_tile = AtomicUsize::new(0);
    macro_rules! run_stack_ctx {
        ($n:expr) => {{
            let mut slots: [Mutex<Option<SubMatMut<'a, T>>>; $n] = [const { Mutex::new(None) }; $n];
            for slot in slots.iter_mut().take(num_chunks) {
                *slot
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = next_chunk();
            }
            pool.parallel_for_capped(eff_threads, eff_threads, |_| {
                if next_tile.load(Ordering::Relaxed) >= num_chunks {
                    return;
                }
                let mut body = |state: &mut S| loop {
                    let tid = next_tile.fetch_add(1, Ordering::Relaxed);
                    if tid >= num_chunks {
                        break;
                    }
                    let sub = slots[tid]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    if let Some(sub) = sub {
                        f(state, tid, sub);
                    }
                };
                with_ctx(&mut body);
            });
        }};
    }
    if num_chunks <= 8 {
        run_stack_ctx!(8);
    } else if num_chunks <= 16 {
        run_stack_ctx!(16);
    } else if num_chunks <= 64 {
        run_stack_ctx!(64);
    } else if num_chunks <= 128 {
        run_stack_ctx!(128);
    } else {
        let slots: Vec<Mutex<Option<SubMatMut<'a, T>>>> =
            (0..num_chunks).map(|_| Mutex::new(next_chunk())).collect();
        pool.parallel_for_capped(eff_threads, eff_threads, |_| {
            if next_tile.load(Ordering::Relaxed) >= num_chunks {
                return;
            }
            let mut body = |state: &mut S| loop {
                let tid = next_tile.fetch_add(1, Ordering::Relaxed);
                if tid >= num_chunks {
                    break;
                }
                let sub = slots[tid]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some(sub) = sub {
                    f(state, tid, sub);
                }
            };
            with_ctx(&mut body);
        });
    }
}

fn dispatch_submat_chunks_capped<'a, T, N, F>(
    max_threads: usize,
    num_chunks: usize,
    next_chunk: &mut N,
    f: F,
) where
    T: Send + 'a,
    N: FnMut() -> Option<SubMatMut<'a, T>>,
    F: Fn(usize, SubMatMut<'_, T>) + Sync,
{
    macro_rules! run_stack {
        ($n:expr) => {{
            let mut slots: [Mutex<Option<SubMatMut<'a, T>>>; $n] = [const { Mutex::new(None) }; $n];
            for slot in slots.iter_mut().take(num_chunks) {
                *slot
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = next_chunk();
            }
            global_pool().parallel_for_capped(max_threads, num_chunks, |tid| {
                let sub = slots[tid]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some(sub) = sub {
                    f(tid, sub);
                }
            });
        }};
    }
    if num_chunks <= 8 {
        run_stack!(8);
    } else if num_chunks <= 16 {
        run_stack!(16);
    } else if num_chunks <= 64 {
        run_stack!(64);
    } else if num_chunks <= 128 {
        run_stack!(128);
    } else {
        let slots: Vec<Mutex<Option<SubMatMut<'a, T>>>> =
            (0..num_chunks).map(|_| Mutex::new(next_chunk())).collect();
        global_pool().parallel_for_capped(max_threads, num_chunks, |tid| {
            let sub = slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(sub) = sub {
                f(tid, sub);
            }
        });
    }
}

/// Same as [`dispatch_submat_chunks`], but schedules chunk `num_chunks - 1` as task 0
/// down to chunk `0` as task `num_chunks - 1`, passing the logical chunk index `rp` to `f`.
fn dispatch_submat_chunks_rev<'a, T, N, F>(num_chunks: usize, next_chunk: &mut N, f: F)
where
    T: Send + 'a,
    N: FnMut() -> Option<SubMatMut<'a, T>>,
    F: Fn(usize, SubMatMut<'_, T>) + Sync,
{
    macro_rules! run_stack_rev {
        ($n:expr) => {{
            let mut slots: [Mutex<Option<SubMatMut<'a, T>>>; $n] = [const { Mutex::new(None) }; $n];
            for rp in 0..num_chunks {
                *slots[num_chunks - 1 - rp]
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = next_chunk();
            }
            global_pool().parallel_for(num_chunks, |tid| {
                let rp = num_chunks - 1 - tid;
                let sub = slots[tid]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some(sub) = sub {
                    f(rp, sub);
                }
            });
        }};
    }
    if num_chunks <= 8 {
        run_stack_rev!(8);
    } else if num_chunks <= 16 {
        run_stack_rev!(16);
    } else if num_chunks <= 64 {
        run_stack_rev!(64);
    } else if num_chunks <= 128 {
        run_stack_rev!(128);
    } else {
        let mut slots: Vec<Mutex<Option<SubMatMut<'a, T>>>> =
            (0..num_chunks).map(|_| Mutex::new(None)).collect();
        for rp in 0..num_chunks {
            *slots[num_chunks - 1 - rp]
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = next_chunk();
        }
        global_pool().parallel_for(num_chunks, |tid| {
            let rp = num_chunks - 1 - tid;
            let sub = slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(sub) = sub {
                f(rp, sub);
            }
        });
    }
}
