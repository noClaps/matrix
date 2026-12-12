//! Zero-dependency reusable scoped thread pool with lock-free dispatch and dynamic work stealing.
//!
//! Uses a phase-locked `OPEN_BIT | active_workers` atomic state so the caller closes a job
//! immediately once all tasks are claimed and only waits for workers that actually entered the
//! job — never stalling on sleeping or OS-preempted workers that have no remaining work.

use std::any::Any;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

const OPEN_BIT: usize = 1 << (usize::BITS - 1);

#[repr(align(128))]
struct CachePadded<T>(T);

struct Shared {
    /// Phase-locked job gate: `OPEN_BIT` indicates workers may enter the current job;
    /// lower bits count workers currently inside the job closure.
    /// Placed on its own 128-byte cache line so worker `next_task` steals do not
    /// false-share with caller polling or worker entry/exit.
    job_state: CachePadded<AtomicUsize>,
    /// Atomic task cursor stolen concurrently by caller and workers; isolated on its
    /// own 128-byte cache line to avoid false sharing with read-only job metadata.
    next_task: CachePadded<AtomicUsize>,
    /// Read-mostly per-job metadata written once by caller before opening the gate.
    meta: CachePadded<JobMeta>,
    /// Number of worker threads currently sleeping on `worker_cv`.
    sleeping_workers: AtomicUsize,
    /// Signals workers to exit during `ThreadPool::drop`.
    shutdown_atomic: AtomicBool,
    /// Set to `true` when any worker catches a panic during the active job.
    has_panic: AtomicBool,
    /// First panic payload caught by a worker thread during the active job.
    worker_panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Mutex & Condvar used ONLY when workers park after their spin window expires.
    sleep_mutex: Mutex<()>,
    worker_cv: Condvar,
}

struct JobMeta {
    /// Maximum number of background workers allowed to enter the current job.
    max_workers: AtomicUsize,
    /// Current job closure pointer. Written by caller only when `job_state == 0`;
    /// read by workers only while holding an active-worker count in `job_state`.
    func_ptr: UnsafeCell<*const (dyn Fn(usize) + Sync)>,
    num_tasks: AtomicUsize,
    /// Monotonically incremented on every job dispatch.
    gen_atomic: AtomicUsize,
}

// SAFETY: Access to `func_ptr` is strictly synchronized via `job_state` Acquire/Release protocol.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Reusable multi-threaded executor supporting zero-allocation scoped `parallel_for`.
pub struct ThreadPool {
    num_threads: usize,
    shared: Arc<Shared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    busy: AtomicBool,
}

struct WorkerExitGuard<'a> {
    job_state: &'a AtomicUsize,
}

impl Drop for WorkerExitGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.job_state.fetch_sub(1, Ordering::Release);
    }
}

struct CallerCloseGuard<'a> {
    busy: &'a AtomicBool,
    shared: &'a Shared,
}

impl Drop for CallerCloseGuard<'_> {
    fn drop(&mut self) {
        // Close the job gate so no late-waking worker can enter `func_ptr`, then wait
        // ONLY for workers that already entered to finish their in-flight task.
        self.shared
            .job_state
            .0
            .fetch_and(!OPEN_BIT, Ordering::AcqRel);
        let mut spins = 0u32;
        while self.shared.job_state.0.load(Ordering::Acquire) != 0 {
            if spins < 32_768 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        let worker_panic = if self.shared.has_panic.swap(false, Ordering::AcqRel) {
            self.shared
                .worker_panic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        } else {
            None
        };
        self.busy.store(false, Ordering::Release);
        if let Some(payload) = worker_panic
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(payload);
        }
    }
}

/// Attempts to atomically increment `active_workers` while `OPEN_BIT` is set
/// and fewer than `max_workers` background workers have entered.
#[inline]
fn try_enter_job(job_state: &AtomicUsize, max_workers: &AtomicUsize) -> bool {
    // Acquire load synchronizes with caller's `job_state.store(OPEN_BIT, Release)`,
    // establishing happens-before for reading `max_workers`.
    let mut s = job_state.load(Ordering::Acquire);
    loop {
        if (s & OPEN_BIT) == 0 {
            return false;
        }
        let active = s & !OPEN_BIT;
        if active >= max_workers.load(Ordering::Relaxed) {
            return false;
        }
        match job_state.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Acquire) {
            Ok(_) => return true,
            Err(actual) => s = actual,
        }
    }
}

impl ThreadPool {
    /// Creates a new reusable pool with `num_threads` total participating threads
    /// (1 caller thread + `num_threads - 1` background worker threads).
    ///
    /// # Panics
    /// Panics if the OS fails to spawn background worker threads.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let dummy: &(dyn Fn(usize) + Sync) = &|_| {};
        let dummy_ptr: *const (dyn Fn(usize) + Sync) = std::ptr::from_ref(dummy);
        let shared = Arc::new(Shared {
            job_state: CachePadded(AtomicUsize::new(0)),
            next_task: CachePadded(AtomicUsize::new(0)),
            meta: CachePadded(JobMeta {
                max_workers: AtomicUsize::new(usize::MAX),
                func_ptr: UnsafeCell::new(dummy_ptr),
                num_tasks: AtomicUsize::new(0),
                gen_atomic: AtomicUsize::new(0),
            }),
            sleeping_workers: AtomicUsize::new(0),
            shutdown_atomic: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            worker_panic: Mutex::new(None),
            sleep_mutex: Mutex::new(()),
            worker_cv: Condvar::new(),
        });

        let num_workers = num_threads.saturating_sub(1);
        let ready = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let sh = Arc::clone(&shared);
            let ready_clone = Arc::clone(&ready);
            handles.push(std::thread::spawn(move || {
                const SPIN_LIMIT: u32 = 16_384;
                ready_clone.fetch_add(1, Ordering::Release);
                let mut seen_gen = 0usize;
                loop {
                    let mut spins = 0u32;
                    let mut cur_gen = sh.meta.0.gen_atomic.load(Ordering::Acquire);
                    while cur_gen == seen_gen {
                        if sh.shutdown_atomic.load(Ordering::Acquire) {
                            return;
                        }
                        if spins < SPIN_LIMIT {
                            std::hint::spin_loop();
                            spins += 1;
                            cur_gen = sh.meta.0.gen_atomic.load(Ordering::Acquire);
                        } else {
                            let mut guard = sh
                                .sleep_mutex
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            sh.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                            loop {
                                cur_gen = sh.meta.0.gen_atomic.load(Ordering::SeqCst);
                                if cur_gen != seen_gen || sh.shutdown_atomic.load(Ordering::SeqCst)
                                {
                                    break;
                                }
                                guard = sh
                                    .worker_cv
                                    .wait(guard)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                            sh.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            drop(guard);
                            if cur_gen == seen_gen && sh.shutdown_atomic.load(Ordering::Acquire) {
                                return;
                            }
                            break;
                        }
                    }

                    if !try_enter_job(&sh.job_state.0, &sh.meta.0.max_workers) {
                        seen_gen = cur_gen;
                        continue;
                    }
                    let _exit_guard = WorkerExitGuard {
                        job_state: &sh.job_state.0,
                    };
                    seen_gen = sh.meta.0.gen_atomic.load(Ordering::Relaxed);

                    // SAFETY: Holding an active-worker count in `job_state` (acquired after
                    // caller's Release store of `OPEN_BIT`) guarantees `func_ptr` and `num_tasks`
                    // remain valid until `_exit_guard` drops.
                    let func_ptr = unsafe { *sh.meta.0.func_ptr.get() };
                    let num_tasks = sh.meta.0.num_tasks.load(Ordering::Relaxed);

                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        loop {
                            let task_id = sh.next_task.0.fetch_add(1, Ordering::Relaxed);
                            if task_id >= num_tasks {
                                break;
                            }
                            unsafe { (*func_ptr)(task_id) };
                        }
                    }));
                    if let Err(payload) = res {
                        let mut slot = sh
                            .worker_panic
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if slot.is_none() {
                            *slot = Some(payload);
                        }
                        sh.has_panic.store(true, Ordering::Release);
                        sh.job_state.0.fetch_and(!OPEN_BIT, Ordering::AcqRel);
                    }
                }
            }));
        }

        while ready.load(Ordering::Acquire) < num_workers {
            std::thread::yield_now();
        }

        Self {
            num_threads,
            shared,
            handles,
            busy: AtomicBool::new(false),
        }
    }

    /// Returns the total number of threads participating in [`Self::parallel_for`]
    /// (including the calling thread).
    #[inline]
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `f(task_id)` for `task_id in 0..num_tasks` across the pool,
    /// blocking until every task has finished. Re-entrant calls run serially.
    ///
    /// # Panics
    /// Propagates panics thrown by `f` on the calling thread after all active
    /// worker threads have finished their in-flight tasks.
    pub fn parallel_for<F: Fn(usize) + Sync>(&self, num_tasks: usize, f: F) {
        self.parallel_for_capped(self.num_threads, num_tasks, f);
    }

    /// Executes `f(task_id)` for `task_id in 0..num_tasks` using at most `max_threads`
    /// participating threads (including the caller).
    pub(crate) fn parallel_for_capped<F: Fn(usize) + Sync>(
        &self,
        max_threads: usize,
        num_tasks: usize,
        f: F,
    ) {
        let effective_threads = max_threads.min(self.num_threads);
        if num_tasks <= 1 || effective_threads <= 1 {
            for t in 0..num_tasks {
                f(t);
            }
            return;
        }
        // Prevent deadlock on nested/concurrent dispatches
        if self.busy.swap(true, Ordering::AcqRel) {
            for t in 0..num_tasks {
                f(t);
            }
            return;
        }

        let trait_obj: &(dyn Fn(usize) + Sync) = &f;
        debug_assert_eq!(self.shared.job_state.0.load(Ordering::Acquire), 0);
        // SAFETY: `job_state == 0` guarantees no worker is reading `func_ptr`, and lifetime
        // erasure to `'static` raw pointer is sound because `CallerCloseGuard` clears `OPEN_BIT`
        // and waits until `active_workers == 0` before returning or unwinding.
        unsafe {
            let func_ptr: *const (dyn Fn(usize) + Sync) = std::mem::transmute::<
                &(dyn Fn(usize) + Sync),
                *const (dyn Fn(usize) + Sync),
            >(trait_obj);
            *self.shared.meta.0.func_ptr.get() = func_ptr;
        }
        self.shared
            .meta
            .0
            .max_workers
            .store(effective_threads - 1, Ordering::Relaxed);
        self.shared
            .meta
            .0
            .num_tasks
            .store(num_tasks, Ordering::Relaxed);
        self.shared.next_task.0.store(0, Ordering::Relaxed);

        let _close_guard = CallerCloseGuard {
            busy: &self.busy,
            shared: &self.shared,
        };

        // Publish job and open gate to workers
        self.shared.job_state.0.store(OPEN_BIT, Ordering::Release);
        self.shared.meta.0.gen_atomic.fetch_add(1, Ordering::SeqCst);

        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .sleep_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.shared.worker_cv.notify_all();
        }

        // Caller thread steals tasks concurrently with workers
        loop {
            let task_id = self.shared.next_task.0.fetch_add(1, Ordering::Relaxed);
            if task_id >= num_tasks {
                break;
            }
            f(task_id);
        }
        // `_close_guard` drops here, clearing `OPEN_BIT` and waiting ONLY for active workers.
    }

    /// Executes `f(chunk_idx, chunk)` in parallel over disjoint `chunk_size`-element mutable
    /// slices of `slice`, blocking until every chunk has finished.
    ///
    /// # Panics
    /// Panics if `chunk_size == 0`, or propagates panics thrown by `f`.
    pub fn parallel_for_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        &self,
        slice: &mut [T],
        chunk_size: usize,
        f: F,
    ) {
        self.parallel_for_chunks_mut_capped(self.num_threads, slice, chunk_size, f);
    }

    /// Executes `f(chunk_idx, chunk)` in parallel over disjoint `chunk_size`-element mutable
    /// slices of `slice` using at most `max_threads` participating threads.
    pub(crate) fn parallel_for_chunks_mut_capped<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        &self,
        max_threads: usize,
        slice: &mut [T],
        chunk_size: usize,
        f: F,
    ) {
        assert!(chunk_size > 0, "chunk_size must be non-zero");
        if slice.is_empty() {
            return;
        }
        let num_chunks = slice.len().div_ceil(chunk_size);
        let effective_threads = max_threads.min(self.num_threads);
        if num_chunks <= 1 || effective_threads <= 1 {
            for (tid, chunk) in slice.chunks_mut(chunk_size).enumerate() {
                f(tid, chunk);
            }
            return;
        }
        dispatch_slice_chunks(
            self,
            max_threads,
            num_chunks,
            slice.chunks_mut(chunk_size),
            f,
        );
    }

    /// Executes `f_a` over disjoint `chunk_a`-element slices of `slice_a` and `f_b` over
    /// disjoint `chunk_b`-element slices of `slice_b` in a single parallel barrier.
    pub(crate) fn parallel_for_two_chunks_mut<
        T: Send,
        FA: Fn(usize, &mut [T]) + Sync,
        FB: Fn(usize, &mut [T]) + Sync,
    >(
        &self,
        slice_a: &mut [T],
        chunk_a: usize,
        f_a: FA,
        slice_b: &mut [T],
        chunk_b: usize,
        f_b: FB,
    ) {
        assert!(chunk_a > 0 && chunk_b > 0, "chunk size must be non-zero");
        let count_a = slice_a.len().div_ceil(chunk_a);
        let count_b = slice_b.len().div_ceil(chunk_b);
        let total = count_a + count_b;
        if total == 0 {
            return;
        }
        if total <= 1 || self.num_threads <= 1 {
            for (tid, chunk) in slice_a.chunks_mut(chunk_a).enumerate() {
                f_a(tid, chunk);
            }
            for (tid, chunk) in slice_b.chunks_mut(chunk_b).enumerate() {
                f_b(tid, chunk);
            }
            return;
        }
        let iter = slice_a
            .chunks_mut(chunk_a)
            .chain(slice_b.chunks_mut(chunk_b));
        dispatch_slice_chunks(self, self.num_threads, total, iter, |tid, chunk| {
            if tid < count_a {
                f_a(tid, chunk);
            } else {
                f_b(tid - count_a, chunk);
            }
        });
    }

    /// Allocates a `Vec<T>` of length `len` without zero-filling and initializes it in parallel
    /// across disjoint `chunk_size`-element [`ChunkWriter`] slabs using at most `max_threads`
    /// participating threads.
    ///
    /// # Panics
    /// Panics if `chunk_size == 0`, if `f` panics on any thread, or if any chunk fails to
    /// initialize all of its elements.
    pub(crate) fn parallel_init_vec_capped<
        T: Copy + Send,
        F: Fn(usize, &mut ChunkWriter<'_, T>) + Sync,
    >(
        &self,
        max_threads: usize,
        len: usize,
        chunk_size: usize,
        f: F,
    ) -> Vec<T> {
        assert!(chunk_size > 0, "chunk_size must be non-zero");
        if len == 0 {
            return Vec::new();
        }
        let mut out: Vec<T> = Vec::with_capacity(len);
        let spare = &mut out.spare_capacity_mut()[..len];
        self.parallel_for_chunks_mut_capped(max_threads, spare, chunk_size, |tid, chunk| {
            let expected = chunk.len();
            let mut writer = ChunkWriter {
                buf: chunk,
                written: 0,
            };
            f(tid, &mut writer);
            assert_eq!(
                writer.written, expected,
                "parallel_init_vec_capped chunk {tid} initialized {} of {expected} elements",
                writer.written
            );
        });
        // SAFETY: `parallel_for_chunks_mut_capped` only returns normally if every chunk ran to
        // completion without panicking (worker panics are propagated), and each chunk asserted
        // `writer.written == chunk.len()` via sequential `MaybeUninit::write`.
        unsafe {
            out.set_len(len);
        }
        out
    }
}

/// Safe sequential initializer for a disjoint `&mut [MaybeUninit<T>]` chunk.
pub(crate) struct ChunkWriter<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    written: usize,
}

impl<T> ChunkWriter<'_, T> {
    #[inline]
    pub(crate) fn push(&mut self, val: T) {
        self.buf[self.written].write(val);
        self.written += 1;
    }

    #[inline]
    pub(crate) fn write_mapped<U: Copy, F: Fn(U) -> T>(&mut self, src: &[U], f: F) {
        let end = self.written + src.len();
        let (dst_chunks, dst_rem) = self.buf[self.written..end].as_chunks_mut::<4>();
        let (src_chunks, src_rem) = src.as_chunks::<4>();
        for (d, s) in dst_chunks.iter_mut().zip(src_chunks) {
            d[0].write(f(s[0]));
            d[1].write(f(s[1]));
            d[2].write(f(s[2]));
            d[3].write(f(s[3]));
        }
        for (slot, &val) in dst_rem.iter_mut().zip(src_rem) {
            slot.write(f(val));
        }
        self.written = end;
    }
}

/// Safe lock-contention-free dispatch of disjoint `&mut [T]` chunks across `pool`:
/// each task `tid` owns a dedicated `Mutex<Option<&mut [T]>>` slot.
fn dispatch_slice_chunks<'a, T, I, F>(
    pool: &ThreadPool,
    max_threads: usize,
    num_chunks: usize,
    chunks: I,
    f: F,
) where
    T: Send + 'a,
    I: Iterator<Item = &'a mut [T]>,
    F: Fn(usize, &mut [T]) + Sync,
{
    macro_rules! run_stack {
        ($n:expr) => {{
            let mut slots: [Mutex<Option<&'a mut [T]>>; $n] = [const { Mutex::new(None) }; $n];
            for (slot, chunk) in slots.iter_mut().zip(chunks) {
                *slot
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(chunk);
            }
            pool.parallel_for_capped(max_threads, num_chunks, |tid| {
                let chunk = slots[tid]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some(chunk) = chunk {
                    f(tid, chunk);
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
    } else {
        let slots: Vec<Mutex<Option<&'a mut [T]>>> = chunks.map(|c| Mutex::new(Some(c))).collect();
        pool.parallel_for_capped(max_threads, num_chunks, |tid| {
            let chunk = slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(chunk) = chunk {
                f(tid, chunk);
            }
        });
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown_atomic.store(true, Ordering::SeqCst);
        {
            let _guard = self
                .shared
                .sleep_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.shared.worker_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

/// Returns the global lazy-initialized thread pool.
#[inline]
pub fn global_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        ThreadPool::new(n)
    })
}
