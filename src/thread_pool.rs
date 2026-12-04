//! Zero-dependency reusable scoped thread pool with lock-free dispatch and dynamic work stealing.
//!
//! Uses a phase-locked `OPEN_BIT | active_workers` atomic state so the caller closes a job
//! immediately once all tasks are claimed and only waits for workers that actually entered the
//! job — never stalling on sleeping or OS-preempted workers that have no remaining work.

use std::cell::UnsafeCell;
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
    job_state: &'a AtomicUsize,
}

impl Drop for CallerCloseGuard<'_> {
    fn drop(&mut self) {
        // Close the job gate so no late-waking worker can enter `func_ptr`, then wait
        // ONLY for workers that already entered to finish their in-flight task.
        self.job_state.fetch_and(!OPEN_BIT, Ordering::AcqRel);
        let mut spins = 0u32;
        while self.job_state.load(Ordering::Acquire) != 0 {
            if spins < 32_768 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        self.busy.store(false, Ordering::Release);
    }
}

/// Attempts to atomically increment `active_workers` while `OPEN_BIT` is set
/// and fewer than `max_workers` background workers have entered.
#[inline]
fn try_enter_job(job_state: &AtomicUsize, max_workers: &AtomicUsize) -> bool {
    let mut s = job_state.load(Ordering::Relaxed);
    loop {
        if (s & OPEN_BIT) == 0 {
            return false;
        }
        let active = s & !OPEN_BIT;
        if active >= max_workers.load(Ordering::Relaxed) {
            return false;
        }
        match job_state.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed) {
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

                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        loop {
                            let task_id = sh.next_task.0.fetch_add(1, Ordering::Relaxed);
                            if task_id >= num_tasks {
                                break;
                            }
                            unsafe { (*func_ptr)(task_id) };
                        }
                    }));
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
        // SAFETY: Lifetime erasure to `'static` raw pointer is sound because `CallerCloseGuard`
        // clears `OPEN_BIT` and waits until `active_workers == 0` before returning or unwinding.
        let func_ptr: *const (dyn Fn(usize) + Sync) = unsafe {
            std::mem::transmute::<&(dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(trait_obj)
        };

        debug_assert_eq!(self.shared.job_state.0.load(Ordering::Acquire), 0);
        unsafe {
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
            job_state: &self.shared.job_state.0,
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
