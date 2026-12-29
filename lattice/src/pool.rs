//! Low-latency persistent worker pool (short spin -> condvar park) to eliminate per-collective
//! OS thread spawn overhead across parallel TB5 rails and full-duplex TX/RX streams.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Short spin iterations before parking on the condvar (~15 us on Apple Silicon P-cores).
const SPIN_ITERS: u32 = 4096;

type TaskFn = unsafe fn(*const (), usize);

struct SharedState {
    /// Monotonic dispatch generation; workers wake whenever `epoch > local_epoch`.
    epoch: AtomicU64,
    active_workers: AtomicUsize,
    completed: AtomicUsize,
    shutdown: AtomicBool,
    /// Type-erased borrowed closure pointer + trampoline valid strictly while `completed < active`.
    task_fn: AtomicUsize,
    task_ctx: AtomicUsize,
    park_lock: Mutex<()>,
    wake_cv: Condvar,
}

/// Persistent thread pool with zero heap allocation per dispatch.
pub struct RailThreadPool {
    shared: Arc<SharedState>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl RailThreadPool {
    /// Spawn `num_workers` persistent background threads (caller thread participates as worker `0`,
    /// so `num_workers` background threads support up to `num_workers + 1` concurrent lanes).
    pub fn new(num_workers: usize) -> Self {
        let shared = Arc::new(SharedState {
            epoch: AtomicU64::new(0),
            active_workers: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            task_fn: AtomicUsize::new(0),
            task_ctx: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let worker_id = idx + 1;
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("lattice-rail-{worker_id}"))
                .spawn(move || worker_loop(s, worker_id))
                .expect("spawn lattice rail worker thread");
            workers.push(handle);
        }
        Self {
            shared,
            dispatch_lock: Mutex::new(()),
            workers,
        }
    }

    /// Maximum concurrent lanes supported (`1` caller thread + background workers).
    #[inline]
    pub fn max_lanes(&self) -> usize {
        self.workers.len() + 1
    }

    /// Execute `f(lane_idx)` for `lane_idx in 0..lanes` in parallel, with lane `0` running on the
    /// calling thread and lanes `1..lanes` running on persistent pool workers.
    pub fn run<F>(&self, lanes: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if lanes <= 1 || self.workers.is_empty() {
            for i in 0..lanes {
                f(i);
            }
            return;
        }
        let active = lanes.min(self.max_lanes());
        let bg_count = active - 1;

        let _guard = self
            .dispatch_lock
            .lock()
            .expect("RailThreadPool dispatch lock poisoned");

        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), lane_id: usize) {
            let f = unsafe { &*(ctx as *const F) };
            f(lane_id);
        }

        let fn_ptr = trampoline::<F> as TaskFn as usize;
        let ctx_ptr = (&f as *const F) as usize;

        self.shared.task_fn.store(fn_ptr, Ordering::Relaxed);
        self.shared.task_ctx.store(ctx_ptr, Ordering::Relaxed);
        self.shared.active_workers.store(bg_count, Ordering::Relaxed);
        self.shared.completed.store(0, Ordering::Relaxed);

        // Publish the new epoch before waking parked workers.
        {
            let _park = self.shared.park_lock.lock().unwrap();
            self.shared.epoch.fetch_add(1, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }

        // Caller executes lane 0 (plus any overflow lanes if lanes > max_lanes).
        f(0);
        for extra in active..lanes {
            f(extra);
        }

        // Spin briefly for background workers to complete before returning so `&f` stays valid.
        let mut spins = 0u32;
        while self.shared.completed.load(Ordering::Acquire) < bg_count {
            spins += 1;
            if spins < SPIN_ITERS {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

fn worker_loop(shared: Arc<SharedState>, worker_id: usize) {
    let mut local_epoch = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            let cur = shared.epoch.load(Ordering::Acquire);
            if cur != local_epoch {
                local_epoch = cur;
                break;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins < SPIN_ITERS {
                std::hint::spin_loop();
            } else {
                let mut guard = shared.park_lock.lock().unwrap();
                while shared.epoch.load(Ordering::Acquire) == local_epoch
                    && !shared.shutdown.load(Ordering::Acquire)
                {
                    guard = shared.wake_cv.wait(guard).unwrap();
                }
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                local_epoch = shared.epoch.load(Ordering::Acquire);
                break;
            }
        }

        let active = shared.active_workers.load(Ordering::Relaxed);
        if worker_id <= active {
            let fn_raw = shared.task_fn.load(Ordering::Relaxed);
            let ctx_raw = shared.task_ctx.load(Ordering::Relaxed);
            let f: TaskFn = unsafe { std::mem::transmute::<usize, TaskFn>(fn_raw) };
            unsafe { f(ctx_raw as *const (), worker_id) };
            shared.completed.fetch_add(1, Ordering::Release);
        }
    }
}

impl Drop for RailThreadPool {
    fn drop(&mut self) {
        {
            let _guard = self.shared.park_lock.lock().unwrap();
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}
