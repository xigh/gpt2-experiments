//! Persistent Thread Pool using crossbeam channels
//!
//! Low-overhead thread pool for parallel matrix operations.

use crossbeam::channel::{self, Receiver, Sender};
use std::sync::OnceLock;
use std::thread;

/// Detect number of performance cores on macOS Apple Silicon
/// Returns None on other platforms or if detection fails
#[cfg(target_os = "macos")]
fn detect_performance_cores() -> Option<usize> {
    use std::ffi::CStr;
    use std::mem;
    use std::os::raw::{c_int, c_void};

    extern "C" {
        fn sysctlbyname(
            name: *const i8,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    unsafe {
        let name = CStr::from_bytes_with_nul(b"hw.perflevel0.physicalcpu\0").ok()?;
        let mut value: u32 = 0;
        let mut size = mem::size_of::<u32>();

        let ret = sysctlbyname(
            name.as_ptr(),
            &mut value as *mut u32 as *mut c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        );

        if ret == 0 && value > 0 {
            Some(value as usize)
        } else {
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_performance_cores() -> Option<usize> {
    None
}

/// Get optimal thread count (P-cores on Apple Silicon, all cores otherwise)
pub fn optimal_thread_count() -> usize {
    detect_performance_cores().unwrap_or_else(|| {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    })
}

type Job = Box<dyn FnOnce() + Send>;

/// Persistent thread pool with pre-spawned workers
pub struct ThreadPool {
    senders: Vec<Sender<Job>>,
    done_rx: Receiver<()>,
    num_threads: usize,
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

impl ThreadPool {
    /// Create a new thread pool with the specified number of workers
    pub fn new(num_threads: usize) -> Self {
        let (done_tx, done_rx) = channel::unbounded();
        let mut senders = Vec::with_capacity(num_threads);

        for _ in 0..num_threads {
            let (tx, rx) = channel::unbounded::<Job>();
            let done = done_tx.clone();

            thread::spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                    let _ = done.send(());
                }
            });

            senders.push(tx);
        }

        Self {
            senders,
            done_rx,
            num_threads,
        }
    }

    /// Get the number of threads in the pool
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Submit a job to a specific worker thread
    #[inline]
    pub fn execute<F: FnOnce() + Send + 'static>(&self, thread_id: usize, f: F) {
        let _ = self.senders[thread_id].send(Box::new(f));
    }

    /// Wait for a specific number of jobs to complete
    #[inline]
    pub fn wait(&self, count: usize) {
        for _ in 0..count {
            let _ = self.done_rx.recv();
        }
    }
}

/// Get or initialize the global thread pool
pub fn global_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let num_threads = optimal_thread_count();
        ThreadPool::new(num_threads)
    })
}

/// Initialize the global pool with a specific number of threads
/// Must be called before any use of global_pool()
pub fn init_global_pool(num_threads: usize) {
    let _ = GLOBAL_POOL.get_or_init(|| ThreadPool::new(num_threads));
}
