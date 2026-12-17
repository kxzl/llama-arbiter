//! Tiny spinning thread pool. Work is split by output rows by the caller; the pool only
//! provides "run f(t) on every thread t and wait".
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread::JoinHandle;

extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}
/// Ask the scheduler for performance cores (QOS_CLASS_USER_INTERACTIVE).
pub fn set_qos_interactive() {
    unsafe {
        pthread_set_qos_class_self_np(0x21, 0);
    }
}

struct Shared {
    gen: AtomicU64,
    done: AtomicUsize,
    job: AtomicPtr<()>,
    stop: AtomicBool,
}

pub struct Pool {
    n: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

type Job<'a> = &'a (dyn Fn(usize) + Sync);

impl Pool {
    pub fn new(n: usize) -> Pool {
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            stop: AtomicBool::new(false),
        });
        let mut handles = Vec::new();
        for t in 1..n {
            let sh = shared.clone();
            handles.push(std::thread::spawn(move || {
                set_qos_interactive();
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let g = sh.gen.load(Acquire);
                        if g != seen {
                            seen = g;
                            break;
                        }
                        if sh.stop.load(Relaxed) {
                            return;
                        }
                        spins += 1;
                        if spins > 50_000 {
                            std::thread::yield_now();
                            spins = 0;
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                    let f: Job = unsafe { *(sh.job.load(Acquire) as *const Job) };
                    f(t);
                    sh.done.fetch_add(1, Release);
                }
            }));
        }
        Pool { n, shared, handles }
    }
    pub fn threads(&self) -> usize {
        self.n
    }
    pub fn run(&self, f: Job) {
        if self.n == 1 {
            f(0);
            return;
        }
        let sh = &self.shared;
        sh.done.store(0, Relaxed);
        sh.job.store(&f as *const Job as *mut (), Release);
        sh.gen.fetch_add(1, Release);
        f(0);
        while sh.done.load(Acquire) != self.n - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        for h in self.handles.drain(..) {
            h.join().ok();
        }
    }
}
