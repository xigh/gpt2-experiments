//! CPU topology detection
//!
//! Detects performance cores on Apple Silicon for optimal thread count.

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
