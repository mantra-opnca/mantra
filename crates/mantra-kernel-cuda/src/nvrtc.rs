//! NVIDIA's run-time compiler, found where a toolkit installs it. cudarc looks for the names of
//! the toolkit it was built against only, and no name it tries is `nvrtc64_112_0.dll`, which is
//! what every toolkit from 11.2 to 11.8 installs on Windows. The compiler's interface used here is
//! the same in every release from 11 on.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;

#[cfg(windows)]
const NAMES: &[&str] = &[
    "nvrtc64_130_0.dll",
    "nvrtc64_120_0.dll",
    "nvrtc64_112_0.dll",
    "nvrtc64_111_0.dll",
    "nvrtc64_110_0.dll",
];
#[cfg(not(windows))]
const NAMES: &[&str] = &[
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so.11.2",
    "libnvrtc.so.11.1",
    "libnvrtc.so.11.0",
    "libnvrtc.so",
];

/// Each name where the loader looks, then in the toolkit `CUDA_PATH` or `CUDA_HOME` names.
fn candidates() -> Vec<PathBuf> {
    let folders = ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .filter_map(std::env::var_os)
        .map(|root| PathBuf::from(root).join(if cfg!(windows) { "bin" } else { "lib64" }));
    std::iter::once(PathBuf::new())
        .chain(folders)
        .flat_map(|folder| NAMES.iter().map(move |name| folder.join(name)))
        .collect()
}

type Program = *mut c_void;

/// The compiler's functions, for as long as the process runs.
pub struct Compiler {
    create: unsafe extern "C" fn(
        *mut Program,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile: unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int,
    ptx_size: unsafe extern "C" fn(Program, *mut usize) -> c_int,
    ptx: unsafe extern "C" fn(Program, *mut c_char) -> c_int,
    log_size: unsafe extern "C" fn(Program, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Program, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut Program) -> c_int,
    /// Its major and minor version, where it says them.
    version: Option<(c_int, c_int)>,
}

/// The compiler, or `None` on a machine without one.
pub fn compiler() -> Option<&'static Compiler> {
    static COMPILER: OnceLock<Option<Compiler>> = OnceLock::new();
    COMPILER
        .get_or_init(|| candidates().iter().find_map(|path| Compiler::load(path)))
        .as_ref()
}

impl Compiler {
    fn load(path: &std::path::Path) -> Option<Self> {
        // SAFETY: the names are the compiler's own library; its initialization has no
        // precondition. Each function is read under its published C signature, and the library is
        // leaked, so a pointer never outlives it.
        unsafe {
            let library: &'static Library = Box::leak(Box::new(Library::new(path).ok()?));
            let ask: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int> =
                library.get(b"nvrtcVersion\0").ok().map(|found| *found);
            let version = ask.and_then(|ask| {
                let (mut major, mut minor) = (0, 0);
                (ask(&mut major, &mut minor) == 0).then_some((major, minor))
            });
            Some(Self {
                version,
                create: *library.get(b"nvrtcCreateProgram\0").ok()?,
                compile: *library.get(b"nvrtcCompileProgram\0").ok()?,
                ptx_size: *library.get(b"nvrtcGetPTXSize\0").ok()?,
                ptx: *library.get(b"nvrtcGetPTX\0").ok()?,
                log_size: *library.get(b"nvrtcGetProgramLogSize\0").ok()?,
                log: *library.get(b"nvrtcGetProgramLog\0").ok()?,
                destroy: *library.get(b"nvrtcDestroyProgram\0").ok()?,
            })
        }
    }

    /// The compiler's name and version, as an outcome records it. From 12.9 on it keeps what it
    /// compiled in the driver's store of kernels.
    pub fn name(&self) -> String {
        self.version.map_or_else(
            || "NVRTC".into(),
            |(major, minor)| format!("NVRTC {major}.{minor}"),
        )
    }

    /// `source` as PTX under `options`, or the compiler's own message.
    pub fn compile(&self, source: &str, options: &[&str]) -> Result<String, String> {
        let source =
            CString::new(source).map_err(|_| "the source holds a zero byte".to_string())?;
        let options: Vec<CString> = options
            .iter()
            .map(|option| CString::new(*option).expect("an option has no zero byte"))
            .collect();
        let options: Vec<*const c_char> = options.iter().map(|option| option.as_ptr()).collect();
        let mut program: Program = std::ptr::null_mut();
        // SAFETY: every pointer is to a live, zero-terminated string or a live number, `program`
        // is what the first call wrote, and it is destroyed once after its last use.
        unsafe {
            let created = (self.create)(
                &mut program,
                source.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
            if created != 0 {
                return Err(format!("the compiler took no program (code {created})"));
            }
            let compiled = (self.compile)(program, options.len() as c_int, options.as_ptr());
            let result = if compiled == 0 {
                text(program, self.ptx_size, self.ptx)
            } else {
                let log = text(program, self.log_size, self.log).unwrap_or_else(|error| error);
                Err(format!("code {compiled}: {log}"))
            };
            (self.destroy)(&mut program);
            result
        }
    }
}

/// A text the compiler holds for `program`.
///
/// # Safety
/// `program` is live, and the two functions are one text's length and copy.
unsafe fn text(
    program: Program,
    size: unsafe extern "C" fn(Program, *mut usize) -> c_int,
    copy: unsafe extern "C" fn(Program, *mut c_char) -> c_int,
) -> Result<String, String> {
    let mut length = 0usize;
    let code = unsafe { size(program, &mut length) };
    if code != 0 {
        return Err(format!("the compiler gave no text (code {code})"));
    }
    // One byte more than asked for, so the text ends in a zero whatever was written.
    let mut bytes = vec![0u8; length + 1];
    let code = unsafe { copy(program, bytes.as_mut_ptr().cast()) };
    if code != 0 {
        return Err(format!("the compiler gave no text (code {code})"));
    }
    CStr::from_bytes_until_nul(&bytes)
        .expect("the last byte is zero")
        .to_str()
        .map(str::to_owned)
        .map_err(|error| error.to_string())
}
