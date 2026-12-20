//! Freestanding x86_64 Linux static PIE runtime, raw syscalls, crash-safe
//! terminal signal restoration, and safe `mmap`-backed arena abstractions.
//!
//! Only `sys.rs` (OS/syscall runtime) and `core/simd.rs` (SSE2 intrinsics) in
//! `frn0/src/` are permitted to contain `unsafe`. Every public API exported from
//! `sys.rs` is 100% safe to call from the rest of the crate (which enforces
//! `#![deny(unsafe_code)]`).

#![allow(unsafe_code)]
#![allow(dead_code)]

use core::arch::{asm, global_asm};
use core::mem::{MaybeUninit, offset_of, size_of};
use core::ops::{Index, IndexMut};
use core::panic::PanicInfo;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use frn0::path::{MAX_OSC52_BYTES, MAX_PATH_BYTES};

// -----------------------------------------------------------------------------
// Raw x86_64 ASM: static PIE _start self-relocator, rt_sigreturn, memory ops
// -----------------------------------------------------------------------------

global_asm!(
    r#"
.section .text._start, "ax", @progbits
.global _start
.type _start, @function
_start:
    xor ebp, ebp
    lea rbx, [rip + __ehdr_start]
    lea rcx, [rip + __rela_dyn_start]
    lea rdx, [rip + __rela_dyn_end]
    lea rdi, [rip + __rw_start]
    lea rsi, [rip + __relro_end]
1:
    cmp rcx, rdx
    je 2f
    # Advance only over complete Elf64_Rela records.
    add rcx, 24
    cmp rcx, rdx
    ja 4f
    cmp qword ptr [rcx - 16], 8     # R_X86_64_RELATIVE, symbol index zero
    jne 4f
    mov rax, [rcx - 24]
    test al, 7
    jnz 4f
    add rax, rbx
    jc 4f
    cmp rax, rdi
    jb 4f
    # Both addresses are 8-byte aligned, so the entire store fits below the end.
    cmp rax, rsi
    jae 4f
    mov r8, [rcx - 8]
    add r8, rbx
    mov [rax], r8
    jmp 1b
2:
    # With no interpreter, seal all relocation pages here before calling Rust.
    lea rdi, [rip + __relro_start]
    sub rsi, rdi
    push {prot_read}
    pop rdx
    push {mprotect}
    pop rax
    syscall
    test rax, rax
    jne 4f
    pop rdi                         # argc
    mov rsi, rsp                    # argv
    and rsp, -16
    call frn_main
    mov edi, eax
3:
    mov eax, {exit_group}
    syscall
4:
    # Invalid relocation or failed protection. Never fall through to Rust.
    push 127
    pop rdi
    jmp 3b
.size _start, . - _start

.section .text.frn_sigreturn, "ax", @progbits
.global frn_sigreturn
.hidden frn_sigreturn
.type frn_sigreturn, @function
frn_sigreturn:
    mov eax, 15
    syscall
    ud2
.size frn_sigreturn, . - frn_sigreturn

.section .text.memcpy, "ax", @progbits
.global memcpy
.hidden memcpy
.type memcpy, @function
memcpy:
.Lcopy_forward:
    mov rax, rdi
    mov rcx, rdx
    rep movsb
    ret
.size memcpy, . - memcpy

.global memmove
.hidden memmove
.type memmove, @function
memmove:
    # Only 0 < dst - src < n (unsigned) needs a backward copy.
    mov rax, rdi
    sub rax, rsi
    jz .Lmove_done
    cmp rax, rdx
    jae .Lcopy_forward

    # Load the whole block before storing, even when the shift is one byte.
    jmp .Lmove_check
.Lmove_block:
    movdqu xmm0, [rsi + rdx]
    movdqu [rdi + rdx], xmm0
.Lmove_check:
    sub rdx, 16
    jae .Lmove_block

    # Underflow leaves -16..-1. The last byte index fits in EDX (-1 if empty).
    add edx, 15
    js .Lmove_done
.Lmove_byte:
    mov cl, [rsi + rdx]
    mov [rdi + rdx], cl
    dec edx
    jns .Lmove_byte
.Lmove_done:
    xchg rax, rdi                   # Return the original destination.
    ret
.size memmove, . - memmove

.section .text.memset, "ax", @progbits
.global memset
.hidden memset
.type memset, @function
memset:
    mov r8, rdi
    mov eax, esi
    mov rcx, rdx
    rep stosb
    mov rax, r8
    ret
.size memset, . - memset

.section .text.memcmp, "ax", @progbits
.global memcmp
.global bcmp
.hidden memcmp
.hidden bcmp
.type memcmp, @function
.type bcmp, @function
memcmp:
bcmp:
    xor eax, eax
    mov rcx, rdx
    jrcxz 1f
    repe cmpsb
    je 1f
    mov al, [rdi - 1]               # Upper bytes of EAX are still zero.
    movzx ecx, byte ptr [rsi - 1]
    sub eax, ecx
1:
    ret
.size memcmp, . - memcmp
.size bcmp, . - bcmp

.section .text.strlen, "ax", @progbits
.global strlen
.hidden strlen
.type strlen, @function
strlen:
    mov rax, rdi
1:
    cmp byte ptr [rax], 0
    je 2f
    inc rax
    jmp 1b
2:
    sub rax, rdi
    ret
.size strlen, . - strlen
"#,
    mprotect = const SYS_MPROTECT,
    prot_read = const PROT_READ,
    exit_group = const SYS_EXIT_GROUP,
);

/// Run-time address of the `frn_sigreturn` stub. A `lea` needs no GOT slot and no relocation.
#[inline(always)]
fn sigreturn_addr() -> usize {
    let p: usize;
    unsafe {
        core::arch::asm!(
            "lea {p}, [rip + frn_sigreturn]",
            p = out(reg) p,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    p
}

// -----------------------------------------------------------------------------
// Linux x86_64 syscall numbers & ABI constants
// -----------------------------------------------------------------------------

pub const SYS_READ: usize = 0;
pub const SYS_WRITE: usize = 1;
pub const SYS_CLOSE: usize = 3;
pub const SYS_POLL: usize = 7;
pub const SYS_LSEEK: usize = 8;
pub const SYS_MMAP: usize = 9;
pub const SYS_MPROTECT: usize = 10;
pub const SYS_MUNMAP: usize = 11;
pub const SYS_RT_SIGACTION: usize = 13;
pub const SYS_RT_SIGPROCMASK: usize = 14;
pub const SYS_IOCTL: usize = 16;
pub const SYS_PREAD64: usize = 17;
pub const SYS_DUP2: usize = 33;
pub const SYS_NANOSLEEP: usize = 35;
pub const SYS_GETPID: usize = 39;
pub const SYS_FORK: usize = 57;
pub const SYS_EXECVE: usize = 59;
pub const SYS_WAIT4: usize = 61;
pub const SYS_KILL: usize = 62;
pub const SYS_FCNTL: usize = 72;
pub const SYS_FSYNC: usize = 74;
pub const SYS_CHDIR: usize = 80;
pub const SYS_FCHMOD: usize = 91;
pub const SYS_FCHOWN: usize = 93;
pub const SYS_UMASK: usize = 95;
pub const SYS_GETEUID: usize = 107;
pub const SYS_SETSID: usize = 112;
pub const SYS_SIGALTSTACK: usize = 131;
pub const SYS_PRCTL: usize = 157;
pub const SYS_GETTID: usize = 186;
pub const SYS_FSETXATTR: usize = 190;
pub const SYS_FGETXATTR: usize = 193;
pub const SYS_FLISTXATTR: usize = 196;
pub const SYS_FREMOVEXATTR: usize = 199;
pub const SYS_GETDENTS64: usize = 217;
pub const SYS_CLOCK_GETTIME: usize = 228;
pub const SYS_EXIT_GROUP: usize = 231;
pub const SYS_TGKILL: usize = 234;
pub const SYS_OPENAT: usize = 257;
pub const SYS_MKDIRAT: usize = 258;
pub const SYS_UNLINKAT: usize = 263;
pub const SYS_LINKAT: usize = 265;
pub const SYS_READLINKAT: usize = 267;
pub const SYS_FCHMODAT: usize = 268;
pub const SYS_PPOLL: usize = 271;
pub const SYS_PIPE2: usize = 293;
pub const SYS_RENAMEAT2: usize = 316;
pub const SYS_GETRANDOM: usize = 318;
pub const SYS_MEMFD_CREATE: usize = 319;
pub const SYS_EXECVEAT: usize = 322;
pub const SYS_STATX: usize = 332;
pub const SYS_PIDFD_OPEN: usize = 434;
pub const SYS_CLOSE_RANGE: usize = 436;
pub const SYS_OPENAT2: usize = 437;
pub const SYS_FACCESSAT2: usize = 439;
pub const SYS_LANDLOCK_CREATE_RULESET: usize = 444;
pub const SYS_LANDLOCK_ADD_RULE: usize = 445;
pub const SYS_LANDLOCK_RESTRICT_SELF: usize = 446;

pub const STDIN_FD: i32 = 0;
pub const STDOUT_FD: i32 = 1;
pub const STDERR_FD: i32 = 2;

pub const AT_FDCWD: i32 = -100;
pub const AT_SYMLINK_NOFOLLOW: u32 = 0x100;
pub const AT_REMOVEDIR: u32 = 0x200;
pub const AT_EACCESS: u32 = 0x200;
pub const AT_SYMLINK_FOLLOW: u32 = 0x400;
pub const AT_NO_AUTOMOUNT: u32 = 0x800;
pub const AT_EMPTY_PATH: u32 = 0x1000;
const WNOHANG: usize = 1;
pub const X_OK: u32 = 1;
pub const W_OK: u32 = 2;
pub const RENAME_NOREPLACE: u32 = 0x1;
pub const RENAME_EXCHANGE: u32 = 0x2;

const PR_SET_NO_NEW_PRIVS: usize = 38;
const CLOSE_RANGE_CLOEXEC: usize = 4;
const F_GETFD: usize = 1;
const F_SETFD: usize = 2;
const F_DUPFD_CLOEXEC: usize = 1030;
const F_ADD_SEALS: usize = 1033;
const FD_CLOEXEC: usize = 1;
const MFD_CLOEXEC: usize = 0x1;
const MFD_ALLOW_SEALING: usize = 0x2;
const MFD_SEAL_RO: usize = 0x0F; // F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
const CLOCK_REALTIME: usize = 0;
const CLOCK_MONOTONIC: usize = 1;
const LANDLOCK_CREATE_RULESET_VERSION: usize = 1;
const LANDLOCK_RULE_PATH_BENEATH: usize = 1;

pub const O_RDONLY: u64 = 0x0;
pub const O_WRONLY: u64 = 0x1;
pub const O_RDWR: u64 = 0x2;
pub const O_CREAT: u64 = 0x40;
pub const O_EXCL: u64 = 0x80;
pub const O_NONBLOCK: u64 = 0x800;
pub const O_DIRECTORY: u64 = 0x10000;
pub const O_NOFOLLOW: u64 = 0x20000;
pub const O_CLOEXEC: u64 = 0x80000;
pub const O_PATH: u64 = 0x200000;
pub const O_TMPFILE: u64 = 0o20200000;

pub const RESOLVE_NO_XDEV: u64 = 0x1;
pub const RESOLVE_NO_MAGICLINKS: u64 = 0x2;
pub const RESOLVE_NO_SYMLINKS: u64 = 0x4;
pub const RESOLVE_BENEATH: u64 = 0x8;

pub const STATX_TYPE: u32 = 0x0001;
pub const STATX_MODE: u32 = 0x0002;
pub const STATX_NLINK: u32 = 0x0004;
pub const STATX_UID: u32 = 0x0008;
pub const STATX_GID: u32 = 0x0010;
pub const STATX_MTIME: u32 = 0x0040;
pub const STATX_CTIME: u32 = 0x0080;
pub const STATX_INO: u32 = 0x0100;
pub const STATX_SIZE: u32 = 0x0200;
pub const STATX_BASIC_STATS: u32 = 0x07ff;
pub const STATX_MNT_ID: u32 = 0x1000;
pub const STATX_MNT_ID_UNIQUE: u32 = 0x4000;

pub const S_IFMT: u16 = 0o170000;
pub const S_IFREG: u16 = 0o100000;
pub const S_IFDIR: u16 = 0o040000;
pub const S_IFLNK: u16 = 0o120000;

pub const DT_UNKNOWN: u8 = 0;
pub const DT_DIR: u8 = 4;
pub const DT_REG: u8 = 8;
pub const DT_LNK: u8 = 10;

pub const TCGETS: usize = 0x5401;
pub const TCSETS: usize = 0x5402;
pub const TIOCGWINSZ: usize = 0x5413;

const RAW_IFLAG_MASK: u32 = 0x1 | 0x2 | 0x8 | 0x20 | 0x40 | 0x80 | 0x100 | 0x400;
const OPOST: u32 = 0x1;
const RAW_LFLAG_MASK: u32 = 0x1 | 0x2 | 0x8 | 0x40 | 0x8000;
const CSIZE: u32 = 0x30;
const PARENB: u32 = 0x100;
const CS8: u32 = 0x30;
const VTIME: usize = 5;
const VMIN: usize = 6;

pub const SIGHUP: i32 = 1;
pub const SIGINT: i32 = 2;
pub const SIGQUIT: i32 = 3;
pub const SIGILL: i32 = 4;
pub const SIGABRT: i32 = 6;
pub const SIGBUS: i32 = 7;
pub const SIGFPE: i32 = 8;
pub const SIGKILL: i32 = 9;
pub const SIGSEGV: i32 = 11;
pub const SIGPIPE: i32 = 13;
pub const SIGTERM: i32 = 15;
pub const SIGCHLD: i32 = 17;
pub const SIGWINCH: i32 = 28;
const SA_RESTORER: u64 = 0x0400_0000;
const SA_ONSTACK: u64 = 0x0800_0000;
const SA_NODEFER: u64 = 0x4000_0000;
const SA_RESETHAND: u64 = 0x8000_0000;
const SIG_BLOCK: usize = 0;
const SIG_UNBLOCK: usize = 1;
const SIG_SETMASK: usize = 2;

pub const POLLIN: i16 = 0x1;
pub const POLLERR: i16 = 0x8;
pub const POLLHUP: i16 = 0x10;

const PROT_READ: usize = 0x1;
const PROT_WRITE: usize = 0x2;
const MAP_PRIVATE: usize = 0x2;
const MAP_ANONYMOUS: usize = 0x20;

pub const EPERM: i32 = 1;
pub const ENOENT: i32 = 2;
pub const ESRCH: i32 = 3;
pub const EINTR: i32 = 4;
pub const EIO: i32 = 5;
pub const E2BIG: i32 = 7;
pub const EBADF: i32 = 9;
pub const EAGAIN: i32 = 11;
pub const EACCES: i32 = 13;
pub const EEXIST: i32 = 17;
pub const EXDEV: i32 = 18;
pub const ENOTDIR: i32 = 20;
pub const EISDIR: i32 = 21;
pub const EINVAL: i32 = 22;
pub const EMFILE: i32 = 24;
pub const ENOTTY: i32 = 25;
pub const EROFS: i32 = 30;
pub const ERANGE: i32 = 34;
pub const ENAMETOOLONG: i32 = 36;
pub const ENOSYS: i32 = 38;
pub const ELOOP: i32 = 40;
pub const ENODATA: i32 = 61;
pub const EOPNOTSUPP: i32 = 95;
pub const ESTALE: i32 = 116;

// -----------------------------------------------------------------------------
// Exact Linux x86_64 kernel ABI structs + compile-time layout assertions
// -----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OpenHow {
    pub flags: u64,
    pub mode: u64,
    pub resolve: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StatxTimestamp {
    pub tv_sec: i64,
    pub tv_nsec: u32,
    pub _reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Statx {
    pub stx_mask: u32,
    pub stx_blksize: u32,
    pub stx_attributes: u64,
    pub stx_nlink: u32,
    pub stx_uid: u32,
    pub stx_gid: u32,
    pub stx_mode: u16,
    pub _spare0: u16,
    pub stx_ino: u64,
    pub stx_size: u64,
    pub stx_blocks: u64,
    pub stx_attributes_mask: u64,
    pub stx_atime: StatxTimestamp,
    pub stx_btime: StatxTimestamp,
    pub stx_ctime: StatxTimestamp,
    pub stx_mtime: StatxTimestamp,
    pub stx_rdev_major: u32,
    pub stx_rdev_minor: u32,
    pub stx_dev_major: u32,
    pub stx_dev_minor: u32,
    pub stx_mnt_id: u64,
    pub stx_dio_mem_align: u32,
    pub stx_dio_offset_align: u32,
    pub stx_subvol: u64,
    pub _spare3: [u64; 11],
}

impl Statx {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Termios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 19],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WinSize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SigAction {
    sa_handler: usize,
    sa_flags: u64,
    sa_restorer: usize,
    sa_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StackT {
    ss_sp: usize,
    ss_flags: i32,
    _pad: i32,
    ss_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LandlockRulesetAttr {
    handled_access_fs: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct LandlockPathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

const _: () = {
    assert!(size_of::<OpenHow>() == 24);
    assert!(offset_of!(OpenHow, flags) == 0);
    assert!(offset_of!(OpenHow, mode) == 8);
    assert!(offset_of!(OpenHow, resolve) == 16);

    assert!(size_of::<Statx>() == 256);
    assert!(offset_of!(Statx, stx_mask) == 0);
    assert!(offset_of!(Statx, stx_nlink) == 16);
    assert!(offset_of!(Statx, stx_uid) == 20);
    assert!(offset_of!(Statx, stx_gid) == 24);
    assert!(offset_of!(Statx, stx_mode) == 28);
    assert!(offset_of!(Statx, stx_ino) == 32);
    assert!(offset_of!(Statx, stx_size) == 40);
    assert!(offset_of!(Statx, stx_ctime) == 96);
    assert!(offset_of!(Statx, stx_mtime) == 112);
    assert!(offset_of!(Statx, stx_dev_major) == 136);
    assert!(offset_of!(Statx, stx_dev_minor) == 140);
    assert!(offset_of!(Statx, stx_mnt_id) == 144);

    assert!(size_of::<Termios>() == 36);
    assert!(offset_of!(Termios, c_line) == 16 && offset_of!(Termios, c_cc) == 17);
    assert!(size_of::<WinSize>() == 8 && offset_of!(WinSize, ws_col) == 2);
    assert!(size_of::<PollFd>() == 8 && offset_of!(PollFd, revents) == 6);
    assert!(size_of::<SigAction>() == 32);
    assert!(offset_of!(SigAction, sa_restorer) == 16 && offset_of!(SigAction, sa_mask) == 24);
    assert!(size_of::<StackT>() == 24);
    assert!(offset_of!(StackT, ss_sp) == 0 && offset_of!(StackT, ss_flags) == 8 && offset_of!(StackT, ss_size) == 16);
    assert!(size_of::<Timespec>() == 16);
    assert!(offset_of!(Timespec, tv_sec) == 0 && offset_of!(Timespec, tv_nsec) == 8);
    assert!(size_of::<LandlockRulesetAttr>() == 8);
    assert!(size_of::<LandlockPathBeneathAttr>() == 12);
    assert!(offset_of!(LandlockPathBeneathAttr, allowed_access) == 0 && offset_of!(LandlockPathBeneathAttr, parent_fd) == 8);
};

// -----------------------------------------------------------------------------
// Inline-asm syscall primitives (`options(nostack)`)
// -----------------------------------------------------------------------------

/// The one `syscall` instruction. Returns the raw kernel value in `rax`.
/// Parameter order: `a1..a3` and `a5` already sit in the registers the kernel reads
/// (`rdi`, `rsi`, `rdx`, `r8`); only `nr` (`rcx`) and `a4` (`r9`) move.
#[inline(never)]
unsafe fn syscall_raw(
    a1: usize,
    a2: usize,
    a3: usize,
    nr: usize,
    a5: usize,
    a4: usize,
) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a1,
            in("rsi") a2,
            in("rdx") a3,
            in("r10") a4,
            in("r8") a5,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    ret
}

/// Splits a raw kernel value: `-4095..=-1` is `-errno`, everything else is the result.
#[inline(always)]
fn ret_val(ret: isize) -> Result<usize, i32> {
    if ret < 0 && ret >= -4095 {
        Err((-ret) as i32)
    } else {
        Ok(ret as usize)
    }
}

/// Inline form: the caller tests the value in a register.
#[inline(always)]
unsafe fn raw_syscall5(
    nr: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> Result<usize, i32> {
    ret_val(unsafe { syscall_raw(a1, a2, a3, nr, a5, a4) })
}

/// Out-of-line form for bounded count syscalls (`Result<u32, i32>` returns in `eax:edx`).
#[inline(never)]
unsafe fn raw_syscall3_u32(nr: usize, a1: usize, a2: usize, a3: usize) -> Result<u32, i32> {
    unsafe { raw_syscall_u32(nr, a1, a2, a3, 0, 0) }
}

#[inline(always)]
unsafe fn raw_syscall_u32(
    nr: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> Result<u32, i32> {
    unsafe { syscall_u32(a1, a2, a3, nr, a5, a4) }
}

#[inline(never)]
unsafe fn syscall_u32(
    a1: usize,
    a2: usize,
    a3: usize,
    nr: usize,
    a5: usize,
    a4: usize,
) -> Result<u32, i32> {
    ret_val(unsafe { syscall_raw(a1, a2, a3, nr, a5, a4) }).map(|v| v as u32)
}

#[inline(never)]
unsafe fn raw_syscall3_unit(nr: usize, a1: usize, a2: usize, a3: usize) -> Result<(), i32> {
    unsafe { raw_syscall_unit(nr, a1, a2, a3, 0, 0) }
}

#[inline(always)]
unsafe fn raw_syscall_unit(
    nr: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> Result<(), i32> {
    unsafe { syscall_unit(a1, a2, a3, nr, a5, a4) }
}

#[inline(never)]
unsafe fn syscall_unit(
    a1: usize,
    a2: usize,
    a3: usize,
    nr: usize,
    a5: usize,
    a4: usize,
) -> Result<(), i32> {
    ret_val(unsafe { syscall_raw(a1, a2, a3, nr, a5, a4) }).map(|_| ())
}

#[inline(always)]
fn sys_mmap_anon(len: usize) -> Result<*mut u8, i32> {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") SYS_MMAP => ret,
            in("rdi") 0usize,
            in("rsi") len,
            in("rdx") PROT_READ | PROT_WRITE,
            in("r10") MAP_PRIVATE | MAP_ANONYMOUS,
            in("r8") usize::MAX,
            in("r9") 0usize,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    if ret < 0 && ret >= -4095 {
        Err((-ret) as i32)
    } else {
        Ok(ret as *mut u8)
    }
}

#[inline(never)]
fn fill_cstr(bytes: &[u8], out: &mut MaybeUninit<[u8; MAX_PATH_BYTES + 1]>) -> Option<NonNull<u8>> {
    if bytes.is_empty() || bytes.len() > MAX_PATH_BYTES {
        return None;
    }
    let p = NonNull::from(out).cast::<u8>();
    for (i, &b) in bytes.iter().enumerate() {
        if b == 0 {
            return None;
        }
        unsafe { *p.as_ptr().add(i) = b };
    }
    unsafe { *p.as_ptr().add(bytes.len()) = 0 };
    Some(p)
}

/// Path syscalls return an fd, 0, or a byte count bounded by the caller's buffer
/// (`readlinkat`: at most 4096, `fgetxattr`: at most 64 KiB), so the value always fits `i32`.
/// `Result<i32, i32>` comes back in `eax:edx`; `Result<usize, i32>` goes through memory.
#[inline(never)]
unsafe fn raw_syscall_cstr_a2(
    nr: usize,
    a1: usize,
    path: &[u8],
    a3: usize,
    a4: usize,
    a5: usize,
) -> Result<i32, i32> {
    let mut cbuf = MaybeUninit::<[u8; MAX_PATH_BYTES + 1]>::uninit();
    let Some(p) = fill_cstr(path, &mut cbuf) else {
        return Err(EINVAL);
    };
    unsafe { raw_syscall_u32(nr, a1, p.as_ptr() as usize, a3, a4, a5) }.map(|v| v as i32)
}

// -----------------------------------------------------------------------------
// Safe typed syscall wrappers (ZERO unsafe required by callers)
// -----------------------------------------------------------------------------

#[inline]
pub fn sys_read(fd: i32, buf: &mut [u8]) -> Result<u32, i32> {
    unsafe { raw_syscall3_u32(SYS_READ, fd as usize, buf.as_mut_ptr() as usize, buf.len()) }
}

#[inline]
pub fn sys_write(fd: i32, buf: &[u8]) -> Result<usize, i32> {
    unsafe { raw_syscall5(SYS_WRITE, fd as usize, buf.as_ptr() as usize, buf.len(), 0, 0) }
}

#[inline(never)]
pub fn write_all(fd: i32, mut buf: &[u8]) -> Result<(), i32> {
    while !buf.is_empty() {
        match sys_write(fd, buf) {
            Ok(0) => return Err(EAGAIN),
            Ok(n) => buf = &buf[n..],
            Err(EINTR) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[inline]
pub fn sys_close(fd: i32) -> Result<(), i32> {
    unsafe { raw_syscall3_unit(SYS_CLOSE, fd as usize, 0, 0) }
}

pub fn sys_ppoll(fds: &mut [PollFd], timeout_ms: i32) -> Result<u32, i32> {
    let mut ts = if timeout_ms >= 0 {
        Some(Timespec {
            tv_sec: (timeout_ms as i64) / 1000,
            tv_nsec: ((timeout_ms as i64) % 1000) * 1_000_000,
        })
    } else {
        None
    };
    let tsp = match ts {
        Some(ref mut t) => t as *mut Timespec as usize,
        None => 0,
    };
    let unmask = PPOLL_SIGMASK.load(Ordering::Acquire);
    unsafe {
        raw_syscall_u32(
            SYS_PPOLL,
            fds.as_mut_ptr() as usize,
            fds.len(),
            tsp,
            &unmask as *const u64 as usize,
            8,
        )
    }
}

#[inline(never)]
fn read_clock(clock: usize, ts: &mut Timespec) -> Result<(), i32> {
    unsafe {
        raw_syscall3_unit(SYS_CLOCK_GETTIME, clock, ts as *mut Timespec as usize, 0)
    }
}

#[inline(never)]
pub fn sys_clock_gettime_realtime() -> Result<i64, i32> {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    read_clock(CLOCK_REALTIME, &mut ts)?;
    if ts.tv_sec < 0 || (ts.tv_nsec as u64) >= 1_000_000_000 {
        return Err(EINVAL);
    }
    Ok(ts.tv_sec)
}

/// Linux `umask(2)` never fails and always returns the previous mask.
#[inline]
pub fn sys_umask(mask: u32) -> u32 {
    unsafe { syscall_raw(mask as usize, 0, 0, SYS_UMASK, 0, 0) as u32 }
}

/// Calls `fchmodat(dirfd, path, mode, flags)`.
#[inline(never)]
pub fn sys_fchmodat(dirfd: i32, path: &[u8], mode: u32, flags: u32) -> Result<(), i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_FCHMODAT,
            dirfd as isize as usize,
            path,
            mode as usize,
            flags as usize,
            0,
        )
    }
    .map(|_| ())
}

/// Changes permissions directly on the exact pinned inode of an `O_PATH` descriptor via
/// `fchmodat(AT_FDCWD, "/proc/self/fd/<opath_fd>", mode, 0)` (works on `0o000` directories
/// before opening `O_RDONLY`, with zero path-name TOCTOU).
#[inline(never)]
pub fn sys_fchmod_opath(opath_fd: i32, mode: u32) -> Result<(), i32> {
    let mut pbuf = [0u8; 32];
    let proc_fd = format_proc_fd(opath_fd, &mut pbuf);
    sys_fchmodat(AT_FDCWD, proc_fd, mode, 0)
}

/// `/proc/self/fd/` prefix of a descriptor path; `PROC_FD_DIR` is the directory itself.
const PROC_FD_PREFIX: &[u8] = b"/proc/self/fd/";
const PROC_FD_DIR: &[u8] = PROC_FD_PREFIX.split_at(PROC_FD_PREFIX.len() - 1).0;

/// NUL-terminated fallback `PATH` entry for children; `DEFAULT_PATH` is its value.
const DEFAULT_PATH_ENV: &[u8] = b"PATH=/usr/bin:/bin\0";
const DEFAULT_PATH: &[u8] = DEFAULT_PATH_ENV.split_at(5).1.split_at(13).0;

#[inline(never)]
pub fn format_proc_fd(fd: i32, out: &mut [u8; 32]) -> &[u8] {
    let mut nb = [0u8; 20];
    let pos = {
        let mut c = frn0::BufCursor::new(out, 32);
        c.push(PROC_FD_PREFIX);
        c.push(frn0::u64_to_dec(fd as u32 as u64, &mut nb));
        c.pos()
    };
    &out[..pos]
}

/// Read-only probe returning the kernel's Landlock ABI version (`0` if unavailable).
pub fn landlock_abi_version() -> u64 {
    unsafe {
        raw_syscall5(
            SYS_LANDLOCK_CREATE_RULESET,
            0,
            0,
            LANDLOCK_CREATE_RULESET_VERSION,
            0,
            0,
        )
    }
    .unwrap_or(0) as u64
}

/// Restricts filesystem mutations (write, create, remove, rename/refer, truncate)
/// to `root_fd`'s subtree (and optionally `extra_fd`'s subtree when `extra_fd >= 0`,
/// with the exact same `allowed_access` mask so Landlock ABI >= 2 `REFER` permits
/// cross-subtree Trash moves while denying all other paths and special-file bits).
/// `allow_sym` grants `LANDLOCK_ACCESS_FS_MAKE_SYM` (`1 << 12`) ONLY to rename/Trash
/// workers so existing symlinks can be moved/trashed while save/create keep it denied.
/// Returns `true` only if the kernel restriction was installed cleanly.
pub fn landlock_restrict_mutations(root_fd: i32, extra_fd: i32, allow_sym: bool) -> bool {
    let abi = landlock_abi_version();
    // Require Landlock ABI >= 2 because cross-directory RENAME_EXCHANGE and Trash moves
    // need LANDLOCK_ACCESS_FS_REFER (ABI v2+); ABI 1 would fail later with misleading EXDEV.
    if abi < 2 {
        return false;
    }
    const DENY_DEV_MASK: u64 = (1 << 6) | (1 << 9) | (1 << 10) | (1 << 11);
    const MAKE_SYM: u64 = 1 << 12;
    let mut mask: u64 = (1 << 1)
        | (1 << 4)
        | (1 << 5)
        | (1 << 7)
        | (1 << 8)
        | DENY_DEV_MASK
        | MAKE_SYM
        | (1 << 13); // LANDLOCK_ACCESS_FS_REFER
    if abi >= 3 {
        mask |= 1 << 14; // LANDLOCK_ACCESS_FS_TRUNCATE
    }
    let attr = LandlockRulesetAttr {
        handled_access_fs: mask,
    };
    let Ok(rs_raw) = (unsafe {
        raw_syscall5(
            SYS_LANDLOCK_CREATE_RULESET,
            &attr as *const LandlockRulesetAttr as usize,
            size_of::<LandlockRulesetAttr>(),
            0,
            0,
            0,
        )
    }) else {
        return false;
    };
    let rs = rs_raw as i32;
    let deny = if allow_sym {
        DENY_DEV_MASK
    } else {
        DENY_DEV_MASK | MAKE_SYM
    };
    let allowed = mask & !deny;
    let add_rule = |fd: i32| -> bool {
        let pb = LandlockPathBeneathAttr {
            allowed_access: allowed,
            parent_fd: fd,
        };
        unsafe {
            raw_syscall3_unit(
                SYS_LANDLOCK_ADD_RULE,
                rs as usize,
                LANDLOCK_RULE_PATH_BENEATH,
                &pb as *const LandlockPathBeneathAttr as usize,
            )
        }
        .is_ok()
    };
    let ok = add_rule(root_fd)
        && (extra_fd < 0 || add_rule(extra_fd))
        && unsafe {
            raw_syscall3_unit(SYS_PRCTL, PR_SET_NO_NEW_PRIVS, 1, 0).is_ok()
                && raw_syscall3_unit(SYS_LANDLOCK_RESTRICT_SELF, rs as usize, 0, 0).is_ok()
        };
    let _ = sys_close(rs);
    ok
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ChildErr {
    PreFork,
    LandlockFailed,
    ChildFailed,
    MaskRestoreFailed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForkErr {
    Errno(i32),
    MaskRestoreFailed,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FileId {
    /// Inode identity. It is the first field, so `&id.pin` has the address of `&id`.
    pub pin: PinIdentity,
    pub size: u64,
    pub mtime_sec: i64,
    pub ctime_sec: i64,
    pub uid: u32,
    pub gid: u32,
    pub mtime_nsec: u32,
    pub ctime_nsec: u32,
    pub nlink: u32,
    pub mode: u16,
    pub _pad: u16, // always 0; makes the 72 bytes padding-free
}

impl FileId {
    pub const ZERO: Self = Self {
        pin: PinIdentity::ZERO,
        size: 0,
        mtime_sec: 0,
        ctime_sec: 0,
        uid: 0,
        gid: 0,
        mtime_nsec: 0,
        ctime_nsec: 0,
        nlink: 0,
        mode: 0,
        _pad: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Eq)]
pub struct PinIdentity {
    pub ino: u64,
    pub mnt_id: u64,
    pub dev_major: u32,
    pub dev_minor: u32,
}

impl PartialEq for PinIdentity {
    #[inline(never)]
    fn eq(&self, other: &Self) -> bool {
        // Compare all four integer fields directly. A short-circuit chain
        // makes LLVM emit a second GOT slot for its memory-compare helper.
        (self.ino == other.ino)
            & (self.mnt_id == other.mnt_id)
            & (self.dev_major == other.dev_major)
            & (self.dev_minor == other.dev_minor)
    }
}

impl PinIdentity {
    pub const ZERO: Self = Self {
        ino: 0,
        mnt_id: 0,
        dev_major: 0,
        dev_minor: 0,
    };
}

pub const WORKER_DETAIL_CAP: usize = 64;

/// Fixed reply of a Landlock worker. `repr(C)`, integers only, no padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WorkerReply {
    pub id: FileId,                      // save: installed FileId / bootstrap: anchor FileId
    pub extra_pin: PinIdentity,          // bootstrap: verified Trash PinIdentity
    pub ctime_sec: i64,                  // rename: new ctime of the open file (flags bit 1)
    pub ctime_nsec: u32,
    pub ok: u8,                          // 1 = success
    pub flags: u8,
    pub err: u8,                         // FsError discriminant when ok != 1
    pub detail_len: u8,                  // byte length in `detail` (<= 64)
    pub detail: [u8; WORKER_DETAIL_CAP], // sanitized conflicting Trash slot name
}

const _: () = assert!(
    core::mem::size_of::<PinIdentity>() == 24
        && core::mem::size_of::<FileId>() == 72
        && core::mem::size_of::<WorkerReply>() == 176
        && core::mem::align_of::<WorkerReply>() == 8
);

const FORK_BLOCK_MASK: u64 = sig_bit(SIGHUP)
    | sig_bit(SIGINT)
    | sig_bit(SIGQUIT)
    | sig_bit(SIGILL)
    | sig_bit(SIGABRT)
    | sig_bit(SIGBUS)
    | sig_bit(SIGFPE)
    | sig_bit(SIGSEGV)
    | sig_bit(SIGTERM)
    | sig_bit(SIGWINCH);

#[inline(never)]
fn sys_sigprocmask(how: usize, set: &u64, old: *mut u64) -> Result<(), i32> {
    unsafe {
        raw_syscall_unit(
            SYS_RT_SIGPROCMASK,
            how,
            set as *const u64 as usize,
            old as usize,
            8,
            0,
        )
    }
}

/// Blocks `FORK_BLOCK_MASK` and forks. On failure both ends of `pipe` are closed; if restoring
/// the parent's signal mask after a failed `fork` fails, returns `ForkErr::MaskRestoreFailed`
/// so the parent terminates cleanly after restoring the terminal.
/// - `Ok(0)`: in the child. `IN_WORKER` is set, `RAW_ACTIVE` and `SIGMASK_SAVED` are cleared,
///   the signals stay blocked.
/// - `Ok(pid)`: in the parent, signals still blocked; the caller restores `*old_mask`.
#[inline(never)]
fn fork_blocked(pipe: &[i32; 2], old_mask: &mut u64) -> Result<i32, ForkErr> {
    if let Err(e) = sys_sigprocmask(SIG_BLOCK, &FORK_BLOCK_MASK, old_mask) {
        let _ = sys_close(pipe[0]);
        let _ = sys_close(pipe[1]);
        return Err(ForkErr::Errno(e));
    }
    match unsafe { raw_syscall3_u32(SYS_FORK, 0, 0, 0) } {
        Ok(0) => {
            IN_WORKER.store(true, Ordering::Release);
            RAW_ACTIVE.store(false, Ordering::Release);
            SIGMASK_SAVED.store(false, Ordering::Release);
            Ok(0)
        }
        Ok(pid) => Ok(pid as i32),
        Err(e) => {
            let _ = sys_close(pipe[0]);
            let _ = sys_close(pipe[1]);
            if sys_sigprocmask(SIG_SETMASK, old_mask, core::ptr::null_mut()).is_err() {
                restore_tty();
                return Err(ForkErr::MaskRestoreFailed);
            }
            Err(ForkErr::Errno(e))
        }
    }
}

/// Executes `f(&mut out)` strictly inside a forked child sandboxed with kernel Landlock
/// pinned to `root_fd` (plus optional `extra_fd >= 0`), returning a fixed `WorkerReply`
/// over a `CLOEXEC` pipe.
/// The child marks `IN_WORKER` and clears `RAW_ACTIVE` immediately and exits via `exit_group`.
pub fn run_in_landlock_child<F: FnOnce(&mut WorkerReply)>(
    root_fd: i32,
    extra_fd: i32,
    allow_sym: bool,
    f: F,
) -> Result<WorkerReply, ChildErr> {
    let mut f_opt = Some(f);
    let mut out = WorkerReply {
        id: FileId::ZERO,
        extra_pin: PinIdentity::ZERO,
        ctime_sec: 0,
        ctime_nsec: 0,
        ok: 0,
        flags: 0,
        err: 0,
        detail_len: 0,
        detail: [0u8; WORKER_DETAIL_CAP],
    };
    fn trampoline<F: FnOnce(&mut WorkerReply)>(ctx: *mut u8, dst: &mut [u8]) {
        let f = unsafe { (*(ctx as *mut Option<F>)).take().unwrap_unchecked() };
        // SAFETY: `dst` is the byte view of the caller's `WorkerReply` made below.
        f(unsafe { &mut *(dst.as_mut_ptr() as *mut WorkerReply) });
    }
    // SAFETY: WorkerReply is repr(C), integers only and padding-free (const-asserted above):
    // every byte is initialised and every bit pattern read back from the pipe is a valid value.
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut out as *mut WorkerReply as *mut u8,
            core::mem::size_of::<WorkerReply>(),
        )
    };
    run_in_landlock_child_raw(
        root_fd,
        extra_fd,
        allow_sym,
        bytes,
        &mut f_opt as *mut Option<F> as *mut u8,
        trampoline::<F>,
    )?;
    Ok(out)
}

#[inline(never)]
fn run_in_landlock_child_raw(
    root_fd: i32,
    extra_fd: i32,
    allow_sym: bool,
    out: &mut [u8],
    ctx: *mut u8,
    run: fn(*mut u8, &mut [u8]),
) -> Result<(), ChildErr> {
    let mut fds = [-1i32; 2];
    if pipe2_cloexec(&mut fds).is_err() {
        return Err(ChildErr::PreFork);
    }

    let mut old_mask = 0u64;
    let pid = match fork_blocked(&fds, &mut old_mask) {
        Ok(p) => p,
        Err(ForkErr::MaskRestoreFailed) => return Err(ChildErr::MaskRestoreFailed),
        Err(ForkErr::Errno(_)) => return Err(ChildErr::PreFork),
    };
    if pid == 0 {
        let _ = sys_close(fds[0]);
        if !landlock_restrict_mutations(root_fd, extra_fd, allow_sym) {
            let _ = sys_close(fds[1]);
            sys_exit_group(126);
        }
        run(ctx, out);
        let ok = write_all(fds[1], out).is_ok();
        let _ = sys_close(fds[1]);
        sys_exit_group(if ok { 0 } else { 125 });
    }

    let restore_ok = sys_sigprocmask(SIG_SETMASK, &old_mask, core::ptr::null_mut()).is_ok();
    let _ = sys_close(fds[1]);
    if !restore_ok {
        // Close handshake channel, restore terminal immediately, check
        // SIGKILL result, and run a strictly bounded WNOHANG reap (never block wait4(..., 0)!).
        let _ = sys_close(fds[0]);
        abort_child_on_fatal_mask(pid as usize);
        return Err(ChildErr::MaskRestoreFailed);
    }

    let mut got = 0usize;
    let mut extra = [0u8; 1];
    let eof_ok = loop {
        let dst = if got < out.len() { &mut out[got..] } else { &mut extra[..] };
        match sys_read(fds[0], dst) {
            Ok(0) => break got == out.len(),
            Ok(n) if got < out.len() => got += n as usize,
            Ok(_) => break false,
            Err(EINTR) => continue,
            Err(_) => break false,
        }
    };
    let _ = sys_close(fds[0]);

    let mut wstatus: i32 = -1;
    let waited = wait4_eintr(pid as usize, &mut wstatus);

    if waited && wstatus == (126 << 8) {
        Err(ChildErr::LandlockFailed)
    } else if waited && wstatus == 0 && eof_ok {
        Ok(())
    } else {
        Err(ChildErr::ChildFailed)
    }
}

/// Fatal parent signal-mask restoration cleanup:
/// 1. Restores the terminal IMMEDIATELY before waiting on any child.
/// 2. Sends `SIGKILL` to the directly owned child and checks the return value.
/// 3. Only if `kill` succeeded (or returned `ESRCH`), attempts a strictly bounded `WNOHANG`
///    reap (<= ~10 ms total, never an unbounded blocking `wait4(..., 0)`).
#[inline(never)]
fn abort_child_on_fatal_mask(pid: usize) {
    restore_tty();
    let kill_ok = matches!(
        unsafe { raw_syscall3_unit(SYS_KILL, pid, SIGKILL as usize, 0) },
        Ok(()) | Err(ESRCH)
    );
    if !kill_ok {
        return;
    }
    let mut wstatus: i32 = -1;
    let ts = Timespec {
        tv_sec: 0,
        tv_nsec: 2_000_000,
    };
    let mut tries = 0u8;
    let mut intrs = 0u8;
    while tries < 5 && intrs < 8 {
        match unsafe { raw_syscall3_u32(SYS_WAIT4, pid, &mut wstatus as *mut i32 as usize, WNOHANG) } {
            Ok(0) => {
                tries += 1;
                let _ = unsafe {
                    raw_syscall3_unit(SYS_NANOSLEEP, &ts as *const Timespec as usize, 0, 0)
                };
            }
            Err(EINTR) => intrs += 1,
            Ok(_) | Err(_) => break,
        }
    }
}

#[inline(never)]
fn wait4_eintr(pid: usize, status: &mut i32) -> bool {
    loop {
        match unsafe { raw_syscall3_u32(SYS_WAIT4, pid, status as *mut i32 as usize, 0) } {
            Ok(wpid) => return wpid as usize == pid,
            Err(EINTR) => continue,
            Err(_) => return false,
        }
    }
}

#[inline(never)]
fn monotonic_ms() -> Option<u64> {
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    if read_clock(CLOCK_MONOTONIC, &mut ts).is_ok()
        && ts.tv_sec >= 0
        && (ts.tv_nsec as u64) < 1_000_000_000
    {
        Some(
            (ts.tv_sec as u64)
                .saturating_mul(1000)
                .saturating_add(ts.tv_nsec as u64 / 1_000_000),
        )
    } else {
        None
    }
}

/// First value of `key_eq` (`b"NAME="`) in the saved environment. With `skip_empty`,
/// empty values are passed over (a later non-empty duplicate wins).
#[inline(never)]
fn get_saved_env(key_eq: &[u8], skip_empty: bool) -> Option<&'static [u8]> {
    let mut ep = SAVED_ENVP.load(Ordering::Acquire) as *const *const u8;
    if ep.is_null() {
        return None;
    }
    let mut limit = 4096usize;
    while limit > 0 {
        let p = unsafe { *ep };
        if p.is_null() {
            break;
        }
        let entry = unsafe { cstr_to_bytes(p) };
        if let Some(val) = entry.strip_prefix(key_eq)
            && !(skip_empty && val.is_empty())
        {
            return Some(val);
        }
        ep = unsafe { ep.add(1) };
        limit -= 1;
    }
    None
}

/// Yield absolute PATH components unchanged, in search order.
#[inline(never)]
fn next_absolute_dir<'a>(path: &'a [u8], start: &mut usize) -> Option<&'a [u8]> {
    while *start < path.len() {
        let tail = path.get(*start..)?;
        let len = tail.iter().position(|&b| b == b':').unwrap_or(tail.len());
        *start += len + 1;
        if tail[0] == b'/' {
            return Some(&tail[..len]);
        }
    }
    None
}

/// Writes a NUL-terminated `"PATH=..."` containing ONLY absolute `/...` entries from `raw`
/// (defaulting to `/usr/bin:/bin` if none remain) so downstream helpers (`omarchy-launch-tui`,
/// `mpv`, `omacut`, `xdg-open`, `wl-copy`) obey the absolute-only `PATH` policy.
#[inline(never)]
fn sanitize_path_env(raw: &[u8], out: &mut [u8; MAX_PATH_BYTES + 8]) -> Result<*const u8, i32> {
    let lim = out.len() - 1;
    let mut c = frn0::BufCursor::new(out, lim);
    c.push(b"PATH=");
    let mut wrote_any = false;
    let mut start = 0usize;
    while let Some(dir) = next_absolute_dir(raw, &mut start) {
        if wrote_any {
            c.push(b":");
        }
        c.push(dir);
        wrote_any = true;
    }
    if !wrote_any {
        c.push(DEFAULT_PATH);
    }
    let pos = c.finish().ok_or(E2BIG)?;
    out[pos] = 0;
    Ok(out.as_ptr())
}

/// Copies the saved environment stripping `LD_*` and sanitizing `PATH=` to absolute-only
/// directories, failing explicitly with `E2BIG` rather than silently truncating,
/// and pins the resolved executable FD in absolute-only `PATH` for `execveat`.
struct PinnedExec {
    fd: OwnedFd,
    is_opath: bool,
}

struct ExecScratch {
    prog: [u8; MAX_PATH_BYTES + 1],
    envp: [*const u8; 512],
    path: [u8; MAX_PATH_BYTES + 8],
    bound: MaybeUninit<[u8; MAX_PATH_BYTES + 1]>,
    targ: MaybeUninit<[u8; MAX_PATH_BYTES + 1]>,
}

struct ExecBuf(NonNull<ExecScratch>);

impl ExecBuf {
    #[inline(never)]
    fn prepare(prog: &[u8]) -> Result<(Self, PinnedExec), SpawnErr> {
        let p = sys_mmap_anon(size_of::<ExecScratch>()).map_err(SpawnErr::Errno)?;
        let Some(nn) = NonNull::new(p as *mut ExecScratch) else {
            return Err(SpawnErr::Errno(EIO));
        };
        let mut me = Self(nn);
        let s = me.get_mut();
        let exec = match resolve_in_path(prog, &mut s.prog) {
            PathLookup::Found(e) => e,
            PathLookup::NotFound => return Err(SpawnErr::OpenerMissing),
            PathLookup::Err(e) => return Err(SpawnErr::Errno(e)),
        };
        let out = &mut s.envp;
        let path_buf = &mut s.path;
        let mut idx = 0usize;
        let mut saw_path = false;
        let mut ep = SAVED_ENVP.load(Ordering::Acquire) as *const *const u8;
        if !ep.is_null() {
            let mut limit = 4096usize;
            loop {
                if limit == 0 {
                    return Err(SpawnErr::Errno(E2BIG));
                }
                let p = unsafe { *ep };
                if p.is_null() {
                    break;
                }
                let entry = unsafe { cstr_to_bytes(p) };
                if !frn0::path::is_ld_env_entry(entry) {
                    let val_ptr = if let Some(val) = entry.strip_prefix(b"PATH=") {
                        if saw_path {
                            core::ptr::null()
                        } else {
                            saw_path = true;
                            sanitize_path_env(val, path_buf).map_err(SpawnErr::Errno)?
                        }
                    } else {
                        p
                    };
                    if !val_ptr.is_null() {
                        if idx + 1 >= out.len() {
                            return Err(SpawnErr::Errno(E2BIG));
                        }
                        out[idx] = val_ptr;
                        idx += 1;
                    }
                }
                ep = unsafe { ep.add(1) };
                limit -= 1;
            }
        }
        if !saw_path {
            if idx + 1 >= out.len() {
                return Err(SpawnErr::Errno(E2BIG));
            }
            out[idx] = DEFAULT_PATH_ENV.as_ptr();
            idx += 1;
        }
        out[idx] = core::ptr::null();
        let exec = PinnedExec {
            fd: lift_fd_above_stdio(exec.fd).map_err(SpawnErr::Errno)?,
            is_opath: exec.is_opath,
        };
        Ok((me, exec))
    }

    fn get_mut(&mut self) -> &mut ExecScratch {
        unsafe { self.0.as_mut() }
    }
}

impl Drop for ExecBuf {
    fn drop(&mut self) {
        munmap_checked(self.0.as_ptr() as *mut u8, size_of::<ExecScratch>());
    }
}

enum PathLookup {
    Found(PinnedExec),
    NotFound,
    Err(i32),
}

fn lift_fd_above_stdio(fd: OwnedFd) -> Result<OwnedFd, i32> {
    if fd.raw() > STDERR_FD {
        return Ok(fd);
    }
    let raw = unsafe { raw_syscall3_u32(SYS_FCNTL, fd.raw() as usize, F_DUPFD_CLOEXEC, 3) }?;
    Ok(OwnedFd::new(raw as i32))
}

#[inline(never)]
fn sys_dup2_eintr(oldfd: i32, newfd: i32) -> Result<(), i32> {
    loop {
        match unsafe { raw_syscall3_unit(SYS_DUP2, oldfd as usize, newfd as usize, 0) } {
            Ok(()) => return Ok(()),
            Err(EINTR) => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Resolves and pins `prog` in absolute-only `PATH` entries, retaining real candidate errors
/// (`EACCES`, non-regular file, `EMFILE`, `ENAMETOOLONG`) instead of collapsing them to
/// `NotFound`, and returning an open `O_CLOEXEC` FD bound to the checked inode for `execveat`.
#[inline(never)]
fn stat_reg_exec(fd: i32, stx: &mut Statx) -> Result<(), i32> {
    sys_statx_fd(fd, STATX_TYPE | STATX_MODE | STATX_INO, stx)?;
    if (stx.stx_mode & S_IFMT) != S_IFREG {
        return Err(EACCES);
    }
    sys_faccessat2_fd(fd, X_OK, AT_EMPTY_PATH | AT_EACCESS)
}

#[inline(never)]
fn resolve_in_path(prog: &[u8], out: &mut [u8; MAX_PATH_BYTES + 1]) -> PathLookup {
    let path_env = match get_saved_env(b"PATH=", false) {
        Some(v) => v,
        None => DEFAULT_PATH,
    };
    let mut first_err: Option<i32> = None;
    let mut start = 0usize;
    while let Some(dir) = next_absolute_dir(path_env, &mut start) {
        let dir = frn0::path::trim_trailing_slashes(dir);
        let Some(pos) =
            frn0::path::join_path(if dir == b"/" { b"" } else { dir }, prog, &mut out[..])
        else {
            first_err.get_or_insert(ENAMETOOLONG);
            continue;
        };
        out[pos] = 0;
        let cand = &out[..pos];
        match sys_openat(AT_FDCWD, cand, O_PATH | O_CLOEXEC, 0) {
            Ok(pfd_raw) => {
                let pfd = OwnedFd::new(pfd_raw);
                let mut stx = Statx::zeroed();
                if let Err(e) = stat_reg_exec(pfd.raw(), &mut stx) {
                    first_err.get_or_insert(e);
                    continue;
                }
                // Reopen the exact pinned inode `O_RDONLY | O_CLOEXEC` via `/proc/self/fd/<pfd>`
                // so `#!` scripts can be inspected via `pread64` and passed to `binfmt_script`.
                // Execute-only (`0111`) native ELFs fall back to the verified `O_PATH` fd (`pfd`).
                let mut pbuf = [0u8; 32];
                let proc_fd = format_proc_fd(pfd.raw(), &mut pbuf);
                match sys_openat(AT_FDCWD, proc_fd, O_RDONLY | O_CLOEXEC, 0) {
                    Ok(exec_raw) => {
                        let exec_fd = OwnedFd::new(exec_raw);
                        let mut stx2 = Statx::zeroed();
                        if stat_reg_exec(exec_fd.raw(), &mut stx2).is_ok()
                            && stx2.stx_dev_major == stx.stx_dev_major
                            && stx2.stx_dev_minor == stx.stx_dev_minor
                            && stx2.stx_ino == stx.stx_ino
                        {
                            return PathLookup::Found(PinnedExec {
                                fd: exec_fd,
                                is_opath: false,
                            });
                        }
                        first_err.get_or_insert(EACCES);
                    }
                    Err(EACCES) => {
                        return PathLookup::Found(PinnedExec {
                            fd: pfd,
                            is_opath: true,
                        });
                    }
                    Err(e) => {
                        first_err.get_or_insert(e);
                    }
                }
            }
            Err(ENOENT | ENOTDIR) => {}
            Err(e) => {
                first_err.get_or_insert(e);
            }
        }
    }
    match first_err {
        Some(e) => PathLookup::Err(e),
        None => PathLookup::NotFound,
    }
}

#[inline(never)]
fn stat_no_symlinks_matches_cstr(
    c_path: *const u8,
    mnt_id_flag: u32,
    expected: &PinIdentity,
) -> bool {
    let how = OpenHow {
        flags: O_PATH | O_CLOEXEC,
        mode: 0,
        resolve: RESOLVE_NO_SYMLINKS,
    };
    let Ok(fd_raw) = (unsafe {
        raw_syscall_u32(
            SYS_OPENAT2,
            AT_FDCWD as isize as usize,
            c_path as usize,
            &how as *const OpenHow as usize,
            size_of::<OpenHow>(),
            0,
        )
    }) else {
        return false;
    };
    let fd = fd_raw as i32;
    let mut stx = Statx::zeroed();
    let ok = sys_statx_fd(fd, STATX_BASIC_STATS | mnt_id_flag, &mut stx).is_ok();
    let _ = sys_close(fd);
    let req = STATX_TYPE | STATX_MODE | STATX_INO | mnt_id_flag;
    ok && (stx.stx_mask & req) == req
        && stx.stx_dev_major == expected.dev_major
        && stx.stx_dev_minor == expected.dev_minor
        && stx.stx_ino == expected.ino
        && stx.stx_mnt_id == expected.mnt_id
}

#[inline(never)]
pub fn stat_no_symlinks_matches(path: &[u8], mnt_id_flag: u32, expected: &PinIdentity) -> bool {
    let mut cbuf = MaybeUninit::<[u8; MAX_PATH_BYTES + 1]>::uninit();
    let Some(p) = fill_cstr(path, &mut cbuf) else {
        return false;
    };
    stat_no_symlinks_matches_cstr(p.as_ptr(), mnt_id_flag, expected)
}

/// Signals a child puts back to `SIG_DFL` before `execve`.
const CHILD_DFL_MASK: u64 = FORK_BLOCK_MASK | sig_bit(SIGPIPE) | sig_bit(SIGCHLD);
const _: () = assert!(CHILD_DFL_MASK >> SIGWINCH == 0); // SIGWINCH (28) is the highest one

#[inline(never)]
fn pipe2_cloexec(fds: &mut [i32; 2]) -> Result<(), i32> {
    unsafe { raw_syscall3_unit(SYS_PIPE2, fds.as_mut_ptr() as usize, O_CLOEXEC as usize, 0) }?;
    for slot in fds.iter_mut() {
        if *slot <= STDERR_FD {
            match unsafe { raw_syscall3_u32(SYS_FCNTL, *slot as usize, F_DUPFD_CLOEXEC, 3) } {
                Ok(n) => {
                    let _ = sys_close(*slot);
                    *slot = n as i32;
                }
                Err(e) => {
                    let _ = sys_close(fds[0]);
                    let _ = sys_close(fds[1]);
                    *fds = [-1, -1];
                    return Err(e);
                }
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn set_fd_cloexec(fd: usize) -> Result<(), i32> {
    let flags = loop {
        match unsafe { raw_syscall3_u32(SYS_FCNTL, fd, F_GETFD, 0) } {
            Ok(f) => break f as usize,
            Err(EINTR) => continue,
            Err(EBADF) => return Ok(()),
            Err(e) => return Err(e),
        }
    };
    if (flags & FD_CLOEXEC) != 0 {
        return Ok(());
    }
    loop {
        match unsafe { raw_syscall3_unit(SYS_FCNTL, fd, F_SETFD, flags | FD_CLOEXEC) } {
            Ok(()) | Err(EBADF) => return Ok(()),
            Err(EINTR) => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Fallback when `SYS_CLOSE_RANGE` returns `ENOSYS`/`EINVAL`: enumerates EVERY open
/// descriptor in `/proc/self/fd` (including FDs >= 1024) in the single-threaded child, marks all
/// FDs >= 3 `FD_CLOEXEC`, retries `EINTR`, skips only `EBADF`, and fails closed on any error.
#[inline(never)]
fn cloexec_via_proc_fd() -> Result<(), i32> {
    let dfd = sys_openat(AT_FDCWD, PROC_FD_DIR, O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0)?;
    let _dfd_guard = OwnedFd::new(dfd);
    let mut buf = [0u8; 4096];
    loop {
        let nread = match sys_getdents64(dfd, &mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => n as usize,
            Err(EINTR) => continue,
            Err(e) => return Err(e),
        };
        let mut rem = &buf[..nread];
        while let Some((name, _, _)) = next_real_dirent(&mut rem) {
            let Some(fd) = frn0::parse_fd_name(name) else {
                return Err(EIO);
            };
            if fd >= 3 && fd != dfd as usize {
                set_fd_cloexec(fd)?;
            }
        }
    }
}

/// Inspects `exec` for `#!` before final target checks:
/// - Execute-only `O_PATH` native ELF (`exec.is_opath`): keeps `FD_CLOEXEC`.
/// - Readable `O_RDONLY`: reads up to 2 bytes via `pread64` handling short reads and failing
///   closed on ANY genuine read error (e.g. `EIO`); clears `FD_CLOEXEC` ONLY on `exec.fd`
///   when the first 2 bytes equal `b"#!"` so `binfmt_script` can open `/dev/fd/<exec_fd>`.
#[inline(never)]
fn prepare_exec_fd(exec: &PinnedExec) -> Result<(), i32> {
    if exec.is_opath {
        return Ok(());
    }
    let mut magic = [0u8; 2];
    let mut got = 0usize;
    while got < 2 {
        match sys_pread(exec.fd.raw(), &mut magic[got..], got as u64) {
            Ok(0) => break,
            Ok(n) => got += n as usize,
            Err(e) => return Err(e),
        }
    }
    if got == 2 && magic == *b"#!" {
        loop {
            match unsafe { raw_syscall3_unit(SYS_FCNTL, exec.fd.raw() as usize, F_SETFD, 0) } {
                Ok(()) => break,
                Err(EINTR) => continue,
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

/// Immediately invokes `SYS_EXECVEAT(exec_fd, "", argv, envp, AT_EMPTY_PATH)` with zero
/// intervening blocking I/O after the final target identity checks.
#[inline(never)]
fn execveat_fd(exec_fd: i32, argv: *const *const u8, envp: *const *const u8) -> i32 {
    match unsafe {
        raw_syscall_unit(
            SYS_EXECVEAT,
            exec_fd as usize,
            b"\0".as_ptr() as usize,
            argv as usize,
            envp as usize,
            AT_EMPTY_PATH as usize,
        )
    } {
        Ok(()) => EINVAL,
        Err(e) => e,
    }
}

/// Shared child setup before `execveat` (and BEFORE final identity checks in external launch):
/// marks FDs >= 3 `FD_CLOEXEC`, resets signals & tty state, lifts `stdin_fd` and
/// `/dev/null` above stdio before `dup2` (so `dup2(fd, fd)` never preserves `FD_CLOEXEC`
/// and drops stderr), and `chdir("/")`.
#[inline(never)]
fn prepare_child_env(stdin_fd: i32) -> Result<(), i32> {
    match unsafe {
        raw_syscall3_unit(SYS_CLOSE_RANGE, 3, u32::MAX as usize, CLOSE_RANGE_CLOEXEC)
    } {
        Ok(()) => {}
        Err(ENOSYS | EINVAL) => cloexec_via_proc_fd()?,
        Err(e) => return Err(e),
    }

    let mut sig = 1;
    while sig <= SIGWINCH {
        if CHILD_DFL_MASK & sig_bit(sig) != 0 {
            install_sig_dfl(sig)?;
        }
        sig += 1;
    }
    let orig = ORIG_SIGMASK.load(Ordering::Acquire);
    sys_sigprocmask(SIG_SETMASK, &orig, core::ptr::null_mut())?;

    if stdin_fd >= 0 {
        let s = lift_fd_above_stdio(OwnedFd::new(stdin_fd))?;
        sys_dup2_eintr(s.raw(), STDIN_FD)?;
        drop(s);
    }
    let dn_raw = sys_openat(AT_FDCWD, b"/dev/null", O_RDWR | O_CLOEXEC, 0)?;
    let dn = lift_fd_above_stdio(OwnedFd::new(dn_raw))?;
    let mut fd = if stdin_fd >= 0 { STDOUT_FD } else { STDIN_FD };
    while fd <= STDERR_FD {
        sys_dup2_eintr(dn.raw(), fd)?;
        fd += 1;
    }
    drop(dn);
    unsafe { raw_syscall3_unit(SYS_CHDIR, b"/\0".as_ptr() as usize, 0, 0) }
}

#[inline(never)]
fn fail_pipe_exit(err_fd: i32, code: i32, exit_code: i32) -> ! {
    let _ = write_all(err_fd, &code.to_le_bytes());
    let _ = sys_close(err_fd);
    sys_exit_group(exit_code);
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WlCopyOutcome {
    Copied,
    Fallback,
    MaskRestoreFailed,
}

/// Copies `data` (<= `MAX_OSC52_BYTES`, 75 KiB) to the Wayland clipboard via `wl-copy` when
/// `WAYLAND_DISPLAY` is set and non-empty, feeding stdin via a read-only-sealed anonymous `memfd`
/// (zero pipe deadlock past 64 KiB, zero disk touch). Strips `LD_*`, sanitizes `PATH` to
/// absolute-only entries, pins the executable FD and launches via `execveat`, marks
/// FDs `>= 3` close-on-exec, uses `chdir("/")`, redirects stdout/stderr to `/dev/null`,
/// enforces a 1 s deadline on the direct child's `pidfd` poll phase (`SIGKILL` + `wait4`, handling
/// clock errors explicitly), and surfaces parent signal-mask restoration failures fatally.
#[inline(never)]
pub fn run_wl_copy(data: &[u8]) -> WlCopyOutcome {
    if data.len() > MAX_OSC52_BYTES || get_saved_env(b"WAYLAND_DISPLAY=", true).is_none() {
        return WlCopyOutcome::Fallback;
    }
    let Ok((mut sc, exec)) = ExecBuf::prepare(b"wl-copy") else {
        return WlCopyOutcome::Fallback;
    };
    let prog_ptr = sc.get_mut().prog.as_ptr();
    let envp_ptr = sc.get_mut().envp.as_ptr();

    let Ok(mfd_raw) = (unsafe {
        raw_syscall3_u32(
            SYS_MEMFD_CREATE,
            b"c\0".as_ptr() as usize,
            MFD_CLOEXEC | MFD_ALLOW_SEALING,
            0,
        )
    }) else {
        return WlCopyOutcome::Fallback;
    };
    let mfd = mfd_raw as i32;
    if write_all(mfd, data).is_err()
        || unsafe { raw_syscall3_unit(SYS_LSEEK, mfd as usize, 0, 0) }.is_err()
        || unsafe { raw_syscall3_unit(SYS_FCNTL, mfd as usize, F_ADD_SEALS, MFD_SEAL_RO) }
            .is_err()
    {
        let _ = sys_close(mfd);
        return WlCopyOutcome::Fallback;
    }

    let mut old_mask = 0u64;
    let pid = match fork_blocked(&[mfd, -1], &mut old_mask) {
        Ok(p) => p,
        Err(ForkErr::MaskRestoreFailed) => return WlCopyOutcome::MaskRestoreFailed,
        Err(ForkErr::Errno(_)) => return WlCopyOutcome::Fallback,
    };
    if pid == 0 {
        if prepare_child_env(mfd).is_err() || prepare_exec_fd(&exec).is_err() {
            sys_exit_group(126);
        }
        let argv = [prog_ptr, core::ptr::null()];
        let _ = execveat_fd(exec.fd.raw(), argv.as_ptr(), envp_ptr);
        sys_exit_group(127);
    }

    let restore_ok = sys_sigprocmask(SIG_SETMASK, &old_mask, core::ptr::null_mut()).is_ok();
    let _ = sys_close(mfd);
    let pid = pid as usize;

    if !restore_ok {
        // Restore terminal and run bounded reap BEFORE closing `exec` (so a slow FUSE
        // close() can never keep the terminal in raw mode).
        abort_child_on_fatal_mask(pid);
        drop(exec);
        return WlCopyOutcome::MaskRestoreFailed;
    }
    drop(exec);

    let exited = if let Ok(pidfd_raw) = unsafe { raw_syscall3_u32(SYS_PIDFD_OPEN, pid, 0, 0) } {
        let pidfd = pidfd_raw as i32;
        let ok = if let Some(start_ms) = monotonic_ms() {
            let deadline = start_ms.saturating_add(1000);
            loop {
                let Some(now) = monotonic_ms() else {
                    break false;
                };
                if now >= deadline {
                    break false;
                }
                let rem = (deadline - now).min(1000) as i32;
                let mut pf = PollFd {
                    fd: pidfd,
                    events: POLLIN,
                    revents: 0,
                };
                match unsafe {
                    raw_syscall3_u32(SYS_POLL, &mut pf as *mut PollFd as usize, 1, rem as usize)
                } {
                    Ok(0) => break false,
                    Ok(_) => break (pf.revents & (POLLIN | POLLHUP | POLLERR)) != 0,
                    Err(EINTR) => continue,
                    Err(_) => break false,
                }
            }
        } else {
            false
        };
        let _ = sys_close(pidfd);
        ok
    } else {
        false
    };
    if !exited {
        let _ = unsafe { raw_syscall3_unit(SYS_KILL, pid, SIGKILL as usize, 0) };
    }
    let mut wstatus = -1i32;
    let waited = wait4_eintr(pid, &mut wstatus);
    if exited && waited && wstatus == 0 {
        WlCopyOutcome::Copied
    } else {
        WlCopyOutcome::Fallback
    }
}

/// Typed launch outcome distinguishing a genuinely absent opener (`OpenerMissing`, eligible for
/// `xdg-open` fallback), stale identity, fatal parent signal-mask restore failure,
/// or real lookup/setup/exec errors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpawnErr {
    OpenerMissing,
    Stale,
    MaskRestoreFailed,
    Errno(i32),
}

/// What the grandchild re-verifies immediately before `execveat`.
pub struct SpawnTarget<'a> {
    pub boundary_abs: &'a [u8],
    pub boundary_id: &'a PinIdentity,
    pub target_abs: &'a [u8],
    pub target_id: &'a PinIdentity,
    pub mnt_id_flag: u32,
}

/// Launches an external opener via double-fork (0 zombies, 0 background threads) with:
/// - pre-fork typed absolute-only `PATH` lookup pinning `exec_fd` for `execveat`,
///   `LD_*`-stripped & absolute-`PATH` `envp`,
/// - `close_range(3, MAX, CLOSE_RANGE_CLOEXEC)` with full `/proc/self/fd` fallback,
/// - checked `setsid()` & signal reset,
/// - child setup (`cloexec`, signals, `chdir("/")`, `/dev/null` stdio) completed BEFORE the final
///   `openat2(RESOLVE_NO_SYMLINKS)` identity checks immediately preceding `execveat`, and
/// - positive intermediate ack pipe + `O_CLOEXEC` error pipe + checked `wait4` & fatal mask restore.
///
/// Consumer contract: `xdg-open`, `omacut`,
/// and `omarchy-launch-tui mpv` accept pathname arguments and re-resolve them after `execveat`, and
/// the detached double-fork handshake proves launch request rather than helper startup completion.
#[inline(never)]
pub fn spawn_external_detached(
    prog: &[u8],
    extra_args_packed: &[u8],
    t: &SpawnTarget<'_>,
) -> Result<(), SpawnErr> {
    let (mut sc, exec) = ExecBuf::prepare(prog)?;
    let s = sc.get_mut();
    let prog_ptr = s.prog.as_ptr();
    let envp_ptr = s.envp.as_ptr();

    let bound_ptr = fill_cstr(t.boundary_abs, &mut s.bound)
        .ok_or(SpawnErr::Errno(EINVAL))?
        .as_ptr() as *const u8;
    let targ_ptr = fill_cstr(t.target_abs, &mut s.targ)
        .ok_or(SpawnErr::Errno(EINVAL))?
        .as_ptr() as *const u8;

    let mut argv = [core::ptr::null::<u8>(); 12];
    let mut ai = 0usize;
    argv[ai] = prog_ptr;
    ai += 1;
    let mut epos = 0usize;
    while let Some(arg) = frn0::next_cstr(extra_args_packed, &mut epos) {
        if ai + 2 >= argv.len() {
            return Err(SpawnErr::Errno(EINVAL));
        }
        argv[ai] = arg.as_ptr();
        ai += 1;
    }
    argv[ai] = targ_ptr;
    argv[ai + 1] = core::ptr::null();

    let mut err_pipe = [-1i32; 2];
    pipe2_cloexec(&mut err_pipe).map_err(SpawnErr::Errno)?;
    let mut ack_pipe = [-1i32; 2];
    if let Err(e) = pipe2_cloexec(&mut ack_pipe) {
        let _ = sys_close(err_pipe[0]);
        let _ = sys_close(err_pipe[1]);
        return Err(SpawnErr::Errno(e));
    }

    let mut old_mask = 0u64;
    let pid1 = match fork_blocked(&err_pipe, &mut old_mask) {
        Ok(p) => p,
        Err(e) => {
            let _ = sys_close(ack_pipe[0]);
            let _ = sys_close(ack_pipe[1]);
            return Err(match e {
                ForkErr::MaskRestoreFailed => SpawnErr::MaskRestoreFailed,
                ForkErr::Errno(c) => SpawnErr::Errno(c),
            });
        }
    };
    if pid1 == 0 {
        let _ = sys_close(err_pipe[0]);
        let _ = sys_close(ack_pipe[0]);
        if let Err(e) = unsafe { raw_syscall3_unit(SYS_SETSID, 0, 0, 0) } {
            let _ = sys_close(ack_pipe[1]);
            fail_pipe_exit(err_pipe[1], e, 1);
        }

        match unsafe { raw_syscall3_u32(SYS_FORK, 0, 0, 0) } {
            Ok(0) => {
                // Grandchild: complete ALL setup (cloexec, signals, chdir, stdio, AND shebang
                // inspection + script FD flag clearing) BEFORE final symlink-free identity checks
                // immediately preceding `execveat`.
                let _ = sys_close(ack_pipe[1]);
                if let Err(e) = prepare_child_env(-1).and_then(|()| prepare_exec_fd(&exec)) {
                    fail_pipe_exit(err_pipe[1], e, 126);
                }
                if !stat_no_symlinks_matches_cstr(bound_ptr, t.mnt_id_flag, t.boundary_id)
                    || !stat_no_symlinks_matches_cstr(targ_ptr, t.mnt_id_flag, t.target_id)
                {
                    fail_pipe_exit(err_pipe[1], ESTALE, 126);
                }
                let err = execveat_fd(exec.fd.raw(), argv.as_ptr(), envp_ptr);
                fail_pipe_exit(err_pipe[1], err, 126);
            }
            Ok(_) => {
                // Intermediate child: close exec & err_pipe, send positive 1-byte ack, exit 0.
                drop(exec);
                let _ = sys_close(err_pipe[1]);
                let ok = write_all(ack_pipe[1], &[1u8]).is_ok();
                let _ = sys_close(ack_pipe[1]);
                sys_exit_group(if ok { 0 } else { 1 });
            }
            Err(e) => {
                let _ = sys_close(ack_pipe[1]);
                fail_pipe_exit(err_pipe[1], e, 1);
            }
        }
    }

    let restore_ok = sys_sigprocmask(SIG_SETMASK, &old_mask, core::ptr::null_mut()).is_ok();
    let _ = sys_close(err_pipe[1]);
    let _ = sys_close(ack_pipe[1]);
    if !restore_ok {
        // Close handshake pipes, restore terminal immediately,
        // and run bounded WNOHANG reap BEFORE dropping `exec` (avoids FUSE close() leaving TTY raw).
        let _ = sys_close(ack_pipe[0]);
        let _ = sys_close(err_pipe[0]);
        abort_child_on_fatal_mask(pid1 as usize);
        drop(exec);
        return Err(SpawnErr::MaskRestoreFailed);
    }
    drop(exec);
    let mut wstatus = -1i32;
    let waited = wait4_eintr(pid1 as usize, &mut wstatus);

    let mut ack_byte = [0u8; 1];
    let ack_ok = loop {
        match sys_read(ack_pipe[0], &mut ack_byte) {
            Ok(1) => break ack_byte[0] == 1,
            Ok(_) => break false,
            Err(EINTR) => continue,
            Err(_) => break false,
        }
    };
    let _ = sys_close(ack_pipe[0]);

    let mut ebuf = [0u8; 4];
    let mut got = 0usize;
    let mut read_err = None;
    while got < 4 {
        match sys_read(err_pipe[0], &mut ebuf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n as usize,
            Err(EINTR) => continue,
            Err(e) => {
                read_err = Some(e);
                break;
            }
        }
    }
    let _ = sys_close(err_pipe[0]);
    if let Some(e) = read_err {
        return Err(SpawnErr::Errno(e));
    }
    if got == 4 {
        let code = i32::from_le_bytes(ebuf);
        if code == ESTALE {
            Err(SpawnErr::Stale)
        } else {
            Err(SpawnErr::Errno(code))
        }
    } else if got != 0 || !waited || wstatus != 0 || !ack_ok {
        Err(SpawnErr::Errno(EIO))
    } else {
        Ok(())
    }
}

#[inline]
pub fn sys_readlinkat(dirfd: i32, path: &[u8], buf: &mut [u8]) -> Result<usize, i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_READLINKAT,
            dirfd as isize as usize,
            path,
            buf.as_mut_ptr() as usize,
            buf.len(),
            0,
        )
    }
    .map(|v| v as usize)
}

#[inline]
pub fn sys_geteuid() -> u32 {
    unsafe { raw_syscall3_u32(SYS_GETEUID, 0, 0, 0) }.unwrap_or(u32::MAX)
}

#[inline(never)]
pub fn sys_pread(fd: i32, buf: &mut [u8], offset: u64) -> Result<u32, i32> {
    loop {
        match unsafe {
            raw_syscall_u32(
                SYS_PREAD64,
                fd as usize,
                buf.as_mut_ptr() as usize,
                buf.len(),
                offset as usize,
                0,
            )
        } {
            Err(EINTR) => continue,
            res => return res,
        }
    }
}

#[inline(never)]
pub fn sys_getrandom(mut buf: &mut [u8]) -> Result<(), i32> {
    while !buf.is_empty() {
        match unsafe { raw_syscall5(SYS_GETRANDOM, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0) }
        {
            Ok(0) => return Err(EAGAIN),
            Ok(n) => buf = &mut buf[n..],
            Err(EINTR) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[inline]
fn sys_gettid() -> u32 {
    unsafe { raw_syscall3_u32(SYS_GETTID, 0, 0, 0) }.unwrap_or(0)
}

#[inline(never)]
pub fn sys_fsync(fd: i32) -> Result<(), i32> {
    loop {
        match unsafe { raw_syscall3_unit(SYS_FSYNC, fd as usize, 0, 0) } {
            Ok(()) => return Ok(()),
            Err(EINTR) => continue,
            Err(e) => return Err(e),
        }
    }
}

#[inline]
pub fn sys_fchmod(fd: i32, mode: u32) -> Result<(), i32> {
    unsafe { raw_syscall3_unit(SYS_FCHMOD, fd as usize, mode as usize, 0) }
}

#[inline]
pub fn sys_fchown(fd: i32, uid: u32, gid: u32) -> Result<(), i32> {
    unsafe { raw_syscall3_unit(SYS_FCHOWN, fd as usize, uid as usize, gid as usize) }
}

#[inline]
pub fn sys_flistxattr(fd: i32, buf: &mut [u8]) -> Result<u32, i32> {
    unsafe {
        raw_syscall3_u32(SYS_FLISTXATTR, fd as usize, buf.as_mut_ptr() as usize, buf.len())
    }
}

#[inline]
pub fn sys_fgetxattr(fd: i32, name: &[u8], val: &mut [u8]) -> Result<usize, i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_FGETXATTR,
            fd as usize,
            name,
            val.as_mut_ptr() as usize,
            val.len(),
            0,
        )
    }
    .map(|v| v as usize)
}

#[inline]
pub fn sys_fsetxattr(fd: i32, name: &[u8], val: &[u8], flags: u32) -> Result<(), i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_FSETXATTR,
            fd as usize,
            name,
            val.as_ptr() as usize,
            val.len(),
            flags as usize,
        )
    }
    .map(|_| ())
}

#[inline]
pub fn sys_fremovexattr(fd: i32, name: &[u8]) -> Result<(), i32> {
    unsafe { raw_syscall_cstr_a2(SYS_FREMOVEXATTR, fd as usize, name, 0, 0, 0) }.map(|_| ())
}

#[inline]
pub fn sys_faccessat2(dirfd: i32, path: &[u8], mode: u32, flags: u32) -> Result<(), i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_FACCESSAT2,
            dirfd as isize as usize,
            path,
            mode as usize,
            flags as usize,
            0,
        )
    }
    .map(|_| ())
}

#[inline]
pub fn sys_faccessat2_fd(fd: i32, mode: u32, flags: u32) -> Result<(), i32> {
    unsafe {
        raw_syscall_unit(
            SYS_FACCESSAT2,
            fd as isize as usize,
            b"\0".as_ptr() as usize,
            mode as usize,
            flags as usize,
            0,
        )
    }
}

#[inline]
pub fn sys_getdents64(fd: i32, buf: &mut [u8]) -> Result<u32, i32> {
    unsafe {
        raw_syscall3_u32(SYS_GETDENTS64, fd as usize, buf.as_mut_ptr() as usize, buf.len())
    }
}

#[inline]
pub fn sys_openat(dirfd: i32, path: &[u8], flags: u64, mode: u64) -> Result<i32, i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_OPENAT,
            dirfd as isize as usize,
            path,
            flags as usize,
            mode as usize,
            0,
        )
    }
}

#[inline]
pub fn sys_openat2(dirfd: i32, path: &[u8], how: &OpenHow) -> Result<i32, i32> {
    unsafe {
        raw_syscall_cstr_a2(
            SYS_OPENAT2,
            dirfd as isize as usize,
            path,
            how as *const OpenHow as usize,
            size_of::<OpenHow>(),
            0,
        )
    }
}

#[inline(never)]
pub fn sys_statx_fd(fd: i32, mask: u32, stx: &mut Statx) -> Result<(), i32> {
    stx.stx_mask = 0;
    unsafe {
        raw_syscall_unit(
            SYS_STATX,
            fd as isize as usize,
            b"\0".as_ptr() as usize,
            AT_EMPTY_PATH as usize,
            mask as usize,
            stx as *mut Statx as usize,
        )
    }
}

/// Direct `statx(dirfd, path, flags, mask, stx)` without opening a descriptor.
#[inline(never)]
pub fn sys_statx_at(
    dirfd: i32,
    path: &[u8],
    flags: u32,
    mask: u32,
    stx: &mut Statx,
) -> Result<(), i32> {
    stx.stx_mask = 0;
    unsafe {
        raw_syscall_cstr_a2(
            SYS_STATX,
            dirfd as isize as usize,
            path,
            flags as usize,
            mask as usize,
            stx as *mut Statx as usize,
        )
    }
    .map(|_| ())
}

#[inline]
pub fn sys_mkdirat(dirfd: i32, path: &[u8], mode: u64) -> Result<(), i32> {
    unsafe { raw_syscall_cstr_a2(SYS_MKDIRAT, dirfd as isize as usize, path, mode as usize, 0, 0) }
        .map(|_| ())
}

#[inline]
pub fn sys_unlinkat(dirfd: i32, path: &[u8], flags: u32) -> Result<(), i32> {
    unsafe { raw_syscall_cstr_a2(SYS_UNLINKAT, dirfd as isize as usize, path, flags as usize, 0, 0) }
        .map(|_| ())
}

#[inline(never)]
unsafe fn raw_syscall_cstr_a2_a4(
    nr: usize,
    a1: usize,
    p1: &[u8],
    a3: usize,
    p2: &[u8],
    a5: usize,
) -> Result<(), i32> {
    let mut obuf = MaybeUninit::<[u8; MAX_PATH_BYTES + 1]>::uninit();
    let mut nbuf = MaybeUninit::<[u8; MAX_PATH_BYTES + 1]>::uninit();
    let Some(optr) = fill_cstr(p1, &mut obuf) else {
        return Err(EINVAL);
    };
    let Some(nptr) = fill_cstr(p2, &mut nbuf) else {
        return Err(EINVAL);
    };
    unsafe { raw_syscall_unit(nr, a1, optr.as_ptr() as usize, a3, nptr.as_ptr() as usize, a5) }
}

#[inline]
pub fn sys_linkat(
    olddirfd: i32,
    oldpath: &[u8],
    newdirfd: i32,
    newpath: &[u8],
    flags: u32,
) -> Result<(), i32> {
    unsafe {
        raw_syscall_cstr_a2_a4(
            SYS_LINKAT,
            olddirfd as isize as usize,
            oldpath,
            newdirfd as isize as usize,
            newpath,
            flags as usize,
        )
    }
}

#[inline]
pub fn sys_renameat2(
    olddirfd: i32,
    oldpath: &[u8],
    newdirfd: i32,
    newpath: &[u8],
    flags: u32,
) -> Result<(), i32> {
    unsafe {
        raw_syscall_cstr_a2_a4(
            SYS_RENAMEAT2,
            olddirfd as isize as usize,
            oldpath,
            newdirfd as isize as usize,
            newpath,
            flags as usize,
        )
    }
}

#[inline(never)]
pub fn sys_exit_group(code: i32) -> ! {
    unsafe {
        asm!(
            "syscall",
            "ud2",
            in("rax") SYS_EXIT_GROUP,
            in("rdi") code as usize,
            options(noreturn, nostack)
        );
    }
}

/// Skip only whole blocks without NUL or slash. Resume at the first hit so
/// a slash in the padding after the terminator never counts.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn dirent_prefix(field: &[u8]) -> usize {
    use core::arch::x86_64::*;
    let mut i = 0;
    while i + 16 <= field.len() {
        // SAFETY: the full unaligned load is within this record's name field.
        let stop = unsafe {
            let v = _mm_loadu_si128(field.as_ptr().add(i).cast());
            let nul = _mm_cmpeq_epi8(v, _mm_setzero_si128());
            let slash = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'/' as i8));
            _mm_movemask_epi8(_mm_or_si128(nul, slash))
        };
        if stop != 0 {
            return i + stop.trailing_zeros() as usize;
        }
        i += 16;
    }
    i
}

/// Returns (name, d_type, record length, slash before the first NUL).
pub fn next_dirent(buf: &[u8]) -> Option<(&[u8], u8, usize, bool)> {
    if buf.len() < 20 {
        return None;
    }
    let d_reclen = u16::from_ne_bytes([buf[16], buf[17]]) as usize;
    if d_reclen < 20 || d_reclen > buf.len() {
        return None;
    }
    let name_field = &buf[19..d_reclen];
    #[cfg(target_arch = "x86_64")]
    let mut nlen = dirent_prefix(name_field);
    #[cfg(not(target_arch = "x86_64"))]
    let mut nlen = 0;
    let mut has_slash = false;
    while let Some(&byte) = name_field.get(nlen) {
        if byte == 0 {
            break;
        }
        has_slash |= byte == b'/';
        nlen += 1;
    }
    Some((name_field.get(..nlen)?, buf[18], d_reclen, has_slash))
}

/// Pops the next real entry from `*rem`, skipping `""`, `"."`, and `".."`.
#[inline(never)]
pub fn next_real_dirent<'a>(rem: &mut &'a [u8]) -> Option<(&'a [u8], u8, bool)> {
    loop {
        let (name, d_type, used, has_slash) = next_dirent(rem)?;
        *rem = rem.get(used..)?;
        if name.len() > 2 || name.iter().any(|&b| b != b'.') {
            return Some((name, d_type, has_slash));
        }
    }
}

// -----------------------------------------------------------------------------
// Crash-safe terminal raw-mode, sigaltstack, signal-masked ppoll & display TTY restore
// -----------------------------------------------------------------------------

const ENTER_TTY_SEQ: &[u8] = b"\x1b[?1049h\x1b[?2004h\x1b[?1000h\x1b[?1002h\x1b[?1006h\x1b[?7l\x1b[?25l";
const RESTORE_TTY_SEQ: &[u8] =
    b"\x1b[?2026l\x1b[?7h\x1b[?2004l\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[0m\x1b[?1049l\x1b[?25h";
const ALT_STACK_SIZE: usize = 32 * 1024;

#[repr(align(16))]
struct AltStack([u8; ALT_STACK_SIZE]);

// Dedicated 32 KiB alternate signal stack in .bss (0 bytes on disk; exceeds AVX-512 MINSIGSTKSZ).
static mut SIGNAL_ALT_STACK: AltStack = AltStack([0u8; ALT_STACK_SIZE]);

static IN_WORKER: AtomicBool = AtomicBool::new(false);
static RAW_ACTIVE: AtomicBool = AtomicBool::new(false);
static DISPLAY_TTY_FD: AtomicI32 = AtomicI32::new(STDOUT_FD);
static SAVED_TERMIOS: [AtomicU32; 9] = [const { AtomicU32::new(0) }; 9];
static SIGMASK_SAVED: AtomicBool = AtomicBool::new(false);
static ORIG_SIGMASK: AtomicU64 = AtomicU64::new(0);
static PPOLL_SIGMASK: AtomicU64 = AtomicU64::new(0);
static WINCH_FLAG: AtomicBool = AtomicBool::new(false);
static TERM_FLAG: AtomicBool = AtomicBool::new(false);
static SAVED_ENVP: AtomicUsize = AtomicUsize::new(0);

#[inline]
const fn sig_bit(sig: i32) -> u64 {
    1u64 << ((sig - 1) as u32)
}

const HANDLED_WAIT_MASK: u64 = sig_bit(SIGINT) | sig_bit(SIGTERM) | sig_bit(SIGWINCH);
/// Default-fatal signals that restore the TTY and re-raise unless inherited as `SIG_IGN`.
const HUP_QUIT_MASK: u64 = sig_bit(SIGHUP) | sig_bit(SIGQUIT);
const _: () = assert!(
    FORK_BLOCK_MASK & CHILD_DFL_MASK & HUP_QUIT_MASK == HUP_QUIT_MASK
        && HANDLED_WAIT_MASK & HUP_QUIT_MASK == 0
);

#[inline]
pub fn display_tty_fd() -> i32 {
    DISPLAY_TTY_FD.load(Ordering::Acquire)
}

extern "C" fn handle_winch(_sig: i32) {
    WINCH_FLAG.store(true, Ordering::Relaxed);
}

extern "C" fn handle_term(_sig: i32) {
    TERM_FLAG.store(true, Ordering::Relaxed);
}

/// Async-signal-safe handler for SIGSEGV, SIGBUS, SIGABRT, SIGHUP and SIGQUIT (runs on
/// SA_ONSTACK): restores saved termios and terminal modes on the actual display TTY (best
/// effort once the terminal has gone), resets SIG_DFL, unblocks `sig`, and re-raises via
/// `tgkill` so the default action (exit status, QUIT core dump) applies.
extern "C" fn handle_fatal_crash(sig: i32) {
    if IN_WORKER.load(Ordering::Acquire) {
        sys_exit_group(128 + sig);
    }
    restore_tty();
    let _ = sigaction_set(sig, 0, SA_RESTORER); // SIG_DFL: same four fields as before
    let unblk = sig_bit(sig);
    let _ = sys_sigprocmask(SIG_UNBLOCK, &unblk, core::ptr::null_mut());
    // frn0 never creates a thread, so this thread is the group leader: tid == tgid == pid.
    let tid = sys_gettid() as usize;
    let _ = unsafe { raw_syscall3_unit(SYS_TGKILL, tid, tid, sig as usize) };
    sys_exit_group(128 + sig);
}

#[inline(never)]
unsafe fn sys_ioctl(fd: i32, req: usize, arg: usize) -> Result<(), i32> {
    unsafe { raw_syscall3_unit(SYS_IOCTL, fd as usize, req, arg) }
}

fn restore_tty() {
    if !RAW_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut words = [0u32; 9];
    for (i, slot) in words.iter_mut().enumerate() {
        *slot = SAVED_TERMIOS[i].load(Ordering::Relaxed);
    }
    let orig: Termios = unsafe { core::mem::transmute_copy(&words) };
    let tc_ok = loop {
        match unsafe { sys_ioctl(STDIN_FD, TCSETS, &orig as *const Termios as usize) } {
            Ok(()) => break true,
            Err(EINTR) => continue,
            Err(_) => break false,
        }
    };
    let seq_ok = write_all(display_tty_fd(), RESTORE_TTY_SEQ).is_ok();
    if tc_ok && seq_ok {
        RAW_ACTIVE.store(false, Ordering::Release);
    }
}

pub fn restore_terminal() {
    restore_tty();
    if SIGMASK_SAVED.swap(false, Ordering::AcqRel) {
        let orig = ORIG_SIGMASK.load(Ordering::Acquire);
        let _ = sys_sigprocmask(SIG_SETMASK, &orig, core::ptr::null_mut());
    }
}

pub fn take_winch_flag() -> bool {
    WINCH_FLAG.swap(false, Ordering::Relaxed)
}

pub fn take_term_flag() -> bool {
    TERM_FLAG.swap(false, Ordering::Relaxed)
}

/// `rt_sigaction(sig, { handler, flags, restorer, mask 0 })`. The restorer is set exactly
/// when `flags` carries `SA_RESTORER` (the kernel ignores the field otherwise).
#[inline(never)]
fn sigaction_set(sig: i32, handler: usize, flags: u64) -> Result<(), i32> {
    let act = SigAction {
        sa_handler: handler,
        sa_flags: flags,
        sa_restorer: if flags & SA_RESTORER != 0 {
            sigreturn_addr()
        } else {
            0
        },
        sa_mask: 0,
    };
    unsafe {
        raw_syscall_unit(SYS_RT_SIGACTION, sig as usize, &act as *const SigAction as usize, 0, 8, 0)
    }
}

fn install_sig_dfl(sig: i32) -> Result<(), i32> {
    sigaction_set(sig, 0, 0) // SIG_DFL
}

fn install_sig_ign(sig: i32) -> Result<(), i32> {
    sigaction_set(sig, 1, 0) // SIG_IGN
}

fn install_sig(sig: i32, handler: extern "C" fn(i32), extra_flags: u64) -> Result<(), i32> {
    sigaction_set(sig, handler as *const () as usize, SA_RESTORER | SA_ONSTACK | extra_flags)
}

/// Current `sa_handler` of `sig` (`0` = SIG_DFL, `1` = SIG_IGN), read without changing it.
fn sigaction_handler(sig: i32) -> Result<usize, i32> {
    let mut old = SigAction { sa_handler: 0, sa_flags: 0, sa_restorer: 0, sa_mask: 0 };
    unsafe {
        raw_syscall_unit(SYS_RT_SIGACTION, sig as usize, 0, &mut old as *mut SigAction as usize, 8, 0)
    }?;
    Ok(old.sa_handler)
}

pub fn enter_raw_terminal() -> Result<(u16, u16), i32> {
    // 1. Verify both stdin and display stdout are terminals BEFORE mutating any state.
    let mut orig: Termios = unsafe { core::mem::zeroed() };
    unsafe { sys_ioctl(STDIN_FD, TCGETS, &mut orig as *mut Termios as usize) }?;
    let mut out_termios: Termios = unsafe { core::mem::zeroed() };
    unsafe { sys_ioctl(STDOUT_FD, TCGETS, &mut out_termios as *mut Termios as usize) }?;
    DISPLAY_TTY_FD.store(STDOUT_FD, Ordering::Release);

    let words: [u32; 9] = unsafe { core::mem::transmute_copy(&orig) };
    for (i, &w) in words.iter().enumerate() {
        SAVED_TERMIOS[i].store(w, Ordering::Relaxed);
    }

    // 2. Install 32 KiB alternate signal stack BEFORE installing handlers or entering raw mode.
    let alt = StackT {
        ss_sp: core::ptr::addr_of_mut!(SIGNAL_ALT_STACK) as usize,
        ss_flags: 0,
        _pad: 0,
        ss_size: ALT_STACK_SIZE,
    };
    unsafe { raw_syscall3_unit(SYS_SIGALTSTACK, &alt as *const StackT as usize, 0, 0) }?;

    // 3. Mask SIGINT/SIGTERM/SIGWINCH so they are delivered atomically only inside ppoll.
    let mut old_mask = 0u64;
    sys_sigprocmask(SIG_BLOCK, &HANDLED_WAIT_MASK, &mut old_mask)?;
    ORIG_SIGMASK.store(old_mask, Ordering::Release);
    PPOLL_SIGMASK.store(old_mask & !HANDLED_WAIT_MASK, Ordering::Release);
    SIGMASK_SAVED.store(true, Ordering::Release);

    // 4. Install and check EVERY signal handler BEFORE changing terminal modes
    //    (resetting SIGCHLD to SIG_DFL so inherited SIG_IGN cannot break wait4,
    //    and ignoring SIGPIPE so writing to a closed wl-copy pipe returns EPIPE).
    //    INT/TERM only set a flag for ppoll. The rest restore the TTY and re-raise; an
    //    inherited ignore of HUP/QUIT is kept, and an inherited block stays in both masks.
    const SIGS: [u8; 7] = [
        SIGINT as u8, SIGTERM as u8, SIGSEGV as u8, SIGBUS as u8, SIGABRT as u8, SIGHUP as u8,
        SIGQUIT as u8,
    ];
    let crash = SA_NODEFER | SA_RESETHAND;
    if let Err(e) = install_sig_dfl(SIGCHLD)
        .and_then(|()| install_sig_ign(SIGPIPE))
        .and_then(|()| install_sig(SIGWINCH, handle_winch, 0))
        .and_then(|()| {
            SIGS.iter().try_for_each(|&s| {
                let sig = i32::from(s);
                if HUP_QUIT_MASK & sig_bit(sig) != 0 && sigaction_handler(sig)? == 1 {
                    return Ok(());
                }
                if (sig_bit(SIGINT) | sig_bit(SIGTERM)) & sig_bit(sig) != 0 {
                    install_sig(sig, handle_term, 0)
                } else {
                    install_sig(sig, handle_fatal_crash, crash)
                }
            })
        })
    {
        restore_terminal();
        return Err(e);
    }

    // 5. Switch terminal into raw mode and enter alternate screen on display TTY.
    let mut raw = orig;
    raw.c_iflag &= !RAW_IFLAG_MASK;
    raw.c_oflag &= !OPOST;
    raw.c_lflag &= !RAW_LFLAG_MASK;
    raw.c_cflag = (raw.c_cflag & !(CSIZE | PARENB)) | CS8;
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;

    // Mark RAW_ACTIVE BEFORE TCSETS so any fatal signal firing right before or after
    // TCSETS still restores saved termios and display modes idempotently.
    RAW_ACTIVE.store(true, Ordering::Release);
    if let Err(e) = unsafe { sys_ioctl(STDIN_FD, TCSETS, &raw as *const Termios as usize) } {
        restore_terminal();
        return Err(e);
    }

    if let Err(e) = write_all(display_tty_fd(), ENTER_TTY_SEQ) {
        restore_terminal();
        return Err(e);
    }
    Ok(query_winsize())
}

pub fn query_winsize() -> (u16, u16) {
    let mut ws: WinSize = unsafe { core::mem::zeroed() };
    let ok = unsafe { sys_ioctl(display_tty_fd(), TIOCGWINSZ, &mut ws as *mut WinSize as usize) }
        .is_ok();
    if !ok || ws.ws_col == 0 || ws.ws_row == 0 {
        let _ = unsafe { sys_ioctl(STDIN_FD, TIOCGWINSZ, &mut ws as *mut WinSize as usize) };
    }
    (if ws.ws_col > 0 { ws.ws_col } else { 80 }, if ws.ws_row > 0 { ws.ws_row } else { 24 })
}

// -----------------------------------------------------------------------------
// Safe RAII wrappers: OwnedFd, MmapBytes, MmapVec<T>
// -----------------------------------------------------------------------------

pub struct OwnedFd(i32);

impl OwnedFd {
    #[inline]
    pub const fn new(fd: i32) -> Self {
        Self(fd)
    }
    #[inline]
    pub const fn raw(&self) -> i32 {
        self.0
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            let _ = sys_close(self.0);
        }
    }
}

/// Last exit of a failed process: a worker child leaves at once; the main process restores
/// the terminal first and says why on stderr.
#[inline(never)]
fn die(msg: &[u8]) -> ! {
    if IN_WORKER.load(Ordering::Acquire) {
        sys_exit_group(101);
    }
    restore_tty();
    let _ = write_all(STDERR_FD, msg);
    sys_exit_group(1);
}

#[inline(never)]
fn alloc_mmap_or_die(len: usize) -> *mut u8 {
    match sys_mmap_anon(len) {
        Ok(ptr) => ptr,
        Err(_) => die(b"frn0: mmap failed\n"),
    }
}

#[inline(never)]
fn munmap_checked(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = unsafe { raw_syscall3_unit(SYS_MUNMAP, ptr as usize, len, 0) };
    }
}

/// Safe fixed-size anonymous `mmap` byte buffer (demand-paged zero by kernel).
pub struct MmapBytes<const N: usize> {
    ptr: *mut u8,
}

impl<const N: usize> MmapBytes<N> {
    #[inline]
    pub fn alloc() -> Self {
        const { assert!(N > 0) };
        Self {
            ptr: alloc_mmap_or_die(N),
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        N
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, N) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, N) }
    }

    /// Reinterprets the first `K * C` bytes as `K` disjoint `[u8; C]` arrays
    /// (checked at compile time; zero `unsafe` in callers, zero stack copies).
    #[inline]
    pub fn as_chunks_mut<const C: usize, const K: usize>(&mut self) -> (&mut [[u8; C]; K], &mut [u8]) {
        const { assert!(C * K <= N) };
        unsafe {
            let chunks = &mut *(self.ptr as *mut [[u8; C]; K]);
            let rest = core::slice::from_raw_parts_mut(self.ptr.add(C * K), N - C * K);
            (chunks, rest)
        }
    }
}

impl<const N: usize> Drop for MmapBytes<N> {
    #[inline]
    fn drop(&mut self) {
        munmap_checked(self.ptr, N);
    }
}

/// Safe grow-up-to-capacity `mmap`-backed vector with real Rust bounds checks.
pub struct MmapVec<T: Copy, const CAP: usize> {
    ptr: *mut T,
    len: usize,
}

impl<T: Copy, const CAP: usize> MmapVec<T, CAP> {
    const BYTE_LEN: usize = {
        let bytes = CAP.checked_mul(size_of::<T>()).expect("mmap capacity overflow");
        assert!(bytes > 0 && core::mem::align_of::<T>() <= 4096);
        bytes
    };

    pub fn new() -> Self {
        Self {
            ptr: alloc_mmap_or_die(Self::BYTE_LEN) as *mut T,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len >= CAP
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    #[inline]
    pub fn push(&mut self, val: T) -> Option<usize> {
        if self.len >= CAP {
            return None;
        }
        let idx = self.len;
        unsafe { self.ptr.add(idx).write(val) };
        self.len += 1;
        Some(idx)
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy, const CAP: usize> Index<usize> for MmapVec<T, CAP> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &T {
        &self.as_slice()[idx]
    }
}

impl<T: Copy, const CAP: usize> IndexMut<usize> for MmapVec<T, CAP> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut T {
        &mut self.as_mut_slice()[idx]
    }
}

impl<T: Copy, const CAP: usize> Drop for MmapVec<T, CAP> {
    fn drop(&mut self) {
        munmap_checked(self.ptr as *mut u8, Self::BYTE_LEN);
    }
}

// -----------------------------------------------------------------------------
// Entry bridge & panic handler
// -----------------------------------------------------------------------------

/// Length of the NUL-terminated string at `ptr`. Written as `repne scasb` so that LLVM
/// does not turn the scan into a `strlen` library call (a GOT slot and a relocation).
#[inline(always)]
unsafe fn cstr_len(ptr: *const u8) -> usize {
    let rest: usize;
    unsafe {
        core::arch::asm!(
            "repne scasb",
            inout("rdi") ptr => _,
            inout("rcx") usize::MAX => rest,
            in("al") 0u8,
            options(nostack, readonly)
        );
    }
    // rcx went down by one for every byte read, the NUL included.
    !rest - 1
}

unsafe fn cstr_to_bytes<'a>(ptr: *const u8) -> &'a [u8] {
    if ptr.is_null() {
        return &[];
    }
    unsafe { core::slice::from_raw_parts(ptr, cstr_len(ptr)) }
}

/// Yields `argv[next..argc]`. Only `frn_main` builds it, from the kernel-supplied vector.
struct ArgvIter {
    argv: *const *const u8,
    next: usize,
    argc: usize,
}

impl Iterator for ArgvIter {
    type Item = &'static [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.argc {
            return None;
        }
        // SAFETY: `next < argc`, and `frn_main` guarantees `argc` immutable NUL-terminated strings.
        let arg = unsafe { cstr_to_bytes(*self.argv.add(self.next)) };
        self.next += 1;
        Some(arg)
    }
}

/// Freestanding C-ABI entry bridge invoked exclusively by `_start` in `global_asm!`.
///
/// # Safety
/// Must only be called once at process startup from `_start` with:
/// - `argc` equal to the kernel-supplied argument count from `[rsp]`, and
/// - `argv` pointing to the kernel-supplied null-terminated array of `argc + 1`
///   valid NUL-terminated C string pointers at `[rsp + 8]`, which remain valid
///   and immutable for the lifetime of the process.
#[unsafe(no_mangle)]
unsafe extern "C" fn frn_main(argc: usize, argv: *const *const u8) -> i32 {
    let args = ArgvIter {
        argv,
        next: 1,
        argc: if argv.is_null() { 0 } else { argc.min(65536) },
    };
    crate::run_main(args, || {
        let mut home: Option<&[u8]> = None;
        let mut xdg_data_home: Option<&[u8]> = None;
        if !argv.is_null() && argc <= 65536 && unsafe { (*argv.add(argc)).is_null() } {
            SAVED_ENVP.store(unsafe { argv.add(argc + 1) } as usize, Ordering::Release);
            home = get_saved_env(b"HOME=", true);
            xdg_data_home = get_saved_env(b"XDG_DATA_HOME=", true);
        }
        (home, xdg_data_home)
    })
}

#[panic_handler]
fn panic_handler(_info: &PanicInfo) -> ! {
    die(b"frn0: fatal panic\n")
}
