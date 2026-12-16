//! Root-contained filesystem operations built on Landlock + `openat2` + `O_TMPFILE`
//! + private `0700` staging directory + cross-dir `RENAME_EXCHANGE` + `/proc/self/fd`.
//!
//! Zero `unsafe` code. Security guarantees:
//! 1. Root directory is pinned at startup (`O_PATH | O_DIRECTORY | O_CLOEXEC`)
//!    with complete `stx_mask` + mount-ID checks and kernel-enforced Landlock
//!    mutation containment (`PR_SET_NO_NEW_PRIVS` + `LANDLOCK_RULE_PATH_BENEATH`).
//!    Saves fail closed if Landlock could not be enabled.
//! 2. Regular files are ALWAYS pinned via `O_PATH | O_NOFOLLOW` + `statx` (`S_IFREG`
//!    + mount ID) BEFORE reopening the exact verified inode via `/proc/self/fd/<pin>`.
//! 3. Write permission (`W_OK`) is checked directly on the pinned descriptor.
//! 4. Hardened atomic save:
//!    - Stages into an unnamed `O_TMPFILE` (`nlink == 0`) so the inode is invisible
//!      in directory namespaces (accessible only to peers authorized to access
//!      `/proc/<pid>/fd`) while data, ownership, mode (`& 0o0777`), final xattrs/ACLs
//!      (failing closed on `ENOSYS`/`ERANGE`, stripping `security.capability`, verifying
//!      exact set & byte-for-byte values against a lossless bounded snapshot), and
//!      `fsync` complete.
//!    - Creates a random `0700` staging subdir bound to BOTH `parent_fd` and `root_fd`
//!      (verifying `uid == geteuid()`, `(mode & 0o077) == 0`, `nlink in {1, 2}`), links the
//!      completed `O_TMPFILE` into it as `"s"`, and commits via cross-dir `RENAME_EXCHANGE`.
//!      Retains `priv_fd` open through final identity verification and `AT_REMOVEDIR`, and
//!      never removes an unverified directory name.
//!    - Post-exchange verifies `tmp_fd` metadata, byte-for-byte `pread` content + EOF,
//!      lossless `tmp_fd` xattr snapshot with zero `security.capability`, and `root_fd`-
//!      resolved `rel_path`.
//!    - Before unlinking the displaced original, verifies metadata, byte-for-byte `pread`
//!      against the opened content baseline, and lossless xattr snapshot; on mismatch,
//!      performs verified rollback (`RENAME_EXCHANGE`) confirming `orig_fd` is restored at
//!      `rel_path` before cleaning up our staged copy (otherwise syncing `priv_fd` and
//!      `parent_fd` and returning `FsError::Unverified`).
//!    - Re-verifies `root_fd`-resolved `rel_path` after cleanup and `fsync` before
//!      returning success so a parent move never clears `dirty`.

use frn0::path::next_path_comp;
use frn0::path::{
    ExternalOpener, MAX_PATH_BYTES, format_trashinfo, has_unsafe_path_chars, is_desktop_entry,
    is_path_ancestor_or_eq, is_trusted_trash_ancestor, join_abs, join_path, last_slash_plus_one,
    normalize_abs_no_dots, paths_overlap, resolve_lexical_target, split_colon_pos,
    split_parent_basename, trash_base_name, trim_trailing_slashes, validate_create_rel,
    validate_rel_path, validate_single_component,
};
use frn0::{
    DtUnknownOutcome, SaveCleanupVerdict, classify_dt_unknown_statx, classify_save_cleanup,
    is_stripped_xattr, next_cstr, sanitize_detail_bytes, xattr_snap_append, xattr_snap_find,
    xattr_snap_next,
};

use crate::Status;
use crate::sys::{
    AT_EACCESS, AT_EMPTY_PATH, AT_FDCWD, AT_NO_AUTOMOUNT, AT_REMOVEDIR, AT_SYMLINK_FOLLOW,
    AT_SYMLINK_NOFOLLOW, ChildErr, EACCES, EBADF, EEXIST, EINVAL, EISDIR, ELOOP, ENODATA, ENOENT,
    ENOSYS, ENOTDIR, EOPNOTSUPP, EPERM, EROFS, EXDEV, O_CLOEXEC, O_CREAT, O_DIRECTORY, O_EXCL,
    O_NOFOLLOW, O_NONBLOCK, O_PATH, O_RDONLY, O_RDWR, O_TMPFILE, O_WRONLY, OpenHow, OwnedFd,
    PinIdentity, RENAME_EXCHANGE, RENAME_NOREPLACE, RESOLVE_BENEATH, RESOLVE_NO_MAGICLINKS,
    RESOLVE_NO_SYMLINKS, RESOLVE_NO_XDEV, S_IFDIR, S_IFLNK, S_IFMT, S_IFREG, STATX_BASIC_STATS,
    STATX_CTIME, STATX_GID, STATX_INO, STATX_MNT_ID, STATX_MNT_ID_UNIQUE, STATX_MODE, STATX_MTIME,
    STATX_NLINK, STATX_SIZE, STATX_TYPE, STATX_UID, SpawnErr, SpawnTarget, Statx, W_OK,
    format_proc_fd, landlock_abi_version, run_in_landlock_child, spawn_external_detached,
    stat_no_symlinks_matches, sys_clock_gettime_realtime, sys_close, sys_faccessat2,
    sys_faccessat2_fd, sys_fchmod, sys_fchmod_opath, sys_fchown, sys_fgetxattr, sys_flistxattr,
    sys_fremovexattr, sys_fsetxattr, sys_fsync, sys_geteuid, sys_getrandom, sys_linkat,
    sys_mkdirat, sys_openat, sys_openat2, sys_pread, sys_readlinkat, sys_renameat2, sys_statx_at,
    sys_statx_fd, sys_umask, sys_unlinkat, write_all,
};

const RESOLVE_CONTAINED: u64 = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_XDEV;

const REQUIRED_STATX_MASK: u32 = STATX_TYPE
    | STATX_MODE
    | STATX_NLINK
    | STATX_UID
    | STATX_GID
    | STATX_MTIME
    | STATX_CTIME
    | STATX_INO
    | STATX_SIZE;

pub use crate::sys::PinIdentity as InodeId;

/// Pinned parent directory + direct child item descriptors and inode identities
/// held open across inline rename and Trash delete prompts to prevent inode reuse.
pub struct PinnedItem {
    pub parent_fd: OwnedFd,
    pub parent_id: InodeId,
    pub item_fd: OwnedFd,
    pub item_id: InodeId,
}

pub use crate::sys::FileId;

impl FileId {
    #[inline(never)]
    pub const fn zeroed() -> Self {
        Self::ZERO
    }

    #[inline(never)]
    pub const fn inode(&self) -> InodeId {
        self.pin
    }

    pub fn matches_inode(&self, other: &InodeId) -> bool {
        self.pin == *other
    }

    #[inline(never)]
    fn matches_path(&self, path: &[u8], mnt_id_flag: u32) -> bool {
        stat_no_symlinks_matches(path, mnt_id_flag, &self.pin)
    }

    pub fn same_inode(&self, other: &Self) -> bool {
        self.pin == other.pin
    }

    #[inline(never)]
    pub fn same_core(&self, other: &Self) -> bool {
        self.same_inode(other)
            && self.size == other.size
            && self.mtime_sec == other.mtime_sec
            && self.mtime_nsec == other.mtime_nsec
            && self.uid == other.uid
            && self.gid == other.gid
            && self.mode == other.mode
    }

    /// Full pre-commit / post-exchange identity check (includes ctime, uid, gid, mode).
    pub fn same_version(&self, other: &Self) -> bool {
        self.same_core(other)
            && self.ctime_sec == other.ctime_sec
            && self.ctime_nsec == other.ctime_nsec
    }

    /// Continuity across `linkat` / `RENAME_EXCHANGE` (which update `ctime`/`nlink`
    /// while preserving inode, `S_IFREG`, `nlink == 1`, `size`, `mtime`, `uid`, `gid`, `mode`).
    pub fn same_across_exchange(&self, other: &Self) -> bool {
        (self.mode & S_IFMT) == S_IFREG && self.nlink == 1 && self.same_core(other)
    }

    pub fn same_exact_single(&self, other: &Self) -> bool {
        self.nlink == 1 && self.same_version(other)
    }
}

pub struct SaveOutcome {
    pub note: Status,
    pub has_warning: bool,
}

pub struct MutOutcome {
    pub dir_sync_warn: bool,
    pub ctime_update: Option<(i64, u32)>,
}

pub enum CopyResolveErr {
    TooLarge,
    Fs(FsError),
}

pub struct PendingSwitch {
    pub root: RootDir,
    pub canon_len: usize,
    pub file_fd: Option<OwnedFd>,
    pub file_off: usize,
    pub file_total: usize,
    pub select_child_len: usize,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FsError {
    Openat2Unsupported = 0,
    LandlockRequired = 1,
    InvalidPath = 2,
    SymlinkBlocked = 3,
    MountMismatch = 4,
    ParentMoved = 5,
    NotRegularFile = 6,
    NotDirectory = 7,
    NotFound = 8,
    PermissionDenied = 9,
    ChangedOnDisk = 10,
    Unverified = 11,
    HardLinked = 12,
    XattrError = 13,
    ExchangeUnsupported = 14,
    AlreadyExists = 15,
    Io = 16,
    WorkerFailed = 17,
    RenameUnverified = 18,
    CreateUnverified = 19,
    NoTrash = 20,
    TrashInside = 21,
    TrashUntrusted = 22,
    CrossDevice = 23,
    TrashUnverified = 24,
    DesktopBlocked = 25,
    UnsafePath = 26,
    OutsideRoot = 27,
    FatalSigMask = 28,
}

impl FsError {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => FsError::Openat2Unsupported,
            1 => FsError::LandlockRequired,
            2 => FsError::InvalidPath,
            3 => FsError::SymlinkBlocked,
            4 => FsError::MountMismatch,
            5 => FsError::ParentMoved,
            6 => FsError::NotRegularFile,
            7 => FsError::NotDirectory,
            8 => FsError::NotFound,
            9 => FsError::PermissionDenied,
            10 => FsError::ChangedOnDisk,
            11 => FsError::Unverified,
            12 => FsError::HardLinked,
            13 => FsError::XattrError,
            14 => FsError::ExchangeUnsupported,
            15 => FsError::AlreadyExists,
            16 => FsError::Io,
            17 => FsError::WorkerFailed,
            18 => FsError::RenameUnverified,
            19 => FsError::CreateUnverified,
            20 => FsError::NoTrash,
            21 => FsError::TrashInside,
            22 => FsError::TrashUntrusted,
            23 => FsError::CrossDevice,
            24 => FsError::TrashUnverified,
            25 => FsError::DesktopBlocked,
            26 => FsError::UnsafePath,
            27 => FsError::OutsideRoot,
            28 => FsError::FatalSigMask,
            _ => return None,
        })
    }

    pub fn is_unverified(self) -> bool {
        matches!(
            self,
            FsError::Unverified
                | FsError::RenameUnverified
                | FsError::CreateUnverified
                | FsError::TrashUnverified
        )
    }

    pub fn short_msg(self) -> Status {
        Status(1 + self as u8)
    }
}

// A checked byte per errno through ELOOP. Check the full i32 before indexing
// so negative or larger errors cannot alias a known code.
#[inline(never)]
const fn map_errno(err: i32) -> FsError {
    const ERRORS: [FsError; ELOOP as usize + 1] = {
        let mut errors = [FsError::Io; ELOOP as usize + 1];
        errors[ENOSYS as usize] = FsError::Openat2Unsupported;
        errors[ELOOP as usize] = FsError::SymlinkBlocked;
        errors[EXDEV as usize] = FsError::MountMismatch;
        errors[ENOENT as usize] = FsError::NotFound;
        errors[EEXIST as usize] = FsError::AlreadyExists;
        errors[EACCES as usize] = FsError::PermissionDenied;
        errors[EPERM as usize] = FsError::PermissionDenied;
        errors[EROFS as usize] = FsError::PermissionDenied;
        errors[ENOTDIR as usize] = FsError::NotDirectory;
        errors
    };
    if err >= 0 && err <= ELOOP {
        ERRORS[err as usize]
    } else {
        FsError::Io
    }
}

// This module belongs to the freestanding binary. Check the original mapping
// at compile time, including values that would alias a valid errno if narrowed.
const _: () = {
    let mut err = -255;
    while err <= 511 {
        let mapped = map_errno(err);
        assert!(match err {
            ENOSYS => matches!(mapped, FsError::Openat2Unsupported),
            ELOOP => matches!(mapped, FsError::SymlinkBlocked),
            EXDEV => matches!(mapped, FsError::MountMismatch),
            ENOENT => matches!(mapped, FsError::NotFound),
            EEXIST => matches!(mapped, FsError::AlreadyExists),
            EACCES | EPERM | EROFS => matches!(mapped, FsError::PermissionDenied),
            ENOTDIR => matches!(mapped, FsError::NotDirectory),
            _ => matches!(mapped, FsError::Io),
        });
        err += 1;
    }
    assert!(matches!(map_errno(i32::MIN), FsError::Io));
    assert!(matches!(map_errno(i32::MAX), FsError::Io));
};

#[inline(never)]
fn map_xattr_errno(err: i32) -> FsError {
    match err {
        EACCES | EPERM | EROFS => FsError::PermissionDenied,
        _ => FsError::XattrError,
    }
}

pub struct RootDir {
    fd: OwnedFd,
    dev_major: u32,
    dev_minor: u32,
    mnt_id: u64,
    mnt_id_flag: u32,
    landlock_supported: bool,
}

/// What `open_contained` accepts: the file type (`0` = any) in the low 16 bits and `allow_dot` in bit 16.
#[derive(Clone, Copy)]
struct Want(u32);

impl Want {
    const ANY: Want = Want(0);
    const REG: Want = Want(S_IFREG as u32);
    const DIR_OR_ROOT: Want = Want((S_IFDIR as u32) | (1 << 16));
    const fn ty(self) -> u16 {
        self.0 as u16
    }
    const fn dot(self) -> bool {
        (self.0 >> 16) != 0
    }
}

impl RootDir {
    #[inline(never)]
    fn from_pinned_dir(fd: OwnedFd, id: &FileId, mnt_id_flag: u32) -> Result<Self, FsError> {
        if (id.mode & S_IFMT) != S_IFDIR {
            return Err(FsError::NotDirectory);
        }
        let probe = openat2_contained(fd.raw(), b".", O_PATH | O_DIRECTORY | O_CLOEXEC, 0)
            .map_err(map_errno)?;
        let _ = sys_close(probe);

        let landlock_supported = landlock_abi_version() >= 2;
        Ok(Self {
            fd,
            dev_major: id.pin.dev_major,
            dev_minor: id.pin.dev_minor,
            mnt_id: id.pin.mnt_id,
            mnt_id_flag,
            landlock_supported,
        })
    }

    /// Resolves and verifies the live canonical absolute path of `self.fd` via
    /// `/proc/self/fd/<fd>` + `openat2(RESOLVE_NO_SYMLINKS)` identity check.
    #[inline(never)]
    pub fn resolve_live_root_abs(
        &self,
        out: &mut [u8],
        st_out: &mut FileId,
    ) -> Result<usize, FsError> {
        resolve_live_fd_abs(self.fd.raw(), self.mnt_id_flag, self.mnt_id, out, st_out)
    }

    /// Resolves and verifies the live canonical parent path + item absolute path (`pin.parent_fd`
    /// + `leaf`), verifying BOTH `self.fd` (root) and `pin.parent_fd` via `RESOLVE_NO_SYMLINKS`
    /// and checking `is_path_ancestor_or_eq(root_abs, parent_abs)`.
    /// Returns `(parent_canon_len, abs_len)` and populates `parent_pin_out`.
    #[inline(never)]
    fn resolve_pinned_parent_and_abs(
        &self,
        pin: &PinnedItem,
        leaf: &[u8],
        parent_buf: &mut [u8],
        out: &mut [u8],
        root_buf: &mut [u8],
        parent_pin_out: &mut PinIdentity,
    ) -> Result<(usize, usize), CopyResolveErr> {
        let mut root_st = FileId::zeroed();
        let root_len = self
            .resolve_live_root_abs(root_buf, &mut root_st)
            .map_err(CopyResolveErr::Fs)?;
        let mut parent_st = FileId::zeroed();
        let parent_len = resolve_live_fd_abs(
            pin.parent_fd.raw(),
            self.mnt_id_flag,
            self.mnt_id,
            parent_buf,
            &mut parent_st,
        )
        .map_err(CopyResolveErr::Fs)?;
        if !parent_st.matches_inode(&pin.parent_id)
            || !is_path_ancestor_or_eq(crate::checked_prefix(root_buf, root_len), crate::checked_prefix(parent_buf, parent_len))
        {
            return Err(CopyResolveErr::Fs(FsError::ParentMoved));
        }
        *parent_pin_out = parent_st.inode();
        let abs_len =
            join_abs(crate::checked_prefix(parent_buf, parent_len), leaf, out).ok_or(CopyResolveErr::TooLarge)?;
        Ok((parent_len, abs_len))
    }

    fn resolve_pinned_abs(
        &self,
        pin: &PinnedItem,
        leaf: &[u8],
        out: &mut [u8],
        root_buf: &mut [u8],
        parent_buf: &mut [u8],
    ) -> Result<usize, CopyResolveErr> {
        let mut dummy = PinIdentity {
            dev_major: 0,
            dev_minor: 0,
            ino: 0,
            mnt_id: 0,
        };
        let (_, abs_len) =
            self.resolve_pinned_parent_and_abs(pin, leaf, parent_buf, out, root_buf, &mut dummy)?;
        Ok(abs_len)
    }

    /// Resolves the live verified absolute path of the root (`rel_opt = None`) or a contained
    /// relative item (`rel_opt = Some(rel)`) for Copy Path (`Ctrl-C`).
    /// Never trusts a cached root string; verifies the live canonical root & pinned parent
    /// via `RESOLVE_NO_SYMLINKS` and confirms the direct child exists without following leaf
    /// symlinks. Returns `Err(CopyResolveErr::TooLarge)` when joining exceeds `MAX_PATH_BYTES`.
    #[inline(never)]
    pub fn resolve_live_copy_path(
        &self,
        rel_opt: Option<&[u8]>,
        expected_item: Option<&InodeId>,
        out: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<usize, CopyResolveErr> {
        let ([root_buf, parent_buf, ..], _) = scratch.as_chunks_mut::<4096>() else {
            return Err(CopyResolveErr::Fs(FsError::InvalidPath));
        };

        let Some(rel) = rel_opt else {
            let mut root_st = FileId::zeroed();
            let root_len = self
                .resolve_live_root_abs(root_buf, &mut root_st)
                .map_err(CopyResolveErr::Fs)?;
            if root_len > out.len() {
                return Err(CopyResolveErr::TooLarge);
            }
            return Ok(frn0::copy_trunc(out, crate::checked_prefix(root_buf, root_len)));
        };

        let Some((parent_rel, basename)) = split_parent_basename(rel) else {
            return Err(CopyResolveErr::Fs(FsError::InvalidPath));
        };
        let pin = self
            .pin_item(parent_rel, basename)
            .map_err(CopyResolveErr::Fs)?;
        if let Some(want) = expected_item {
            if pin.item_id != *want {
                return Err(CopyResolveErr::Fs(FsError::ChangedOnDisk));
            }
        }
        let len = self.resolve_pinned_abs(&pin, basename, out, root_buf, parent_buf)?;
        if self
            .verify_parent_contained(parent_rel, &pin.parent_id)
            .is_err()
            || !self.child_is_inode(pin.parent_fd.raw(), basename, &pin.item_id)
        {
            return Err(CopyResolveErr::Fs(FsError::ParentMoved));
        }
        Ok(len)
    }

    /// Opens & pins a contained directory (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`)
    /// so it stays pinned open while the user edits rename/new-item names (preventing inode reuse).
    #[inline(never)]
    pub fn open_pinned_dir_rel(&self, rel: &[u8]) -> Result<(OwnedFd, InodeId), FsError> {
        let mut st = FileId::zeroed();
        let fd = self.open_contained(
            rel,
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
            Want::DIR_OR_ROOT,
            &mut st,
        )?;
        Ok((fd, st.inode()))
    }

    /// Opens & pins a direct child inside an already-pinned directory (`O_PATH | O_NOFOLLOW | O_CLOEXEC`).
    fn open_pinned_item_in(
        &self,
        parent_fd: &OwnedFd,
        name: &[u8],
    ) -> Result<(OwnedFd, InodeId), FsError> {
        let mut st = FileId::zeroed();
        let fd = self.open_at_verified(
            parent_fd.raw(),
            name,
            O_PATH | O_NOFOLLOW | O_CLOEXEC,
            &mut st,
        )?;
        Ok((fd, st.inode()))
    }

    /// Pins `parent_rel` and its direct child `name` (see `open_pinned_dir_rel` / `open_pinned_item_in`).
    #[inline(never)]
    pub fn pin_item(&self, parent_rel: &[u8], name: &[u8]) -> Result<PinnedItem, FsError> {
        let (parent_fd, parent_id) = self.open_pinned_dir_rel(parent_rel)?;
        let (item_fd, item_id) = self.open_pinned_item_in(&parent_fd, name)?;
        Ok(PinnedItem {
            parent_fd,
            parent_id,
            item_fd,
            item_id,
        })
    }

    #[inline(never)]
    pub fn stat_fd_into(&self, fd: i32, out: &mut FileId) -> Result<(), FsError> {
        statx_require_mnt(fd, self.mnt_id_flag, out)?;
        if out.pin.mnt_id != self.mnt_id {
            return Err(FsError::MountMismatch);
        }
        Ok(())
    }

    #[inline(never)]
    fn open_at_verified(
        &self,
        dirfd: i32,
        rel: &[u8],
        flags: u64,
        out: &mut FileId,
    ) -> Result<OwnedFd, FsError> {
        let fd = OwnedFd::new(openat2_contained(dirfd, rel, flags, 0).map_err(map_errno)?);
        self.stat_fd_into(fd.raw(), out)?;
        Ok(fd)
    }

    #[inline(never)]
    fn stat_child_into(&self, dirfd: i32, name: &[u8], out: &mut FileId) -> Result<(), FsError> {
        let _fd = self.open_at_verified(dirfd, name, O_PATH | O_NOFOLLOW | O_CLOEXEC, out)?;
        Ok(())
    }

    #[inline(never)]
    fn child_is_inode(&self, dirfd: i32, name: &[u8], want: &InodeId) -> bool {
        want.mnt_id == self.mnt_id && open_path_matches_inode(dirfd, name, self.mnt_id_flag, want)
    }

    #[inline(never)]
    fn fd_matches_inode(&self, fd: i32, want: &InodeId) -> bool {
        let mut st = FileId::zeroed();
        self.stat_fd_into(fd, &mut st).is_ok() && st.matches_inode(want)
    }

    #[inline(never)]
    fn stat_fd_exact_single(&self, fd: i32, want: &FileId) -> bool {
        let mut st = FileId::zeroed();
        self.stat_fd_into(fd, &mut st).is_ok() && st.same_exact_single(want)
    }

    #[inline(never)]
    fn stat_reg_exact_single(&self, rel: &[u8], want: &FileId) -> bool {
        let mut st = FileId::zeroed();
        self.stat_reg_into(rel, &mut st).is_ok() && st.same_exact_single(want)
    }

    #[inline(never)]
    fn stat_reg_into(&self, rel: &[u8], out: &mut FileId) -> Result<(), FsError> {
        let _fd = self.open_contained(rel, O_PATH | O_NOFOLLOW | O_CLOEXEC, Want::REG, out)?;
        Ok(())
    }

    #[inline(never)]
    fn open_contained(
        &self,
        rel: &[u8],
        flags: u64,
        want: Want,
        out: &mut FileId,
    ) -> Result<OwnedFd, FsError> {
        if !validate_rel_path(rel, want.dot()) {
            return Err(FsError::InvalidPath);
        }
        let fd = self.open_at_verified(self.fd.raw(), rel, flags, out)?;
        let want_type = want.ty();
        if want_type != 0 && (out.mode & S_IFMT) != want_type {
            return Err(if (out.mode & S_IFMT) == S_IFLNK {
                FsError::SymlinkBlocked
            } else if want_type == S_IFDIR {
                FsError::NotDirectory
            } else {
                FsError::NotRegularFile
            });
        }
        Ok(fd)
    }

    #[inline(never)]
    fn verify_parent_contained(
        &self,
        parent_rel: &[u8],
        expected_parent: &InodeId,
    ) -> Result<(), FsError> {
        let mut live_parent = FileId::zeroed();
        let _fd = self.open_contained(
            parent_rel,
            O_PATH | O_DIRECTORY | O_CLOEXEC,
            Want::DIR_OR_ROOT,
            &mut live_parent,
        )?;
        if !live_parent.matches_inode(expected_parent) {
            return Err(FsError::ParentMoved);
        }
        Ok(())
    }

    /// Reopens an ALREADY-verified `O_PATH` pin directly via `/proc/self/fd/<N>` so
    /// no untrusted pathname is ever reopened (eliminates device/FIFO swap races).
    #[inline(never)]
    fn reopen_pinned_ro(
        &self,
        pin_fd: &OwnedFd,
        pin_st: &FileId,
        out: &mut FileId,
    ) -> Result<OwnedFd, FsError> {
        let mut pbuf = [0u8; 32];
        let proc_path = format_proc_fd(pin_fd.raw(), &mut pbuf);
        let io_fd = OwnedFd::new(
            sys_openat(AT_FDCWD, proc_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC, 0)
                .map_err(map_errno)?,
        );
        self.stat_fd_into(io_fd.raw(), out)?;
        if (out.mode & S_IFMT) != S_IFREG {
            return Err(FsError::NotRegularFile);
        }
        if !out.same_inode(pin_st) {
            return Err(FsError::ChangedOnDisk);
        }
        Ok(io_fd)
    }

    fn check_pinned_writable(&self, pin_fd: &OwnedFd) -> Result<(), FsError> {
        match sys_faccessat2_fd(pin_fd.raw(), W_OK, AT_EMPTY_PATH | AT_EACCESS) {
            Ok(()) => Ok(()),
            Err(EINVAL) => {
                let mut pbuf = [0u8; 32];
                let proc_path = format_proc_fd(pin_fd.raw(), &mut pbuf);
                sys_faccessat2(AT_FDCWD, proc_path, W_OK, AT_EACCESS).map_err(map_errno)
            }
            Err(e) => Err(map_errno(e)),
        }
    }

    pub fn open_dir(&self, rel: &[u8]) -> Result<OwnedFd, FsError> {
        let mut st = FileId::zeroed();
        self.open_contained(
            rel,
            O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NONBLOCK,
            Want::DIR_OR_ROOT,
            &mut st,
        )
    }

    pub fn stat_rel_into(&self, rel: &[u8], out: &mut FileId) -> Result<(), FsError> {
        let _fd = self.open_contained(rel, O_PATH | O_NOFOLLOW | O_CLOEXEC, Want::ANY, out)?;
        Ok(())
    }

    /// Classifies a `DT_UNKNOWN` dirent directly against the already-open listing-directory FD
    /// using `statx(AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT)` with zero root-relative walk.
    #[inline(never)]
    pub fn classify_dirent_at(&self, dir_fd: i32, name: &[u8]) -> DtUnknownOutcome {
        let mut stx = Statx::zeroed();
        let mask = STATX_TYPE | self.mnt_id_flag;
        let res = sys_statx_at(
            dir_fd,
            name,
            AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT,
            mask,
            &mut stx,
        )
        .map(|()| {
            let mask_ok =
                (stx.stx_mask & STATX_TYPE) != 0 && (stx.stx_mask & self.mnt_id_flag) != 0;
            (
                stx.stx_mode,
                stx.stx_dev_major,
                stx.stx_dev_minor,
                stx.stx_mnt_id,
                mask_ok,
            )
        });
        classify_dt_unknown_statx(
            res,
            self.dev_major,
            self.dev_minor,
            self.mnt_id,
            ENOENT,
            S_IFMT,
        )
    }

    /// Pins `rel` via `O_PATH | O_NOFOLLOW`, verifies `S_IFREG` + mount ID, then
    /// reopens that exact pinned object via `/proc/self/fd/<pin>`.
    #[inline(never)]
    pub fn open_regular_file(&self, rel: &[u8], out: &mut FileId) -> Result<OwnedFd, FsError> {
        let mut pin_st = FileId::zeroed();
        let pin_fd =
            self.open_contained(rel, O_PATH | O_NOFOLLOW | O_CLOEXEC, Want::REG, &mut pin_st)?;
        self.reopen_pinned_ro(&pin_fd, &pin_st, out)
    }

    #[inline(never)]
    fn open_target_for_verify(
        &self,
        parent_fd: i32,
        basename: &[u8],
        expected: &FileId,
    ) -> Result<OwnedFd, FsError> {
        let mut st = FileId::zeroed();
        let pin_fd = self.open_at_verified(
            parent_fd,
            basename,
            O_PATH | O_NOFOLLOW | O_CLOEXEC,
            &mut st,
        )?;
        check_target_matches(&st, expected)?;
        self.check_pinned_writable(&pin_fd)?;
        let mut rd_st = FileId::zeroed();
        let rd_fd = self.reopen_pinned_ro(&pin_fd, &st, &mut rd_st)?;
        check_target_matches(&rd_st, expected)?;
        Ok(rd_fd)
    }

    /// Creates & fully populates an unnamed `O_TMPFILE` (`nlink == 0`) beneath `root_fd/parent_rel`.
    /// Because it has no directory entry, it is invisible in directory namespaces (accessible
    /// only to peers authorized to access `/proc/<pid>/fd`) while final mode/ACL and `fsync` complete.
    #[inline(never)]
    fn prepare_unnamed_tmpfile(
        &self,
        parent_rel: &[u8],
        orig_fd: i32,
        expected: &FileId,
        data: &[u8],
        xattr_scratch: &mut [u8],
        xattr_snap: &mut [u8],
        staged_id: &mut FileId,
    ) -> Result<(OwnedFd, (usize, usize)), FsError> {
        let tmp_raw = match openat2_contained(
            self.fd.raw(),
            parent_rel,
            O_TMPFILE | O_RDWR | O_CLOEXEC,
            0o600,
        ) {
            Ok(fd) => fd,
            Err(EOPNOTSUPP) | Err(EINVAL) | Err(EISDIR) => {
                return Err(FsError::ExchangeUnsupported);
            }
            Err(e) => return Err(map_errno(e)),
        };
        let tmp_fd = OwnedFd::new(tmp_raw);
        let mut st = FileId::zeroed();
        self.stat_fd_into(tmp_fd.raw(), &mut st)?;
        if (st.mode & S_IFMT) != S_IFREG || st.nlink != 0 {
            return Err(FsError::Io);
        }

        write_all(tmp_fd.raw(), data).map_err(map_errno)?;

        if let Err(e) = sys_fchown(tmp_fd.raw(), expected.uid, expected.gid) {
            self.stat_fd_into(tmp_fd.raw(), &mut st)?;
            if !(e == EPERM && st.uid == expected.uid && st.gid == expected.gid) {
                return Err(map_errno(e));
            }
        }

        // Clear any inherited default POSIX ACL (fail closed on ENOSYS!).
        match sys_fremovexattr(tmp_fd.raw(), b"system.posix_acl_access") {
            Ok(()) | Err(ENODATA) | Err(EOPNOTSUPP) => {}
            Err(e) => return Err(map_xattr_errno(e)),
        }

        sys_fchmod(tmp_fd.raw(), (expected.mode & 0o0777) as u32).map_err(map_errno)?;

        // Install final source xattrs/ACLs, record lossless snapshot, and verify dst_fd byte-for-byte.
        let snap_meta = copy_and_snapshot_xattrs(orig_fd, tmp_fd.raw(), xattr_scratch, xattr_snap)?;

        sys_fsync(tmp_fd.raw()).map_err(map_errno)?;
        self.stat_fd_into(tmp_fd.raw(), staged_id)?;
        if staged_id.nlink != 0
            || staged_id.size != data.len() as u64
            || staged_id.uid != expected.uid
            || staged_id.gid != expected.gid
            || (staged_id.mode & 0o7777) != (expected.mode & 0o0777)
        {
            return Err(FsError::PermissionDenied);
        }
        Ok((tmp_fd, snap_meta))
    }

    /// Creates a random private `0700` staging subdirectory inside `parent_fd` and binds
    /// it to BOTH `parent_fd` AND `root_fd/parent_rel` before any payload is materialized.
    /// Never removes `priv_name` if identity validation fails.
    #[inline(never)]
    fn create_private_stage_dir(
        &self,
        parent_rel: &[u8],
        parent_fd: i32,
        priv_name: &mut [u8; 24],
        rel_buf: &mut [u8],
        priv_st_out: &mut FileId,
    ) -> Result<OwnedFd, FsError> {
        let mut rnd = [0u8; 8];
        let mut plen = 0usize;
        let mut created = false;
        for _ in 0..16u32 {
            sys_getrandom(&mut rnd).map_err(map_errno)?;
            format_priv_dir_name(priv_name, &rnd);
            // Exact relative path is built BEFORE mkdirat, so an over-long path never creates a dir.
            plen = join_path(parent_rel, priv_name, rel_buf).ok_or(FsError::InvalidPath)?;
            match sys_mkdirat(parent_fd, priv_name, 0o700) {
                Ok(()) => {
                    created = true;
                    break;
                }
                Err(EEXIST) => continue,
                Err(e) => return Err(map_errno(e)),
            }
        }
        if !created {
            return Err(FsError::Io);
        }
        let priv_rel = crate::checked_prefix(rel_buf, plen);

        let mut priv_child_st = FileId::zeroed();
        if let Ok(priv_fd) = self.open_contained(
            priv_rel,
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
            Want::DIR_OR_ROOT,
            priv_st_out,
        ) {
            if self
                .stat_child_into(parent_fd, priv_name, &mut priv_child_st)
                .is_ok()
                && priv_st_out.same_inode(&priv_child_st)
                && priv_st_out.uid == sys_geteuid()
                && (priv_st_out.mode & 0o077) == 0
                && (priv_st_out.nlink == 1 || priv_st_out.nlink == 2)
            {
                return Ok(priv_fd);
            }
        }
        // Identity is unproved: never issue AT_REMOVEDIR on an unverified public name.
        Err(FsError::ChangedOnDisk)
    }
}

struct StageCtx<'a> {
    rel_path: &'a [u8],
    parent_rel: &'a [u8],
    basename: &'a [u8],
    parent_ino: InodeId,
    parent_fd: i32,
    priv_name: &'a [u8],
    priv_fd: &'a OwnedFd,
    priv_ino: InodeId,
    expected: &'a FileId,
    staged_id: &'a FileId,
}

impl RootDir {
    /// Removes `priv_name` from `parent_fd` ONLY after verifying `parent_fd` containment
    /// and `priv_name` inode identity while `priv_fd` remains OPEN (preventing inode
    /// recycling), then confirms `priv_fd.nlink == 0` before returning.
    /// Reserves `Ok(false)` ("old temp kept") strictly for a POSITIVELY identified retained
    /// staging directory; ANY ambiguity returns `Err(FsError::Unverified)` keeping `dirty = true`.
    #[inline(never)]
    fn remove_verified_priv_dir_raw(
        &self,
        parent_rel: &[u8],
        parent_id: &InodeId,
        parent_fd: i32,
        priv_name: &[u8],
        priv_fd: i32,
        priv_st: &InodeId,
    ) -> Result<bool, FsError> {
        if self.verify_parent_contained(parent_rel, parent_id).is_err()
            || !self.child_is_inode(parent_fd, priv_name, priv_st)
        {
            let _ = sys_fsync(priv_fd);
            return Err(FsError::Unverified);
        }
        let unlinked = sys_unlinkat(parent_fd, priv_name, AT_REMOVEDIR).is_ok();
        let mut after = FileId::zeroed();
        let stat_ok = self.stat_fd_into(priv_fd, &mut after).is_ok();
        let staged_intact = !unlinked
            && stat_ok
            && after.nlink > 0
            && self.verify_parent_contained(parent_rel, parent_id).is_ok();
        let priv_named = !unlinked && self.child_is_inode(parent_fd, priv_name, priv_st);
        match classify_save_cleanup(unlinked, stat_ok, after.nlink, staged_intact, priv_named) {
            SaveCleanupVerdict::Clean => Ok(true),
            SaveCleanupVerdict::RetainedWarn => {
                let _ = sys_fsync(priv_fd);
                Ok(false)
            }
            SaveCleanupVerdict::Unverified => {
                let _ = sys_fsync(priv_fd);
                Err(FsError::Unverified)
            }
        }
    }

    fn remove_verified_priv_dir(&self, ctx: &StageCtx<'_>) -> Result<bool, FsError> {
        self.remove_verified_priv_dir_raw(
            ctx.parent_rel,
            &ctx.parent_ino,
            ctx.parent_fd,
            ctx.priv_name,
            ctx.priv_fd.raw(),
            &ctx.priv_ino,
        )
    }

    #[inline(never)]
    fn staged_is(&self, ctx: &StageCtx<'_>, ino: &InodeId) -> bool {
        self.child_is_inode(ctx.priv_fd.raw(), b"s", ino)
    }

    #[inline(never)]
    fn unlink_staged(ctx: &StageCtx<'_>) -> bool {
        sys_unlinkat(ctx.priv_fd.raw(), b"s", 0).is_ok()
    }

    #[inline(never)]
    fn verify_ctx_parent(&self, ctx: &StageCtx<'_>) -> bool {
        self.verify_parent_contained(ctx.parent_rel, &ctx.parent_ino)
            .is_ok()
    }

    /// Attempts freshly verified reverse `RENAME_EXCHANGE` rollback of a mutated
    /// displaced original; unlinks our staged copy and removes `priv_name` only if
    /// both `rel_path` restoration and staged return verify, otherwise preserves all
    /// entries and returns `FsError::Unverified`.
    #[inline(never)]
    fn rollback_or_preserve_displaced(&self, ctx: &StageCtx<'_>) -> FsError {
        let mut st = FileId::zeroed();
        let exp_ino = &ctx.expected.pin;
        let stg_ino = &ctx.staged_id.pin;
        let rolled_back = self.verify_ctx_parent(ctx)
            && self.staged_is(ctx, exp_ino)
            && self.child_is_inode(ctx.parent_fd, ctx.basename, stg_ino)
            && sys_renameat2(
                ctx.priv_fd.raw(),
                b"s",
                ctx.parent_fd,
                ctx.basename,
                RENAME_EXCHANGE,
            )
            .is_ok()
            && self.stat_reg_into(ctx.rel_path, &mut st).is_ok()
            && st.same_inode(ctx.expected)
            && self.staged_is(ctx, stg_ino);
        if rolled_back {
            let unlinked = Self::unlink_staged(ctx) && !self.staged_is(ctx, stg_ino);
            match self.remove_verified_priv_dir(ctx) {
                Ok(true) if unlinked => FsError::ChangedOnDisk,
                _ => FsError::Unverified,
            }
        } else {
            FsError::Unverified
        }
    }

    /// Hardened atomic save executed strictly inside a per-root Landlock child worker,
    /// using `O_TMPFILE` + private `0700` dir + cross-dir `RENAME_EXCHANGE`.
    /// With `is_new`, creates `rel_path` instead and never replaces an existing entry.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn atomic_save(
        &self,
        rel_path: &[u8],
        is_new: bool,
        expected: &FileId,
        orig_bytes: &[u8],
        data: &[u8],
        xattr_scratch: &mut [u8],
        xattr_snap: &mut [u8],
        new_id_out: &mut FileId,
    ) -> Result<SaveOutcome, FsError> {
        if !self.landlock_supported {
            return Err(FsError::LandlockRequired);
        }
        let reply = self.run_worker(
            self.fd.raw(),
            -1,
            false,
            FsError::Unverified,
            None,
            &mut WorkerOp::Save {
                rel_path,
                is_new,
                expected,
                orig_bytes,
                data,
                xattr_scratch,
                xattr_snap,
            },
        )?;
        *new_id_out = reply.id;
        let w = reply.flags & 3;
        let note = match w {
            1 => Status::KEPT,
            2 => Status::SYNC,
            3 => Status::BOTH,
            _ => Status::SAVED,
        };
        Ok(SaveOutcome {
            note,
            has_warning: w != 0,
        })
    }

    #[inline(never)]
    fn verify_fd_payload(
        fd: i32,
        bytes: &[u8],
        snap: &[u8],
        snap_count: usize,
        require_no_cap: bool,
        scratch: &mut [u8],
    ) -> bool {
        let chunk_len = scratch.len().min(32 * 1024);
        verify_fd_bytes(fd, bytes, &mut scratch[..chunk_len])
            && verify_fd_matches_xattr_snap(fd, snap, snap_count, require_no_cap, scratch).is_ok()
    }

    /// Post-exchange verification, displaced-original rollback/cleanup, and private staging
    /// dir removal using raw descriptors (single caller in `atomic_save_inner`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn verify_and_cleanup_exchange(
        &self,
        ctx: &StageCtx<'_>,
        tmp_fd: i32,
        orig_fd: i32,
        orig_bytes: &[u8],
        data: &[u8],
        snap: &[u8],
        snap_count: usize,
        xattr_scratch: &mut [u8],
        inst_st: &mut FileId,
        retained_kind: &mut u8,
        retained_orig_st: &mut FileId,
    ) -> Option<FsError> {
        let mut st_a = FileId::zeroed();
        let mut st_b = FileId::zeroed();
        // 6a. Full post-exchange installed verification: metadata + byte-for-byte pread +
        //     lossless xattr snapshot (with zero security.capability) + root-resolved rel_path.
        let installed_verified = self.stat_fd_into(tmp_fd, &mut st_a).is_ok()
            && st_a.same_across_exchange(ctx.staged_id)
            && Self::verify_fd_payload(tmp_fd, data, snap, snap_count, true, xattr_scratch)
            && self.stat_reg_into(ctx.rel_path, inst_st).is_ok()
            && inst_st.same_exact_single(&st_a);

        if !installed_verified {
            return Some(FsError::Unverified);
        }

        // 6b. Displaced original check (metadata + byte-for-byte pread vs opened baseline +
        //     lossless xattr snapshot) + freshly verified rollback on concurrent mutation.
        let displaced_exact = self
            .stat_child_into(ctx.priv_fd.raw(), b"s", &mut st_a)
            .is_ok()
            && self.stat_fd_into(orig_fd, &mut st_b).is_ok()
            && st_a.same_across_exchange(ctx.expected)
            && st_b.same_across_exchange(ctx.expected)
            && st_a.same_version(&st_b)
            && Self::verify_fd_payload(orig_fd, orig_bytes, snap, snap_count, false, xattr_scratch);

        if !displaced_exact {
            return Some(self.rollback_or_preserve_displaced(ctx));
        }
        if !self.verify_ctx_parent(ctx) {
            // 7a. Parent moved: preserve priv_fd/s untouched and keep editor dirty.
            return Some(FsError::Unverified);
        }
        if self
            .stat_child_into(ctx.priv_fd.raw(), b"s", &mut st_a)
            .is_err()
            || !st_a.same_exact_single(&st_b)
        {
            // 7b-pre. Displaced original mutated between pre-scan stat and unlink:
            // NEVER unlink priv_fd/s; roll back or preserve as error.
            return Some(self.rollback_or_preserve_displaced(ctx));
        }

        // 7b. Verified post-commit cleanup inside private `0700` dir while `priv_fd` stays open.
        // NEVER downgrade a failed `statx`, unexpected `nlink != 0`, or renamed/replaced
        // `parent_fd/priv_name` recovery directory to "old temp kept" / clean `dirty`!
        let unlinked = Self::unlink_staged(ctx);
        let stat_ok = self.stat_fd_into(orig_fd, &mut st_a).is_ok();
        let mut st_c = FileId::zeroed();
        let mut st_priv = FileId::zeroed();
        let staged_intact = !unlinked
            && stat_ok
            && self.verify_ctx_parent(ctx)
            && st_a.same_exact_single(&st_b)
            && self
                .stat_child_into(ctx.priv_fd.raw(), b"s", &mut st_c)
                .is_ok()
            && st_c.same_exact_single(&st_b);
        let priv_named = !unlinked
            && self
                .stat_child_into(ctx.parent_fd, ctx.priv_name, &mut st_priv)
                .is_ok()
            && (st_priv.mode & S_IFMT) == S_IFDIR
            && st_priv.matches_inode(&ctx.priv_ino);
        match classify_save_cleanup(unlinked, stat_ok, st_a.nlink, staged_intact, priv_named) {
            SaveCleanupVerdict::Clean => match self.remove_verified_priv_dir(ctx) {
                Ok(true) => None,
                Ok(false) => {
                    *retained_kind = 1;
                    None
                }
                Err(e) => Some(e),
            },
            SaveCleanupVerdict::RetainedWarn => {
                let _ = sys_fsync(ctx.priv_fd.raw());
                *retained_kind = 2;
                *retained_orig_st = st_b;
                None
            }
            SaveCleanupVerdict::Unverified => {
                let _ = sys_fsync(ctx.priv_fd.raw());
                Some(FsError::Unverified)
            }
        }
    }

    /// First save of a document with no file on disk. Stages the payload in an unnamed `O_TMPFILE`
    /// under the process umask, then publishes it with `linkat`, which never replaces an entry.
    #[inline(never)]
    fn atomic_create_new_inner(
        &self,
        rel_path: &[u8],
        data: &[u8],
        scratch: &mut [u8],
        new_id_out: &mut FileId,
    ) -> Result<u8, FsError> {
        let Some((parent_rel, basename)) = split_parent_basename(rel_path) else {
            return Err(FsError::InvalidPath);
        };
        let mut st = FileId::zeroed();
        let parent_fd = self.open_contained(
            parent_rel,
            O_RDONLY | O_DIRECTORY | O_CLOEXEC,
            Want::DIR_OR_ROOT,
            &mut st,
        )?;
        let parent_ino = st.inode();
        self.verify_parent_contained(parent_rel, &parent_ino)?;
        match self.stat_child_into(parent_fd.raw(), basename, &mut st) {
            Ok(()) => return Err(FsError::AlreadyExists),
            Err(FsError::NotFound) => {}
            Err(e) => return Err(e),
        }
        let flags = O_RDWR | O_TMPFILE | O_CLOEXEC;
        let tmp_fd = match openat2_contained(parent_fd.raw(), b".", flags, 0o666) {
            Ok(fd) => OwnedFd::new(fd),
            Err(EOPNOTSUPP | EINVAL | EISDIR) => return Err(FsError::ExchangeUnsupported),
            Err(e) => return Err(map_errno(e)),
        };
        write_all(tmp_fd.raw(), data).map_err(map_errno)?;
        sys_fsync(tmp_fd.raw()).map_err(map_errno)?;
        self.stat_fd_into(tmp_fd.raw(), &mut st)?;
        if (st.mode & S_IFMT) != S_IFREG || st.nlink != 0 || st.size != data.len() as u64 {
            return Err(FsError::Io);
        }
        self.verify_parent_contained(parent_rel, &parent_ino)?;
        let mut pbuf = [0u8; 32];
        let proc_tmp = format_proc_fd(tmp_fd.raw(), &mut pbuf);
        sys_linkat(AT_FDCWD, proc_tmp, parent_fd.raw(), basename, AT_SYMLINK_FOLLOW)
            .map_err(map_errno)?;

        // The file is visible from here on: every later failure is `Unverified`.
        let dir_sync_warn = fsync_dir_or_path(parent_fd.raw()).is_err();
        let chunk_len = scratch.len().min(32 * 1024);
        let verified = self
            .open_contained(rel_path, O_PATH | O_NOFOLLOW | O_CLOEXEC, Want::REG, new_id_out)
            .is_ok_and(|_| {
                new_id_out.same_across_exchange(&st)
                    && verify_fd_bytes(tmp_fd.raw(), data, &mut scratch[..chunk_len])
            });
        if !verified {
            return Err(FsError::Unverified);
        }
        Ok((dir_sync_warn as u8) << 1)
    }

    #[inline(never)]
    fn atomic_save_inner(
        &self,
        rel_path: &[u8],
        expected: &FileId,
        orig_bytes: &[u8],
        data: &[u8],
        xattr_scratch: &mut [u8],
        xattr_snap: &mut [u8],
        new_id_out: &mut FileId,
    ) -> Result<u8, FsError> {
        let Some((parent_rel, basename)) = split_parent_basename(rel_path) else {
            return Err(FsError::InvalidPath);
        };
        if expected.nlink != 1 {
            return Err(if expected.nlink > 1 {
                FsError::HardLinked
            } else {
                FsError::ChangedOnDisk
            });
        }

        // Establish exact 0700 creation mode inside this isolated Landlock worker.
        let _ = sys_umask(0o077);

        // 1-2. Pin parent dir (`O_RDONLY | O_DIRECTORY` for real fsync) and verify live target.
        let mut st_a = FileId::zeroed();
        let parent_fd = self.open_contained(
            parent_rel,
            O_RDONLY | O_DIRECTORY | O_CLOEXEC,
            Want::DIR_OR_ROOT,
            &mut st_a,
        )?;
        let parent_ino = st_a.inode();
        self.verify_parent_contained(parent_rel, &parent_ino)?;
        let orig_fd = self.open_target_for_verify(parent_fd.raw(), basename, expected)?;

        // 3. Stage payload & final ACL/xattrs into an unnamed O_TMPFILE (`nlink == 0`).
        let mut staged_id = FileId::zeroed();
        let (tmp_fd, (snap_len, snap_count)) = self.prepare_unnamed_tmpfile(
            parent_rel,
            orig_fd.raw(),
            expected,
            data,
            xattr_scratch,
            xattr_snap,
            &mut staged_id,
        )?;
        let snap = crate::checked_prefix(xattr_snap, snap_len);

        // 4. Re-verify parent & target, then create a random private `0700` staging subdir
        //    bound to BOTH `parent_fd` and `root_fd/parent_rel`.
        let mut st_b = FileId::zeroed();
        self.verify_parent_contained(parent_rel, &parent_ino)?;
        self.stat_child_into(parent_fd.raw(), basename, &mut st_a)?;
        check_target_matches(&st_a, expected)?;
        let mut priv_name = [0u8; 24];
        let priv_fd = self.create_private_stage_dir(
            parent_rel,
            parent_fd.raw(),
            &mut priv_name,
            xattr_scratch,
            &mut st_a,
        )?;
        let priv_ino = st_a.inode();

        let mut inst_st = FileId::zeroed();
        let mut retained_kind = 0u8;
        let mut retained_orig_st = FileId::zeroed();
        let mut fail_err = {
            let ctx = StageCtx {
                rel_path,
                parent_rel,
                basename,
                parent_ino,
                parent_fd: parent_fd.raw(),
                priv_name: &priv_name,
                priv_fd: &priv_fd,
                priv_ino,
                expected,
                staged_id: &staged_id,
            };
            // 5. Materialize `tmp_fd` inside private `0700` dir as `"s"` and run cross-dir RENAME_EXCHANGE.
            if let Err(e) = self.link_and_exchange(&ctx, tmp_fd.raw(), &mut st_a, &mut st_b) {
                let mut cleanup_ok = true;
                if self.staged_is(&ctx, &staged_id.pin) {
                    cleanup_ok &= Self::unlink_staged(&ctx);
                }
                match self.remove_verified_priv_dir(&ctx) {
                    Ok(true) if cleanup_ok => return Err(e),
                    _ => return Err(FsError::Unverified),
                }
            }
            self.verify_and_cleanup_exchange(
                &ctx,
                tmp_fd.raw(),
                orig_fd.raw(),
                orig_bytes,
                data,
                snap,
                snap_count,
                xattr_scratch,
                &mut inst_st,
                &mut retained_kind,
                &mut retained_orig_st,
            )
        };

        // Keep `priv_fd` and `orig_fd` OPEN through `fsync(parent_fd)` and the final
        // 7c verification so retained recovery data is rechecked right before clearing `dirty`.
        let fsync_warn = sys_fsync(parent_fd.raw()).is_err();

        // 7c. Final root-relative & open-fd destination check while `tmp_fd`, `priv_fd`, and
        //     `orig_fd` stay OPEN (prevents inode recycling before declaring save verified & clean).
        if fail_err.is_none()
            && (self
                .verify_parent_contained(parent_rel, &parent_ino)
                .is_err()
                || !self.stat_reg_exact_single(rel_path, &inst_st)
                || !self.stat_fd_exact_single(tmp_fd.raw(), &inst_st))
        {
            fail_err = Some(FsError::Unverified);
        }
        if fail_err.is_none() && retained_kind != 0 {
            let priv_ok = self.stat_fd_into(priv_fd.raw(), &mut st_a).is_ok()
                && st_a.nlink > 0
                && self
                    .stat_child_into(parent_fd.raw(), &priv_name, &mut st_b)
                    .is_ok()
                && (st_b.mode & S_IFMT) == S_IFDIR
                && st_b.matches_inode(&priv_ino);
            let orig_ok = retained_kind != 2
                || (self.stat_fd_into(orig_fd.raw(), &mut st_a).is_ok()
                    && st_a.same_exact_single(&retained_orig_st)
                    && self.stat_child_into(priv_fd.raw(), b"s", &mut st_b).is_ok()
                    && st_b.same_exact_single(&retained_orig_st));
            if !(priv_ok && orig_ok) {
                fail_err = Some(FsError::Unverified);
            }
        }
        if fail_err == Some(FsError::Unverified) {
            let _ = sys_fsync(priv_fd.raw());
        }
        drop(priv_fd);
        drop(orig_fd);
        drop(tmp_fd);

        if let Some(e) = fail_err {
            return Err(e);
        }

        *new_id_out = inst_st;
        Ok(((retained_kind != 0) as u8) | ((fsync_warn as u8) << 1))
    }

    #[inline(never)]
    fn link_and_exchange(
        &self,
        ctx: &StageCtx<'_>,
        tmp_fd: i32,
        st_a: &mut FileId,
        st_b: &mut FileId,
    ) -> Result<(), FsError> {
        let mut pbuf = [0u8; 32];
        let proc_tmp = format_proc_fd(tmp_fd, &mut pbuf);
        sys_linkat(
            AT_FDCWD,
            proc_tmp,
            ctx.priv_fd.raw(),
            b"s",
            AT_SYMLINK_FOLLOW,
        )
        .map_err(map_errno)?;
        self.stat_fd_into(tmp_fd, st_a)?;
        self.stat_child_into(ctx.priv_fd.raw(), b"s", st_b)?;
        if !st_a.same_across_exchange(ctx.staged_id) || !st_b.same_across_exchange(ctx.staged_id) {
            return Err(FsError::ChangedOnDisk);
        }
        if !self.verify_ctx_parent(ctx) {
            return Err(FsError::ParentMoved);
        }
        self.stat_child_into(ctx.parent_fd, ctx.basename, st_a)?;
        check_target_matches(st_a, ctx.expected)?;
        match sys_renameat2(
            ctx.priv_fd.raw(),
            b"s",
            ctx.parent_fd,
            ctx.basename,
            RENAME_EXCHANGE,
        ) {
            Ok(()) => Ok(()),
            Err(ENOENT) => Err(FsError::ChangedOnDisk),
            Err(EINVAL | ENOSYS | EOPNOTSUPP) => Err(FsError::ExchangeUnsupported),
            Err(e) => Err(map_errno(e)),
        }
    }

    /// Hardened inline rename inside a per-root Landlock child worker using direct same-parent
    /// `renameat2(..., RENAME_NOREPLACE)`.
    /// Preserves ordinary Linux same-parent rename of `0555` directories, eliminates staging-dir
    /// crash orphaning and removal races, verifies pinned parent/item identity pre- and post-rename,
    /// optionally captures `ctime` for an open file, and reports parent directory `fsync` errors.
    #[inline(never)]
    pub fn rename_item(
        &self,
        old_rel: &[u8],
        new_name_raw: &[u8],
        pin: &PinnedItem,
        open_file_id: Option<&FileId>,
        out_rel: &mut [u8],
    ) -> Result<MutOutcome, FsError> {
        let Some((parent_rel, old_name)) = split_parent_basename(old_rel) else {
            return Err(FsError::InvalidPath);
        };
        let Some(new_name) = validate_single_component(new_name_raw) else {
            return Err(FsError::InvalidPath);
        };
        let new_len = join_path(parent_rel, new_name, out_rel).ok_or(FsError::InvalidPath)?;
        let mut kind = MutKind::Rename(RenameArgs {
            pin,
            old_name,
            new_name,
            open_file_id,
        });
        self.run_mut_worker(parent_rel, crate::checked_prefix(out_rel, new_len), -1, &mut kind)
    }

    /// Hardened `Ctrl-N` new file/folder creation inside a per-root Landlock child worker.
    /// Uses caller-pinned target directory descriptor, atomic `mkdirat` for intermediate/leaf dirs,
    /// `openat2(O_CREAT | O_EXCL | O_NOFOLLOW, RESOLVE_CONTAINED)` for regular files, and reports
    /// any directory `fsync` failure.
    #[inline(never)]
    pub fn create_item(
        &self,
        base_dir_rel: &[u8],
        raw_name: &[u8],
        pinned_dir_fd: i32,
        expected_dir: &InodeId,
        out_rel: &mut [u8],
    ) -> Result<(usize, bool, MutOutcome), FsError> {
        let Some((rel_tail, make_dir)) = validate_create_rel(raw_name) else {
            return Err(FsError::InvalidPath);
        };
        let created_len = join_path(base_dir_rel, rel_tail, out_rel).ok_or(FsError::InvalidPath)?;
        let mut kind = MutKind::Create(CreateArgs {
            pinned_dir_fd,
            expected_dir,
            rel_tail,
            make_dir,
        });
        let outcome = self.run_mut_worker(base_dir_rel, crate::checked_prefix(out_rel, created_len), -1, &mut kind)?;
        Ok((created_len, make_dir, outcome))
    }

    /// Hardened freedesktop Trash move inside a dual-rule Landlock child worker confined strictly
    /// to `{root_fd, trash_fd}`:
    /// - Pins & validates the configured XDG parent anchor separately (`uid == euid`, `dev`,
    ///   `mnt_id`, expected literal path binding via `openat2(RESOLVE_NO_SYMLINKS)`) using
    ///   `O_PATH | O_DIRECTORY | O_CLOEXEC` traversal, carrying verified anchor
    ///   identity across bootstrap and verifying `openat2(anchor_fd, "Trash", RESOLVE_CONTAINED)`
    ///   plus expected literal paths BEFORE any `fchmod(0o700)`.
    /// - Resolves relative & dangling symlinks lexically against the live pinned source parent
    ///   and walks dangling prefixes for intermediate symlinks, failing closed on BOTH `Overlaps`
    ///   and `Unresolved` BEFORE any Trash directory creation.
    /// - Resolves & verifies live `parent_canon`, formats `.trashinfo` with checked `CLOCK_REALTIME`,
    ///   stages `.trashinfo` via `O_TMPFILE` + `linkat` (ZERO `unlinkat` in shared `Trash/info`!),
    ///   moves directly with `RENAME_NOREPLACE`, and post-verifies payload, `.trashinfo`, `Trash`,
    ///   and `parent_canon` binding inside the Landlock worker.
    /// Returns `Ok(dir_sync_warn)` on verified Trash move.
    #[inline(never)]
    pub fn trash_item(
        &self,
        rel_path: &[u8],
        trash_dir: &[u8],
        pin: &PinnedItem,
        detail_out: &mut [u8],
        detail_len_out: &mut usize,
        scratch: &mut [u8],
    ) -> Result<bool, FsError> {
        *detail_len_out = 0;
        if !self.landlock_supported {
            return Err(FsError::LandlockRequired);
        }
        if trash_dir.is_empty() || trash_dir[0] != b'/' {
            return Err(FsError::NoTrash);
        }
        let Some((parent_rel, leaf)) = split_parent_basename(rel_path) else {
            return Err(FsError::InvalidPath);
        };
        if scratch.len() < 40_960 {
            return Err(FsError::InvalidPath);
        }
        let Some((head, info_buf)) = scratch.split_at_mut_checked(6 * 4096) else {
            return Err(FsError::InvalidPath);
        };
        let (
            [
                parent_buf,
                abs_buf,
                exp_trash_buf,
                canon_buf,
                tmp_buf1,
                tmp_buf2,
            ],
            _,
        ) = head.as_chunks_mut::<4096>()
        else {
            return Err(FsError::InvalidPath);
        };

        let exp_trash_len =
            normalize_abs_no_dots(trash_dir, exp_trash_buf).ok_or(FsError::TrashUntrusted)?;
        let exp_trash = crate::checked_prefix(exp_trash_buf, exp_trash_len);
        let slash = last_slash_plus_one(exp_trash);
        if slash <= 1 || &exp_trash[slash..] != b"Trash" {
            return Err(FsError::TrashUntrusted);
        }
        let exp_anchor = &exp_trash[..slash - 1];

        // Verify pinned source parent + item, reject unsupported file types BEFORE any Trash
        // setup, and resolve LIVE canonical parent & item path.
        let mut item_st = FileId::zeroed();
        self.verify_pinned_parent_and_item(parent_rel, pin, leaf, &mut item_st)?;
        let ftype = item_st.mode & S_IFMT;
        if ftype != S_IFREG && ftype != S_IFDIR && ftype != S_IFLNK {
            return Err(FsError::NotRegularFile);
        }
        let mut dummy_pin = PinIdentity {
            dev_major: 0,
            dev_minor: 0,
            ino: 0,
            mnt_id: 0,
        };
        let (parent_canon_len, abs_len) = self
            .resolve_pinned_parent_and_abs(pin, leaf, parent_buf, abs_buf, tmp_buf1, &mut dummy_pin)
            .map_err(|e| match e {
                CopyResolveErr::TooLarge => FsError::InvalidPath,
                CopyResolveErr::Fs(f) => f,
            })?;
        let parent_canon = crate::checked_prefix(parent_buf, parent_canon_len);
        let abs_path = crate::checked_prefix(abs_buf, abs_len);

        // Bidirectional lexical overlap check BEFORE touching Trash filesystem at all.
        if paths_overlap(abs_path, exp_trash) {
            return Err(FsError::TrashInside);
        }
        let is_symlink = ftype == S_IFLNK;

        // Walk `exp_anchor` from `/` with `O_PATH`, reject non-sticky
        // group-/world-writable or third-user ancestors, sync owner-writable ancestors so retries
        // cannot bypass failed bootstrap durability, carry verified Trash identity across bootstrap
        // handoff, validate literal path bindings + symlink overlap BEFORE any bootstrap.
        let mut expected_anchor_ino: Option<InodeId> = None;
        let mut expected_trash_pin: Option<PinIdentity> = None;
        let mut expected_base_pin: Option<(usize, PinIdentity)> = None;
        let (anchor_fd, anchor_st, trash_path_fd, mut trash_st, canon_len) = {
            let mut pass = 0u8;
            loop {
                let (walked_fd, walked_end, missing_anchor_cnt) =
                    walk_dir_no_symlinks(exp_anchor, 2, self.mnt_id_flag)?;
                let walked_path = crate::checked_prefix(exp_anchor, walked_end);
                let mut walked_st = FileId::zeroed();
                let walked_canon_len = verify_live_expected_dir(
                    walked_fd.raw(),
                    walked_path,
                    self.mnt_id_flag,
                    &pin.parent_id,
                    tmp_buf1,
                    &mut walked_st,
                )?;
                let planned_len = append_clean_rel(
                    crate::checked_prefix(tmp_buf1, walked_canon_len),
                    &exp_trash[walked_end..],
                    canon_buf,
                )
                .ok_or(FsError::InvalidPath)?;
                check_trash_overlap(
                    abs_path,
                    is_symlink,
                    pin.parent_fd.raw(),
                    parent_canon,
                    leaf,
                    exp_trash,
                    crate::checked_prefix(canon_buf, planned_len),
                    self.mnt_id_flag,
                    tmp_buf1,
                    tmp_buf2,
                )?;

                if pass > 0 {
                    if missing_anchor_cnt != 0 {
                        return Err(FsError::TrashUnverified);
                    }
                    if let Some(want_a) = expected_anchor_ino {
                        if !walked_st.matches_inode(&want_a) {
                            return Err(FsError::TrashUnverified);
                        }
                    }
                    if let Some((blen, bpin)) = expected_base_pin {
                        if !stat_no_symlinks_matches(crate::checked_prefix(exp_anchor, blen), self.mnt_id_flag, &bpin) {
                            return Err(FsError::TrashUnverified);
                        }
                    }
                }

                if missing_anchor_cnt == 0 {
                    match openat2_contained(
                        walked_fd.raw(),
                        b"Trash",
                        O_PATH | O_DIRECTORY | O_CLOEXEC,
                        0,
                    ) {
                        Ok(t_raw) => {
                            let t_pfd = OwnedFd::new(t_raw);
                            let mut t_st = FileId::zeroed();
                            let tcanon_len = verify_live_expected_dir(
                                t_pfd.raw(),
                                exp_trash,
                                self.mnt_id_flag,
                                &pin.parent_id,
                                canon_buf,
                                &mut t_st,
                            )?;
                            if let Some(want_t) = expected_trash_pin {
                                if t_st.pin != want_t {
                                    return Err(FsError::TrashUnverified);
                                }
                            }
                            if !walked_st.matches_path(exp_anchor, self.mnt_id_flag) {
                                return Err(FsError::TrashUntrusted);
                            }
                            check_trash_overlap(
                                abs_path,
                                is_symlink,
                                pin.parent_fd.raw(),
                                parent_canon,
                                leaf,
                                exp_trash,
                                crate::checked_prefix(canon_buf, tcanon_len),
                                self.mnt_id_flag,
                                tmp_buf1,
                                tmp_buf2,
                            )?;
                            break (walked_fd, walked_st, t_pfd, t_st, tcanon_len);
                        }
                        Err(ENOENT) => {
                            if pass > 0 {
                                return Err(FsError::TrashUnverified);
                            }
                            expected_anchor_ino = Some(walked_st.inode());
                        }
                        Err(e) => return Err(map_errno(e)),
                    }
                } else if pass > 0 {
                    return Err(FsError::TrashUnverified);
                }

                expected_base_pin = Some((walked_end, walked_st.inode()));
                let boot_tail = &exp_trash[walked_end + 1..];
                let mut bkind = MutKind::BootstrapTrash {
                    base_fd: walked_fd.raw(),
                    base_ino: walked_st.inode(),
                    exp_base: walked_path,
                    exp_trash,
                    tail: boot_tail,
                    src_parent: pin.parent_id,
                    canon_scratch: tmp_buf1,
                };
                let boot_reply = self.run_worker(
                    walked_fd.raw(),
                    -1,
                    false,
                    FsError::TrashUnverified,
                    None,
                    &mut WorkerOp::Mut {
                        base_dir_rel: b"",
                        target_rel: b"",
                        kind: &mut bkind,
                    },
                )?;
                let boot_anchor = boot_reply.id.inode();
                if let Some(want_a) = expected_anchor_ino {
                    if want_a != boot_anchor {
                        return Err(FsError::TrashUnverified);
                    }
                } else {
                    expected_anchor_ino = Some(boot_anchor);
                }
                if boot_reply.extra_pin.ino == 0 {
                    return Err(FsError::TrashUnverified);
                }
                expected_trash_pin = Some(boot_reply.extra_pin);
                drop(walked_fd);
                pass = 1;
            }
        };
        let trash_canon = crate::checked_prefix(canon_buf, canon_len);
        let anchor_pin = &anchor_st.pin;
        let trash_ino = trash_st.inode();

        // Repair non-`0o0700` (including `000`/ACL/setgid `2700`!) Trash
        // dir directly through the pinned `O_PATH` descriptor BEFORE requiring `O_RDONLY`, after
        // verifying expected anchor + `anchor_fd/Trash` + literal Trash bindings!
        if (trash_st.mode & 0o7777) != 0o700 {
            if !verify_trash_binding(
                anchor_fd.raw(),
                anchor_pin,
                self.mnt_id_flag,
                exp_anchor,
                exp_trash,
                &trash_ino,
            ) {
                return Err(FsError::TrashUntrusted);
            }
            verify_and_tighten_private_opath(
                trash_path_fd.raw(),
                self.mnt_id_flag,
                &pin.parent_id,
                &mut trash_st,
            )?;
            if !verify_trash_binding(
                anchor_fd.raw(),
                anchor_pin,
                self.mnt_id_flag,
                exp_anchor,
                exp_trash,
                &trash_ino,
            ) {
                return Err(FsError::TrashUntrusted);
            }
        }

        // Reopen verified exact-`0o0700` `trash_path_fd` `O_RDONLY | O_DIRECTORY | O_CLOEXEC`.
        let trash_fd = OwnedFd::new(reopen_directory(trash_path_fd.raw()).map_err(map_errno)?);
        let mut trash_ro_st = FileId::zeroed();
        check_owned_dir_mount(
            trash_fd.raw(),
            self.mnt_id_flag,
            &pin.parent_id,
            &mut trash_ro_st,
        )?;
        if !trash_ro_st.matches_inode(&trash_ino) || (trash_ro_st.mode & 0o7777) != 0o700 {
            return Err(FsError::TrashUntrusted);
        }

        // ALWAYS enforce durability on BOTH the Trash parent (`anchor_fd`) and `Trash`
        // before moving the source — even on retries after a prior failed bootstrap sync!
        fsync_dir_or_path(anchor_fd.raw()).map_err(map_errno)?;
        sys_fsync(trash_fd.raw()).map_err(map_errno)?;

        let mut kind = MutKind::Trash(TrashArgs {
            pin,
            trash_fd: trash_fd.raw(),
            trash_ino,
            leaf,
            exp_trash,
            trash_canon,
            parent_buf,
            abs_buf,
            tmp_buf: tmp_buf1,
            info_buf,
        });
        let outcome = self.run_mut_worker_detail(
            parent_rel,
            rel_path,
            trash_fd.raw(),
            Some((detail_out, detail_len_out)),
            &mut kind,
        )?;

        // While `anchor_fd`, `trash_path_fd`, and `trash_fd` stay OPEN, verify live
        // expected anchor + `anchor_fd/Trash` + expected Trash path STILL bind identically!
        if !verify_trash_binding(
            anchor_fd.raw(),
            anchor_pin,
            self.mnt_id_flag,
            exp_anchor,
            exp_trash,
            &trash_ino,
        ) {
            return Err(FsError::TrashUnverified);
        }
        drop(trash_fd);
        drop(trash_path_fd);
        drop(anchor_fd);
        Ok(outcome.dir_sync_warn)
    }

    /// Hardened external launch (`Alt-O` / media / PDF / binary `Enter`):
    /// refuses `.desktop`/`.directory` (raw & canonical), refuses unsafe path chars, pins
    /// target beneath `self.fd` via `openat2(O_PATH, RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)`,
    /// checks canonical containment & symlink-free `(dev, ino, mnt_id)` BOTH pre-fork AND in
    /// the double-forked grandchild immediately before `execve` (after child setup), strips
    /// `LD_*`, sanitizes `PATH` to absolute-only entries, marks FDs >= 3 `FD_CLOEXEC`, and
    /// falls back from Omarchy media openers (`omarchy-launch-tui` / `omacut`) to `xdg-open`
    /// ONLY on true `SpawnErr::OpenerMissing`.
    ///
    /// Consumer contract: external desktop/media tools accept pathname arguments and re-resolve
    /// them after `execve`.
    #[inline(never)]
    pub fn open_external(
        &self,
        rel_opt: Option<&[u8]>,
        opener: ExternalOpener,
        scratch: &mut [u8],
    ) -> Result<ExternalOpener, FsError> {
        let ([bound_buf, target_buf, ..], _) = scratch.as_chunks_mut::<4096>() else {
            return Err(FsError::InvalidPath);
        };
        if let Some(rel) = rel_opt {
            if !validate_rel_path(rel, true) {
                return Err(FsError::InvalidPath);
            }
            if is_desktop_entry(rel) {
                return Err(FsError::DesktopBlocked);
            }
            if has_unsafe_path_chars(rel) {
                return Err(FsError::UnsafePath);
            }
        }

        let mut root_st = FileId::zeroed();
        let blen = self.resolve_live_root_abs(bound_buf, &mut root_st)?;
        let bound_abs = crate::checked_prefix(bound_buf, blen);
        if has_unsafe_path_chars(bound_abs) {
            return Err(FsError::UnsafePath);
        }
        let bound_pin = root_st.inode();

        let mut _target_fd = OwnedFd::new(-1);
        let (target_abs, target_pin) = match rel_opt {
            None | Some(b".") => {
                if is_desktop_entry(bound_abs) {
                    return Err(FsError::DesktopBlocked);
                }
                (bound_abs, bound_pin)
            }
            Some(rel) => {
                let how = OpenHow {
                    flags: O_PATH | O_CLOEXEC,
                    mode: 0,
                    resolve: RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
                };
                let raw = sys_openat2(self.fd.raw(), rel, &how).map_err(|e| {
                    if e == EXDEV {
                        FsError::OutsideRoot
                    } else {
                        map_errno(e)
                    }
                })?;
                _target_fd = OwnedFd::new(raw);
                let mut tst = FileId::zeroed();
                statx_require_mnt(_target_fd.raw(), self.mnt_id_flag, &mut tst)?;
                let ftype = tst.mode & S_IFMT;
                if ftype != S_IFREG && ftype != S_IFDIR {
                    return Err(FsError::NotRegularFile);
                }
                let tlen = readlink_proc_fd(_target_fd.raw(), target_buf)?;
                let tabs = crate::checked_prefix(target_buf, tlen);
                if is_desktop_entry(tabs) {
                    return Err(FsError::DesktopBlocked);
                }
                if has_unsafe_path_chars(tabs) {
                    return Err(FsError::UnsafePath);
                }
                if !is_path_ancestor_or_eq(bound_abs, tabs) {
                    return Err(FsError::OutsideRoot);
                }
                let tpin = tst.inode();
                if !stat_no_symlinks_matches(tabs, self.mnt_id_flag, &tpin) {
                    return Err(FsError::ChangedOnDisk);
                }
                (tabs, tpin)
            }
        };

        const MPV_ARGS: &[u8] =
            b"mpv\0--no-video\0--no-config\0--sub-auto=no\0--audio-file-auto=no\0--\0";
        let target = SpawnTarget {
            boundary_abs: bound_abs,
            boundary_id: &bound_pin,
            target_abs,
            target_id: &target_pin,
            mnt_id_flag: self.mnt_id_flag,
        };
        let launch = |actual| {
            let (prog, extra): (&[u8], &[u8]) = match actual {
                ExternalOpener::AudioMpv => (b"omarchy-launch-tui", MPV_ARGS),
                ExternalOpener::VideoOmacut => (b"omacut", b""),
                ExternalOpener::XdgOpen => (b"xdg-open", b""),
            };
            spawn_external_detached(prog, extra, &target)
        };
        let mut actual = opener;
        loop {
            match launch(actual) {
                Err(SpawnErr::OpenerMissing) if actual != ExternalOpener::XdgOpen => {
                    actual = ExternalOpener::XdgOpen;
                }
                Ok(()) => return Ok(actual),
                Err(SpawnErr::OpenerMissing) => return Err(FsError::NotFound),
                Err(SpawnErr::Stale) => return Err(FsError::ChangedOnDisk),
                Err(SpawnErr::MaskRestoreFailed) => return Err(FsError::FatalSigMask),
                Err(SpawnErr::Errno(e)) => return Err(map_errno(e)),
            }
        }
    }

    #[inline(never)]
    fn run_worker(
        &self,
        landlock_root: i32,
        extra_fd: i32,
        allow_sym: bool,
        unverified_err: FsError,
        detail_out: Option<(&mut [u8], &mut usize)>,
        op: &mut WorkerOp<'_, '_>,
    ) -> Result<crate::sys::WorkerReply, FsError> {
        let reply = run_in_landlock_child(landlock_root, extra_fd, allow_sym, |r| {
            let res = match op {
                WorkerOp::Save {
                    rel_path,
                    is_new: true,
                    data,
                    xattr_scratch,
                    ..
                } => self.atomic_create_new_inner(rel_path, data, xattr_scratch, &mut r.id),
                WorkerOp::Save {
                    rel_path,
                    expected,
                    orig_bytes,
                    data,
                    xattr_scratch,
                    xattr_snap,
                    ..
                } => self.atomic_save_inner(
                    rel_path,
                    expected,
                    orig_bytes,
                    data,
                    xattr_scratch,
                    xattr_snap,
                    &mut r.id,
                ),
                WorkerOp::Mut {
                    base_dir_rel,
                    target_rel,
                    kind,
                } => match kind {
                    MutKind::Rename(a) => self.exec_rename_op(base_dir_rel, target_rel, a, r),
                    MutKind::Create(a) => self.exec_create_op(base_dir_rel, target_rel, a),
                    MutKind::Trash(a) => self.exec_trash_op(base_dir_rel, a, r),
                    MutKind::BootstrapTrash {
                        base_fd,
                        base_ino,
                        exp_base,
                        exp_trash,
                        tail,
                        src_parent,
                        canon_scratch,
                    } => exec_bootstrap_trash(
                        *base_fd,
                        base_ino,
                        exp_base,
                        exp_trash,
                        tail,
                        self.mnt_id_flag,
                        src_parent,
                        canon_scratch,
                        &mut r.id,
                        &mut r.extra_pin,
                    ),
                },
            };
            match res {
                Ok(flags) => {
                    r.ok = 1;
                    r.flags = flags;
                }
                Err(e) => r.err = e as u8,
            }
        })
        .map_err(|e| map_child_err(e, unverified_err))?;
        // Propagate sanitized Trash slot detail on BOTH success and error so a
        // parent-side post-move binding failure still reports `"delete unverified (check Trash: <slot>)"`.
        if let Some((buf, len_out)) = detail_out {
            let dlen = (reply.detail_len as usize).min(reply.detail.len());
            *len_out = sanitize_detail_bytes(crate::checked_prefix(&reply.detail, dlen), buf);
        }
        if reply.ok != 1 {
            return Err(FsError::from_u8(reply.err).unwrap_or(unverified_err));
        }
        Ok(reply)
    }

    #[inline(never)]
    fn run_mut_worker(
        &self,
        base_dir_rel: &[u8],
        target_rel: &[u8],
        extra_fd: i32,
        kind: &mut MutKind<'_>,
    ) -> Result<MutOutcome, FsError> {
        self.run_mut_worker_detail(base_dir_rel, target_rel, extra_fd, None, kind)
    }

    #[inline(never)]
    fn run_mut_worker_detail(
        &self,
        base_dir_rel: &[u8],
        target_rel: &[u8],
        extra_fd: i32,
        detail_out: Option<(&mut [u8], &mut usize)>,
        kind: &mut MutKind<'_>,
    ) -> Result<MutOutcome, FsError> {
        if !self.landlock_supported {
            return Err(FsError::LandlockRequired);
        }
        let (landlock_root, allow_sym, unverified_err) = match kind {
            MutKind::Rename(_) => (self.fd.raw(), true, FsError::RenameUnverified),
            MutKind::Create(_) => (self.fd.raw(), false, FsError::CreateUnverified),
            MutKind::Trash(_) => (self.fd.raw(), true, FsError::TrashUnverified),
            MutKind::BootstrapTrash { base_fd, .. } => (*base_fd, false, FsError::TrashUnverified),
        };
        let reply = self.run_worker(
            landlock_root,
            extra_fd,
            allow_sym,
            unverified_err,
            detail_out,
            &mut WorkerOp::Mut {
                base_dir_rel,
                target_rel,
                kind,
            },
        )?;
        Ok(MutOutcome {
            dir_sync_warn: (reply.flags & 1) != 0,
            ctime_update: ((reply.flags & 2) != 0).then_some((reply.ctime_sec, reply.ctime_nsec)),
        })
    }

    #[inline(never)]
    fn verify_pinned_dir(
        &self,
        pinned_fd: i32,
        dir_rel: &[u8],
        expected: &InodeId,
    ) -> Result<(), FsError> {
        let mut st = FileId::zeroed();
        self.stat_fd_into(pinned_fd, &mut st)?;
        if (st.mode & S_IFMT) != S_IFDIR || !st.matches_inode(expected) {
            return Err(FsError::ParentMoved);
        }
        self.verify_parent_contained(dir_rel, expected)
    }

    #[inline(never)]
    fn open_existing_dir(
        &self,
        dir_fd: i32,
        name: &[u8],
        out_ino: &mut InodeId,
    ) -> Result<OwnedFd, FsError> {
        let mut st = FileId::zeroed();
        match self.open_at_verified(
            dir_fd,
            name,
            O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
            &mut st,
        ) {
            Ok(fd) if (st.mode & S_IFMT) == S_IFDIR => {
                *out_ino = st.inode();
                Ok(fd)
            }
            Ok(_) => Err(FsError::NotDirectory),
            Err(FsError::NotDirectory) => {
                if self.stat_child_into(dir_fd, name, &mut st).is_ok()
                    && (st.mode & S_IFMT) == S_IFLNK
                {
                    Err(FsError::SymlinkBlocked)
                } else {
                    Err(FsError::NotDirectory)
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Atomically creates a directory directly inside `ctx.dir_fd` via `mkdirat` (`O_EXCL`
    /// semantics on Linux) and verifies it via `O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`
    /// so restrictive umasks (e.g. `0o777`) never fail verification after creation.
    #[inline(never)]
    fn create_dir_direct(
        &self,
        ctx: &mut CreateCtx<'_>,
        name: &[u8],
        is_leaf: bool,
        out_ino: &mut InodeId,
    ) -> Result<OwnedFd, FsError> {
        self.verify_parent_contained(ctx.dir_rel, &ctx.dir_ino)?;
        match sys_mkdirat(ctx.dir_fd, name, 0o777) {
            Ok(()) => {
                let mut new_st = FileId::zeroed();
                let fd = self
                    .open_at_verified(
                        ctx.dir_fd,
                        name,
                        O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                        &mut new_st,
                    )
                    .map_err(|_| FsError::CreateUnverified)?;
                if (new_st.mode & S_IFMT) != S_IFDIR
                    || new_st.uid != sys_geteuid()
                    || new_st.pin.mnt_id != self.mnt_id
                {
                    return Err(FsError::CreateUnverified);
                }
                *out_ino = new_st.inode();
                if fsync_dir_or_path(ctx.dir_fd).is_err() {
                    ctx.dir_sync_warn = true;
                }
                Ok(fd)
            }
            Err(EEXIST) if !is_leaf => self.open_existing_dir(ctx.dir_fd, name, out_ino),
            Err(EEXIST) => Err(FsError::AlreadyExists),
            Err(e) => Err(map_errno(e)),
        }
    }

    #[inline(never)]
    fn verify_target_under_root(
        &self,
        target_rel: &[u8],
        want_type: u16,
        want_ino: &InodeId,
    ) -> bool {
        let mut root_st = FileId::zeroed();
        self.open_contained(
            target_rel,
            O_PATH | O_NOFOLLOW | O_CLOEXEC,
            Want(want_type as u32),
            &mut root_st,
        )
        .is_ok()
            && root_st.matches_inode(want_ino)
    }

    #[inline(never)]
    fn verify_pinned_parent_and_item(
        &self,
        parent_rel: &[u8],
        pin: &PinnedItem,
        name: &[u8],
        item_st_out: &mut FileId,
    ) -> Result<(), FsError> {
        self.verify_pinned_dir(pin.parent_fd.raw(), parent_rel, &pin.parent_id)?;
        if !self.child_is_inode(pin.parent_fd.raw(), name, &pin.item_id) {
            return Err(FsError::ChangedOnDisk);
        }
        self.stat_fd_into(pin.item_fd.raw(), item_st_out)?;
        if !item_st_out.matches_inode(&pin.item_id) {
            return Err(FsError::ChangedOnDisk);
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_rename_op(
        &self,
        parent_rel: &[u8],
        target_rel: &[u8],
        a: &RenameArgs<'_>,
        r: &mut crate::sys::WorkerReply,
    ) -> Result<u8, FsError> {
        let mut pre_st = FileId::zeroed();
        self.verify_pinned_parent_and_item(parent_rel, a.pin, a.old_name, &mut pre_st)?;
        if !open_path_matches_inode(
            a.pin.parent_fd.raw(),
            a.old_name,
            self.mnt_id_flag,
            &a.pin.item_id,
        ) {
            return Err(FsError::ChangedOnDisk);
        }
        let pre_open_matched = a.open_file_id.is_some_and(|oid| pre_st.same_version(oid));

        // Direct same-parent `RENAME_NOREPLACE`: preserves `0555` directory renames
        // and eliminates staging-dir crash orphaning and removal races.
        match sys_renameat2(
            a.pin.parent_fd.raw(),
            a.old_name,
            a.pin.parent_fd.raw(),
            a.new_name,
            RENAME_NOREPLACE,
        ) {
            Ok(()) => {}
            Err(ENOENT) => return Err(FsError::ChangedOnDisk),
            Err(EEXIST) => return Err(FsError::AlreadyExists),
            Err(EINVAL | ENOSYS | EOPNOTSUPP) => return Err(FsError::ExchangeUnsupported),
            Err(e) => return Err(map_errno(e)),
        }

        let mut post_st = FileId::zeroed();
        let post_ok = self.stat_fd_into(a.pin.item_fd.raw(), &mut post_st).is_ok()
            && post_st.matches_inode(&a.pin.item_id);
        let mut flags = sys_fsync(a.pin.parent_fd.raw()).is_err() as u8;
        if pre_open_matched && post_ok && a.open_file_id.is_some_and(|oid| post_st.same_core(oid)) {
            r.ctime_sec = post_st.ctime_sec;
            r.ctime_nsec = post_st.ctime_nsec;
            flags |= 2;
        }
        let verified = post_ok
            && open_path_matches_inode(
                a.pin.parent_fd.raw(),
                a.new_name,
                self.mnt_id_flag,
                &a.pin.item_id,
            )
            && self
                .verify_parent_contained(parent_rel, &a.pin.parent_id)
                .is_ok()
            && self.verify_target_under_root(target_rel, 0, &a.pin.item_id);
        if verified {
            Ok(flags)
        } else {
            Err(FsError::RenameUnverified)
        }
    }

    #[inline(never)]
    fn exec_create_op(
        &self,
        base_dir_rel: &[u8],
        target_rel: &[u8],
        a: &CreateArgs<'_>,
    ) -> Result<u8, FsError> {
        self.verify_pinned_dir(a.pinned_dir_fd, base_dir_rel, a.expected_dir)?;

        let mut owned_cur = OwnedFd::new(-1);
        let mut ctx = CreateCtx {
            dir_fd: a.pinned_dir_fd,
            dir_rel: base_dir_rel,
            dir_ino: *a.expected_dir,
            dir_sync_warn: false,
        };
        let base_prefix = if base_dir_rel == b"." {
            0
        } else {
            base_dir_rel.len() + 1
        };
        let mut seg_start = 0usize;
        let mut created_any = false;

        for (i, &b) in a.rel_tail.iter().enumerate() {
            if b != b'/' {
                continue;
            }
            let part = &a.rel_tail[seg_start..i];
            let mut step_ino = ctx.dir_ino;
            let next_fd = match self.open_existing_dir(ctx.dir_fd, part, &mut step_ino) {
                Ok(fd) => fd,
                Err(FsError::NotFound) => {
                    let fd = self
                        .create_dir_direct(&mut ctx, part, false, &mut step_ino)
                        .map_err(|e| {
                            if created_any {
                                FsError::CreateUnverified
                            } else {
                                e
                            }
                        })?;
                    created_any = true;
                    fd
                }
                Err(e) => {
                    return Err(if created_any {
                        FsError::CreateUnverified
                    } else {
                        e
                    });
                }
            };
            let next_rel = &target_rel[..base_prefix + i];
            self.verify_parent_contained(next_rel, &step_ino)
                .map_err(|e| {
                    if created_any {
                        FsError::CreateUnverified
                    } else {
                        e
                    }
                })?;
            ctx.dir_fd = next_fd.raw();
            ctx.dir_rel = next_rel;
            ctx.dir_ino = step_ino;
            owned_cur = next_fd;
            seg_start = i + 1;
        }

        let leaf = &a.rel_tail[seg_start..];
        self.verify_parent_contained(ctx.dir_rel, &ctx.dir_ino)
            .map_err(|e| {
                if created_any {
                    FsError::CreateUnverified
                } else {
                    e
                }
            })?;
        let mut want_ino = ctx.dir_ino;
        let leaf_fd = if a.make_dir {
            self.create_dir_direct(&mut ctx, leaf, true, &mut want_ino)
                .map_err(|e| {
                    if created_any {
                        FsError::CreateUnverified
                    } else {
                        e
                    }
                })?
        } else {
            let fd = OwnedFd::new(
                openat2_contained(
                    ctx.dir_fd,
                    leaf,
                    O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                    0o666,
                )
                .map_err(|e| {
                    if created_any {
                        FsError::CreateUnverified
                    } else {
                        map_errno(e)
                    }
                })?,
            );
            let mut st = FileId::zeroed();
            self.stat_fd_into(fd.raw(), &mut st)
                .map_err(|_| FsError::CreateUnverified)?;
            if (st.mode & S_IFMT) != S_IFREG {
                return Err(FsError::CreateUnverified);
            }
            want_ino = st.inode();
            if fsync_dir_or_path(ctx.dir_fd).is_err() {
                ctx.dir_sync_warn = true;
            }
            fd
        };

        let verified = self.verify_target_under_root(
            target_rel,
            if a.make_dir { S_IFDIR } else { S_IFREG },
            &want_ino,
        );
        drop(leaf_fd);
        drop(owned_cur);
        if verified {
            Ok(ctx.dir_sync_warn as u8)
        } else {
            Err(FsError::CreateUnverified)
        }
    }

    /// Publishes an exact-`0600` durably synced `.trashinfo` file into `ctx.info_fd` via
    /// anonymous `O_TMPFILE` + `linkat` (falling back to `O_CREAT | O_EXCL | O_NOFOLLOW` if
    /// `O_TMPFILE` is unavailable). NEVER calls `unlinkat` in shared `Trash/info`.
    #[inline(never)]
    fn publish_trashinfo(
        &self,
        ctx: &TrashCtx<'_>,
        info_name: &[u8],
        published: &mut bool,
    ) -> Result<Option<(OwnedFd, InodeId)>, FsError> {
        match openat2_contained(ctx.info_fd, b".", O_WRONLY | O_TMPFILE | O_CLOEXEC, 0o600) {
            Ok(raw_fd) => {
                let fd = OwnedFd::new(raw_fd);
                write_all(fd.raw(), ctx.info_bytes).map_err(map_errno)?;
                sys_fchmod(fd.raw(), 0o600).map_err(map_errno)?;
                let mut info_st = FileId::zeroed();
                statx_require_mnt(fd.raw(), self.mnt_id_flag, &mut info_st)?;
                if (info_st.mode & S_IFMT) != S_IFREG
                    || info_st.uid != sys_geteuid()
                    || (info_st.mode & 0o777) != 0o600
                    || info_st.pin.mnt_id != self.mnt_id
                    || info_st.nlink != 0
                {
                    return Err(FsError::TrashUnverified);
                }
                sys_fsync(fd.raw()).map_err(map_errno)?;
                let info_ino = info_st.inode();
                let mut pbuf = [0u8; 32];
                let proc_tmp = format_proc_fd(fd.raw(), &mut pbuf);
                match sys_linkat(
                    AT_FDCWD,
                    proc_tmp,
                    ctx.info_fd,
                    info_name,
                    AT_SYMLINK_FOLLOW,
                ) {
                    Ok(()) => *published = true,
                    Err(EEXIST) => return Ok(None), // Anonymous O_TMPFILE drops cleanly; ZERO unlinkat!
                    Err(e) => return Err(map_errno(e)),
                }
                // `.trashinfo` is already visible; dir-sync failure returns TrashUnverified with slot.
                sys_fsync(ctx.info_fd).map_err(|_| FsError::TrashUnverified)?;
                Ok(Some((fd, info_ino)))
            }
            Err(EOPNOTSUPP | EISDIR | ENOENT | EINVAL) => {
                // Fallback without O_TMPFILE: O_CREAT|O_EXCL|O_NOFOLLOW, ALSO with ZERO unlinkat!
                let fd = match openat2_contained(
                    ctx.info_fd,
                    info_name,
                    O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                    0o600,
                ) {
                    Ok(raw) => {
                        *published = true;
                        OwnedFd::new(raw)
                    }
                    Err(EEXIST) => return Ok(None),
                    Err(e) => return Err(map_errno(e)),
                };
                if sys_fchmod(fd.raw(), 0o600).is_err() {
                    return Err(FsError::TrashUnverified);
                }
                let mut info_st = FileId::zeroed();
                if statx_require_mnt(fd.raw(), self.mnt_id_flag, &mut info_st).is_err()
                    || (info_st.mode & S_IFMT) != S_IFREG
                    || info_st.uid != sys_geteuid()
                    || (info_st.mode & 0o777) != 0o600
                    || info_st.pin.mnt_id != self.mnt_id
                {
                    return Err(FsError::TrashUnverified);
                }
                let info_ino = info_st.inode();
                write_all(fd.raw(), ctx.info_bytes)
                    .and_then(|()| sys_fsync(fd.raw()))
                    .and_then(|()| sys_fsync(ctx.info_fd))
                    .map_err(|_| FsError::TrashUnverified)?;
                Ok(Some((fd, info_ino)))
            }
            Err(e) => Err(map_errno(e)),
        }
    }

    #[inline(never)]
    fn try_trash_slot(
        &self,
        ctx: &mut TrashCtx<'_>,
        item_name: &[u8],
        info_name: &[u8],
        published: &mut bool,
    ) -> Result<Option<u8>, FsError> {
        // Pre-check `files/<item_name>` BEFORE publishing any `.trashinfo` so normal slot
        // collisions create ZERO `.trashinfo` entries!
        if path_exists_at(ctx.files_fd, item_name)? {
            return Ok(None);
        }

        // Publish & durably fsync `.trashinfo` + `Trash/info` BEFORE moving payload; keep
        // `info_file_fd` open across the move and NEVER unlink in shared `Trash/info`!
        let Some((info_file_fd, info_ino)) = self.publish_trashinfo(ctx, info_name, published)?
        else {
            return Ok(None);
        };

        // Re-verify source parent containment and source inode right before direct move.
        if self
            .verify_parent_contained(ctx.parent_rel, &ctx.pin.parent_id)
            .is_err()
            || !open_path_matches_inode(
                ctx.pin.parent_fd.raw(),
                ctx.leaf,
                self.mnt_id_flag,
                &ctx.pin.item_id,
            )
        {
            return Err(FsError::ChangedOnDisk);
        }

        match sys_renameat2(
            ctx.pin.parent_fd.raw(),
            ctx.leaf,
            ctx.files_fd,
            item_name,
            RENAME_NOREPLACE,
        ) {
            Ok(()) => {
                // Verify payload, metadata, `Trash/files`, `Trash/info`, `trash_fd`,
                // root containment, AND `parent_canon` binding while `info_file_fd` & `pin.item_fd`
                // remain OPEN! On mismatch, retain both `.trashinfo` & `files/<slot>` untouched.
                let checks: [(i32, &[u8], &InodeId); 4] = [
                    (ctx.files_fd, item_name, &ctx.pin.item_id),
                    (ctx.info_fd, info_name, &info_ino),
                    (ctx.trash_fd, b"files", &ctx.files_ino),
                    (ctx.trash_fd, b"info", &ctx.info_ino),
                ];
                let all_ok = checks
                    .iter()
                    .all(|&(d, n, id)| open_path_matches_inode(d, n, self.mnt_id_flag, id))
                    && self.fd_matches_inode(ctx.trash_fd, &ctx.trash_ino)
                    && self
                        .verify_parent_contained(ctx.parent_rel, &ctx.pin.parent_id)
                        .is_ok()
                    && stat_no_symlinks_matches(
                        ctx.parent_canon,
                        self.mnt_id_flag,
                        &ctx.parent_pin,
                    );
                let mut dir_sync_warn = false;
                for fd in [
                    ctx.pin.parent_fd.raw(),
                    ctx.files_fd,
                    ctx.info_fd,
                    ctx.trash_fd,
                ] {
                    dir_sync_warn |= sys_fsync(fd).is_err();
                }
                drop(info_file_fd);
                if all_ok {
                    Ok(Some(dir_sync_warn as u8))
                } else {
                    Err(FsError::TrashUnverified)
                }
            }
            Err(EEXIST) => {
                // Another Trash client claimed `files/<item_name>` AFTER we published
                // `.trashinfo` for `item_name`. STOP immediately (never leave an orphan `Path=`
                // beside their payload and retry another slot!), preserve both entries, fail closed!
                drop(info_file_fd);
                Err(FsError::TrashUnverified)
            }
            Err(ENOENT) => Err(FsError::ChangedOnDisk),
            Err(EXDEV) => Err(FsError::CrossDevice),
            Err(EINVAL) => Err(FsError::TrashInside),
            Err(ENOSYS | EOPNOTSUPP) => Err(FsError::ExchangeUnsupported),
            Err(e) => Err(map_errno(e)),
        }
    }

    #[inline(never)]
    fn exec_trash_op(
        &self,
        parent_rel: &[u8],
        a: &mut TrashArgs<'_>,
        r: &mut crate::sys::WorkerReply,
    ) -> Result<u8, FsError> {
        // Establish exact 0700 creation mode inside this isolated Landlock worker.
        let _ = sys_umask(0o077);

        let mut st = FileId::zeroed();
        self.verify_pinned_parent_and_item(parent_rel, a.pin, a.leaf, &mut st)?;
        let ftype = st.mode & S_IFMT;
        if ftype != S_IFREG && ftype != S_IFDIR && ftype != S_IFLNK {
            return Err(FsError::NotRegularFile);
        }
        if !self.fd_matches_inode(a.trash_fd, &a.trash_ino) {
            return Err(FsError::TrashUnverified);
        }

        let mut files_ino = a.trash_ino;
        let mut info_ino = a.trash_ino;
        let trash_pin = a.trash_ino;
        let mut open_subdir = |name: &[u8], ino: &mut InodeId| {
            open_private_subdir_at(
                a.trash_fd,
                a.exp_trash,
                &trash_pin,
                name,
                self.mnt_id_flag,
                &a.pin.parent_id,
                a.tmp_buf,
                a.abs_buf,
                ino,
            )
        };
        let files_fd = open_subdir(b"files", &mut files_ino)?;
        let info_fd = open_subdir(b"info", &mut info_ino)?;

        // Resolve & verify live `parent_canon` + `abs_path` INSIDE the Trash worker
        // immediately before formatting `.trashinfo`, and propagate `CLOCK_REALTIME` errors!
        let mut parent_pin = PinIdentity::ZERO;
        let (parent_canon_len, abs_len) = self
            .resolve_pinned_parent_and_abs(
                a.pin,
                a.leaf,
                a.parent_buf,
                a.abs_buf,
                a.tmp_buf,
                &mut parent_pin,
            )
            .map_err(|e| match e {
                CopyResolveErr::TooLarge => FsError::InvalidPath,
                CopyResolveErr::Fs(f) => f,
            })?;
        let abs_path = crate::checked_prefix(a.abs_buf, abs_len);
        if paths_overlap(abs_path, a.exp_trash) || paths_overlap(abs_path, a.trash_canon) {
            return Err(FsError::TrashInside);
        }
        let now_secs = sys_clock_gettime_realtime().map_err(map_errno)?;
        let info_len =
            format_trashinfo(abs_path, now_secs, a.info_buf).ok_or(FsError::InvalidPath)?;

        let mut ctx = TrashCtx {
            parent_rel,
            parent_canon: crate::checked_prefix(a.parent_buf, parent_canon_len),
            parent_pin,
            pin: a.pin,
            trash_fd: a.trash_fd,
            trash_ino: a.trash_ino,
            files_fd: files_fd.raw(),
            files_ino,
            info_fd: info_fd.raw(),
            info_ino,
            leaf: a.leaf,
            info_bytes: crate::checked_prefix(a.info_buf, info_len),
        };

        let base = trash_base_name(a.leaf);
        let mut name_arr = [0u8; 256];
        let name_buf: &mut [u8] = &mut name_arr;
        let mut nbuf = [0u8; 20];
        let base_len = frn0::copy_trunc(name_buf, base);

        for n in 1u32..=10_000 {
            let (ilen, flen) = {
                let mut c = frn0::BufCursor::new(&mut name_buf[base_len..], 255 - base_len);
                if n > 1 {
                    c.push(b".");
                    c.push(frn0::u64_to_dec(n as u64, &mut nbuf));
                }
                let i = base_len + c.pos();
                c.push(b".trashinfo");
                (i, base_len + c.pos())
            };
            let mut published = false;
            let slot_res = self.try_trash_slot(
                &mut ctx,
                crate::checked_prefix(name_buf, ilen),
                crate::checked_prefix(name_buf, flen),
                &mut published,
            );
            if published {
                // Record the sanitized slot as soon as `.trashinfo` is
                // visible, on BOTH success (for parent final-binding check) AND post-pub errors!
                let dlen = sanitize_detail_bytes(crate::checked_prefix(name_buf, ilen), &mut r.detail);
                r.detail_len = dlen as u8;
            }
            match slot_res {
                Ok(Some(flags)) => return Ok(flags),
                Ok(None) => {}
                Err(e) => return Err(e),
            }
        }
        Err(FsError::AlreadyExists)
    }
}

struct TrashCtx<'a> {
    parent_rel: &'a [u8],
    parent_canon: &'a [u8],
    parent_pin: PinIdentity,
    pin: &'a PinnedItem,
    trash_fd: i32,
    trash_ino: InodeId,
    files_fd: i32,
    files_ino: InodeId,
    info_fd: i32,
    info_ino: InodeId,
    leaf: &'a [u8],
    info_bytes: &'a [u8],
}

#[inline(never)]
fn path_exists_at(dirfd: i32, name: &[u8]) -> Result<bool, FsError> {
    match sys_openat(dirfd, name, O_PATH | O_NOFOLLOW | O_CLOEXEC, 0) {
        Ok(fd) => {
            let _ = sys_close(fd);
            Ok(true)
        }
        Err(ENOENT) => Ok(false),
        Err(e) => Err(map_errno(e)),
    }
}

#[inline(never)]
fn resolve_live_fd_abs(
    fd: i32,
    mnt_id_flag: u32,
    expected_mnt_id: u64,
    out: &mut [u8],
    st_out: &mut FileId,
) -> Result<usize, FsError> {
    statx_require_mnt(fd, mnt_id_flag, st_out)?;
    if st_out.pin.mnt_id != expected_mnt_id {
        return Err(FsError::MountMismatch);
    }
    let len = readlink_proc_fd(fd, out)?;
    if len > MAX_PATH_BYTES {
        return Err(FsError::InvalidPath);
    }
    if !stat_no_symlinks_matches(crate::checked_prefix(out, len), mnt_id_flag, &st_out.pin) {
        return Err(FsError::ParentMoved);
    }
    Ok(len)
}

#[inline(never)]
fn open_path_matches_inode(dir_fd: i32, name: &[u8], mnt_id_flag: u32, want: &InodeId) -> bool {
    let Ok(raw) = openat2_contained(dir_fd, name, O_PATH | O_NOFOLLOW | O_CLOEXEC, 0) else {
        return false;
    };
    let fd = OwnedFd::new(raw);
    let mut st = FileId::zeroed();
    statx_require_mnt(fd.raw(), mnt_id_flag, &mut st).is_ok() && st.matches_inode(want)
}

#[inline(never)]
fn check_trusted_ancestor(
    fd: i32,
    mnt_id_flag: u32,
    euid: u32,
    sync_if_writable: bool,
) -> Result<(), FsError> {
    let mut st = FileId::zeroed();
    statx_require_mnt(fd, mnt_id_flag, &mut st)?;
    if (st.mode & S_IFMT) != S_IFDIR {
        return Err(FsError::NotDirectory);
    }
    if !is_trusted_trash_ancestor(st.uid, euid, st.mode) {
        return Err(FsError::TrashUntrusted);
    }
    // Any euid-owned owner-writable directory along the XDG chain could have had a
    // child created during a prior interrupted/failed bootstrap. Enforce durability on every
    // walk so retries cannot bypass a failed `fsync` (e.g. `0o300` ancestor), while pre-existing
    // non-writable `0o111` search-only grandparents remain cleanly allowed.
    if sync_if_writable && st.uid == euid && (st.mode & 0o200) != 0 {
        fsync_dir_or_path(fd).map_err(map_errno)?;
    }
    Ok(())
}

/// Walks normalized absolute `dir_path` component-by-component from `/` using
/// `O_PATH | O_DIRECTORY | O_CLOEXEC` with `RESOLVE_NO_SYMLINKS`.
/// Refuses non-sticky group-/world-writable or third-user-owned ancestors along the entire chain,
/// enforces durability on owner-writable ancestors, and refuses symlinks, `.`/`..`, bare `/`,
/// or `> max_missing` trailing missing directories.
/// Returns `(deepest_existing_fd, walked_end_offset_in_dir_path, missing_count)`.
#[inline(never)]
fn walk_dir_no_symlinks(
    dir_path: &[u8],
    max_missing: usize,
    mnt_id_flag: u32,
) -> Result<(OwnedFd, usize, usize), FsError> {
    if dir_path.len() < 2 || dir_path[0] != b'/' {
        return Err(FsError::TrashUntrusted);
    }
    let euid = sys_geteuid();
    let mut cur = OwnedFd::new(
        sys_openat(AT_FDCWD, b"/", O_PATH | O_DIRECTORY | O_CLOEXEC, 0).map_err(map_errno)?,
    );
    check_trusted_ancestor(cur.raw(), mnt_id_flag, euid, false)?;
    let how = OpenHow {
        flags: O_PATH | O_DIRECTORY | O_CLOEXEC,
        mode: 0,
        resolve: RESOLVE_NO_SYMLINKS,
    };
    let mut i = 0usize;
    let mut walked_end = 0usize;
    while let Some((_, comp)) = next_path_comp(dir_path, &mut i) {
        if comp == b"." || comp == b".." || comp.len() > 255 {
            return Err(FsError::TrashUntrusted);
        }
        match sys_openat2(cur.raw(), comp, &how) {
            Ok(next_fd) => {
                cur = OwnedFd::new(next_fd);
                check_trusted_ancestor(cur.raw(), mnt_id_flag, euid, true)?;
                walked_end = i;
            }
            Err(ENOENT) => {
                let mut missing = 1usize;
                let mut j = i;
                while let Some((_, c)) = next_path_comp(dir_path, &mut j) {
                    if c == b"." || c == b".." || c.len() > 255 {
                        return Err(FsError::TrashUntrusted);
                    }
                    missing += 1;
                }
                if walked_end == 0 || missing > max_missing {
                    return Err(FsError::TrashUntrusted);
                }
                return Ok((cur, walked_end, missing));
            }
            Err(e) => return Err(map_errno(e)),
        }
    }
    if walked_end == 0 {
        return Err(FsError::TrashUntrusted);
    }
    Ok((cur, walked_end, 0))
}

#[inline(never)]
fn append_clean_rel(base: &[u8], tail: &[u8], out: &mut [u8]) -> Option<usize> {
    let mut c = frn0::BufCursor::new(out, MAX_PATH_BYTES);
    if base != b"/" {
        c.push(base);
    }
    let mut i = 0usize;
    while let Some((_, comp)) = next_path_comp(tail, &mut i) {
        c.push(b"/");
        c.push(comp);
    }
    if c.pos() == 0 {
        c.push(b"/");
    }
    c.finish()
}

#[inline(never)]
fn check_owned_dir_mount(
    fd: i32,
    mnt_id_flag: u32,
    src_parent: &InodeId,
    st: &mut FileId,
) -> Result<(), FsError> {
    statx_require_mnt(fd, mnt_id_flag, st)?;
    if (st.mode & S_IFMT) != S_IFDIR {
        return Err(FsError::NotDirectory);
    }
    if st.pin.mnt_id != src_parent.mnt_id
        || st.pin.dev_major != src_parent.dev_major
        || st.pin.dev_minor != src_parent.dev_minor
    {
        return Err(FsError::CrossDevice);
    }
    if st.uid != sys_geteuid() {
        return Err(FsError::TrashUntrusted);
    }
    Ok(())
}

/// Validates a pinned directory `fd` against owner, mount/device, trusted permissions,
/// the EXPECTED literal path (blocking moved ancestors), and its live `/proc/self/fd` path.
#[inline(never)]
fn verify_live_expected_dir(
    fd: i32,
    expected_literal_path: &[u8],
    mnt_id_flag: u32,
    src_parent: &InodeId,
    canon_out: &mut [u8],
    st: &mut FileId,
) -> Result<usize, FsError> {
    check_owned_dir_mount(fd, mnt_id_flag, src_parent, st)?;
    if !is_trusted_trash_ancestor(st.uid, sys_geteuid(), st.mode) {
        return Err(FsError::TrashUntrusted);
    }
    let pin = &st.pin;
    if !stat_no_symlinks_matches(expected_literal_path, mnt_id_flag, pin) {
        return Err(FsError::TrashUntrusted);
    }
    let len = readlink_proc_fd(fd, canon_out)?;
    if !stat_no_symlinks_matches(crate::checked_prefix(canon_out, len), mnt_id_flag, pin) {
        return Err(FsError::TrashUntrusted);
    }
    Ok(len)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SymlinkOverlap {
    Disjoint,
    Overlaps,
    Unresolved,
}

#[inline(never)]
fn check_trash_overlap(
    abs_path: &[u8],
    is_symlink: bool,
    parent_fd: i32,
    parent_canon: &[u8],
    leaf: &[u8],
    trash_dir: &[u8],
    trash_canon: &[u8],
    mnt_id_flag: u32,
    tmp1: &mut [u8],
    tmp2: &mut [u8],
) -> Result<(), FsError> {
    if paths_overlap(abs_path, trash_dir) || paths_overlap(abs_path, trash_canon) {
        return Err(FsError::TrashInside);
    }
    if is_symlink {
        match symlink_overlaps_trash(
            parent_fd,
            parent_canon,
            leaf,
            trash_dir,
            trash_canon,
            mnt_id_flag,
            tmp1,
            tmp2,
        ) {
            SymlinkOverlap::Disjoint => {}
            SymlinkOverlap::Overlaps | SymlinkOverlap::Unresolved => {
                return Err(FsError::TrashInside);
            }
        }
    }
    Ok(())
}

/// Resolves a dangling symlink target (`raw_target`) component-by-component in exact kernel
/// order using `openat2(RESOLVE_NO_SYMLINKS)` directly from pinned descriptors:
/// - Relative targets start from the pinned `parent_fd` (NEVER restarting from saved `parent_canon`).
/// - `..` resolves directly from the current open directory FD (`openat2(cur_fd, "..", ...)`).
/// - Never collapses `comp/..` lexically before confirming `comp` is an existing non-symlink dir.
/// - Validates the live `/proc/self/fd/<cur_fd>` prefix with `stat_no_symlinks_matches` before
///   and after appending the missing suffix so renamed/deleted ancestors fail closed (`None`).
#[inline(never)]
fn resolve_dangling_target_no_symlinks(
    parent_fd: i32,
    raw_target: &[u8],
    mnt_id_flag: u32,
    out: &mut [u8],
) -> Option<usize> {
    if raw_target.is_empty() {
        return None;
    }
    let cap = out.len().min(MAX_PATH_BYTES);
    let mut owned_cur = if raw_target[0] == b'/' {
        OwnedFd::new(sys_openat(AT_FDCWD, b"/", O_PATH | O_DIRECTORY | O_CLOEXEC, 0).ok()?)
    } else {
        OwnedFd::new(-1)
    };
    let mut cur_fd = if raw_target[0] == b'/' {
        owned_cur.raw()
    } else {
        parent_fd
    };
    let mut cur_st = FileId::zeroed();
    if statx_require_mnt(cur_fd, mnt_id_flag, &mut cur_st).is_err()
        || (cur_st.mode & S_IFMT) != S_IFDIR
    {
        return None;
    }
    let step_how = OpenHow {
        flags: O_PATH | O_CLOEXEC,
        mode: 0,
        resolve: RESOLVE_NO_SYMLINKS,
    };
    let dir_how = OpenHow {
        flags: O_PATH | O_DIRECTORY | O_CLOEXEC,
        mode: 0,
        resolve: RESOLVE_NO_SYMLINKS,
    };
    let mut pos = 0usize;
    let mut prefix_len = 0usize;
    let mut prefix_pin = PinIdentity::ZERO;
    let mut missing = false;
    let mut i = 0usize;
    while let Some((_, comp)) = next_path_comp(raw_target, &mut i) {
        if comp == b"." {
            if !missing {
                let mut st = FileId::zeroed();
                if statx_require_mnt(cur_fd, mnt_id_flag, &mut st).is_err()
                    || (st.mode & S_IFMT) != S_IFDIR
                {
                    return None;
                }
            }
            continue;
        }
        if comp == b".." {
            // Never collapse `..` after an unverified/missing component or
            // non-directory; step directly from the pinned `cur_fd` without `AT_FDCWD` path lookup!
            if missing {
                return None;
            }
            let mut st = FileId::zeroed();
            if statx_require_mnt(cur_fd, mnt_id_flag, &mut st).is_err()
                || (st.mode & S_IFMT) != S_IFDIR
            {
                return None;
            }
            let up_raw = sys_openat2(cur_fd, b"..", &dir_how).ok()?;
            owned_cur = OwnedFd::new(up_raw);
            cur_fd = owned_cur.raw();
            continue;
        }
        if comp.len() > 255 {
            return None;
        }
        if !missing {
            match sys_openat2(cur_fd, comp, &step_how) {
                Ok(next_fd) => {
                    owned_cur = OwnedFd::new(next_fd);
                    cur_fd = owned_cur.raw();
                    continue;
                }
                Err(ENOENT) => {
                    // First missing component: capture and verify the LIVE canonical path of the
                    // pinned `cur_fd` before assembling the non-existent tail!
                    let mut st = FileId::zeroed();
                    if statx_require_mnt(cur_fd, mnt_id_flag, &mut st).is_err()
                        || (st.mode & S_IFMT) != S_IFDIR
                    {
                        return None;
                    }
                    let plen = readlink_proc_fd(cur_fd, out).ok()?;
                    let pin = st.inode();
                    if plen == 0
                        || plen > cap
                        || !stat_no_symlinks_matches(crate::checked_prefix(out, plen), mnt_id_flag, &pin)
                    {
                        return None;
                    }
                    prefix_len = plen;
                    prefix_pin = pin;
                    pos = if crate::checked_prefix(out, plen) == b"/" { 0 } else { plen };
                    missing = true;
                }
                Err(_) => return None, // ELOOP (symlink before `..` or suffix!), ENOTDIR, EACCES
            }
        }
        let need = pos.checked_add(1)?.checked_add(comp.len())?;
        if need > cap {
            return None;
        }
        out[pos] = b'/';
        pos += 1;
        frn0::copy_trunc(&mut out[pos..need], comp);
        pos = need;
    }
    if !missing || prefix_len == 0 {
        return None;
    }
    // Re-validate the live pinned prefix right before declaring a resolved dangling target.
    if !stat_no_symlinks_matches(crate::checked_prefix(out, prefix_len), mnt_id_flag, &prefix_pin) {
        return None;
    }
    let _ = &owned_cur;
    Some(pos)
}

/// Checks if a selected symlink resolves to (or targets — including relative and dangling
/// `..` paths walked in kernel order) Trash or anything inside/above it.
/// Distinguishes `Unresolved` from `Disjoint` so callers fail closed BEFORE Trash bootstrap!
#[inline(never)]
fn symlink_overlaps_trash(
    parent_fd: i32,
    parent_canon: &[u8],
    leaf: &[u8],
    trash_dir: &[u8],
    trash_canon: &[u8],
    mnt_id_flag: u32,
    buf1: &mut [u8],
    buf2: &mut [u8],
) -> SymlinkOverlap {
    let Ok(raw_len) = sys_readlinkat(parent_fd, leaf, buf1) else {
        return SymlinkOverlap::Unresolved;
    };
    if raw_len == 0 || raw_len >= buf1.len() {
        return SymlinkOverlap::Unresolved;
    }
    let raw_target = crate::checked_prefix(buf1, raw_len);
    let Some(lex_len) = resolve_lexical_target(parent_canon, raw_target, buf2) else {
        return SymlinkOverlap::Unresolved;
    };
    if paths_overlap(crate::checked_prefix(buf2, lex_len), trash_dir) || paths_overlap(crate::checked_prefix(buf2, lex_len), trash_canon) {
        return SymlinkOverlap::Overlaps;
    }

    match sys_openat(parent_fd, leaf, O_PATH | O_CLOEXEC, 0) {
        Ok(raw) => {
            let fd = OwnedFd::new(raw);
            match readlink_proc_fd(fd.raw(), buf2) {
                Ok(n) => {
                    if paths_overlap(crate::checked_prefix(buf2, n), trash_dir)
                        || paths_overlap(crate::checked_prefix(buf2, n), trash_canon)
                    {
                        SymlinkOverlap::Overlaps
                    } else {
                        SymlinkOverlap::Disjoint
                    }
                }
                Err(_) => SymlinkOverlap::Unresolved,
            }
        }
        Err(ENOENT) => {
            // Walk raw target components in kernel order directly from
            // pinned descriptors without collapsing `..` across symlinks or using `AT_FDCWD`!
            let Some(dlen) =
                resolve_dangling_target_no_symlinks(parent_fd, raw_target, mnt_id_flag, buf2)
            else {
                return SymlinkOverlap::Unresolved;
            };
            if paths_overlap(crate::checked_prefix(buf2, dlen), trash_dir) || paths_overlap(crate::checked_prefix(buf2, dlen), trash_canon)
            {
                SymlinkOverlap::Overlaps
            } else {
                SymlinkOverlap::Disjoint
            }
        }
        Err(_) => SymlinkOverlap::Unresolved,
    }
}

#[inline(never)]
fn reopen_directory(fd: i32) -> Result<i32, i32> {
    let mut path = [0u8; 32];
    sys_openat(
        AT_FDCWD,
        format_proc_fd(fd, &mut path),
        O_RDONLY | O_DIRECTORY | O_CLOEXEC,
        0,
    )
}

/// Durably `fsync`s a directory FD (whether `O_RDONLY` or `O_PATH`, reopening `/proc/self/fd`
/// if `fsync` returns `EBADF`) and ALWAYS propagates reopen or `fsync` errors.
#[inline(never)]
fn fsync_dir_or_path(dir_fd: i32) -> Result<(), i32> {
    match sys_fsync(dir_fd) {
        Ok(()) => Ok(()),
        Err(EBADF) => {
            let ro = reopen_directory(dir_fd)?;
            let res = sys_fsync(ro);
            let _ = sys_close(ro);
            res
        }
        Err(e) => Err(e),
    }
}

#[inline(never)]
fn exec_bootstrap_trash(
    base_fd: i32,
    base_ino: &InodeId,
    exp_base: &[u8],
    exp_trash: &[u8],
    tail: &[u8],
    mnt_id_flag: u32,
    src_parent: &InodeId,
    canon_scratch: &mut [u8],
    anchor_id_out: &mut FileId,
    trash_pin_out: &mut PinIdentity,
) -> Result<u8, FsError> {
    // Set umask 0077 inside isolated Landlock worker; Linux umask(2) never fails.
    let _ = sys_umask(0o077);
    let mut prev_st = FileId::zeroed();
    // Re-verify expected literal binding of `base_fd` INSIDE the worker right before `mkdirat`.
    let _ = verify_live_expected_dir(
        base_fd,
        exp_base,
        mnt_id_flag,
        src_parent,
        canon_scratch,
        &mut prev_st,
    )?;
    if !prev_st.matches_inode(base_ino) {
        return Err(FsError::TrashUntrusted);
    }

    let mut cur_owned = OwnedFd::new(-1);
    let mut cur_fd = base_fd;
    let mut parent_end = exp_base.len();
    let mut i = 0usize;
    let mut saw_last = false;
    while let Some((_, comp)) = next_path_comp(tail, &mut i) {
        let is_last = tail[i..].iter().all(|&b| b == b'/');
        let child_end = parent_end + 1 + comp.len();
        if child_end > exp_trash.len() || &exp_trash[parent_end + 1..child_end] != comp {
            return Err(FsError::TrashUnverified);
        }
        if !prev_st.matches_path(crate::checked_prefix(exp_trash, parent_end), mnt_id_flag) {
            return Err(FsError::TrashUntrusted);
        }
        let created = match sys_mkdirat(cur_fd, comp, 0o700) {
            Ok(()) => true,
            Err(EEXIST) => false,
            Err(e) => return Err(map_errno(e)),
        };
        let next_fd = OwnedFd::new(
            openat2_contained(
                cur_fd,
                comp,
                O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                0,
            )
            .map_err(map_errno)?,
        );
        let mut st = FileId::zeroed();
        check_owned_dir_mount(next_fd.raw(), mnt_id_flag, src_parent, &mut st)?;
        if !is_trusted_trash_ancestor(st.uid, sys_geteuid(), st.mode)
            || !st.matches_path(crate::checked_prefix(exp_trash, child_end), mnt_id_flag)
        {
            return Err(FsError::TrashUntrusted);
        }
        // If a default POSIX ACL, setgid inheritance (`2700`), or existing
        // dir left mode != exact `0o0700` (including `000`), repair via pinned `O_PATH` descriptor!
        if (created || is_last) && (st.mode & 0o7777) != 0o700 {
            if !verify_trash_binding(
                cur_fd,
                &prev_st.pin,
                mnt_id_flag,
                crate::checked_prefix(exp_trash, parent_end),
                crate::checked_prefix(exp_trash, child_end),
                &st.pin,
            ) {
                return Err(FsError::TrashUntrusted);
            }
            verify_and_tighten_private_opath(next_fd.raw(), mnt_id_flag, src_parent, &mut st)?;
        }
        // STRICT durability sync for EVERY walked/mutated bootstrap dir.
        fsync_dir_or_path(cur_fd).map_err(map_errno)?;
        if is_last {
            fsync_dir_or_path(next_fd.raw()).map_err(map_errno)?;
            *anchor_id_out = prev_st;
            *trash_pin_out = st.inode();
            saw_last = true;
        }
        prev_st = st;
        parent_end = child_end;
        cur_fd = next_fd.raw();
        cur_owned = next_fd;
    }
    let _ = &cur_owned;
    if saw_last {
        Ok(0)
    } else {
        Err(FsError::TrashUnverified)
    }
}

/// Callers construct or validate `exp_child` as `exp_parent`, a slash and one component.
#[inline(never)]
fn verify_trash_binding(
    parent_fd: i32,
    parent_pin: &PinIdentity,
    mnt_id_flag: u32,
    exp_parent: &[u8],
    exp_child: &[u8],
    child_pin: &PinIdentity,
) -> bool {
    let Some(name) = exp_child.get(exp_parent.len() + 1..) else {
        return false;
    };
    stat_no_symlinks_matches(exp_parent, mnt_id_flag, parent_pin)
        && open_path_matches_inode(parent_fd, name, mnt_id_flag, child_pin)
        && stat_no_symlinks_matches(exp_child, mnt_id_flag, child_pin)
}

/// Verifies ownership/mount on a pinned `O_PATH` directory descriptor and repairs its mode to
/// exact `0o0700` (`mode & 0o7777`, clearing setuid/setgid/sticky bits too) directly through
/// `/proc/self/fd/<opath_fd>` (works on `0o000` dirs BEFORE reopening `O_RDONLY`).
#[inline(never)]
fn verify_and_tighten_private_opath(
    opath_fd: i32,
    mnt_id_flag: u32,
    src_parent: &InodeId,
    st: &mut FileId,
) -> Result<(), FsError> {
    check_owned_dir_mount(opath_fd, mnt_id_flag, src_parent, st)?;
    if (st.mode & 0o7777) != 0o700 {
        sys_fchmod_opath(opath_fd, 0o700).map_err(|_| FsError::TrashUntrusted)?;
        check_owned_dir_mount(opath_fd, mnt_id_flag, src_parent, st)?;
        if (st.mode & 0o7777) != 0o700 {
            return Err(FsError::TrashUntrusted);
        }
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn open_private_subdir_at(
    parent_fd: i32,
    exp_parent: &[u8],
    parent_pin: &PinIdentity,
    name: &[u8],
    mnt_id_flag: u32,
    src_parent: &InodeId,
    canon_scratch: &mut [u8],
    child_path_buf: &mut [u8],
    out_ino: &mut InodeId,
) -> Result<OwnedFd, FsError> {
    let child_len = join_abs(exp_parent, name, child_path_buf).ok_or(FsError::InvalidPath)?;
    let exp_child = crate::checked_prefix(child_path_buf, child_len);
    // Verify live literal binding of `parent_fd` IMMEDIATELY before EACH `mkdirat`.
    private_binding(parent_fd, exp_parent, mnt_id_flag, src_parent, canon_scratch, parent_pin)?;

    let created = match sys_mkdirat(parent_fd, name, 0o700) {
        Ok(()) => true,
        Err(EEXIST) => false,
        Err(e) => return Err(map_errno(e)),
    };
    let pfd = OwnedFd::new(
        openat2_contained(
            parent_fd,
            name,
            O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
            0,
        )
        .map_err(map_errno)?,
    );
    let mut st = FileId::zeroed();
    check_owned_dir_mount(pfd.raw(), mnt_id_flag, src_parent, &mut st)?;
    if !created && !is_trusted_trash_ancestor(st.uid, sys_geteuid(), st.mode) {
        return Err(FsError::TrashUntrusted);
    }
    let ino = st.inode();
    // Repair `000`/non-`0o0700` mode via pinned `O_PATH` descriptor
    // BEFORE opening `O_RDONLY`, after verifying BOTH parent and child literal bindings!
    if (st.mode & 0o7777) != 0o700 {
        if !verify_trash_binding(
            parent_fd,
            parent_pin,
            mnt_id_flag,
            exp_parent,
            exp_child,
            &ino,
        ) {
            return Err(FsError::TrashUntrusted);
        }
        verify_and_tighten_private_opath(pfd.raw(), mnt_id_flag, src_parent, &mut st)?;
    }
    let fd = OwnedFd::new(reopen_directory(pfd.raw()).map_err(map_errno)?);
    private_binding(fd.raw(), exp_child, mnt_id_flag, src_parent, canon_scratch, &ino)?;
    if !open_path_matches_inode(parent_fd, name, mnt_id_flag, &ino)
        || !stat_no_symlinks_matches(exp_parent, mnt_id_flag, parent_pin)
    {
        return Err(FsError::TrashUntrusted);
    }
    // Always durably sync BOTH parent (`Trash`) and child (`files`/`info`) even on retries.
    sys_fsync(parent_fd).map_err(map_errno)?;
    sys_fsync(fd.raw()).map_err(map_errno)?;
    *out_ino = ino;
    Ok(fd)
}

#[inline(never)]
fn private_binding(fd: i32, path: &[u8], flag: u32, src: &InodeId, scratch: &mut [u8], expected: &PinIdentity) -> Result<(), FsError> {
    let mut st = FileId::zeroed();
    verify_live_expected_dir(fd, path, flag, src, scratch, &mut st)?;
    if st.pin != *expected || (st.mode & 0o7777) != 0o700 {
        return Err(FsError::TrashUntrusted);
    }
    Ok(())
}

struct CreateCtx<'a> {
    dir_fd: i32,
    dir_rel: &'a [u8],
    dir_ino: InodeId,
    dir_sync_warn: bool,
}

struct RenameArgs<'a> {
    pin: &'a PinnedItem,
    old_name: &'a [u8],
    new_name: &'a [u8],
    open_file_id: Option<&'a FileId>,
}

struct CreateArgs<'a> {
    pinned_dir_fd: i32,
    expected_dir: &'a InodeId,
    rel_tail: &'a [u8],
    make_dir: bool,
}

struct TrashArgs<'a> {
    pin: &'a PinnedItem,
    trash_fd: i32,
    trash_ino: InodeId,
    leaf: &'a [u8],
    exp_trash: &'a [u8],
    trash_canon: &'a [u8],
    parent_buf: &'a mut [u8],
    abs_buf: &'a mut [u8],
    tmp_buf: &'a mut [u8],
    info_buf: &'a mut [u8],
}

enum WorkerOp<'a, 'b> {
    Save {
        rel_path: &'a [u8],
        is_new: bool,
        expected: &'a FileId,
        orig_bytes: &'a [u8],
        data: &'a [u8],
        xattr_scratch: &'a mut [u8],
        xattr_snap: &'a mut [u8],
    },
    Mut {
        base_dir_rel: &'a [u8],
        target_rel: &'a [u8],
        kind: &'a mut MutKind<'b>,
    },
}

enum MutKind<'a> {
    Rename(RenameArgs<'a>),
    Create(CreateArgs<'a>),
    Trash(TrashArgs<'a>),
    BootstrapTrash {
        base_fd: i32,
        base_ino: InodeId,
        exp_base: &'a [u8],
        exp_trash: &'a [u8],
        tail: &'a [u8],
        src_parent: InodeId,
        canon_scratch: &'a mut [u8],
    },
}

#[inline(never)]
fn openat2_contained(dirfd: i32, rel: &[u8], flags: u64, mode: u64) -> Result<i32, i32> {
    let how = OpenHow {
        flags,
        mode,
        resolve: RESOLVE_CONTAINED,
    };
    sys_openat2(dirfd, rel, &how)
}

const TARGET_NO_SYM: u8 = 16;
/// Last `open_target` pass: pin the parent of a literal CLI leaf that must still be absent.
const STEP_NEW_FILE: u8 = 3;
pub const TARGET_DIR_ONLY: u8 = 4;
pub const TARGET_CLI: u8 = 8;

const OPATH_DIR: u8 = 1;
const OPATH_NO_SYM: u8 = RESOLVE_NO_SYMLINKS as u8;
const OPATH_BENEATH: u8 = RESOLVE_BENEATH as u8;

#[inline(never)]
fn open_opath_stat(
    dirfd: i32,
    path: &[u8],
    flags: u8,
    out: &mut FileId,
    mnt: &mut u32,
) -> Result<OwnedFd, FsError> {
    let how = OpenHow {
        flags: O_PATH
            | O_CLOEXEC
            | if (flags & OPATH_DIR) != 0 {
                O_DIRECTORY
            } else {
                0
            },
        mode: 0,
        resolve: u64::from(flags & (OPATH_NO_SYM | OPATH_BENEATH)),
    };
    let fd = OwnedFd::new(sys_openat2(dirfd, path, &how).map_err(map_errno)?);
    *mnt = statx_detect_mnt_id(fd.raw(), out)?;
    Ok(fd)
}

/// Safely probes a path via `O_PATH` (FIFO-safe) and returns pinned descriptors
/// (`RootDir` for dirs; parent `RootDir` + verified `file_fd` for regular files).
/// Pins the intended parent BEFORE probing a non-dot leaf and verifies live parent
/// binding before adopting it as workspace. With `TARGET_CLI`, enforces `openat2`
/// `RESOLVE_NO_SYMLINKS` across EVERY component (including `:LINE[:COL]` fallbacks), and turns a
/// missing leaf into a new-file target. `preset_pos` (`+LINE[:COL]`) probes the literal path only.
#[inline(never)]
pub fn open_target(
    path: &[u8],
    mode: u8,
    preset_pos: Option<(usize, usize)>,
    resolved_out: &mut [u8; 4096],
    file_id_out: &mut FileId,
    pos_out: &mut (usize, usize),
) -> Result<PendingSwitch, FsError> {
    *pos_out = preset_pos.unwrap_or((0, 0));
    if path.is_empty() || path.len() > MAX_PATH_BYTES || frn0::has_byte(path, 0) {
        return Err(FsError::InvalidPath);
    }
    let is_cli = (mode & TARGET_CLI) != 0;
    let is_canon = (mode & TARGET_NO_SYM) != 0;
    let mut cur = trim_trailing_slashes(path);
    let dir_only = (mode & TARGET_DIR_ONLY) != 0 || cur.len() != path.len();
    let no_sym = if is_cli || is_canon { OPATH_NO_SYM } else { 0 };
    let mut step = 0u8;
    let mut parent_st = FileId::zeroed();
    let mut leaf_st = FileId::zeroed();
    let mut pmnt = 0u32;
    let mut lmnt = 0u32;
    let (pfd, lfd, leaf_name) = loop {
        let Some((parent, leaf)) = cur.split_at_checked(last_slash_plus_one(cur)) else {
            return Err(FsError::InvalidPath);
        };
        let res = (|| -> Result<(OwnedFd, OwnedFd), FsError> {
            let mut pfd = OwnedFd::new(-1);
            let (mut dirfd, mut name, mut lflags) = (AT_FDCWD, cur, no_sym);
            if !matches!(leaf, b"" | b"." | b"..") {
                let parent_in = if parent.is_empty() {
                    b".".as_slice()
                } else {
                    trim_trailing_slashes(parent)
                };
                pfd = open_opath_stat(
                    AT_FDCWD,
                    parent_in,
                    OPATH_DIR | no_sym,
                    &mut parent_st,
                    &mut pmnt,
                )?;
                dirfd = pfd.raw();
                name = leaf;
                lflags = if no_sym != 0 {
                    OPATH_NO_SYM | OPATH_BENEATH
                } else {
                    0
                };
            }
            let lfd = match open_opath_stat(dirfd, name, lflags, &mut leaf_st, &mut lmnt) {
                Err(FsError::NotFound) if step == STEP_NEW_FILE && pfd.raw() >= 0 => {
                    return Ok((pfd, OwnedFd::new(-1)));
                }
                r => r?,
            };
            let ft = leaf_st.mode & S_IFMT;
            let err = if ft == S_IFLNK {
                Some(FsError::SymlinkBlocked)
            } else if ft == S_IFDIR && preset_pos.is_some() {
                Some(FsError::NotRegularFile)
            } else if ft == S_IFDIR {
                (step > 0 || is_canon).then_some(FsError::NotFound)
            } else if dir_only {
                Some(FsError::NotDirectory)
            } else if ft != S_IFREG {
                Some(FsError::NotRegularFile)
            } else if pfd.raw() < 0 {
                Some(FsError::InvalidPath)
            } else {
                None
            };
            if let Some(e) = err {
                Err(e)
            } else {
                Ok((pfd, lfd))
            }
        })();
        match res {
            Ok((pfd, lfd)) => break (pfd, lfd, leaf),
            // A filled `leaf_st` means `DIR:LINE` reached a directory, which stays `NotFound`.
            Err(FsError::NotFound)
                if is_cli && !dir_only && step < STEP_NEW_FILE && leaf_st.mode == 0 =>
            {
                if step < 2
                    && preset_pos.is_none()
                    && let Some((prefix, num)) = split_colon_pos(cur)
                {
                    *pos_out = if step == 0 { (num, 1) } else { (num, pos_out.0) };
                    cur = prefix;
                    step += 1;
                } else {
                    *pos_out = (0, 0);
                    cur = path;
                    step = STEP_NEW_FILE;
                }
            }
            Err(e) => return Err(e),
        }
    };
    let is_dir = (leaf_st.mode & S_IFMT) == S_IFDIR;
    let (root_fd, root_st, flag, held_pin) = if is_dir {
        (lfd, &leaf_st, lmnt, pfd)
    } else {
        (pfd, &parent_st, pmnt, lfd)
    };
    let root = RootDir::from_pinned_dir(root_fd, root_st, flag)?;
    // Prevent LLVM jump-threading from duplicating `from_pinned_dir` across both arms.
    let (canon_len, file_fd, file_off, file_total) = if core::hint::black_box(is_dir) {
        let canon_len = readlink_proc_fd(root.fd.raw(), resolved_out)
            .unwrap_or_else(|_| frn0::copy_trunc(resolved_out, cur));
        (canon_len, None, 0, canon_len)
    } else {
        if is_canon {
            leaf_st.pin = file_id_out.pin;
        }
        let is_new = held_pin.raw() < 0;
        let file_fd = match root.open_regular_file(leaf_name, file_id_out) {
            Ok(fd) => Some(fd),
            Err(FsError::NotFound) if is_new => None,
            Err(FsError::SymlinkBlocked) if no_sym == 0 => {
                file_id_out.pin = leaf_st.pin;
                return reopen_ctrl_l_canon(held_pin.raw(), resolved_out, file_id_out);
            }
            Err(e) => return Err(e),
        };
        // Also refuses a new-file leaf that appeared after the probe.
        if file_fd.is_some() && !file_id_out.same_inode(&leaf_st) {
            return Err(FsError::ChangedOnDisk);
        }
        let dir_len = root.resolve_live_root_abs(resolved_out, &mut leaf_st)?;
        if !leaf_st.matches_inode(&parent_st.pin) {
            return Err(FsError::ParentMoved);
        }
        let sep = usize::from(dir_len > 1);
        let file_off = dir_len + sep;
        let file_total = file_off + leaf_name.len();
        if file_total > MAX_PATH_BYTES {
            return Err(FsError::InvalidPath);
        }
        if sep != 0 {
            if let Some(s) = resolved_out.get_mut(dir_len) {
                *s = b'/';
            }
        }
        if let Some(dst) = resolved_out.get_mut(file_off..) {
            frn0::copy_trunc(dst, leaf_name);
        }
        (dir_len, file_fd, file_off, file_total)
    };
    Ok(PendingSwitch {
        root,
        canon_len,
        file_fd,
        file_off,
        file_total,
        select_child_len: 0,
    })
}

/// Re-opens a `Ctrl-L` symlink-to-regular-file via its pinned canonical path with
/// `RESOLVE_NO_SYMLINKS` enforced end-to-end; `file_id_out.pin` carries the original
/// pinned inode into `TARGET_NO_SYM` and receives the reopened `FileId`.
#[inline(never)]
fn reopen_ctrl_l_canon(
    pin_fd: i32,
    resolved_out: &mut [u8; 4096],
    file_id_out: &mut FileId,
) -> Result<PendingSwitch, FsError> {
    let mut canon = [0u8; 4096];
    let n = readlink_proc_fd(pin_fd, &mut canon)?;
    let mut dummy = (0, 0);
    open_target(
        &canon.as_slice()[..n & MAX_PATH_BYTES],
        TARGET_NO_SYM,
        None,
        resolved_out,
        file_id_out,
        &mut dummy,
    )
}

/// Safely probes an arbitrary user-entered path (`Ctrl-L`) via `O_PATH` (FIFO-safe!).
pub fn open_path_target(
    abs_path: &[u8],
    resolved_out: &mut [u8; 4096],
    file_id_out: &mut FileId,
) -> Result<PendingSwitch, FsError> {
    let mut dummy = (0, 0);
    open_target(abs_path, 0, None, resolved_out, file_id_out, &mut dummy)
}

/// Safely opens a CLI target (`DIR`, `FILE[:LINE[:COL]]` or a new file) with literal-first probing
/// and `O_NOFOLLOW` leaf-symlink containment.
pub fn open_cli_target(
    arg: &[u8],
    preset_pos: Option<(usize, usize)>,
    resolved_out: &mut [u8; 4096],
    file_id_out: &mut FileId,
    pos_out: &mut (usize, usize),
) -> Result<PendingSwitch, FsError> {
    open_target(arg, TARGET_CLI, preset_pos, resolved_out, file_id_out, pos_out)
}

#[inline(never)]
fn readlink_proc_fd(fd: i32, out: &mut [u8]) -> Result<usize, FsError> {
    if out.len() < 2 {
        return Err(FsError::InvalidPath);
    }
    let mut pbuf = [0u8; 32];
    let proc_path = format_proc_fd(fd, &mut pbuf);
    let n = sys_readlinkat(AT_FDCWD, proc_path, out).map_err(map_errno)?;
    if n == 0 || n >= out.len() || out[0] != b'/' || out[..n].ends_with(b" (deleted)") {
        return Err(FsError::InvalidPath);
    }
    Ok(n)
}

fn map_child_err(e: ChildErr, unverified: FsError) -> FsError {
    match e {
        ChildErr::PreFork => FsError::WorkerFailed,
        ChildErr::LandlockFailed => FsError::LandlockRequired,
        ChildErr::ChildFailed => unverified,
        ChildErr::MaskRestoreFailed => FsError::FatalSigMask,
    }
}

/// Verifies `fd` contains the exact bytes of `expected` at offsets `0..expected.len()`
/// followed immediately by EOF (`pread` of 1 byte at `expected.len()` returns `0`).
#[inline(never)]
fn verify_fd_bytes(fd: i32, expected: &[u8], chunk: &mut [u8]) -> bool {
    if chunk.is_empty() {
        return false;
    }
    let mut rem = expected;
    let mut off = 0u64;
    while !rem.is_empty() {
        let want = rem.len().min(chunk.len());
        match sys_pread(fd, &mut chunk[..want], off) {
            Ok(0) | Err(_) => return false,
            Ok(n) => {
                let n = n as usize;
                let Some((head, tail)) = rem.split_at_checked(n) else {
                    return false;
                };
                let Some((got, _)) = chunk.split_at_checked(n) else {
                    return false;
                };
                if got != head {
                    return false;
                }
                rem = tail;
                off += n as u64;
            }
        }
    }
    matches!(sys_pread(fd, &mut chunk[..1], expected.len() as u64), Ok(0))
}

fn statx_detect_mnt_id(fd: i32, out: &mut FileId) -> Result<u32, FsError> {
    match statx_require_mnt(fd, STATX_MNT_ID_UNIQUE, out) {
        Ok(()) => Ok(STATX_MNT_ID_UNIQUE),
        Err(FsError::Openat2Unsupported) => {
            statx_require_mnt(fd, STATX_MNT_ID, out)?;
            Ok(STATX_MNT_ID)
        }
        Err(e) => Err(e),
    }
}

#[inline(never)]
fn statx_require_mnt(fd: i32, mnt_id_flag: u32, out: &mut FileId) -> Result<(), FsError> {
    let mut stx = crate::sys::Statx::zeroed();
    sys_statx_fd(fd, STATX_BASIC_STATS | mnt_id_flag, &mut stx).map_err(map_errno)?;
    let req = REQUIRED_STATX_MASK | mnt_id_flag;
    if (stx.stx_mask & req) != req {
        return Err(FsError::Openat2Unsupported);
    }
    *out = FileId {
        pin: InodeId {
            ino: stx.stx_ino,
            mnt_id: stx.stx_mnt_id,
            dev_major: stx.stx_dev_major,
            dev_minor: stx.stx_dev_minor,
        },
        size: stx.stx_size,
        mtime_sec: stx.stx_mtime.tv_sec,
        ctime_sec: stx.stx_ctime.tv_sec,
        uid: stx.stx_uid,
        gid: stx.stx_gid,
        mtime_nsec: stx.stx_mtime.tv_nsec,
        ctime_nsec: stx.stx_ctime.tv_nsec,
        nlink: stx.stx_nlink,
        mode: stx.stx_mode,
        _pad: 0,
    };
    Ok(())
}

fn check_target_matches(live: &FileId, expected: &FileId) -> Result<(), FsError> {
    if (live.mode & S_IFMT) == S_IFLNK {
        return Err(FsError::SymlinkBlocked);
    }
    if (live.mode & S_IFMT) != S_IFREG {
        return Err(FsError::ChangedOnDisk);
    }
    if live.nlink > 1 {
        return Err(FsError::HardLinked);
    }
    if live.nlink != 1 || !live.same_version(expected) {
        return Err(FsError::ChangedOnDisk);
    }
    Ok(())
}

/// Lists xattr names into `buf`. A filesystem without xattrs is an empty list.
fn read_xattr_list(fd: i32, buf: &mut [u8]) -> Result<usize, FsError> {
    match sys_flistxattr(fd, buf) {
        Ok(n) => Ok(n as usize),
        Err(EOPNOTSUPP) => Ok(0),
        Err(e) => Err(map_xattr_errno(e)),
    }
}

fn get_xattr_checked(fd: i32, name: &[u8], buf: &mut [u8]) -> Result<usize, FsError> {
    match sys_fgetxattr(fd, name, buf) {
        Ok(n) => Ok(n),
        Err(ENODATA) => Err(FsError::ChangedOnDisk),
        Err(e) => Err(map_xattr_errno(e)),
    }
}

fn xattr_split_and_list<'a>(
    fd: i32,
    scratch: &'a mut [u8],
) -> Result<(&'a [u8], &'a mut [u8]), FsError> {
    let half = scratch.len() / 2;
    if half == 0 {
        return Err(FsError::XattrError);
    }
    let (list_buf, val_buf) = scratch.split_at_mut(half);
    let list_len = read_xattr_list(fd, list_buf)?;
    Ok((crate::checked_prefix(list_buf, list_len), val_buf))
}

/// Copies all non-capability xattrs/ACLs from `src_fd` to `dst_fd`, packs an exact
/// lossless binary snapshot into `snap` (failing closed on overflow/`ENOSYS`/`ERANGE`),
/// and verifies `dst_fd` matches the snapshot byte-for-byte with zero `security.capability`.
#[inline(never)]
fn copy_and_snapshot_xattrs(
    src_fd: i32,
    dst_fd: i32,
    scratch: &mut [u8],
    snap: &mut [u8],
) -> Result<(usize, usize), FsError> {
    let (list, val_buf) = xattr_split_and_list(src_fd, scratch)?;
    let mut slen = 0usize;
    let mut scnt = 0usize;
    let mut pos = 0usize;
    while let Some(name) = next_cstr(list, &mut pos) {
        if is_stripped_xattr(name) {
            continue;
        }
        if xattr_snap_find(crate::checked_prefix(snap, slen), name).is_some() {
            return Err(FsError::XattrError);
        }
        let vlen = get_xattr_checked(src_fd, name, val_buf)?;
        if !xattr_snap_append(snap, &mut slen, name, crate::checked_prefix(val_buf, vlen)) {
            return Err(FsError::XattrError);
        }
        sys_fsetxattr(dst_fd, name, crate::checked_prefix(val_buf, vlen), 0).map_err(map_xattr_errno)?;
        scnt += 1;
    }
    verify_fd_matches_xattr_snap(dst_fd, crate::checked_prefix(snap, slen), scnt, true, scratch)?;
    Ok((slen, scnt))
}

/// Verifies `fd`'s xattrs/ACLs match the lossless binary snapshot `snap` (`snap_count` entries)
/// in exact attribute set AND byte-for-byte values. Fails closed on `ENOSYS`/`ERANGE`,
/// rejects `security.capability` whenever `require_no_cap` is true, and tolerates `EOPNOTSUPP`
/// only when `snap_count == 0`.
#[inline(never)]
fn verify_fd_matches_xattr_snap(
    fd: i32,
    snap: &[u8],
    snap_count: usize,
    require_no_cap: bool,
    scratch: &mut [u8],
) -> Result<(), FsError> {
    let (list, val_buf) = xattr_split_and_list(fd, scratch)?;

    let mut fd_count = 0usize;
    let mut pos = 0usize;
    while let Some(name) = next_cstr(list, &mut pos) {
        if is_stripped_xattr(name) {
            if require_no_cap {
                return Err(FsError::XattrError);
            }
            continue;
        }
        if xattr_snap_find(snap, name).is_none() {
            return Err(FsError::XattrError);
        }
        fd_count += 1;
    }
    if fd_count != snap_count {
        return Err(FsError::XattrError);
    }

    let mut checked = 0usize;
    pos = 0;
    while let Some((s_name, s_val)) = xattr_snap_next(snap, &mut pos) {
        let vlen = sys_fgetxattr(fd, s_name, val_buf).map_err(map_xattr_errno)?;
        if vlen != s_val.len() || crate::checked_prefix(val_buf, vlen) != s_val {
            return Err(FsError::XattrError);
        }
        checked += 1;
    }
    if checked != snap_count {
        return Err(FsError::XattrError);
    }
    Ok(())
}

fn format_priv_dir_name(out: &mut [u8; 24], rnd: &[u8; 8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out[..8].copy_from_slice(b".frn0-s.");
    for i in 0..8usize {
        let b = rnd[i];
        out[8 + i * 2] = HEX[(b >> 4) as usize];
        out[9 + i * 2] = HEX[(b & 0x0f) as usize];
    }
}

/// Reads up to `dst.len()` bytes starting from offset 0 of an open regular file via `pread64`.
pub fn read_bounded(fd: i32, dst: &mut [u8]) -> Result<usize, FsError> {
    let mut total = 0usize;
    while total < dst.len() {
        match sys_pread(fd, &mut dst[total..], total as u64) {
            Ok(0) => break,
            Ok(n) => total += n as usize,
            Err(e) => return Err(map_errno(e)),
        }
    }
    Ok(total)
}
