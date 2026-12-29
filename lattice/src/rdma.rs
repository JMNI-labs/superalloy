//! Lazy `librdma.dylib` dynamic loader, macOS TB5 UC verbs FFI, mock RDMA backend, and
//! multi-rail unreliable-connection (UC) collective transport.
//!
//! Apple Silicon RDMA over Thunderbolt 5 (TN3205) exposes two-sided `IBV_WR_SEND` / `post_recv`
//! over `IBV_QPT_UC` with `max_inline_data == 0`, `IBV_MTU_1024`, and at most 10 UC queue pairs
//! per host. All struct layouts below are verified at compile time against the macOS ARM64 SDK
//! `<infiniband/verbs.h>`.

use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::LatticeError;
use crate::fabric::{FabricShape, MAX_UC_QPS_PER_HOST};
use crate::pool::RailThreadPool;

pub const IBV_MTU_256: u32 = 1;
pub const IBV_MTU_512: u32 = 2;
pub const IBV_MTU_1024: u32 = 3;
pub const IBV_MTU_2048: u32 = 4;
pub const IBV_MTU_4096: u32 = 5;
pub const IBV_QPT_UC: u32 = 3;

pub const IBV_QPS_INIT: u32 = 1;
pub const IBV_QPS_RTR: u32 = 2;
pub const IBV_QPS_RTS: u32 = 3;
pub const IBV_QPS_SQE: u32 = 5;
pub const IBV_QPS_ERR: u32 = 6;

pub const IBV_ACCESS_LOCAL_WRITE: c_int = 1;

pub const IBV_WR_SEND: u32 = 2;
pub const IBV_SEND_SIGNALED: c_uint = 1 << 1;
pub const IBV_WC_SUCCESS: u32 = 0;

pub const IBV_QP_STATE: c_int = 1 << 0;
pub const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
pub const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
pub const IBV_QP_PORT: c_int = 1 << 5;
pub const IBV_QP_AV: c_int = 1 << 7;
pub const IBV_QP_PATH_MTU: c_int = 1 << 8;
pub const IBV_QP_RQ_PSN: c_int = 1 << 12;
pub const IBV_QP_SQ_PSN: c_int = 1 << 16;
pub const IBV_QP_DEST_QPN: c_int = 1 << 20;

/// Adaptive UC frame pool: `4 KiB << k` for `k in 0..8` (`4 KiB ..= 512 KiB`).
pub const UC_FRAME_BASE_BYTES: usize = 4096;
pub const UC_BUFFER_SIZES: usize = 8;
pub const UC_PIPELINE_SLOTS: usize = 4;
pub const UC_MAX_SEND_WR: u32 = 32;
pub const UC_MAX_RECV_WR: u32 = 32;
pub const UC_STALL_CHECK_POLLS: u64 = 1024;
pub const UC_STALL_QUERY_INTERVAL: Duration = Duration::from_millis(100);

pub const WR_KIND_SEND: u64 = 1;
pub const WR_KIND_RECV: u64 = 2;

#[repr(C)]
pub struct IbvDevice {
    _private: [u8; 0],
}

#[repr(C)]
pub struct IbvPd {
    _private: [u8; 0],
}

#[repr(C)]
pub struct IbvContextOps {
    pub _prefix: [*mut c_void; 11],
    pub poll_cq:
        Option<unsafe extern "C" fn(cq: *mut IbvCq, num_entries: c_int, wc: *mut IbvWc) -> c_int>,
    pub _middle: [*mut c_void; 13],
    pub post_send: Option<
        unsafe extern "C" fn(
            qp: *mut IbvQp,
            wr: *mut IbvSendWr,
            bad_wr: *mut *mut IbvSendWr,
        ) -> c_int,
    >,
    pub post_recv: Option<
        unsafe extern "C" fn(
            qp: *mut IbvQp,
            wr: *mut IbvRecvWr,
            bad_wr: *mut *mut IbvRecvWr,
        ) -> c_int,
    >,
    pub _suffix: [*mut c_void; 5],
}

#[repr(C)]
pub struct IbvContext {
    pub device: *mut IbvDevice,
    pub ops: IbvContextOps,
    pub _rest: [u8; 88],
}

#[repr(C)]
pub struct IbvMr {
    pub context: *mut IbvContext,
    pub pd: *mut IbvPd,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

#[repr(C)]
pub struct IbvCq {
    pub context: *mut IbvContext,
    pub channel: *mut c_void,
    pub cq_context: *mut c_void,
    pub handle: u32,
    pub cqe: c_int,
    pub _rest: [u8; 120],
}

#[repr(C)]
pub struct IbvQp {
    pub context: *mut IbvContext,
    pub qp_context: *mut c_void,
    pub pd: *mut IbvPd,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: u32,
    pub qp_type: u32,
    pub _rest: [u8; 120],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvPortAttr {
    pub state: u32,
    pub max_mtu: u32,
    pub active_mtu: u32,
    pub gid_tbl_len: c_int,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: u32,
    pub sq_sig_all: c_int,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
pub struct IbvGlobalRoute {
    pub dgid: [u8; 16],
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpAttr {
    pub qp_state: u32,
    pub cur_qp_state: u32,
    pub path_mtu: u32,
    pub path_mig_state: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: c_uint,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub _pad: u8,
    pub rate_limit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub opcode: u32,
    pub send_flags: c_uint,
    pub imm_data: u32,
    pub _union_tail: [u64; 11],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvRecvWr {
    pub wr_id: u64,
    pub next: *mut IbvRecvWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub _rest: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvGid {
    raw: [u8; 16],
}

// Compile-time macOS ARM64 SDK <infiniband/verbs.h> ABI assertions.
#[cfg(target_os = "macos")]
const _: () = {
    assert!(std::mem::size_of::<IbvContextOps>() == 256);
    assert!(std::mem::offset_of!(IbvContextOps, poll_cq) == 88);
    assert!(std::mem::offset_of!(IbvContextOps, post_send) == 200);
    assert!(std::mem::offset_of!(IbvContextOps, post_recv) == 208);
    assert!(std::mem::size_of::<IbvContext>() == 352);
    assert!(std::mem::offset_of!(IbvContext, ops) == 8);
    assert!(std::mem::size_of::<IbvMr>() == 48);
    assert!(std::mem::offset_of!(IbvMr, lkey) == 36);
    assert!(std::mem::offset_of!(IbvMr, rkey) == 40);
    assert!(std::mem::size_of::<IbvCq>() == 152);
    assert!(std::mem::size_of::<IbvQp>() == 184);
    assert!(std::mem::offset_of!(IbvQp, qp_num) == 52);
    assert!(std::mem::size_of::<IbvPortAttr>() == 52);
    assert!(std::mem::offset_of!(IbvPortAttr, active_mtu) == 8);
    assert!(std::mem::offset_of!(IbvPortAttr, gid_tbl_len) == 12);
    assert!(std::mem::offset_of!(IbvPortAttr, lid) == 34);
    assert!(std::mem::size_of::<IbvQpCap>() == 20);
    assert!(std::mem::size_of::<IbvQpInitAttr>() == 64);
    assert!(std::mem::size_of::<IbvGlobalRoute>() == 24);
    assert!(std::mem::size_of::<IbvAhAttr>() == 32);
    assert!(std::mem::size_of::<IbvQpAttr>() == 144);
    assert!(std::mem::offset_of!(IbvQpAttr, ah_attr) == 56);
    assert!(std::mem::offset_of!(IbvQpAttr, pkey_index) == 120);
    assert!(std::mem::offset_of!(IbvQpAttr, port_num) == 129);
    assert!(std::mem::size_of::<IbvSge>() == 16);
    assert!(std::mem::size_of::<IbvSendWr>() == 128);
    assert!(std::mem::offset_of!(IbvSendWr, send_flags) == 32);
    assert!(std::mem::size_of::<IbvRecvWr>() == 32);
    assert!(std::mem::size_of::<IbvWc>() == 48);
    assert!(std::mem::offset_of!(IbvWc, byte_len) == 20);
    assert!(std::mem::offset_of!(IbvWc, qp_num) == 28);
};

/// Lazily resolved `librdma.dylib` verbs entrypoints.
pub struct LibrdmaApi {
    _handle: *mut c_void,
    get_device_list: unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice,
    get_device_name: unsafe extern "C" fn(*mut IbvDevice) -> *const c_char,
    free_device_list: unsafe extern "C" fn(*mut *mut IbvDevice),
    open_device: unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext,
    close_device: unsafe extern "C" fn(*mut IbvContext) -> c_int,
    alloc_pd: unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd,
    dealloc_pd: unsafe extern "C" fn(*mut IbvPd) -> c_int,
    create_cq:
        unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq,
    destroy_cq: unsafe extern "C" fn(*mut IbvCq) -> c_int,
    create_qp: unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp,
    destroy_qp: unsafe extern "C" fn(*mut IbvQp) -> c_int,
    query_port: unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int,
    query_gid: unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int,
    query_qp: unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int, *mut IbvQpInitAttr) -> c_int,
    modify_qp: unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int,
    reg_mr: unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr,
    dereg_mr: unsafe extern "C" fn(*mut IbvMr) -> c_int,
}

unsafe impl Send for LibrdmaApi {}
unsafe impl Sync for LibrdmaApi {}

static LIBRDMA: OnceLock<Result<LibrdmaApi, String>> = OnceLock::new();

fn load_librdma() -> Result<LibrdmaApi, String> {
    #[cfg(target_os = "macos")]
    let lib_name = b"librdma.dylib\0";
    #[cfg(not(target_os = "macos"))]
    let lib_name = b"libibverbs.so.1\0";

    let cname = CStr::from_bytes_with_nul(lib_name).expect("static NUL-terminated name");
    let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
    if handle.is_null() {
        let detail = unsafe {
            let err = libc::dlerror();
            if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            }
        };
        return Err(format!("cannot load RDMA verbs library: {detail}"));
    }

    macro_rules! sym {
        ($name:literal, $ty:ty) => {{
            let sym_name = CString::new($name).unwrap();
            let ptr = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
            if ptr.is_null() {
                unsafe { libc::dlclose(handle) };
                return Err(format!("RDMA library missing required symbol {}", $name));
            }
            unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
        }};
    }

    Ok(LibrdmaApi {
        _handle: handle,
        get_device_list: sym!(
            "ibv_get_device_list",
            unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice
        ),
        get_device_name: sym!(
            "ibv_get_device_name",
            unsafe extern "C" fn(*mut IbvDevice) -> *const c_char
        ),
        free_device_list: sym!(
            "ibv_free_device_list",
            unsafe extern "C" fn(*mut *mut IbvDevice)
        ),
        open_device: sym!(
            "ibv_open_device",
            unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext
        ),
        close_device: sym!(
            "ibv_close_device",
            unsafe extern "C" fn(*mut IbvContext) -> c_int
        ),
        alloc_pd: sym!(
            "ibv_alloc_pd",
            unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd
        ),
        dealloc_pd: sym!("ibv_dealloc_pd", unsafe extern "C" fn(*mut IbvPd) -> c_int),
        create_cq: sym!(
            "ibv_create_cq",
            unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq
        ),
        destroy_cq: sym!("ibv_destroy_cq", unsafe extern "C" fn(*mut IbvCq) -> c_int),
        create_qp: sym!(
            "ibv_create_qp",
            unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp
        ),
        destroy_qp: sym!("ibv_destroy_qp", unsafe extern "C" fn(*mut IbvQp) -> c_int),
        query_port: sym!(
            "ibv_query_port",
            unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int
        ),
        query_gid: sym!(
            "ibv_query_gid",
            unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int
        ),
        query_qp: sym!(
            "ibv_query_qp",
            unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int, *mut IbvQpInitAttr) -> c_int
        ),
        modify_qp: sym!(
            "ibv_modify_qp",
            unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int
        ),
        reg_mr: sym!(
            "ibv_reg_mr",
            unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr
        ),
        dereg_mr: sym!("ibv_dereg_mr", unsafe extern "C" fn(*mut IbvMr) -> c_int),
    })
}

/// Ensure the platform RDMA verbs library (`librdma.dylib` on macOS) is loaded.
pub fn ensure_librdma() -> Result<&'static LibrdmaApi, LatticeError> {
    LIBRDMA
        .get_or_init(load_librdma)
        .as_ref()
        .map_err(|e| LatticeError::RdmaUnavailable(e.clone()))
}

/// Enumerate active RDMA device names via `ibv_get_device_list` (empty when `rdma_ctl` is disabled).
pub fn list_live_rdma_devices() -> Result<Vec<String>, LatticeError> {
    let api = ensure_librdma()?;
    let mut num: c_int = 0;
    let list = unsafe { (api.get_device_list)(&mut num) };
    if list.is_null() {
        return Ok(Vec::new());
    }
    let mut names = Vec::with_capacity(num.max(0) as usize);
    for i in 0..(num.max(0) as usize) {
        let dev = unsafe { *list.add(i) };
        if !dev.is_null() {
            let name = unsafe { CStr::from_ptr((api.get_device_name)(dev)) };
            if let Ok(s) = name.to_str() {
                names.push(s.to_string());
            }
        }
    }
    unsafe { (api.free_device_list)(list) };
    Ok(names)
}

/// Serializable UC queue-pair destination exchanged over the TCP rendezvous channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaDestination {
    pub local_id: u16,
    pub qp_num: u32,
    pub psn: u32,
    pub gid: [u8; 16],
    /// Local RDMA device name (`rdma_en*`) for diagnostic reporting and pairing validation.
    #[serde(default)]
    pub device_name: String,
    /// Port active MTU enum (`IBV_MTU_256..=IBV_MTU_4096`, `0` = legacy `IBV_MTU_1024`).
    #[serde(default)]
    pub path_mtu: u32,
}

impl RdmaDestination {
    /// Extract the IPv4 `/30` subnet key `(a, b, c, d & !3)` if `gid` is an IPv4-mapped GID.
    pub fn ipv4_slash30_subnet(&self) -> Option<[u8; 4]> {
        if is_ipv4_mapped_gid(&self.gid) {
            Some([
                self.gid[12],
                self.gid[13],
                self.gid[14],
                self.gid[15] & 0xfc,
            ])
        } else {
            None
        }
    }
}

/// Completion entry returned by [`RdmaBackend::poll_cq`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RdmaCompletion {
    pub wr_id: u64,
    pub status: u32,
    pub byte_len: u32,
    pub qp_num: u32,
}

/// Registered memory handle returned by [`RdmaBackend::reg_mr`].
#[derive(Debug, Clone, Copy)]
pub struct RegisteredMr<M: Copy> {
    pub handle: M,
    pub lkey: u32,
}

/// Created UC queue pair metadata in `INIT` state.
#[derive(Debug, Clone, Copy)]
pub struct CreatedUcQp<Q: Copy> {
    pub handle: Q,
    pub qp_num: u32,
}

/// Device port metadata queried on open.
#[derive(Debug, Clone, Copy)]
pub struct RdmaPortInfo {
    pub lid: u16,
    pub sgid_index: u8,
    pub gid: [u8; 16],
    pub active_mtu: u32,
}

/// Monomorphized RDMA verbs surface (`LiveRdma` in production, `MockRdma` in deterministic tests).
pub trait RdmaBackend: Send + Sync + Clone + 'static {
    type DevHandle: Copy + Send + Sync;
    type MrHandle: Copy + Send + Sync;
    type CqHandle: Copy + Send + Sync;
    type QpHandle: Copy + Send + Sync;

    fn open_device(&self, name: &str) -> Result<(Self::DevHandle, RdmaPortInfo), LatticeError>;
    fn close_device(&self, dev: Self::DevHandle);

    /// Register a page-aligned memory region (including caller-owned UMA `MTLBuffer.contents`).
    ///
    /// # Safety
    /// `addr..addr+len` must stay valid and pinned until [`Self::dereg_mr`] returns.
    unsafe fn reg_mr(
        &self,
        dev: Self::DevHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, LatticeError>;
    fn dereg_mr(&self, dev: Self::DevHandle, mr: Self::MrHandle);

    fn create_cq(&self, dev: Self::DevHandle, entries: i32) -> Result<Self::CqHandle, LatticeError>;
    fn destroy_cq(&self, dev: Self::DevHandle, cq: Self::CqHandle);

    fn create_uc_qp_init(
        &self,
        dev: Self::DevHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
        max_recv_wr: u32,
    ) -> Result<CreatedUcQp<Self::QpHandle>, LatticeError>;

    fn connect_uc_qp(
        &self,
        qp: Self::QpHandle,
        sgid_index: u8,
        local_psn: u32,
        path_mtu: u32,
        dst: &RdmaDestination,
    ) -> Result<(), LatticeError>;

    fn destroy_qp(&self, qp: Self::QpHandle);

    fn post_send(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        addr: u64,
        len: u32,
        lkey: u32,
    ) -> Result<(), LatticeError>;

    fn post_recv(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        addr: u64,
        len: u32,
        lkey: u32,
    ) -> Result<(), LatticeError>;

    fn poll_cq(
        &self,
        cq: Self::CqHandle,
        out: &mut [RdmaCompletion],
    ) -> Result<usize, LatticeError>;

    fn query_qp_state(&self, qp: Self::QpHandle) -> Result<u32, LatticeError>;
}

#[derive(Clone, Copy)]
pub struct LiveDev {
    ctx: NonNull<IbvContext>,
    pd: NonNull<IbvPd>,
}
unsafe impl Send for LiveDev {}
unsafe impl Sync for LiveDev {}

#[derive(Clone, Copy)]
pub struct LiveMr(NonNull<IbvMr>);
unsafe impl Send for LiveMr {}
unsafe impl Sync for LiveMr {}

#[derive(Clone, Copy)]
pub struct LiveCq(NonNull<IbvCq>);
unsafe impl Send for LiveCq {}
unsafe impl Sync for LiveCq {}

#[derive(Clone, Copy)]
pub struct LiveQp(NonNull<IbvQp>);
unsafe impl Send for LiveQp {}
unsafe impl Sync for LiveQp {}

/// Production macOS TB5 RDMA backend backed by lazily `dlopen`'d `librdma.dylib`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveRdma;

fn is_ipv4_mapped_gid(raw: &[u8; 16]) -> bool {
    raw[..10].iter().all(|&b| b == 0) && raw[10] == 0xff && raw[11] == 0xff
}

impl RdmaBackend for LiveRdma {
    type DevHandle = LiveDev;
    type MrHandle = LiveMr;
    type CqHandle = LiveCq;
    type QpHandle = LiveQp;

    fn open_device(&self, name: &str) -> Result<(Self::DevHandle, RdmaPortInfo), LatticeError> {
        let api = ensure_librdma()?;
        let mut num: c_int = 0;
        let list = unsafe { (api.get_device_list)(&mut num) };
        if list.is_null() {
            return Err(LatticeError::RdmaUnavailable(
                "ibv_get_device_list returned null".to_string(),
            ));
        }
        let mut found: *mut IbvDevice = std::ptr::null_mut();
        for i in 0..(num.max(0) as usize) {
            let dev = unsafe { *list.add(i) };
            if dev.is_null() {
                continue;
            }
            let dev_name = unsafe { CStr::from_ptr((api.get_device_name)(dev)) };
            if dev_name.to_str() == Ok(name) {
                found = dev;
                break;
            }
        }
        if found.is_null() {
            unsafe { (api.free_device_list)(list) };
            return Err(LatticeError::RdmaUnavailable(format!(
                "RDMA device '{name}' not found ({num} available)"
            )));
        }
        let ctx = unsafe { (api.open_device)(found) };
        unsafe { (api.free_device_list)(list) };
        let Some(ctx) = NonNull::new(ctx) else {
            return Err(LatticeError::Transport(format!(
                "ibv_open_device('{name}') failed: {}",
                std::io::Error::last_os_error()
            )));
        };

        let mut port: IbvPortAttr = unsafe { std::mem::zeroed() };
        if unsafe { (api.query_port)(ctx.as_ptr(), 1, &mut port) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(LatticeError::Transport(format!(
                "ibv_query_port('{name}') failed: {err}"
            )));
        }
        let mut selected_gid: Option<(u8, [u8; 16])> = None;
        for idx in 0..port.gid_tbl_len.max(0) {
            let mut gid = IbvGid::default();
            if unsafe { (api.query_gid)(ctx.as_ptr(), 1, idx, &mut gid) } == 0
                && is_ipv4_mapped_gid(&gid.raw)
            {
                selected_gid = Some((idx as u8, gid.raw));
                break;
            }
        }
        let Some((sgid_index, gid)) = selected_gid else {
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(LatticeError::Transport(format!(
                "no IPv4-mapped GID on '{name}'; assign an IPv4 link-local or /30 address to the TB5 port"
            )));
        };

        let Some(pd) = NonNull::new(unsafe { (api.alloc_pd)(ctx.as_ptr()) }) else {
            let err = std::io::Error::last_os_error();
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(LatticeError::Transport(format!(
                "ibv_alloc_pd('{name}') failed: {err}"
            )));
        };

        Ok((
            LiveDev { ctx, pd },
            RdmaPortInfo {
                lid: port.lid,
                sgid_index,
                gid,
                active_mtu: port.active_mtu,
            },
        ))
    }

    fn close_device(&self, dev: Self::DevHandle) {
        if let Ok(api) = ensure_librdma() {
            unsafe {
                (api.dealloc_pd)(dev.pd.as_ptr());
                (api.close_device)(dev.ctx.as_ptr());
            }
        }
    }

    unsafe fn reg_mr(
        &self,
        dev: Self::DevHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, LatticeError> {
        let api = ensure_librdma()?;
        let mr = unsafe { (api.reg_mr)(dev.pd.as_ptr(), addr.cast(), len, IBV_ACCESS_LOCAL_WRITE) };
        let Some(mr) = NonNull::new(mr) else {
            return Err(LatticeError::Transport(format!(
                "ibv_reg_mr(len={len}) failed: {}",
                std::io::Error::last_os_error()
            )));
        };
        let lkey = unsafe { (*mr.as_ptr()).lkey };
        Ok(RegisteredMr {
            handle: LiveMr(mr),
            lkey,
        })
    }

    fn dereg_mr(&self, _dev: Self::DevHandle, mr: Self::MrHandle) {
        if let Ok(api) = ensure_librdma() {
            unsafe { (api.dereg_mr)(mr.0.as_ptr()) };
        }
    }

    fn create_cq(&self, dev: Self::DevHandle, entries: i32) -> Result<Self::CqHandle, LatticeError> {
        let api = ensure_librdma()?;
        let cq = unsafe {
            (api.create_cq)(
                dev.ctx.as_ptr(),
                entries as c_int,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        NonNull::new(cq).map(LiveCq).ok_or_else(|| {
            LatticeError::Transport(format!(
                "ibv_create_cq(entries={entries}) failed: {}",
                std::io::Error::last_os_error()
            ))
        })
    }

    fn destroy_cq(&self, _dev: Self::DevHandle, cq: Self::CqHandle) {
        if let Ok(api) = ensure_librdma() {
            unsafe { (api.destroy_cq)(cq.0.as_ptr()) };
        }
    }

    fn create_uc_qp_init(
        &self,
        dev: Self::DevHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
        max_recv_wr: u32,
    ) -> Result<CreatedUcQp<Self::QpHandle>, LatticeError> {
        let api = ensure_librdma()?;
        let mut init_attr = IbvQpInitAttr {
            qp_context: dev.ctx.as_ptr().cast(),
            send_cq: cq.0.as_ptr(),
            recv_cq: cq.0.as_ptr(),
            srq: std::ptr::null_mut(),
            cap: IbvQpCap {
                max_send_wr,
                max_recv_wr,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 0,
            },
            qp_type: IBV_QPT_UC,
            sq_sig_all: 0,
        };
        let Some(qp) = NonNull::new(unsafe { (api.create_qp)(dev.pd.as_ptr(), &mut init_attr) })
        else {
            return Err(LatticeError::Transport(format!(
                "ibv_create_qp(UC) failed: {}",
                std::io::Error::last_os_error()
            )));
        };

        let mut attr = IbvQpAttr {
            qp_state: IBV_QPS_INIT,
            port_num: 1,
            pkey_index: 0,
            qp_access_flags: IBV_ACCESS_LOCAL_WRITE as c_uint,
            ..Default::default()
        };
        let mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        let rc = unsafe { (api.modify_qp)(qp.as_ptr(), &mut attr, mask) };
        if rc != 0 {
            unsafe { (api.destroy_qp)(qp.as_ptr()) };
            return Err(LatticeError::Transport(format!(
                "ibv_modify_qp(INIT) failed with errno {rc}"
            )));
        }
        let qp_num = unsafe { (*qp.as_ptr()).qp_num };
        Ok(CreatedUcQp {
            handle: LiveQp(qp),
            qp_num,
        })
    }

    fn connect_uc_qp(
        &self,
        qp: Self::QpHandle,
        sgid_index: u8,
        local_psn: u32,
        path_mtu: u32,
        dst: &RdmaDestination,
    ) -> Result<(), LatticeError> {
        let api = ensure_librdma()?;
        let effective_mtu = if (IBV_MTU_256..=IBV_MTU_4096).contains(&path_mtu) {
            path_mtu
        } else {
            IBV_MTU_1024
        };
        let mut rtr = IbvQpAttr {
            qp_state: IBV_QPS_RTR,
            path_mtu: effective_mtu,
            rq_psn: dst.psn & 0x00ff_ffff,
            dest_qp_num: dst.qp_num,
            ah_attr: IbvAhAttr {
                dlid: dst.local_id,
                sl: 0,
                src_path_bits: 0,
                static_rate: 0,
                is_global: u8::from(dst.gid != [0u8; 16]),
                port_num: 1,
                grh: IbvGlobalRoute {
                    dgid: dst.gid,
                    sgid_index,
                    hop_limit: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
        let rc = unsafe { (api.modify_qp)(qp.0.as_ptr(), &mut rtr, rtr_mask) };
        if rc != 0 {
            return Err(LatticeError::Transport(format!(
                "ibv_modify_qp(RTR, mtu={effective_mtu}) failed with errno {rc}"
            )));
        }

        let mut rts = IbvQpAttr {
            qp_state: IBV_QPS_RTS,
            sq_psn: local_psn & 0x00ff_ffff,
            ..Default::default()
        };
        let rts_mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
        let rc = unsafe { (api.modify_qp)(qp.0.as_ptr(), &mut rts, rts_mask) };
        if rc != 0 {
            return Err(LatticeError::Transport(format!(
                "ibv_modify_qp(RTS) failed with errno {rc}"
            )));
        }
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        if let Ok(api) = ensure_librdma() {
            unsafe { (api.destroy_qp)(qp.0.as_ptr()) };
        }
    }

    fn post_send(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        addr: u64,
        len: u32,
        lkey: u32,
    ) -> Result<(), LatticeError> {
        let mut sge = IbvSge {
            addr,
            length: len,
            lkey,
        };
        let mut wr = IbvSendWr {
            wr_id,
            next: std::ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            opcode: IBV_WR_SEND,
            send_flags: IBV_SEND_SIGNALED,
            imm_data: 0,
            _union_tail: [0; 11],
        };
        let mut bad: *mut IbvSendWr = std::ptr::null_mut();
        let rc = unsafe {
            let ctx = (*qp.0.as_ptr()).context;
            let Some(post_send) = (*ctx).ops.post_send else {
                return Err(LatticeError::Transport("ibv_context.ops.post_send is null".into()));
            };
            post_send(qp.0.as_ptr(), &mut wr, &mut bad)
        };
        if rc != 0 {
            return Err(LatticeError::Transport(format!(
                "ibv_post_send failed with status {rc}"
            )));
        }
        Ok(())
    }

    fn post_recv(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        addr: u64,
        len: u32,
        lkey: u32,
    ) -> Result<(), LatticeError> {
        let mut sge = IbvSge {
            addr,
            length: len,
            lkey,
        };
        let mut wr = IbvRecvWr {
            wr_id,
            next: std::ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            _pad: 0,
        };
        let mut bad: *mut IbvRecvWr = std::ptr::null_mut();
        let rc = unsafe {
            let ctx = (*qp.0.as_ptr()).context;
            let Some(post_recv) = (*ctx).ops.post_recv else {
                return Err(LatticeError::Transport("ibv_context.ops.post_recv is null".into()));
            };
            post_recv(qp.0.as_ptr(), &mut wr, &mut bad)
        };
        if rc != 0 {
            return Err(LatticeError::Transport(format!(
                "ibv_post_recv failed with status {rc}"
            )));
        }
        Ok(())
    }

    fn poll_cq(
        &self,
        cq: Self::CqHandle,
        out: &mut [RdmaCompletion],
    ) -> Result<usize, LatticeError> {
        let mut raw = [IbvWc::default(); 64];
        let limit = out.len().min(raw.len());
        let n = unsafe {
            let ctx = (*cq.0.as_ptr()).context;
            let Some(poll_cq) = (*ctx).ops.poll_cq else {
                return Err(LatticeError::Transport("ibv_context.ops.poll_cq is null".into()));
            };
            poll_cq(cq.0.as_ptr(), limit as c_int, raw.as_mut_ptr())
        };
        if n < 0 {
            return Err(LatticeError::Transport(format!(
                "ibv_poll_cq failed with code {n}"
            )));
        }
        let count = n as usize;
        for (dst, src) in out.iter_mut().zip(raw.iter()).take(count) {
            *dst = RdmaCompletion {
                wr_id: src.wr_id,
                status: src.status,
                byte_len: src.byte_len,
                qp_num: src.qp_num,
            };
        }
        Ok(count)
    }

    fn query_qp_state(&self, qp: Self::QpHandle) -> Result<u32, LatticeError> {
        let api = ensure_librdma()?;
        let mut attr = IbvQpAttr::default();
        let mut init = IbvQpInitAttr {
            qp_context: std::ptr::null_mut(),
            send_cq: std::ptr::null_mut(),
            recv_cq: std::ptr::null_mut(),
            srq: std::ptr::null_mut(),
            cap: IbvQpCap::default(),
            qp_type: 0,
            sq_sig_all: 0,
        };
        let rc = unsafe { (api.query_qp)(qp.0.as_ptr(), &mut attr, IBV_QP_STATE, &mut init) };
        if rc != 0 {
            return Err(LatticeError::Transport(format!(
                "ibv_query_qp failed with status {rc}"
            )));
        }
        Ok(attr.qp_state)
    }
}

/// Page-aligned registered buffer (owned or borrowed zero-copy UMA buffer) for RDMA transfers.
pub struct UcBuffer<B: RdmaBackend> {
    backend: B,
    dev: B::DevHandle,
    ptr: *mut u8,
    len: usize,
    owned_layout: Option<std::alloc::Layout>,
    mr: RegisteredMr<B::MrHandle>,
}

unsafe impl<B: RdmaBackend> Send for UcBuffer<B> {}
unsafe impl<B: RdmaBackend> Sync for UcBuffer<B> {}

impl<B: RdmaBackend> UcBuffer<B> {
    /// Allocate a new 16 KiB-aligned buffer and register it with `dev`.
    pub fn alloc_aligned(backend: B, dev: B::DevHandle, len: usize) -> Result<Self, LatticeError> {
        let alloc_len = len.max(16_384);
        let layout = std::alloc::Layout::from_size_align(alloc_len, 16_384)
            .map_err(|e| LatticeError::Transport(format!("aligned buffer layout: {e}")))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(LatticeError::Transport(
                "out of memory allocating RDMA buffer".to_string(),
            ));
        }
        let mr = match unsafe { backend.reg_mr(dev, ptr, alloc_len) } {
            Ok(mr) => mr,
            Err(e) => {
                unsafe { std::alloc::dealloc(ptr, layout) };
                return Err(e);
            }
        };
        Ok(Self {
            backend,
            dev,
            ptr,
            len: alloc_len,
            owned_layout: Some(layout),
            mr,
        })
    }

    /// Zero-copy register a caller-owned 16 KiB-aligned UMA buffer (e.g. `MTLStorageModeShared`).
    ///
    /// # Safety
    /// `ptr..ptr+len` must remain live and unmoved until this `UcBuffer` is dropped.
    pub unsafe fn register_external_zero_copy(
        backend: B,
        dev: B::DevHandle,
        ptr: *mut u8,
        len: usize,
    ) -> Result<Self, LatticeError> {
        if ptr.is_null() || len == 0 || !(ptr as usize).is_multiple_of(4096) {
            return Err(LatticeError::Transport(
                "external zero-copy RDMA buffer must be non-null and 4 KiB-aligned".to_string(),
            ));
        }
        let mr = unsafe { backend.reg_mr(dev, ptr, len)? };
        Ok(Self {
            backend,
            dev,
            ptr,
            len,
            owned_layout: None,
            mr,
        })
    }

    #[inline]
    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn lkey(&self) -> u32 {
        self.mr.lkey
    }

    #[inline]
    pub fn as_slice(&self, n: usize) -> &[u8] {
        debug_assert!(n <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr, n) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self, n: usize) -> &mut [u8] {
        debug_assert!(n <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}

impl<B: RdmaBackend> Drop for UcBuffer<B> {
    fn drop(&mut self) {
        self.backend.dereg_mr(self.dev, self.mr.handle);
        if let Some(layout) = self.owned_layout {
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

/// Select the optimal UC chunk size (`4 KiB ..= 512 KiB`) for `msg_bytes`.
#[inline]
pub fn uc_chunk_bytes_for_message(msg_bytes: usize) -> usize {
    for k in (1..UC_BUFFER_SIZES).rev() {
        let buf_sz = UC_FRAME_BASE_BYTES << k;
        let min_msg = if k >= 5 { buf_sz * 4 } else { buf_sz };
        if msg_bytes >= min_msg {
            return buf_sz;
        }
    }
    UC_FRAME_BASE_BYTES
}

/// One connected UC RDMA link between local rank and one remote peer on one TB5 rail.
pub struct UcLink<B: RdmaBackend> {
    backend: B,
    dev: B::DevHandle,
    port: RdmaPortInfo,
    cq: B::CqHandle,
    /// Active UC queue pair; set to `None` once torn down (including fail-closed DMA fencing).
    qp: Option<B::QpHandle>,
    local_dest: RdmaDestination,
    send_slots: Vec<UcBuffer<B>>,
    recv_slots: Vec<UcBuffer<B>>,
    /// Explicitly lifecycle-managed zero-copy MRs registered via [`RegisteredUcBuffer`].
    registered_mrs: HashMap<u64, RegisteredMr<B::MrHandle>>,
}

/// RAII cleanup guard ensuring `UcLink::open` never leaks QP/CQ/device on partial failure.
struct RawUcGuard<B: RdmaBackend> {
    backend: B,
    dev: Option<B::DevHandle>,
    cq: Option<B::CqHandle>,
    qp: Option<B::QpHandle>,
}

impl<B: RdmaBackend> RawUcGuard<B> {
    fn disarm(mut self) -> (B::DevHandle, B::CqHandle, B::QpHandle) {
        let dev = self.dev.take().expect("dev set");
        let cq = self.cq.take().expect("cq set");
        let qp = self.qp.take().expect("qp set");
        (dev, cq, qp)
    }
}

impl<B: RdmaBackend> Drop for RawUcGuard<B> {
    fn drop(&mut self) {
        if let Some(qp) = self.qp.take() {
            self.backend.destroy_qp(qp);
        }
        if let (Some(dev), Some(cq)) = (self.dev, self.cq.take()) {
            self.backend.destroy_cq(dev, cq);
        }
        if let Some(dev) = self.dev.take() {
            self.backend.close_device(dev);
        }
    }
}

impl<B: RdmaBackend> UcLink<B> {
    pub fn open(backend: B, device_name: &str, local_psn: u32) -> Result<Self, LatticeError> {
        let (dev, port) = backend.open_device(device_name)?;
        let mut guard = RawUcGuard {
            backend: backend.clone(),
            dev: Some(dev),
            cq: None,
            qp: None,
        };
        let cq = backend.create_cq(dev, (UC_MAX_SEND_WR + UC_MAX_RECV_WR) as i32)?;
        guard.cq = Some(cq);
        let created = backend.create_uc_qp_init(dev, cq, UC_MAX_SEND_WR, UC_MAX_RECV_WR)?;
        guard.qp = Some(created.handle);

        let max_slot_bytes = UC_FRAME_BASE_BYTES << (UC_BUFFER_SIZES - 1); // 512 KiB
        let mut send_slots = Vec::with_capacity(UC_PIPELINE_SLOTS);
        let mut recv_slots = Vec::with_capacity(UC_PIPELINE_SLOTS);
        for _ in 0..UC_PIPELINE_SLOTS {
            send_slots.push(UcBuffer::alloc_aligned(backend.clone(), dev, max_slot_bytes)?);
            recv_slots.push(UcBuffer::alloc_aligned(backend.clone(), dev, max_slot_bytes)?);
        }

        let (dev, cq, qp) = guard.disarm();
        let local_dest = RdmaDestination {
            local_id: port.lid,
            qp_num: created.qp_num,
            psn: local_psn & 0x00ff_ffff,
            gid: port.gid,
            device_name: device_name.to_string(),
            path_mtu: port.active_mtu,
        };
        Ok(Self {
            backend,
            dev,
            port,
            cq,
            qp: Some(qp),
            local_dest,
            send_slots,
            recv_slots,
            registered_mrs: HashMap::new(),
        })
    }

    #[inline]
    fn active_qp(&self) -> Result<B::QpHandle, LatticeError> {
        self.qp.ok_or_else(|| {
            LatticeError::Transport("UC queue pair has been torn down after fault".to_string())
        })
    }

    /// Immediately destroy the active QP so no in-flight WRs can reference caller-registered
    /// memory after a fatal error or timeout. Idempotent.
    pub fn fence_and_destroy_qp(&mut self) {
        if let Some(qp) = self.qp.take() {
            self.backend.destroy_qp(qp);
        }
    }

    /// Register a caller-pinned memory region under `region_id` on this link's protection domain.
    ///
    /// # Safety
    /// `ptr..ptr+len` must stay valid and pinned until [`Self::deregister_region`] is called.
    pub unsafe fn register_region(
        &mut self,
        region_id: u64,
        ptr: *mut u8,
        len: usize,
    ) -> Result<u32, LatticeError> {
        let mr = unsafe { self.backend.reg_mr(self.dev, ptr, len)? };
        let lkey = mr.lkey;
        if let Some(prev) = self.registered_mrs.insert(region_id, mr) {
            self.backend.dereg_mr(self.dev, prev.handle);
        }
        Ok(lkey)
    }

    /// Deregister a previously registered region on this link's protection domain.
    pub fn deregister_region(&mut self, region_id: u64) {
        if let Some(mr) = self.registered_mrs.remove(&region_id) {
            self.backend.dereg_mr(self.dev, mr.handle);
        }
    }

    pub fn local_destination(&self) -> RdmaDestination {
        self.local_dest.clone()
    }

    pub fn connect(&self, peer: &RdmaDestination) -> Result<(), LatticeError> {
        let qp = self.active_qp()?;
        let negotiated_mtu = match (self.port.active_mtu, peer.path_mtu) {
            (l, p) if (IBV_MTU_256..=IBV_MTU_1024).contains(&l)
                && (IBV_MTU_256..=IBV_MTU_1024).contains(&p) =>
            {
                l.min(p)
            }
            // Apple Silicon TB5 RDMA (TN3205) reports active_mtu=4096 in ibv_query_port,
            // but hardware UC performance & stability require IBV_MTU_1024.
            _ => IBV_MTU_1024,
        };
        self.backend.connect_uc_qp(
            qp,
            self.port.sgid_index,
            self.local_dest.psn,
            negotiated_mtu,
            peer,
        )
    }

    /// Exchange `send_bytes` and receive `recv_bytes.len()` simultaneously over this UC link.
    pub fn exchange_bytes(
        &mut self,
        send_bytes: &[u8],
        recv_bytes: &mut [u8],
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        self.exchange_bytes_inner(send_bytes, recv_bytes, None, deadline)
    }

    /// Exchange `send_bytes` into `recv_bytes` while overlapping `local_dst.copy_from_slice(send_bytes)`
    /// behind the initial posted TB5 RDMA work requests.
    pub fn exchange_bytes_with_local_copy(
        &mut self,
        send_bytes: &[u8],
        recv_bytes: &mut [u8],
        local_dst: &mut [u8],
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        if local_dst.len() != send_bytes.len() {
            return Err(LatticeError::Protocol(format!(
                "UC exchange local_dst length mismatch: send={} local_dst={}",
                send_bytes.len(),
                local_dst.len()
            )));
        }
        self.exchange_bytes_inner(send_bytes, recv_bytes, Some(local_dst), deadline)
    }

    fn exchange_bytes_inner(
        &mut self,
        send_bytes: &[u8],
        recv_bytes: &mut [u8],
        local_dst: Option<&mut [u8]>,
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        if send_bytes.len() != recv_bytes.len() {
            return Err(LatticeError::Protocol(format!(
                "UC symmetric exchange length mismatch: send={} recv={}",
                send_bytes.len(),
                recv_bytes.len()
            )));
        }
        let total = send_bytes.len();
        if total == 0 {
            return Ok(());
        }
        let qp = self.active_qp()?;

        let chunk = uc_chunk_bytes_for_message(total);
        let mut send_off = 0usize;
        let mut recv_post_off = 0usize;
        let mut recv_done_off = 0usize;
        let mut in_flight = 0usize;

        for slot in 0..UC_PIPELINE_SLOTS {
            if recv_post_off >= total {
                break;
            }
            let n = chunk.min(total - recv_post_off);
            let wr_id = (WR_KIND_RECV << 16) | (slot as u64);
            self.backend.post_recv(
                qp,
                wr_id,
                self.recv_slots[slot].addr(),
                n as u32,
                self.recv_slots[slot].lkey(),
            )?;
            recv_post_off += n;
            in_flight += 1;
        }
        for slot in 0..UC_PIPELINE_SLOTS {
            if send_off >= total {
                break;
            }
            let n = chunk.min(total - send_off);
            self.send_slots[slot]
                .as_mut_slice(n)
                .copy_from_slice(&send_bytes[send_off..send_off + n]);
            let wr_id = (WR_KIND_SEND << 16) | (slot as u64);
            self.backend.post_send(
                qp,
                wr_id,
                self.send_slots[slot].addr(),
                n as u32,
                self.send_slots[slot].lkey(),
            )?;
            send_off += n;
            in_flight += 1;
        }

        // Overlap the local AllGather slice copy while initial WRs are already in flight on TB5!
        if let Some(dst) = local_dst {
            dst.copy_from_slice(send_bytes);
        }

        let started = Instant::now();
        let mut empty_polls = 0u64;
        let mut last_qp_check = started;
        let mut wc = [RdmaCompletion::default(); 16];

        while in_flight > 0 {
            let now = Instant::now();
            if now.duration_since(started) >= deadline {
                return Err(LatticeError::Timeout {
                    operation: "rdma_uc_exchange".to_string(),
                    elapsed_ms: now.duration_since(started).as_millis() as u64,
                });
            }
            let n = self.backend.poll_cq(self.cq, &mut wc)?;
            if n == 0 {
                empty_polls += 1;
                if empty_polls.is_multiple_of(UC_STALL_CHECK_POLLS) {
                    if now.duration_since(last_qp_check) >= UC_STALL_QUERY_INTERVAL {
                        last_qp_check = now;
                        let state = self.backend.query_qp_state(qp)?;
                        if state == IBV_QPS_ERR || state == IBV_QPS_SQE {
                            return Err(LatticeError::Transport(format!(
                                "UC queue pair entered error state ({state})"
                            )));
                        }
                    }
                    std::thread::yield_now();
                }
                continue;
            }
            empty_polls = 0;
            for item in &wc[..n] {
                if item.status != IBV_WC_SUCCESS {
                    return Err(LatticeError::Transport(format!(
                        "UC work completion failed (status={}, qp={}, wr_id={})",
                        item.status, item.qp_num, item.wr_id
                    )));
                }
                in_flight -= 1;
                let kind = item.wr_id >> 16;
                let slot = (item.wr_id & 0xffff) as usize;
                if kind == WR_KIND_SEND {
                    if send_off < total {
                        let bytes = chunk.min(total - send_off);
                        self.send_slots[slot]
                            .as_mut_slice(bytes)
                            .copy_from_slice(&send_bytes[send_off..send_off + bytes]);
                        self.backend.post_send(
                            qp,
                            item.wr_id,
                            self.send_slots[slot].addr(),
                            bytes as u32,
                            self.send_slots[slot].lkey(),
                        )?;
                        send_off += bytes;
                        in_flight += 1;
                    }
                } else if kind == WR_KIND_RECV {
                    let bytes = chunk.min(total - recv_done_off);
                    if item.byte_len as usize != bytes {
                        return Err(LatticeError::Transport(format!(
                            "UC recv length mismatch: expected {bytes} bytes, got {}",
                            item.byte_len
                        )));
                    }
                    recv_bytes[recv_done_off..recv_done_off + bytes]
                        .copy_from_slice(self.recv_slots[slot].as_slice(bytes));
                    recv_done_off += bytes;
                    if recv_post_off < total {
                        let next_bytes = chunk.min(total - recv_post_off);
                        self.backend.post_recv(
                            qp,
                            item.wr_id,
                            self.recv_slots[slot].addr(),
                            next_bytes as u32,
                            self.recv_slots[slot].lkey(),
                        )?;
                        recv_post_off += next_bytes;
                        in_flight += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Pipelined fused exchange + L2-hot ARM64 NEON reduction:
    /// reduces each completed `recv_slots[slot]` chunk directly with `local_reduce` into `dst`
    /// while the next chunks are in flight over TB5 RDMA (eliminating the `recv_scratch` copy).
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_reduce_bytes(
        &mut self,
        dtype: crate::transport::CollectiveDtype,
        local_first: bool,
        send_bytes: &[u8],
        local_reduce: &[u8],
        dst: &mut [u8],
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        let total = dst.len();
        let elem = dtype.element_bytes();
        if send_bytes.len() != total
            || local_reduce.len() != total
            || !total.is_multiple_of(elem)
        {
            return Err(LatticeError::Protocol(format!(
                "UC exchange_reduce_bytes invalid lengths: send={} local={} dst={total}",
                send_bytes.len(),
                local_reduce.len()
            )));
        }
        if total == 0 {
            return Ok(());
        }
        let qp = self.active_qp()?;
        let chunk = (uc_chunk_bytes_for_message(total) / elem) * elem;
        let mut send_off = 0usize;
        let mut recv_post_off = 0usize;
        let mut recv_done_off = 0usize;
        let mut in_flight = 0usize;

        for slot in 0..UC_PIPELINE_SLOTS {
            if recv_post_off >= total {
                break;
            }
            let n = chunk.min(total - recv_post_off);
            let wr_id = (WR_KIND_RECV << 16) | (slot as u64);
            self.backend.post_recv(
                qp,
                wr_id,
                self.recv_slots[slot].addr(),
                n as u32,
                self.recv_slots[slot].lkey(),
            )?;
            recv_post_off += n;
            in_flight += 1;
        }
        for slot in 0..UC_PIPELINE_SLOTS {
            if send_off >= total {
                break;
            }
            let n = chunk.min(total - send_off);
            self.send_slots[slot]
                .as_mut_slice(n)
                .copy_from_slice(&send_bytes[send_off..send_off + n]);
            let wr_id = (WR_KIND_SEND << 16) | (slot as u64);
            self.backend.post_send(
                qp,
                wr_id,
                self.send_slots[slot].addr(),
                n as u32,
                self.send_slots[slot].lkey(),
            )?;
            send_off += n;
            in_flight += 1;
        }

        let started = Instant::now();
        let mut empty_polls = 0u64;
        let mut last_qp_check = started;
        let mut wc = [RdmaCompletion::default(); 16];

        while in_flight > 0 {
            let now = Instant::now();
            if now.duration_since(started) >= deadline {
                return Err(LatticeError::Timeout {
                    operation: "rdma_uc_exchange_reduce".to_string(),
                    elapsed_ms: now.duration_since(started).as_millis() as u64,
                });
            }
            let n = self.backend.poll_cq(self.cq, &mut wc)?;
            if n == 0 {
                empty_polls += 1;
                if empty_polls.is_multiple_of(UC_STALL_CHECK_POLLS) {
                    if now.duration_since(last_qp_check) >= UC_STALL_QUERY_INTERVAL {
                        last_qp_check = now;
                        let state = self.backend.query_qp_state(qp)?;
                        if state == IBV_QPS_ERR || state == IBV_QPS_SQE {
                            return Err(LatticeError::Transport(format!(
                                "UC queue pair entered error state ({state})"
                            )));
                        }
                    }
                    std::thread::yield_now();
                }
                continue;
            }
            empty_polls = 0;
            for item in &wc[..n] {
                if item.status != IBV_WC_SUCCESS {
                    return Err(LatticeError::Transport(format!(
                        "UC work completion failed (status={}, qp={}, wr_id={})",
                        item.status, item.qp_num, item.wr_id
                    )));
                }
                in_flight -= 1;
                let kind = item.wr_id >> 16;
                let slot = (item.wr_id & 0xffff) as usize;
                if kind == WR_KIND_SEND {
                    if send_off < total {
                        let bytes = chunk.min(total - send_off);
                        self.send_slots[slot]
                            .as_mut_slice(bytes)
                            .copy_from_slice(&send_bytes[send_off..send_off + bytes]);
                        self.backend.post_send(
                            qp,
                            item.wr_id,
                            self.send_slots[slot].addr(),
                            bytes as u32,
                            self.send_slots[slot].lkey(),
                        )?;
                        send_off += bytes;
                        in_flight += 1;
                    }
                } else if kind == WR_KIND_RECV {
                    let bytes = chunk.min(total - recv_done_off);
                    if item.byte_len as usize != bytes {
                        return Err(LatticeError::Transport(format!(
                            "UC recv length mismatch: expected {bytes} bytes, got {}",
                            item.byte_len
                        )));
                    }
                    let r_slice = self.recv_slots[slot].as_slice(bytes);
                    let l_slice = &local_reduce[recv_done_off..recv_done_off + bytes];
                    let d_slice = &mut dst[recv_done_off..recv_done_off + bytes];
                    if local_first {
                        crate::reduce::reduce_sum_pair(dtype, l_slice, r_slice, d_slice)?;
                    } else {
                        crate::reduce::reduce_sum_pair(dtype, r_slice, l_slice, d_slice)?;
                    }
                    recv_done_off += bytes;
                    if recv_post_off < total {
                        let next_bytes = chunk.min(total - recv_post_off);
                        self.backend.post_recv(
                            qp,
                            item.wr_id,
                            self.recv_slots[slot].addr(),
                            next_bytes as u32,
                            self.recv_slots[slot].lkey(),
                        )?;
                        recv_post_off += next_bytes;
                        in_flight += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Zero-copy symmetric exchange directly between two explicitly registered regions
    /// (zero CPU staging copy on both send and receive!), optionally overlapping `local_dst`
    /// copy behind the initial posted TB5 RDMA work requests.
    ///
    /// # Safety
    /// `send_ptr..send_ptr+len` and `recv_ptr..recv_ptr+len` must lie strictly inside the memory
    /// ranges registered under `send_region_id` and `recv_region_id`, and must not alias.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exchange_registered_bytes(
        &mut self,
        send_region_id: u64,
        send_ptr: *const u8,
        recv_region_id: u64,
        recv_ptr: *mut u8,
        len: usize,
        local_dst: Option<&mut [u8]>,
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        if len == 0 {
            return Ok(());
        }
        let qp = self.active_qp()?;
        let s_lkey = self
            .registered_mrs
            .get(&send_region_id)
            .ok_or_else(|| {
                LatticeError::Protocol(format!(
                    "send region {send_region_id} is not registered on UC link"
                ))
            })?
            .lkey;
        let r_lkey = self
            .registered_mrs
            .get(&recv_region_id)
            .ok_or_else(|| {
                LatticeError::Protocol(format!(
                    "recv region {recv_region_id} is not registered on UC link"
                ))
            })?
            .lkey;

        // Apple Silicon TB5 RDMA caps per-WQE SGE length at 512 KiB (`uc_chunk_bytes_for_message`).
        let chunk = uc_chunk_bytes_for_message(len);
        let res = (|| -> Result<(), LatticeError> {
            let mut send_off = 0usize;
            let mut recv_post_off = 0usize;
            let mut recv_done_off = 0usize;
            let mut in_flight = 0usize;
            let s_base = send_ptr as u64;
            let r_base = recv_ptr as u64;

            for _ in 0..UC_PIPELINE_SLOTS {
                if recv_post_off >= len {
                    break;
                }
                let n = chunk.min(len - recv_post_off);
                self.backend.post_recv(
                    qp,
                    WR_KIND_RECV << 16,
                    r_base + recv_post_off as u64,
                    n as u32,
                    r_lkey,
                )?;
                recv_post_off += n;
                in_flight += 1;
            }
            for _ in 0..UC_PIPELINE_SLOTS {
                if send_off >= len {
                    break;
                }
                let n = chunk.min(len - send_off);
                self.backend.post_send(
                    qp,
                    WR_KIND_SEND << 16,
                    s_base + send_off as u64,
                    n as u32,
                    s_lkey,
                )?;
                send_off += n;
                in_flight += 1;
            }

            if let Some(dst) = local_dst {
                let src_slice = unsafe { std::slice::from_raw_parts(send_ptr, len) };
                dst.copy_from_slice(src_slice);
            }

            let started = Instant::now();
            let mut empty_polls = 0u64;
            let mut last_qp_check = started;
            let mut wc = [RdmaCompletion::default(); 16];

            while in_flight > 0 {
                let now = Instant::now();
                if now.duration_since(started) >= deadline {
                    return Err(LatticeError::Timeout {
                        operation: "rdma_uc_zero_copy_exchange".to_string(),
                        elapsed_ms: now.duration_since(started).as_millis() as u64,
                    });
                }
                let n = self.backend.poll_cq(self.cq, &mut wc)?;
                if n == 0 {
                    empty_polls += 1;
                    if empty_polls.is_multiple_of(UC_STALL_CHECK_POLLS) {
                        if now.duration_since(last_qp_check) >= UC_STALL_QUERY_INTERVAL {
                            last_qp_check = now;
                            let state = self.backend.query_qp_state(qp)?;
                            if state == IBV_QPS_ERR || state == IBV_QPS_SQE {
                                return Err(LatticeError::Transport(format!(
                                    "UC queue pair entered error state ({state})"
                                )));
                            }
                        }
                        std::thread::yield_now();
                    }
                    continue;
                }
                empty_polls = 0;
                for item in &wc[..n] {
                    if item.status != IBV_WC_SUCCESS {
                        return Err(LatticeError::Transport(format!(
                            "UC work completion failed (status={}, qp={}, wr_id={})",
                            item.status, item.qp_num, item.wr_id
                        )));
                    }
                    in_flight -= 1;
                    let kind = item.wr_id >> 16;
                    if kind == WR_KIND_SEND {
                        if send_off < len {
                            let bytes = chunk.min(len - send_off);
                            self.backend.post_send(
                                qp,
                                WR_KIND_SEND << 16,
                                s_base + send_off as u64,
                                bytes as u32,
                                s_lkey,
                            )?;
                            send_off += bytes;
                            in_flight += 1;
                        }
                    } else if kind == WR_KIND_RECV {
                        let bytes = chunk.min(len - recv_done_off);
                        if item.byte_len as usize != bytes {
                            return Err(LatticeError::Transport(format!(
                                "UC zero-copy recv length mismatch: expected {bytes} bytes, got {}",
                                item.byte_len
                            )));
                        }
                        recv_done_off += bytes;
                        if recv_post_off < len {
                            let next_bytes = chunk.min(len - recv_post_off);
                            self.backend.post_recv(
                                qp,
                                WR_KIND_RECV << 16,
                                r_base + recv_post_off as u64,
                                next_bytes as u32,
                                r_lkey,
                            )?;
                            recv_post_off += next_bytes;
                            in_flight += 1;
                        }
                    }
                }
            }
            Ok(())
        })();
        if res.is_err() {
            // Fence all in-flight WRs referencing caller-registered memory before returning so
            // dropping `RegisteredUcBuffer` can never race with live HCA DMA.
            self.fence_and_destroy_qp();
        }
        res
    }

    /// Zero-copy send + pipelined in-slot L2-hot NEON reduction into `dst`.
    ///
    /// DMAs directly out of the registered `send_bytes` buffer (eliminating the send staging
    /// memcpy) while reducing each completed L2-hot receive slot directly into `dst`.
    ///
    /// # Safety
    /// `send_bytes` must lie strictly within the memory range registered under `send_region_id`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exchange_reduce_registered_bytes(
        &mut self,
        dtype: crate::transport::CollectiveDtype,
        local_first: bool,
        send_region_id: u64,
        send_bytes: &[u8],
        local_reduce: &[u8],
        dst: &mut [u8],
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        let total = dst.len();
        let elem = dtype.element_bytes();
        if send_bytes.len() != total
            || local_reduce.len() != total
            || !total.is_multiple_of(elem)
        {
            return Err(LatticeError::Protocol(format!(
                "UC exchange_reduce_registered_bytes invalid lengths: send={} local={} dst={total}",
                send_bytes.len(),
                local_reduce.len()
            )));
        }
        if total == 0 {
            return Ok(());
        }
        let qp = self.active_qp()?;
        let s_lkey = self
            .registered_mrs
            .get(&send_region_id)
            .ok_or_else(|| {
                LatticeError::Protocol(format!(
                    "send region {send_region_id} is not registered on UC link"
                ))
            })?
            .lkey;
        let chunk = (uc_chunk_bytes_for_message(total) / elem) * elem;
        let res = (|| -> Result<(), LatticeError> {
            let s_base = send_bytes.as_ptr() as u64;
            let mut send_off = 0usize;
            let mut recv_post_off = 0usize;
            let mut recv_done_off = 0usize;
            let mut in_flight = 0usize;

            for slot in 0..UC_PIPELINE_SLOTS {
                if recv_post_off >= total {
                    break;
                }
                let n = chunk.min(total - recv_post_off);
                let wr_id = (WR_KIND_RECV << 16) | (slot as u64);
                self.backend.post_recv(
                    qp,
                    wr_id,
                    self.recv_slots[slot].addr(),
                    n as u32,
                    self.recv_slots[slot].lkey(),
                )?;
                recv_post_off += n;
                in_flight += 1;
            }
            for _ in 0..UC_PIPELINE_SLOTS {
                if send_off >= total {
                    break;
                }
                let n = chunk.min(total - send_off);
                self.backend.post_send(
                    qp,
                    WR_KIND_SEND << 16,
                    s_base + send_off as u64,
                    n as u32,
                    s_lkey,
                )?;
                send_off += n;
                in_flight += 1;
            }

            let started = Instant::now();
            let mut empty_polls = 0u64;
            let mut last_qp_check = started;
            let mut wc = [RdmaCompletion::default(); 16];

            while in_flight > 0 {
                let now = Instant::now();
                if now.duration_since(started) >= deadline {
                    return Err(LatticeError::Timeout {
                        operation: "rdma_uc_zero_copy_exchange_reduce".to_string(),
                        elapsed_ms: now.duration_since(started).as_millis() as u64,
                    });
                }
                let n = self.backend.poll_cq(self.cq, &mut wc)?;
                if n == 0 {
                    empty_polls += 1;
                    if empty_polls.is_multiple_of(UC_STALL_CHECK_POLLS) {
                        if now.duration_since(last_qp_check) >= UC_STALL_QUERY_INTERVAL {
                            last_qp_check = now;
                            let state = self.backend.query_qp_state(qp)?;
                            if state == IBV_QPS_ERR || state == IBV_QPS_SQE {
                                return Err(LatticeError::Transport(format!(
                                    "UC queue pair entered error state ({state})"
                                )));
                            }
                        }
                        std::thread::yield_now();
                    }
                    continue;
                }
                empty_polls = 0;
                for item in &wc[..n] {
                    if item.status != IBV_WC_SUCCESS {
                        return Err(LatticeError::Transport(format!(
                            "UC work completion failed (status={}, qp={}, wr_id={})",
                            item.status, item.qp_num, item.wr_id
                        )));
                    }
                    in_flight -= 1;
                    let kind = item.wr_id >> 16;
                    let slot = (item.wr_id & 0xffff) as usize;
                    if kind == WR_KIND_SEND {
                        if send_off < total {
                            let bytes = chunk.min(total - send_off);
                            self.backend.post_send(
                                qp,
                                WR_KIND_SEND << 16,
                                s_base + send_off as u64,
                                bytes as u32,
                                s_lkey,
                            )?;
                            send_off += bytes;
                            in_flight += 1;
                        }
                    } else if kind == WR_KIND_RECV {
                        let bytes = chunk.min(total - recv_done_off);
                        if item.byte_len as usize != bytes {
                            return Err(LatticeError::Transport(format!(
                                "UC zero-copy recv length mismatch: expected {bytes} bytes, got {}",
                                item.byte_len
                            )));
                        }
                        let r_slice = self.recv_slots[slot].as_slice(bytes);
                        let l_slice = &local_reduce[recv_done_off..recv_done_off + bytes];
                        let d_slice = &mut dst[recv_done_off..recv_done_off + bytes];
                        if local_first {
                            crate::reduce::reduce_sum_pair(dtype, l_slice, r_slice, d_slice)?;
                        } else {
                            crate::reduce::reduce_sum_pair(dtype, r_slice, l_slice, d_slice)?;
                        }
                        recv_done_off += bytes;
                        if recv_post_off < total {
                            let next_bytes = chunk.min(total - recv_post_off);
                            self.backend.post_recv(
                                qp,
                                item.wr_id,
                                self.recv_slots[slot].addr(),
                                next_bytes as u32,
                                self.recv_slots[slot].lkey(),
                            )?;
                            recv_post_off += next_bytes;
                            in_flight += 1;
                        }
                    }
                }
            }
            Ok(())
        })();
        if res.is_err() {
            self.fence_and_destroy_qp();
        }
        res
    }

    /// Directional send-only pipelined transfer (used by multi-node Ring collectives).
    pub fn send_bytes_only(
        &mut self,
        send_bytes: &[u8],
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        let total = send_bytes.len();
        if total == 0 {
            return Ok(());
        }
        let qp = self.active_qp()?;
        let chunk = uc_chunk_bytes_for_message(total);
        let mut send_off = 0usize;
        let mut in_flight = 0usize;
        for slot in 0..UC_PIPELINE_SLOTS {
            if send_off >= total {
                break;
            }
            let n = chunk.min(total - send_off);
            self.send_slots[slot]
                .as_mut_slice(n)
                .copy_from_slice(&send_bytes[send_off..send_off + n]);
            let wr_id = (WR_KIND_SEND << 16) | (slot as u64);
            self.backend.post_send(
                qp,
                wr_id,
                self.send_slots[slot].addr(),
                n as u32,
                self.send_slots[slot].lkey(),
            )?;
            send_off += n;
            in_flight += 1;
        }
        let started = Instant::now();
        let mut empty_polls = 0u64;
        let mut last_qp_check = started;
        let mut wc = [RdmaCompletion::default(); 16];
        while in_flight > 0 {
            let now = Instant::now();
            if now.duration_since(started) >= deadline {
                return Err(LatticeError::Timeout {
                    operation: "rdma_uc_send".to_string(),
                    elapsed_ms: now.duration_since(started).as_millis() as u64,
                });
            }
            let n = self.backend.poll_cq(self.cq, &mut wc)?;
            if n == 0 {
                empty_polls += 1;
                if empty_polls.is_multiple_of(UC_STALL_CHECK_POLLS) {
                    if now.duration_since(last_qp_check) >= UC_STALL_QUERY_INTERVAL {
                        last_qp_check = now;
                        let state = self.backend.query_qp_state(qp)?;
                        if state == IBV_QPS_ERR || state == IBV_QPS_SQE {
                            return Err(LatticeError::Transport(format!(
                                "UC queue pair entered error state ({state})"
                            )));
                        }
                    }
                    std::thread::yield_now();
                }
                continue;
            }
            empty_polls = 0;
            for item in &wc[..n] {
                if item.status != IBV_WC_SUCCESS {
                    return Err(LatticeError::Transport(format!(
                        "UC send completion failed (status={}, qp={})",
                        item.status, item.qp_num
                    )));
                }
                in_flight -= 1;
                let slot = (item.wr_id & 0xffff) as usize;
                if send_off < total {
                    let bytes = chunk.min(total - send_off);
                    self.send_slots[slot]
                        .as_mut_slice(bytes)
                        .copy_from_slice(&send_bytes[send_off..send_off + bytes]);
                    self.backend.post_send(
                        qp,
                        item.wr_id,
                        self.send_slots[slot].addr(),
                        bytes as u32,
                        self.send_slots[slot].lkey(),
                    )?;
                    send_off += bytes;
                    in_flight += 1;
                }
            }
        }
        Ok(())
    }

    /// Directional receive-only pipelined transfer (used by multi-node Ring collectives).
    pub fn recv_bytes_only(
        &mut self,
        recv_bytes: &mut [u8],
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        let total = recv_bytes.len();
        if total == 0 {
            return Ok(());
        }
        let qp = self.active_qp()?;
        let chunk = uc_chunk_bytes_for_message(total);
        let mut recv_post_off = 0usize;
        let mut recv_done_off = 0usize;
        let mut in_flight = 0usize;
        for slot in 0..UC_PIPELINE_SLOTS {
            if recv_post_off >= total {
                break;
            }
            let n = chunk.min(total - recv_post_off);
            let wr_id = (WR_KIND_RECV << 16) | (slot as u64);
            self.backend.post_recv(
                qp,
                wr_id,
                self.recv_slots[slot].addr(),
                n as u32,
                self.recv_slots[slot].lkey(),
            )?;
            recv_post_off += n;
            in_flight += 1;
        }
        let started = Instant::now();
        let mut empty_polls = 0u64;
        let mut last_qp_check = started;
        let mut wc = [RdmaCompletion::default(); 16];
        while in_flight > 0 {
            let now = Instant::now();
            if now.duration_since(started) >= deadline {
                return Err(LatticeError::Timeout {
                    operation: "rdma_uc_recv".to_string(),
                    elapsed_ms: now.duration_since(started).as_millis() as u64,
                });
            }
            let n = self.backend.poll_cq(self.cq, &mut wc)?;
            if n == 0 {
                empty_polls += 1;
                if empty_polls.is_multiple_of(UC_STALL_CHECK_POLLS) {
                    if now.duration_since(last_qp_check) >= UC_STALL_QUERY_INTERVAL {
                        last_qp_check = now;
                        let state = self.backend.query_qp_state(qp)?;
                        if state == IBV_QPS_ERR || state == IBV_QPS_SQE {
                            return Err(LatticeError::Transport(format!(
                                "UC queue pair entered error state ({state})"
                            )));
                        }
                    }
                    std::thread::yield_now();
                }
                continue;
            }
            empty_polls = 0;
            for item in &wc[..n] {
                if item.status != IBV_WC_SUCCESS {
                    return Err(LatticeError::Transport(format!(
                        "UC recv completion failed (status={}, qp={})",
                        item.status, item.qp_num
                    )));
                }
                in_flight -= 1;
                let slot = (item.wr_id & 0xffff) as usize;
                let bytes = chunk.min(total - recv_done_off);
                if item.byte_len as usize != bytes {
                    return Err(LatticeError::Transport(format!(
                        "UC recv length mismatch: expected {bytes} bytes, got {}",
                        item.byte_len
                    )));
                }
                recv_bytes[recv_done_off..recv_done_off + bytes]
                    .copy_from_slice(self.recv_slots[slot].as_slice(bytes));
                recv_done_off += bytes;
                if recv_post_off < total {
                    let next_bytes = chunk.min(total - recv_post_off);
                    self.backend.post_recv(
                        qp,
                        item.wr_id,
                        self.recv_slots[slot].addr(),
                        next_bytes as u32,
                        self.recv_slots[slot].lkey(),
                    )?;
                    recv_post_off += next_bytes;
                    in_flight += 1;
                }
            }
        }
        Ok(())
    }

    /// Execute an authenticated one-shot 4 KiB UC `FABRIC_CHECK` exchange and verify peer digest.
    pub fn fabric_check(
        &mut self,
        local_rank: u32,
        peer_rank: u32,
        deadline: Duration,
    ) -> Result<(), LatticeError> {
        let mut tx = [0u8; 4096];
        let mut rx = [0u8; 4096];
        fill_fabric_probe_payload(local_rank, peer_rank, &mut tx);
        self.exchange_bytes(&tx, &mut rx, deadline)?;
        let mut expected = [0u8; 4096];
        fill_fabric_probe_payload(peer_rank, local_rank, &mut expected);
        if rx != expected {
            return Err(LatticeError::Transport(format!(
                "UC FABRIC_CHECK payload mismatch from peer rank {peer_rank}"
            )));
        }
        Ok(())
    }
}

impl<B: RdmaBackend> Drop for UcLink<B> {
    fn drop(&mut self) {
        // Strict reverse RDMA teardown order: QP -> MRs -> CQ -> PD/device.
        // Destroying QP first fences in-flight DMA; clearing buffers deregisters every MR while
        // the protection domain and device context are still alive.
        self.fence_and_destroy_qp();
        for (_, mr) in self.registered_mrs.drain() {
            self.backend.dereg_mr(self.dev, mr.handle);
        }
        self.send_slots.clear();
        self.recv_slots.clear();
        self.backend.destroy_cq(self.dev, self.cq);
        self.backend.close_device(self.dev);
    }
}

/// Deterministic 4 KiB `FABRIC_CHECK` payload derived via SHA-256 over `(sender, receiver)`.
pub fn fill_fabric_probe_payload(sender_rank: u32, receiver_rank: u32, out: &mut [u8; 4096]) {
    let mut seed = Sha256::new();
    seed.update(b"superalloy-lattice-fabric-check-v1");
    seed.update(sender_rank.to_le_bytes());
    seed.update(receiver_rank.to_le_bytes());
    let base: [u8; 32] = seed.finalize().into();
    for (block_idx, chunk) in out.chunks_exact_mut(32).enumerate() {
        let mut h = Sha256::new();
        h.update(base);
        h.update((block_idx as u32).to_le_bytes());
        chunk.copy_from_slice(&h.finalize());
    }
}

static NEXT_TRANSPORT_ID: AtomicU64 = AtomicU64::new(1);

/// Lifetime-bound zero-copy RDMA buffer registered across every active link of a
/// [`UcCollectiveTransport`].
///
/// The `'a` lifetime statically guarantees that all MRs are deregistered before either the
/// underlying memory or the transport's protection domains are destroyed.
pub struct RegisteredUcBuffer<'a, B: RdmaBackend> {
    transport: &'a UcCollectiveTransport<B>,
    transport_id: u64,
    region_id: u64,
    ptr: *mut u8,
    logical_len: usize,
    owned_layout: Option<std::alloc::Layout>,
}

unsafe impl<B: RdmaBackend> Send for RegisteredUcBuffer<'_, B> {}
unsafe impl<B: RdmaBackend> Sync for RegisteredUcBuffer<'_, B> {}

impl<B: RdmaBackend> RegisteredUcBuffer<'_, B> {
    #[inline]
    pub fn len(&self) -> usize {
        self.logical_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.logical_len == 0
    }

    #[inline]
    pub fn region_id(&self) -> u64 {
        self.region_id
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.logical_len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.logical_len) }
    }
}

impl<B: RdmaBackend> Drop for RegisteredUcBuffer<'_, B> {
    fn drop(&mut self) {
        self.transport.deregister_region_all(self.region_id);
        if let Some(layout) = self.owned_layout {
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

/// Multi-rail UC RDMA collective engine supporting `PointToPoint`, `FullMesh`, and `Ring`
/// topologies within Apple Silicon's `1..=10` UC QP/host hardware ceiling.
pub struct UcCollectiveTransport<B: RdmaBackend> {
    transport_id: u64,
    world_size: u32,
    local_rank: u32,
    shape: FabricShape,
    rails_per_peer: usize,
    physical_rails: usize,
    multi_rail_min_bytes: usize,
    op_timeout: Duration,
    poisoned: AtomicBool,
    ops_completed: AtomicU64,
    bytes_transferred: AtomicU64,
    next_region_id: AtomicU64,
    /// `peer_links[peer_rank]` holds `rails_per_peer` links for directly connected peers.
    peer_links: Vec<Vec<Mutex<UcLink<B>>>>,
    rail_pool: RailThreadPool,
}

impl<B: RdmaBackend> UcCollectiveTransport<B> {
    pub fn new(
        world_size: u32,
        local_rank: u32,
        peer_links: Vec<Vec<UcLink<B>>>,
        multi_rail_min_bytes: usize,
        op_timeout: Duration,
    ) -> Result<Self, LatticeError> {
        if world_size < 2 || !world_size.is_power_of_two() || peer_links.len() != world_size as usize
        {
            return Err(LatticeError::InvalidTopology(format!(
                "invalid UC transport world_size={world_size} links={}",
                peer_links.len()
            )));
        }
        let mut rails_per_peer = 0usize;
        let mut total_qps = 0usize;
        for (p, links) in peer_links.iter().enumerate() {
            if p as u32 == local_rank {
                if !links.is_empty() {
                    return Err(LatticeError::InvalidTopology(
                        "local rank must not hold loopback peer links".to_string(),
                    ));
                }
            } else {
                if links.is_empty() || links.len() > MAX_UC_QPS_PER_HOST {
                    return Err(LatticeError::InvalidTopology(format!(
                        "peer rank {p} has {} UC channels (must be 1..={MAX_UC_QPS_PER_HOST})",
                        links.len()
                    )));
                }
                if rails_per_peer == 0 {
                    rails_per_peer = links.len();
                } else if links.len() != rails_per_peer {
                    return Err(LatticeError::InvalidTopology(
                        "all peers must have identical rail count".to_string(),
                    ));
                }
                total_qps += links.len();
            }
        }
        if total_qps > MAX_UC_QPS_PER_HOST {
            return Err(LatticeError::InvalidTopology(format!(
                "total host UC QPs {total_qps} exceeds hardware ceiling {MAX_UC_QPS_PER_HOST}"
            )));
        }
        let shape = if world_size == 2 {
            FabricShape::PointToPoint
        } else {
            FabricShape::FullMesh
        };
        let wrapped = peer_links
            .into_iter()
            .map(|links| links.into_iter().map(Mutex::new).collect())
            .collect();
        Ok(Self {
            transport_id: NEXT_TRANSPORT_ID.fetch_add(1, Ordering::Relaxed),
            world_size,
            local_rank,
            shape,
            rails_per_peer,
            physical_rails: rails_per_peer,
            multi_rail_min_bytes: multi_rail_min_bytes.max(16),
            op_timeout,
            poisoned: AtomicBool::new(false),
            ops_completed: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
            next_region_id: AtomicU64::new(1),
            peer_links: wrapped,
            // Size pool for all `total_qps` so FullMesh dispatches all peers × rails in one epoch
            // (zero OS thread spawns and zero multi-peer `dispatch_lock` cycle deadlocks!).
            rail_pool: RailThreadPool::new(total_qps.saturating_sub(1)),
        })
    }

    /// Construct a multi-node bidirectional Ring UC transport (`world_size >= 4`, power of two).
    ///
    /// Connects `local_rank` to `left_peer = (rank + world - 1) % world` via `left_links` and
    /// `right_peer = (rank + 1) % world` via `right_links` (e.g. 4x M5 Ultra with 3 cables per
    /// edge = 6 QPs/host, 12 cables total).
    pub fn new_ring(
        world_size: u32,
        local_rank: u32,
        left_links: Vec<UcLink<B>>,
        right_links: Vec<UcLink<B>>,
        multi_rail_min_bytes: usize,
        op_timeout: Duration,
    ) -> Result<Self, LatticeError> {
        if world_size < 4 || !world_size.is_power_of_two() || local_rank >= world_size {
            return Err(LatticeError::InvalidTopology(format!(
                "Ring UC transport requires power-of-two world_size >= 4 and rank < world_size \
                 (got world={world_size}, rank={local_rank})"
            )));
        }
        if left_links.is_empty() || left_links.len() != right_links.len() {
            return Err(LatticeError::InvalidTopology(format!(
                "Ring UC transport requires equal non-empty left/right rails (left={}, right={})",
                left_links.len(),
                right_links.len()
            )));
        }
        let rails_per_peer = left_links.len();
        let total_qps = rails_per_peer * 2;
        if total_qps > MAX_UC_QPS_PER_HOST {
            return Err(LatticeError::InvalidTopology(format!(
                "Ring UC transport total QPs {total_qps} exceeds hardware ceiling {MAX_UC_QPS_PER_HOST}"
            )));
        }
        let left_peer = ((local_rank + world_size - 1) % world_size) as usize;
        let right_peer = ((local_rank + 1) % world_size) as usize;
        let mut peer_links: Vec<Vec<Mutex<UcLink<B>>>> = (0..world_size as usize)
            .map(|_| Vec::new())
            .collect();
        peer_links[left_peer] = left_links.into_iter().map(Mutex::new).collect();
        peer_links[right_peer] = right_links.into_iter().map(Mutex::new).collect();

        Ok(Self {
            transport_id: NEXT_TRANSPORT_ID.fetch_add(1, Ordering::Relaxed),
            world_size,
            local_rank,
            shape: FabricShape::Ring,
            rails_per_peer,
            physical_rails: rails_per_peer,
            multi_rail_min_bytes: multi_rail_min_bytes.max(16),
            op_timeout,
            poisoned: AtomicBool::new(false),
            ops_completed: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
            next_region_id: AtomicU64::new(1),
            peer_links,
            // Ring steps run send(right_links) and recv(left_links) concurrently across 2*rails lanes.
            rail_pool: RailThreadPool::new(total_qps.saturating_sub(1)),
        })
    }

    #[inline]
    pub fn shape(&self) -> FabricShape {
        self.shape
    }

    fn deregister_region_all(&self, region_id: u64) {
        for links in &self.peer_links {
            for lm in links {
                let mut guard = lm.lock().unwrap_or_else(|e| e.into_inner());
                guard.deregister_region(region_id);
            }
        }
    }

    /// Allocate a 16 KiB-aligned zero-copy buffer registered across every active UC link.
    pub fn alloc_registered(&self, len: usize) -> Result<RegisteredUcBuffer<'_, B>, LatticeError> {
        self.ensure_healthy()?;
        let alloc_len = len.max(16_384).div_ceil(4096) * 4096;
        let layout = std::alloc::Layout::from_size_align(alloc_len, 16_384)
            .map_err(|e| LatticeError::Transport(format!("registered buffer layout: {e}")))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(LatticeError::Transport(
                "out of memory allocating registered RDMA buffer".to_string(),
            ));
        }
        let region_id = self.next_region_id.fetch_add(1, Ordering::Relaxed);
        if let Err(e) = unsafe { self.register_region_all(region_id, ptr, alloc_len) } {
            unsafe { std::alloc::dealloc(ptr, layout) };
            return Err(e);
        }
        Ok(RegisteredUcBuffer {
            transport: self,
            transport_id: self.transport_id,
            region_id,
            ptr,
            logical_len: len,
            owned_layout: Some(layout),
        })
    }

    /// Zero-copy register a caller-owned 4 KiB-aligned UMA buffer (e.g. Metal `MTLStorageModeShared`)
    /// across every active UC link.
    ///
    /// # Safety
    /// `ptr..ptr+len` must stay valid, pinned, and unmoved until the returned [`RegisteredUcBuffer`]
    /// is dropped.
    pub unsafe fn register_external(
        &self,
        ptr: *mut u8,
        len: usize,
    ) -> Result<RegisteredUcBuffer<'_, B>, LatticeError> {
        self.ensure_healthy()?;
        if ptr.is_null() || len == 0 || !(ptr as usize).is_multiple_of(4096) {
            return Err(LatticeError::Transport(
                "external zero-copy RDMA buffer must be non-null, non-empty, and 4 KiB-aligned"
                    .to_string(),
            ));
        }
        let region_id = self.next_region_id.fetch_add(1, Ordering::Relaxed);
        unsafe { self.register_region_all(region_id, ptr, len)? };
        Ok(RegisteredUcBuffer {
            transport: self,
            transport_id: self.transport_id,
            region_id,
            ptr,
            logical_len: len,
            owned_layout: None,
        })
    }

    unsafe fn register_region_all(
        &self,
        region_id: u64,
        ptr: *mut u8,
        len: usize,
    ) -> Result<(), LatticeError> {
        for links in &self.peer_links {
            for lm in links {
                let res = lm
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| unsafe { g.register_region(region_id, ptr, len) });
                if let Err(e) = res {
                    self.deregister_region_all(region_id);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Configure how many parallel UC QPs share each physical TB5 cable (`1..=4`).
    ///
    /// Expects `peer_links` ordered with stream index outer and physical cable inner so that
    /// `links[0..physical_rails]` covers every physical cable once for medium messages (`< 2 MiB`)
    /// while `>= 2 MiB` engages all `rails_per_peer` QPs to saturate full line rate.
    pub fn with_streams_per_rail(mut self, streams_per_rail: usize) -> Self {
        if streams_per_rail > 1 && self.rails_per_peer.is_multiple_of(streams_per_rail) {
            self.physical_rails = (self.rails_per_peer / streams_per_rail).max(1);
        } else {
            self.physical_rails = self.rails_per_peer;
        }
        self
    }

    #[inline]
    fn active_rails_for(&self, total: usize) -> usize {
        if total < self.multi_rail_min_bytes {
            1
        } else if total < 2 * 1024 * 1024 {
            self.physical_rails
        } else {
            self.rails_per_peer
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn ops_completed(&self) -> u64 {
        self.ops_completed.load(Ordering::Acquire)
    }

    pub fn bytes_transferred(&self) -> u64 {
        self.bytes_transferred.load(Ordering::Acquire)
    }

    fn ensure_healthy(&self) -> Result<(), LatticeError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(LatticeError::Transport(
                "UC collective transport is poisoned".to_string(),
            ));
        }
        Ok(())
    }

    /// Stripe a symmetric byte exchange across `1..=rails_per_peer` UC links using the persistent pool.
    pub fn exchange_with_peer(
        &self,
        peer: usize,
        send_buf: &[u8],
        recv_buf: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        if send_buf.len() != recv_buf.len() {
            return Err(LatticeError::Protocol(format!(
                "UC exchange_with_peer length mismatch: send={} recv={}",
                send_buf.len(),
                recv_buf.len()
            )));
        }
        if peer >= self.peer_links.len() || self.peer_links[peer].is_empty() {
            return Err(LatticeError::InvalidTopology(format!(
                "UC exchange_with_peer invalid peer rank {peer}"
            )));
        }
        let links = &self.peer_links[peer];
        let total = send_buf.len();
        let active_rails = self.active_rails_for(total);
        let res = if active_rails == 1 {
            let mut guard = links[0]
                .lock()
                .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))?;
            guard.exchange_bytes(send_buf, recv_buf, self.op_timeout)
        } else {
            let base = total / active_rails;
            let rem = total % active_rails;
            let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
            let recv_base = recv_buf.as_mut_ptr() as usize;
            let timeout = self.op_timeout;
            self.rail_pool.run(active_rails, |r| {
                let off = r * base + r.min(rem);
                let len = base + usize::from(r < rem);
                if len == 0 {
                    return;
                }
                let s_slice = &send_buf[off..off + len];
                let r_slice = unsafe {
                    std::slice::from_raw_parts_mut((recv_base as *mut u8).add(off), len)
                };
                let step = links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| g.exchange_bytes(s_slice, r_slice, timeout));
                if let Err(e) = step {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            match first_err.into_inner().unwrap() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((total * 2) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Exchange `chunk_bytes` simultaneously with every peer in a FullMesh in a single
    /// `RailThreadPool` epoch (zero OS thread spawns, deadlock-free across all `world` ranks).
    pub fn exchange_all_peers<'a, F>(
        &self,
        send_for_peer: F,
        recv_bufs: &mut [Vec<u8>],
        chunk_bytes: usize,
    ) -> Result<(), LatticeError>
    where
        F: Fn(usize) -> &'a [u8] + Sync,
    {
        self.ensure_healthy()?;
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        if recv_bufs.len() != world {
            return Err(LatticeError::InvalidTopology(format!(
                "exchange_all_peers recv_bufs len {} != world {world}",
                recv_bufs.len()
            )));
        }
        for (p, buf) in recv_bufs.iter_mut().enumerate() {
            if p != local && buf.len() < chunk_bytes {
                buf.resize(chunk_bytes, 0);
            }
        }
        if chunk_bytes == 0 {
            return Ok(());
        }
        let peers: Vec<usize> = (0..world).filter(|&p| p != local).collect();
        let recv_ptrs: Vec<usize> = recv_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();
        let active_rails = self.active_rails_for(chunk_bytes);
        let base = chunk_bytes / active_rails;
        let rem = chunk_bytes % active_rails;
        let timeout = self.op_timeout;
        let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);

        self.rail_pool.run(peers.len() * active_rails, |lane| {
            let peer = peers[lane / active_rails];
            let r = lane % active_rails;
            let off = r * base + r.min(rem);
            let len = base + usize::from(r < rem);
            if len == 0 {
                return;
            }
            let s_all = send_for_peer(peer);
            let s_slice = &s_all[off..off + len];
            let r_slice = unsafe {
                std::slice::from_raw_parts_mut((recv_ptrs[peer] as *mut u8).add(off), len)
            };
            let step = self.peer_links[peer][r]
                .lock()
                .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                .and_then(|mut g| g.exchange_bytes(s_slice, r_slice, timeout));
            if let Err(e) = step {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
            }
        });
        let res = match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((chunk_bytes * 2 * peers.len()) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Stripe TP2 AllGather across `1..=rails_per_peer` UC links, overlapping the local slice copy
    /// behind the initial posted TB5 RDMA work requests on every active rail worker.
    pub fn tp2_all_gather(
        &self,
        peer: usize,
        send_buf: &[u8],
        local_out: &mut [u8],
        peer_out: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        if send_buf.len() != local_out.len() || send_buf.len() != peer_out.len() {
            return Err(LatticeError::Protocol(format!(
                "UC tp2_all_gather length mismatch: send={} local={} peer={}",
                send_buf.len(),
                local_out.len(),
                peer_out.len()
            )));
        }
        if peer >= self.peer_links.len() || self.peer_links[peer].is_empty() {
            return Err(LatticeError::InvalidTopology(format!(
                "UC tp2_all_gather invalid peer rank {peer}"
            )));
        }
        let links = &self.peer_links[peer];
        let total = send_buf.len();
        let active_rails = self.active_rails_for(total);
        let timeout = self.op_timeout;
        let res = if active_rails == 1 {
            links[0]
                .lock()
                .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                .and_then(|mut g| {
                    g.exchange_bytes_with_local_copy(send_buf, peer_out, local_out, timeout)
                })
        } else {
            let base = total / active_rails;
            let rem = total % active_rails;
            let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
            let peer_base = peer_out.as_mut_ptr() as usize;
            let local_base = local_out.as_mut_ptr() as usize;
            self.rail_pool.run(active_rails, |r| {
                let off = r * base + r.min(rem);
                let len = base + usize::from(r < rem);
                if len == 0 {
                    return;
                }
                let s_slice = &send_buf[off..off + len];
                let p_slice = unsafe {
                    std::slice::from_raw_parts_mut((peer_base as *mut u8).add(off), len)
                };
                let l_slice = unsafe {
                    std::slice::from_raw_parts_mut((local_base as *mut u8).add(off), len)
                };
                let step = links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| {
                        g.exchange_bytes_with_local_copy(s_slice, p_slice, l_slice, timeout)
                    });
                if let Err(e) = step {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            match first_err.into_inner().unwrap() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((total * 2) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Zero-alloc fused TP2 per-rail UC exchange + pipelined in-slot L2-hot NEON reduction.
    pub fn tp2_fused_exchange_reduce(
        &self,
        peer: usize,
        dtype: crate::transport::CollectiveDtype,
        send_slice: &[u8],
        local_reduce_slice: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let total = dst.len();
        let elem = dtype.element_bytes();
        if send_slice.len() != total
            || local_reduce_slice.len() != total
            || !total.is_multiple_of(elem)
        {
            return Err(LatticeError::Protocol(format!(
                "UC tp2_fused_exchange_reduce invalid lengths: send={} local={} dst={total} dtype={dtype:?}",
                send_slice.len(),
                local_reduce_slice.len()
            )));
        }
        if peer >= self.peer_links.len() || self.peer_links[peer].is_empty() {
            return Err(LatticeError::InvalidTopology(format!(
                "UC tp2_fused_exchange_reduce invalid peer rank {peer}"
            )));
        }
        let links = &self.peer_links[peer];
        let active_rails = self.active_rails_for(total);
        let local_first = self.local_rank == 0;
        let timeout = self.op_timeout;

        let res = if active_rails == 1 {
            links[0]
                .lock()
                .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                .and_then(|mut guard| {
                    guard.exchange_reduce_bytes(
                        dtype,
                        local_first,
                        send_slice,
                        local_reduce_slice,
                        dst,
                        timeout,
                    )
                })
        } else {
            let units = total / elem;
            let base = units / active_rails;
            let rem = units % active_rails;
            let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
            let dst_base = dst.as_mut_ptr() as usize;
            self.rail_pool.run(active_rails, |r| {
                let off = (r * base + r.min(rem)) * elem;
                let len = (base + usize::from(r < rem)) * elem;
                if len == 0 {
                    return;
                }
                let s_stripe = &send_slice[off..off + len];
                let l_stripe = &local_reduce_slice[off..off + len];
                let d_stripe = unsafe {
                    std::slice::from_raw_parts_mut((dst_base as *mut u8).add(off), len)
                };
                let step = links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| {
                        g.exchange_reduce_bytes(
                            dtype,
                            local_first,
                            s_stripe,
                            l_stripe,
                            d_stripe,
                            timeout,
                        )
                    });
                if let Err(e) = step {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            match first_err.into_inner().unwrap() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((total * 2) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Zero-copy TP2 AllGather between explicitly registered [`RegisteredUcBuffer`]s.
    ///
    /// DMAs directly from `src` into `dst[peer * chunk ..]` across active TB5 QPs with zero CPU
    /// staging copies, overlapping the local slice copy behind initial posted WRs. Falls back
    /// cleanly to [`CollectiveTransport::all_gather`] for `world > 2`.
    pub fn all_gather_registered(
        &self,
        src: &RegisteredUcBuffer<'_, B>,
        dst: &mut RegisteredUcBuffer<'_, B>,
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        if src.transport_id != self.transport_id || dst.transport_id != self.transport_id {
            return Err(LatticeError::Protocol(
                "RegisteredUcBuffer belongs to a different UcCollectiveTransport".to_string(),
            ));
        }
        if src.region_id == dst.region_id {
            return Err(LatticeError::Protocol(
                "all_gather_registered requires distinct src and dst buffers".to_string(),
            ));
        }
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let chunk = src.len();
        if dst.len() != chunk * world {
            return Err(LatticeError::Protocol(format!(
                "UC all_gather_registered output length {} != {} * {world}",
                dst.len(),
                chunk
            )));
        }
        if world != 2 {
            return crate::transport::CollectiveTransport::all_gather(
                self,
                src.as_slice(),
                dst.as_mut_slice(),
            );
        }
        let peer = 1 - local;
        let links = &self.peer_links[peer];
        let active_rails = self.active_rails_for(chunk);
        let timeout = self.op_timeout;
        let send_id = src.region_id;
        let recv_id = dst.region_id;
        let src_slice = src.as_slice();
        let (first, second) = dst.as_mut_slice().split_at_mut(chunk);
        let (local_out, peer_out) = if local == 0 {
            (first, second)
        } else {
            (second, first)
        };
        let res = if active_rails == 1 {
            links[0]
                .lock()
                .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                .and_then(|mut g| unsafe {
                    g.exchange_registered_bytes(
                        send_id,
                        src_slice.as_ptr(),
                        recv_id,
                        peer_out.as_mut_ptr(),
                        chunk,
                        Some(local_out),
                        timeout,
                    )
                })
        } else {
            let base = chunk / active_rails;
            let rem = chunk % active_rails;
            let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
            let src_base = src_slice.as_ptr() as usize;
            let peer_base = peer_out.as_mut_ptr() as usize;
            let local_base = local_out.as_mut_ptr() as usize;
            self.rail_pool.run(active_rails, |r| {
                let off = r * base + r.min(rem);
                let len = base + usize::from(r < rem);
                if len == 0 {
                    return;
                }
                let l_slice = unsafe {
                    std::slice::from_raw_parts_mut((local_base as *mut u8).add(off), len)
                };
                let step = links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| unsafe {
                        g.exchange_registered_bytes(
                            send_id,
                            (src_base as *const u8).add(off),
                            recv_id,
                            (peer_base as *mut u8).add(off),
                            len,
                            Some(l_slice),
                            timeout,
                        )
                    });
                if let Err(e) = step {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            match first_err.into_inner().unwrap() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((chunk * 2) as u64, Ordering::Relaxed);
            self.bump_ops();
        }
        res
    }

    fn tp2_fused_exchange_reduce_registered(
        &self,
        peer: usize,
        dtype: crate::transport::CollectiveDtype,
        send_region_id: u64,
        send_slice: &[u8],
        local_reduce_slice: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        let total = dst.len();
        let elem = dtype.element_bytes();
        if send_slice.len() != total
            || local_reduce_slice.len() != total
            || !total.is_multiple_of(elem)
        {
            return Err(LatticeError::Protocol(format!(
                "UC registered exchange_reduce invalid lengths: send={} local={} dst={total}",
                send_slice.len(),
                local_reduce_slice.len()
            )));
        }
        let links = &self.peer_links[peer];
        let active_rails = self.active_rails_for(total);
        let local_first = self.local_rank == 0;
        let timeout = self.op_timeout;
        let res = if active_rails == 1 {
            links[0]
                .lock()
                .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                .and_then(|mut g| unsafe {
                    g.exchange_reduce_registered_bytes(
                        dtype,
                        local_first,
                        send_region_id,
                        send_slice,
                        local_reduce_slice,
                        dst,
                        timeout,
                    )
                })
        } else {
            let units = total / elem;
            let base = units / active_rails;
            let rem = units % active_rails;
            let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
            let dst_base = dst.as_mut_ptr() as usize;
            self.rail_pool.run(active_rails, |r| {
                let off = (r * base + r.min(rem)) * elem;
                let len = (base + usize::from(r < rem)) * elem;
                if len == 0 {
                    return;
                }
                let s_stripe = &send_slice[off..off + len];
                let l_stripe = &local_reduce_slice[off..off + len];
                let d_stripe = unsafe {
                    std::slice::from_raw_parts_mut((dst_base as *mut u8).add(off), len)
                };
                let step = links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| unsafe {
                        g.exchange_reduce_registered_bytes(
                            dtype,
                            local_first,
                            send_region_id,
                            s_stripe,
                            l_stripe,
                            d_stripe,
                            timeout,
                        )
                    });
                if let Err(e) = step {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            match first_err.into_inner().unwrap() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((total * 2) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Zero-copy send + pipelined in-slot HW-NEON BF16/F32 AllReduce on registered buffers.
    pub fn all_reduce_sum_registered(
        &self,
        dtype: crate::transport::CollectiveDtype,
        src: &RegisteredUcBuffer<'_, B>,
        dst: &mut RegisteredUcBuffer<'_, B>,
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        if src.transport_id != self.transport_id || dst.transport_id != self.transport_id {
            return Err(LatticeError::Protocol(
                "RegisteredUcBuffer belongs to a different UcCollectiveTransport".to_string(),
            ));
        }
        if src.region_id == dst.region_id {
            return Err(LatticeError::Protocol(
                "all_reduce_sum_registered requires distinct src and dst buffers".to_string(),
            ));
        }
        if self.world_size != 2 {
            return crate::transport::CollectiveTransport::all_reduce_sum(
                self,
                dtype,
                src.as_slice(),
                dst.as_mut_slice(),
            );
        }
        let peer = (1 - self.local_rank) as usize;
        let s = src.as_slice();
        self.tp2_fused_exchange_reduce_registered(peer, dtype, src.region_id, s, s, dst.as_mut_slice())?;
        self.bump_ops();
        Ok(())
    }

    /// Zero-copy send + pipelined in-slot HW-NEON ReduceScatter on registered buffers.
    pub fn reduce_scatter_sum_registered(
        &self,
        dtype: crate::transport::CollectiveDtype,
        src: &RegisteredUcBuffer<'_, B>,
        dst: &mut RegisteredUcBuffer<'_, B>,
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        if src.transport_id != self.transport_id || dst.transport_id != self.transport_id {
            return Err(LatticeError::Protocol(
                "RegisteredUcBuffer belongs to a different UcCollectiveTransport".to_string(),
            ));
        }
        if src.region_id == dst.region_id {
            return Err(LatticeError::Protocol(
                "reduce_scatter_sum_registered requires distinct src and dst buffers".to_string(),
            ));
        }
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let shard = dst.len();
        if src.len() != shard * world || !shard.is_multiple_of(dtype.element_bytes()) {
            return Err(LatticeError::Protocol(format!(
                "UC reduce_scatter_sum_registered invalid sizes: src={} dst={} world={world}",
                src.len(),
                shard
            )));
        }
        if world != 2 {
            return crate::transport::CollectiveTransport::reduce_scatter_sum(
                self,
                dtype,
                src.as_slice(),
                dst.as_mut_slice(),
            );
        }
        let peer = 1 - local;
        let s = src.as_slice();
        let send_shard = &s[peer * shard..(peer + 1) * shard];
        let local_shard = &s[local * shard..(local + 1) * shard];
        self.tp2_fused_exchange_reduce_registered(
            peer,
            dtype,
            src.region_id,
            send_shard,
            local_shard,
            dst.as_mut_slice(),
        )?;
        self.bump_ops();
        Ok(())
    }

    /// Simultaneous Ring step: stripe `send_buf` to `right_peer` while striping `recv_buf` from
    /// `left_peer` across parallel TB5 cables.
    pub fn ring_send_recv(&self, send_buf: &[u8], recv_buf: &mut [u8]) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        if self.shape != FabricShape::Ring {
            return Err(LatticeError::InvalidTopology(
                "ring_send_recv requires FabricShape::Ring".to_string(),
            ));
        }
        if send_buf.len() != recv_buf.len() {
            return Err(LatticeError::Protocol(format!(
                "ring_send_recv length mismatch: send={} recv={}",
                send_buf.len(),
                recv_buf.len()
            )));
        }
        let total = send_buf.len();
        if total == 0 {
            return Ok(());
        }
        let left_peer = ((self.local_rank + self.world_size - 1) % self.world_size) as usize;
        let right_peer = ((self.local_rank + 1) % self.world_size) as usize;
        let left_links = &self.peer_links[left_peer];
        let right_links = &self.peer_links[right_peer];
        let active_rails = self.active_rails_for(total);
        let timeout = self.op_timeout;

        let base = total / active_rails;
        let rem = total % active_rails;
        let recv_base = recv_buf.as_mut_ptr() as usize;
        let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
        // Dispatch all `2 * active_rails` directional lanes (0..active_rails send right,
        // active_rails..2*active_rails recv left) on the persistent `RailThreadPool` (zero OS spawns).
        self.rail_pool.run(active_rails * 2, |lane| {
            let is_recv = lane >= active_rails;
            let r = if is_recv { lane - active_rails } else { lane };
            let off = r * base + r.min(rem);
            let len = base + usize::from(r < rem);
            if len == 0 {
                return;
            }
            let step = if is_recv {
                let r_slice = unsafe {
                    std::slice::from_raw_parts_mut((recv_base as *mut u8).add(off), len)
                };
                left_links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| g.recv_bytes_only(r_slice, timeout))
            } else {
                let s_slice = &send_buf[off..off + len];
                right_links[r]
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))
                    .and_then(|mut g| g.send_bytes_only(s_slice, timeout))
            };
            if let Err(e) = step {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
            }
        });
        let res = match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((total * 2) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Bandwidth-optimal Ring AllGather (`world - 1` steps directly into `dst`).
    pub fn ring_all_gather(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let chunk = src.len();
        if dst.len() != chunk * world {
            return Err(LatticeError::Protocol(format!(
                "ring_all_gather output length {} != {} * {world}",
                dst.len(),
                chunk
            )));
        }
        dst[local * chunk..(local + 1) * chunk].copy_from_slice(src);
        for step in 0..(world - 1) {
            let send_idx = (local + world - step) % world;
            let recv_idx = (local + world - step - 1) % world;
            let send_off = send_idx * chunk;
            let recv_off = recv_idx * chunk;
            debug_assert_ne!(send_idx, recv_idx);
            let (send_slice, recv_slice) = if send_off < recv_off {
                let (lo, hi) = dst.split_at_mut(recv_off);
                (&lo[send_off..send_off + chunk], &mut hi[..chunk])
            } else {
                let (lo, hi) = dst.split_at_mut(send_off);
                (&hi[..chunk], &mut lo[recv_off..recv_off + chunk])
            };
            self.ring_send_recv(send_slice, recv_slice)?;
        }
        Ok(())
    }

    /// Bandwidth-optimal Ring ReduceScatter (`world - 1` steps, rank `r` receives reduced shard `r`).
    pub fn ring_reduce_scatter_sum(
        &self,
        dtype: crate::transport::CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let shard = dst.len();
        let elem = dtype.element_bytes();
        if src.len() != shard * world || !shard.is_multiple_of(elem) {
            return Err(LatticeError::Protocol(format!(
                "ring_reduce_scatter_sum invalid sizes: src={} dst={} world={world}",
                src.len(),
                shard
            )));
        }
        let mut accum = src.to_vec();
        let mut rx = vec![0u8; shard];
        for step in 0..(world - 1) {
            let send_idx = (local + world - 1 - step) % world;
            let recv_idx = (local + world - 2 - step) % world;
            let send_off = send_idx * shard;
            let recv_off = recv_idx * shard;
            self.ring_send_recv(&accum[send_off..send_off + shard], &mut rx)?;
            crate::reduce::reduce_sum_in_place(dtype, &mut accum[recv_off..recv_off + shard], &rx)?;
        }
        dst.copy_from_slice(&accum[local * shard..(local + 1) * shard]);
        Ok(())
    }

    pub fn run_fabric_check(&self) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        for (peer, links) in self.peer_links.iter().enumerate() {
            if peer as u32 == self.local_rank {
                continue;
            }
            for link_mutex in links {
                let mut guard = link_mutex
                    .lock()
                    .map_err(|_| LatticeError::Transport("UC link mutex poisoned".into()))?;
                if let Err(e) = guard.fabric_check(self.local_rank, peer as u32, self.op_timeout) {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    #[inline]
    pub fn local_rank(&self) -> u32 {
        self.local_rank
    }

    #[inline]
    pub fn rails_per_peer(&self) -> usize {
        self.rails_per_peer
    }

    #[inline]
    pub fn bump_ops(&self) {
        self.ops_completed.fetch_add(1, Ordering::Relaxed);
    }
}

// ============================================================================
// Deterministic in-memory MockRdma fabric for CPU unit tests (zero hardware dep)
// ============================================================================

#[derive(Default)]
struct MockQpState {
    cq_id: u64,
    peer_qp_num: Option<u32>,
    state: u32,
    posted_recvs: VecDeque<(u64, u64, u32)>,
    pending_inbound: VecDeque<Vec<u8>>,
    drop_next_sends: u32,
}

#[derive(Default)]
struct MockFabricInner {
    next_id: u64,
    next_qpn: u32,
    cqs: HashMap<u64, VecDeque<RdmaCompletion>>,
    qps: HashMap<u32, MockQpState>,
    active_mrs: std::collections::HashSet<u64>,
}

/// Deterministic in-memory UC verbs fabric supporting paired QPs and packet-drop/error injection.
#[derive(Clone, Default)]
pub struct MockRdma {
    inner: Arc<Mutex<MockFabricInner>>,
}

impl MockRdma {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(MockFabricInner {
                next_id: 1,
                next_qpn: 100,
                cqs: HashMap::new(),
                qps: HashMap::new(),
                active_mrs: std::collections::HashSet::new(),
            })),
        }
    }

    /// Return whether `qp_num` is still live (not yet destroyed via `destroy_qp`).
    pub fn is_qp_alive(&self, qp_num: u32) -> bool {
        self.inner.lock().unwrap().qps.contains_key(&qp_num)
    }

    /// Return the current count of live (registered and not yet deregistered) mock MRs.
    pub fn active_mr_count(&self) -> usize {
        self.inner.lock().unwrap().active_mrs.len()
    }

    /// Inject a simulated UC packet drop on the next `count` sends from `qp_num`.
    pub fn inject_drop(&self, qp_num: u32, count: u32) {
        let mut g = self.inner.lock().unwrap();
        if let Some(qp) = g.qps.get_mut(&qp_num) {
            qp.drop_next_sends = count;
        }
    }

    /// Force a QP into `IBV_QPS_ERR` to test stall-check fault containment.
    pub fn inject_qp_error(&self, qp_num: u32) {
        let mut g = self.inner.lock().unwrap();
        if let Some(qp) = g.qps.get_mut(&qp_num) {
            qp.state = IBV_QPS_ERR;
        }
    }
}

impl RdmaBackend for MockRdma {
    type DevHandle = u64;
    type MrHandle = u64;
    type CqHandle = u64;
    type QpHandle = u32;

    fn open_device(&self, name: &str) -> Result<(Self::DevHandle, RdmaPortInfo), LatticeError> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        let hash = Sha256::digest(name.as_bytes());
        let mut gid = [0u8; 16];
        gid[10] = 0xff;
        gid[11] = 0xff;
        gid[12] = 169;
        gid[13] = 254;
        gid[14] = hash[0];
        gid[15] = (id as u8).max(1);
        Ok((
            id,
            RdmaPortInfo {
                lid: id as u16,
                sgid_index: 1,
                gid,
                active_mtu: IBV_MTU_4096,
            },
        ))
    }

    fn close_device(&self, _dev: Self::DevHandle) {}

    unsafe fn reg_mr(
        &self,
        _dev: Self::DevHandle,
        _addr: *mut u8,
        _len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, LatticeError> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.active_mrs.insert(id);
        Ok(RegisteredMr {
            handle: id,
            lkey: id as u32,
        })
    }

    fn dereg_mr(&self, _dev: Self::DevHandle, mr: Self::MrHandle) {
        let mut g = self.inner.lock().unwrap();
        g.active_mrs.remove(&mr);
    }

    fn create_cq(&self, _dev: Self::DevHandle, _entries: i32) -> Result<Self::CqHandle, LatticeError> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.cqs.insert(id, VecDeque::new());
        Ok(id)
    }

    fn destroy_cq(&self, _dev: Self::DevHandle, cq: Self::CqHandle) {
        let mut g = self.inner.lock().unwrap();
        g.cqs.remove(&cq);
    }

    fn create_uc_qp_init(
        &self,
        _dev: Self::DevHandle,
        cq: Self::CqHandle,
        _max_send_wr: u32,
        _max_recv_wr: u32,
    ) -> Result<CreatedUcQp<Self::QpHandle>, LatticeError> {
        let mut g = self.inner.lock().unwrap();
        let qpn = g.next_qpn;
        g.next_qpn += 1;
        g.qps.insert(
            qpn,
            MockQpState {
                cq_id: cq,
                peer_qp_num: None,
                state: IBV_QPS_INIT,
                posted_recvs: VecDeque::new(),
                pending_inbound: VecDeque::new(),
                drop_next_sends: 0,
            },
        );
        Ok(CreatedUcQp {
            handle: qpn,
            qp_num: qpn,
        })
    }

    fn connect_uc_qp(
        &self,
        qp: Self::QpHandle,
        _sgid_index: u8,
        _local_psn: u32,
        _path_mtu: u32,
        dst: &RdmaDestination,
    ) -> Result<(), LatticeError> {
        if dst.qp_num == 0 || !is_ipv4_mapped_gid(&dst.gid) {
            return Err(LatticeError::Protocol(
                "mock connect_uc_qp requires non-zero qp_num and IPv4-mapped GID".to_string(),
            ));
        }
        let mut g = self.inner.lock().unwrap();
        let state = g
            .qps
            .get_mut(&qp)
            .ok_or_else(|| LatticeError::Transport(format!("unknown mock QP {qp}")))?;
        if state.state != IBV_QPS_INIT {
            return Err(LatticeError::Transport(format!(
                "mock QP {qp} must be in INIT before RTR/RTS (state={})",
                state.state
            )));
        }
        // Validate explicit INIT -> RTR -> RTS progression.
        state.peer_qp_num = Some(dst.qp_num);
        state.state = IBV_QPS_RTR;
        state.state = IBV_QPS_RTS;
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        let mut g = self.inner.lock().unwrap();
        g.qps.remove(&qp);
    }

    fn post_send(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        addr: u64,
        len: u32,
        _lkey: u32,
    ) -> Result<(), LatticeError> {
        let payload = unsafe { std::slice::from_raw_parts(addr as *const u8, len as usize) }.to_vec();
        let mut g = self.inner.lock().unwrap();
        let (src_cq, peer_qpn, dropped) = {
            let src = g
                .qps
                .get_mut(&qp)
                .ok_or_else(|| LatticeError::Transport(format!("unknown mock QP {qp}")))?;
            if src.state != IBV_QPS_RTS {
                return Err(LatticeError::Transport(format!(
                    "mock QP {qp} not in RTS (state={})",
                    src.state
                )));
            }
            let drop_this = if src.drop_next_sends > 0 {
                src.drop_next_sends -= 1;
                true
            } else {
                false
            };
            (src.cq_id, src.peer_qp_num, drop_this)
        };
        if let Some(cq) = g.cqs.get_mut(&src_cq) {
            cq.push_back(RdmaCompletion {
                wr_id,
                status: IBV_WC_SUCCESS,
                byte_len: len,
                qp_num: qp,
            });
        }
        if dropped {
            return Ok(());
        }
        let Some(peer_qpn) = peer_qpn else {
            return Err(LatticeError::Transport("mock QP not connected".into()));
        };
        let maybe_recv = {
            let dst = g
                .qps
                .get_mut(&peer_qpn)
                .ok_or_else(|| LatticeError::Transport(format!("missing peer QP {peer_qpn}")))?;
            if let Some(recv_entry) = dst.posted_recvs.pop_front() {
                Some((dst.cq_id, recv_entry))
            } else {
                dst.pending_inbound.push_back(payload.clone());
                None
            }
        };
        if let Some((dst_cq, (recv_wr_id, recv_addr, recv_len))) = maybe_recv {
            let copy_len = payload.len().min(recv_len as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), recv_addr as *mut u8, copy_len);
            }
            if let Some(cq) = g.cqs.get_mut(&dst_cq) {
                cq.push_back(RdmaCompletion {
                    wr_id: recv_wr_id,
                    status: IBV_WC_SUCCESS,
                    byte_len: copy_len as u32,
                    qp_num: peer_qpn,
                });
            }
        }
        Ok(())
    }

    fn post_recv(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        addr: u64,
        len: u32,
        _lkey: u32,
    ) -> Result<(), LatticeError> {
        let mut g = self.inner.lock().unwrap();
        let (cq_id, pending) = {
            let dst = g
                .qps
                .get_mut(&qp)
                .ok_or_else(|| LatticeError::Transport(format!("unknown mock QP {qp}")))?;
            if let Some(payload) = dst.pending_inbound.pop_front() {
                (dst.cq_id, Some(payload))
            } else {
                dst.posted_recvs.push_back((wr_id, addr, len));
                (dst.cq_id, None)
            }
        };
        if let Some(payload) = pending {
            let copy_len = payload.len().min(len as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), addr as *mut u8, copy_len);
            }
            if let Some(cq) = g.cqs.get_mut(&cq_id) {
                cq.push_back(RdmaCompletion {
                    wr_id,
                    status: IBV_WC_SUCCESS,
                    byte_len: copy_len as u32,
                    qp_num: qp,
                });
            }
        }
        Ok(())
    }

    fn poll_cq(
        &self,
        cq: Self::CqHandle,
        out: &mut [RdmaCompletion],
    ) -> Result<usize, LatticeError> {
        let mut g = self.inner.lock().unwrap();
        let queue = g
            .cqs
            .get_mut(&cq)
            .ok_or_else(|| LatticeError::Transport(format!("unknown mock CQ {cq}")))?;
        let mut count = 0usize;
        while count < out.len() {
            let Some(item) = queue.pop_front() else {
                break;
            };
            out[count] = item;
            count += 1;
        }
        Ok(count)
    }

    fn query_qp_state(&self, qp: Self::QpHandle) -> Result<u32, LatticeError> {
        let g = self.inner.lock().unwrap();
        let state = g
            .qps
            .get(&qp)
            .ok_or_else(|| LatticeError::Transport(format!("unknown mock QP {qp}")))?;
        Ok(state.state)
    }
}
