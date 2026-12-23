use crate::util::linear_scan::Region;
use crate::util::metadata::side_metadata::SideMetadataSpec;
use crate::util::metadata::side_metadata::spec_defs::{
    COMPRESSOR_MARK, IBM_MC_ALLOC, IBM_MC_OFFSET_VECTOR,
};
use crate::util::Address;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

pub const SNAPSHOT_MAGIC: &[u8; 8] = b"MMTKCSN1";
pub const SNAPSHOT_VERSION: u32 = 1;
pub const PLAN_NEW_PASS: u32 = 1;
pub const PLAN_NEXT_PASS: u32 = 2;

const HEADER_BYTES: usize = 128;

#[derive(Clone)]
struct SnapshotConfig {
    out_path: String,
    target_gc: usize,
}

static SNAPSHOT_CFG: OnceLock<Option<SnapshotConfig>> = OnceLock::new();
static GC_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn config() -> Option<&'static SnapshotConfig> {
    SNAPSHOT_CFG
        .get_or_init(|| {
            let out_path = std::env::var("MMTK_SNAPSHOT_OUT").ok()?;
            let out_path = out_path.trim().to_string();
            if out_path.is_empty() {
                return None;
            }
            let target_gc = std::env::var("MMTK_SNAPSHOT_GC")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v >= 1)
                .unwrap_or(1);
            Some(SnapshotConfig {
                out_path,
                target_gc,
            })
        })
        .as_ref()
}

pub struct SnapshotObject {
    pub old_addr: u64,
    pub size: u32,
    pub align: u16,
    pub align_offset: i16,
    pub edges: Vec<(u32, u64)>, // (slot_offset_from_old_addr, target_old_addr)
}

pub struct SnapshotMeta {
    pub plan_id: u32,
    pub space_start: Address,
    pub space_end: Address,
    pub side_buf_base: usize,
    pub far_dist_bytes: usize,
    pub side_buf_cap: usize,
}

/// If `MMTK_SNAPSHOT_OUT` is configured and the current GC matches `MMTK_SNAPSHOT_GC`,
/// invokes `collect` to gather live objects + in-space edges and writes the binary snapshot.
pub fn maybe_capture_snapshot<F>(meta: SnapshotMeta, collect: F)
where
    F: FnOnce() -> Vec<SnapshotObject>,
{
    let Some(cfg) = config() else {
        return;
    };
    let gc_index = GC_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    if gc_index != cfg.target_gc {
        return;
    }

    let objects = collect();
    let num_objects = objects.len() as u64;
    let num_edges: u64 = objects.iter().map(|o| o.edges.len() as u64).sum();

    if let Err(e) = write_snapshot(
        &cfg.out_path,
        gc_index as u64,
        &meta,
        &objects,
        num_objects,
        num_edges,
    ) {
        eprintln!(
            "[gc_cache_snapshot] ERROR writing {}: {}",
            cfg.out_path, e
        );
    } else {
        eprintln!(
            "[gc_cache_snapshot] wrote {} (plan={}, gc={}, objs={}, edges={}, space=[{:#x}..{:#x}))",
            cfg.out_path,
            if meta.plan_id == PLAN_NEW_PASS {
                "NewPass"
            } else {
                "NextPass"
            },
            gc_index,
            num_objects,
            num_edges,
            meta.space_start.as_usize(),
            meta.space_end.as_usize(),
        );
    }
}

/// Scan marked objects in `[start, end)` using `MARK_SPEC` in ascending address order,
/// matching `compact_fast_impl`'s scan order.
pub fn scan_marked_addrs(start: Address, end: Address, mut f: impl FnMut(Address)) {
    const MARK_SPEC: SideMetadataSpec = COMPRESSOR_MARK;
    MARK_SPEC.scan_non_zero_values::<u8>(start, end, &mut |addr: Address| {
        f(addr);
    });
}

/// Keep a tiny dummy helper for Block::BYTES consistency check.
#[derive(Copy, Clone)]
struct Block256;
impl Region for Block256 {
    const LOG_BYTES: usize = 8;
    fn from_aligned_address(_address: Address) -> Self {
        Self
    }
    fn start(&self) -> Address {
        Address::ZERO
    }
}

fn write_snapshot(
    out_path: &str,
    gc_index: u64,
    meta: &SnapshotMeta,
    objects: &[SnapshotObject],
    num_objects: u64,
    num_edges: u64,
) -> std::io::Result<()> {
    let path = Path::new(out_path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

    let mark_base = COMPRESSOR_MARK.get_absolute_offset().as_usize() as u64;
    let alloc_base = IBM_MC_ALLOC.get_absolute_offset().as_usize() as u64;
    let offset_base = IBM_MC_OFFSET_VECTOR.get_absolute_offset().as_usize() as u64;

    let mut header = [0u8; HEADER_BYTES];
    header[0..8].copy_from_slice(SNAPSHOT_MAGIC);
    header[8..12].copy_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&meta.plan_id.to_le_bytes());
    header[16..24].copy_from_slice(&gc_index.to_le_bytes());
    header[24..32].copy_from_slice(&(meta.space_start.as_usize() as u64).to_le_bytes());
    header[32..40].copy_from_slice(&(meta.space_end.as_usize() as u64).to_le_bytes());
    header[40..48].copy_from_slice(&mark_base.to_le_bytes());
    header[48..56].copy_from_slice(&alloc_base.to_le_bytes());
    header[56..64].copy_from_slice(&offset_base.to_le_bytes());
    header[64..72].copy_from_slice(&(meta.side_buf_base as u64).to_le_bytes());
    header[72..80].copy_from_slice(&(meta.far_dist_bytes as u64).to_le_bytes());
    header[80..88].copy_from_slice(&(meta.side_buf_cap as u64).to_le_bytes());
    header[88..96].copy_from_slice(&num_objects.to_le_bytes());
    header[96..104].copy_from_slice(&num_edges.to_le_bytes());
    header[104..108].copy_from_slice(&(Block256::BYTES as u32).to_le_bytes());
    // bytes 108..128 reserved (0)
    w.write_all(&header)?;

    for obj in objects {
        w.write_all(&obj.old_addr.to_le_bytes())?;
        w.write_all(&obj.size.to_le_bytes())?;
        w.write_all(&obj.align.to_le_bytes())?;
        w.write_all(&obj.align_offset.to_le_bytes())?;
        w.write_all(&(obj.edges.len() as u32).to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;
        for &(slot_off, target_addr) in &obj.edges {
            w.write_all(&slot_off.to_le_bytes())?;
            w.write_all(&0u32.to_le_bytes())?;
            w.write_all(&target_addr.to_le_bytes())?;
        }
    }
    w.flush()
}
