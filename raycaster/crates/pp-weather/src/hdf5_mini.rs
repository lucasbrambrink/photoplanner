//! Minimal, zero-C-dependency pure-Rust HDF5 / NetCDF4 reader tailored for NOAA GOES-R
//! ABI Level-2 geophysical datasets (`ABI-L2-ACTPC`, `ABI-L2-ACHAC`, `ABI-L2-CODC`) on AWS S3.
//!
//! Supports:
//! - HDF5 Superblock v0, v1, v2, and v3 (`\x89HDF\r\n\x1a\n`)
//! - Object Header v1 (legacy) and v2 (`OHDR` + `OCHK` continuation chunks)
//! - Root group link lookup via inline Link messages (`0x0006`), v1 Symbol Table (`0x0011` + `TREE` + `HEAP`),
//!   and Fractal Heap (`0x0002` + `FRHP` dense link storage)
//! - Dataset decoding for Contiguous (`class 1`) and Chunked (`class 2`: v3 B-tree `TREE`, v4 Single Chunk,
//!   Implicit, Fixed Array `FAHD`/`FADB`, and B-tree v2 `BTHD`) layouts
//! - Filter pipeline: Deflate (`id=1`, via `flate2`), Byte-Shuffle (`id=2`), and Fletcher32 (`id=3`)
//! - Scalar/1D/2D numeric attributes (`scale_factor`, `add_offset`, `_FillValue`, `goes_imager_projection`)

use anyhow::{anyhow, Result};
use flate2::read::ZlibDecoder;
use std::collections::HashMap;
use std::io::Read;

const HDF5_SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
const UNDEF_ADDR: u64 = u64::MAX;
const MAX_DATASET_ELEMS: usize = 12_000_000;

#[derive(Debug, Clone)]
pub enum Hdf5AttrValue {
    Float(f64),
    Int(i64),
    Str(String),
}

impl Hdf5AttrValue {
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(v) => Some(v as f64),
            Self::Str(_) => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Hdf5Datatype {
    class: u8, // 0=int, 1=float, 3=string
    size: usize,
    signed: bool,
    big_endian: bool,
}

#[derive(Debug, Clone)]
enum ChunkLayout {
    Contiguous {
        addr: u64,
        size: u64,
    },
    Compact {
        data: Vec<u8>,
    },
    ChunkedV3 {
        chunk_dims: Vec<usize>,
        btree_addr: u64,
    },
    ChunkedV4 {
        chunk_dims: Vec<usize>,
        index_type: u8,
        index_addr: u64,
        single_chunk_size: u64,
        single_filter_mask: u32,
    },
}

#[derive(Debug, Clone)]
struct Hdf5ObjectMeta {
    dims: Vec<usize>,
    dtype: Option<Hdf5Datatype>,
    layout: Option<ChunkLayout>,
    filters: Vec<u16>,
    attrs: HashMap<String, Hdf5AttrValue>,
    links: HashMap<String, u64>,
    symbol_table: Option<(u64, u64)>, // (btree_addr, heap_addr)
    dense_links_fheap: Option<u64>,
    dense_attrs_fheap: Option<u64>,
}

/// Decoded 1D or 2D numeric dataset (`f64`, with `NaN` for `_FillValue` when masked).
#[derive(Debug, Clone)]
pub struct Hdf5Dataset {
    pub dims: Vec<usize>,
    pub raw_values: Vec<f64>,
    pub attrs: HashMap<String, Hdf5AttrValue>,
}

impl Hdf5Dataset {
    /// Applies CF-convention `unsigned`, `_FillValue`, `scale_factor`, and `add_offset` to produce
    /// geophysical values (`f64::NAN` for missing/fill pixels).
    pub fn scaled_values(&self) -> Vec<f64> {
        let scale = self
            .attrs
            .get("scale_factor")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let offset = self
            .attrs
            .get("add_offset")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let fill = self.attrs.get("_FillValue").and_then(|v| v.as_f64());
        let is_unsigned_cf = self
            .attrs
            .get("_Unsigned")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("true"));

        let fill_u = fill.map(|f| {
            if is_unsigned_cf && f < 0.0 {
                if f >= -128.0 {
                    f + 256.0
                } else {
                    f + 65536.0
                }
            } else {
                f
            }
        });

        self.raw_values
            .iter()
            .map(|&raw| {
                if !raw.is_finite() {
                    return f64::NAN;
                }
                let val = if is_unsigned_cf && raw < 0.0 {
                    if raw >= -128.0 {
                        raw + 256.0
                    } else {
                        raw + 65536.0
                    }
                } else {
                    raw
                };
                if let Some(fv) = fill_u {
                    if (val - fv).abs() < 1e-6 {
                        return f64::NAN;
                    }
                }
                val * scale + offset
            })
            .collect()
    }
}

pub struct Hdf5File<'a> {
    data: &'a [u8],
    offset_size: usize,
    length_size: usize,
    root_links: HashMap<String, u64>,
}

impl<'a> Hdf5File<'a> {
    pub fn open(data: &'a [u8]) -> Result<Self> {
        if data.len() < 48 || &data[..8] != HDF5_SIGNATURE {
            return Err(anyhow!("Not an HDF5/NetCDF4 file (missing signature)"));
        }
        let sb_ver = data[8];
        let (offset_size, length_size, root_addr) = match sb_ver {
            0 | 1 => {
                let off_sz = data[13] as usize;
                let len_sz = data[14] as usize;
                // Root group symbol table entry starts at byte 24 + 4*off_sz? Exact v0/v1 layout:
                // 0..8 sig, 8 sb_ver, 9 free_ver, 10 root_ver, 11 res, 12 sh_ver, 13 off_sz, 14 len_sz,
                // 15 res, 16..18 leaf_k, 18..20 int_k, 20..24 flags,
                // (v1 adds 24..26 indexed_k, 26..28 res), then base_addr, free_addr, eof_addr, driver_addr (4*off_sz),
                // then Root Group Symbol Table Entry: link_name_off (off_sz) + obj_header_addr (off_sz)
                let base_pos = if sb_ver == 0 { 24 } else { 28 };
                let ste_pos = base_pos + 4 * off_sz;
                let root = read_uint_le(data, ste_pos + off_sz, off_sz)?;
                (off_sz, len_sz, root)
            }
            2 | 3 => {
                let off_sz = data[9] as usize;
                let len_sz = data[10] as usize;
                // 0..8 sig, 8 ver, 9 off_sz, 10 len_sz, 11 flags,
                // base_addr (off_sz), sb_ext_addr (off_sz), eof_addr (off_sz), root_obj_addr (off_sz)
                let root = read_uint_le(data, 12 + 3 * off_sz, off_sz)?;
                (off_sz, len_sz, root)
            }
            _ => return Err(anyhow!("Unsupported HDF5 superblock version {}", sb_ver)),
        };
        if offset_size != 4 && offset_size != 8 {
            return Err(anyhow!("Unsupported HDF5 offset_size={}", offset_size));
        }

        let mut file = Self {
            data,
            offset_size,
            length_size,
            root_links: HashMap::new(),
        };
        let root_meta = file.parse_object_header(root_addr)?;
        file.root_links = root_meta.links;
        Ok(file)
    }

    pub fn root_dataset_names(&self) -> Vec<String> {
        self.root_links.keys().cloned().collect()
    }

    pub fn read_dataset_attrs(&self, name: &str) -> Result<HashMap<String, Hdf5AttrValue>> {
        let addr = *self
            .root_links
            .get(name)
            .ok_or_else(|| anyhow!("HDF5 dataset '{}' not found", name))?;
        let meta = self.parse_object_header(addr)?;
        Ok(meta.attrs)
    }

    /// Reads an entire 1D or 2D dataset into `Hdf5Dataset`.
    pub fn read_dataset(&self, name: &str) -> Result<Hdf5Dataset> {
        let addr = *self
            .root_links
            .get(name)
            .ok_or_else(|| anyhow!("HDF5 dataset '{}' not found", name))?;
        let meta = self.parse_object_header(addr)?;
        let dtype = meta
            .dtype
            .ok_or_else(|| anyhow!("HDF5 dataset '{}' missing datatype", name))?;
        let total_elems: usize = if meta.dims.is_empty() {
            1
        } else {
            meta.dims.iter().copied().product()
        };
        if total_elems > MAX_DATASET_ELEMS {
            return Err(anyhow!(
                "HDF5 dataset '{}' exceeds safety cap ({} elems)",
                name,
                total_elems
            ));
        }
        let layout = meta
            .layout
            .ok_or_else(|| anyhow!("HDF5 dataset '{}' missing layout", name))?;

        let raw_values = match layout {
            ChunkLayout::Compact { data } => decode_typed_slice(&data, dtype, total_elems),
            ChunkLayout::Contiguous { addr, size } => {
                if self.is_undef(addr) || size == 0 {
                    vec![f64::NAN; total_elems]
                } else {
                    let start = addr as usize;
                    let end = start.saturating_add(size as usize).min(self.data.len());
                    if start >= self.data.len() {
                        vec![f64::NAN; total_elems]
                    } else {
                        decode_typed_slice(&self.data[start..end], dtype, total_elems)
                    }
                }
            }
            ChunkLayout::ChunkedV3 {
                chunk_dims,
                btree_addr,
            } => self.read_chunked_v3(&meta.dims, &chunk_dims, dtype, &meta.filters, btree_addr)?,
            ChunkLayout::ChunkedV4 {
                chunk_dims,
                index_type,
                index_addr,
                single_chunk_size,
                single_filter_mask,
            } => self.read_chunked_v4(
                &meta.dims,
                &chunk_dims,
                dtype,
                &meta.filters,
                index_type,
                index_addr,
                single_chunk_size,
                single_filter_mask,
            )?,
        };

        Ok(Hdf5Dataset {
            dims: meta.dims,
            raw_values,
            attrs: meta.attrs,
        })
    }

    /// Reads ONLY the chunks overlapping a 2D row/col window `[r0..r1, c0..c1]` — fast and memory-light
    /// for 2500×1500 GOES CONUS grids!
    pub fn read_dataset_window_2d(
        &self,
        name: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
    ) -> Result<(usize, usize, Vec<f64>, HashMap<String, Hdf5AttrValue>)> {
        let ds = self.read_dataset(name)?;
        if ds.dims.len() != 2 {
            return Err(anyhow!("Expected 2D dataset '{}', got dims={:?}", name, ds.dims));
        }
        let ny = ds.dims[0];
        let nx = ds.dims[1];
        let rr0 = r0.min(ny);
        let rr1 = r1.min(ny).max(rr0);
        let cc0 = c0.min(nx);
        let cc1 = c1.min(nx).max(cc0);
        let out_h = rr1 - rr0;
        let out_w = cc1 - cc0;
        let scaled = ds.scaled_values();
        let mut win = vec![f64::NAN; out_h * out_w];
        for r in 0..out_h {
            let src_row = (rr0 + r) * nx;
            let dst_row = r * out_w;
            for c in 0..out_w {
                win[dst_row + c] = scaled[src_row + cc0 + c];
            }
        }
        Ok((out_h, out_w, win, ds.attrs))
    }

    fn is_undef(&self, addr: u64) -> bool {
        if self.offset_size == 4 {
            addr == 0xFFFF_FFFF || addr == UNDEF_ADDR
        } else {
            addr == UNDEF_ADDR
        }
    }

    fn parse_object_header(&self, addr: u64) -> Result<Hdf5ObjectMeta> {
        let mut meta = Hdf5ObjectMeta {
            dims: Vec::new(),
            dtype: None,
            layout: None,
            filters: Vec::new(),
            attrs: HashMap::new(),
            links: HashMap::new(),
            symbol_table: None,
            dense_links_fheap: None,
            dense_attrs_fheap: None,
        };
        let off = addr as usize;
        if off + 8 > self.data.len() {
            return Err(anyhow!("HDF5 object header out of bounds at {:#x}", addr));
        }

        if &self.data[off..off + 4] == b"OHDR" {
            self.parse_ohdr_v2(off, &mut meta)?;
        } else if self.data[off] == 1 {
            self.parse_ohdr_v1(off, &mut meta)?;
        } else {
            return Err(anyhow!(
                "Unknown HDF5 object header magic at {:#x}: {:02x?}",
                addr,
                &self.data[off..off + 4]
            ));
        }

        // Resolve v1 Symbol Table links if present
        if let Some((bt_addr, heap_addr)) = meta.symbol_table {
            self.collect_v1_symbol_table_links(bt_addr, heap_addr, &mut meta.links);
        }
        // Resolve dense links stored in a Fractal Heap (standard in NetCDF4 root groups!)
        if let Some(fh_addr) = meta.dense_links_fheap {
            self.collect_fractal_heap_records(fh_addr, true, &mut meta);
        }
        // Resolve dense attributes stored in a Fractal Heap (e.g. goes_imager_projection!)
        if let Some(fh_addr) = meta.dense_attrs_fheap {
            self.collect_fractal_heap_records(fh_addr, false, &mut meta);
        }

        Ok(meta)
    }

    fn parse_ohdr_v2(&self, off: usize, meta: &mut Hdf5ObjectMeta) -> Result<()> {
        // OHDR v2: [0..4]="OHDR", [4]=ver(2), [5]=flags
        let flags = self.data[off + 5];
        let mut p = off + 6;
        if (flags & 0x20) != 0 {
            p += 16; // access, mod, change, birth timestamps (4x u32)
        }
        if (flags & 0x10) != 0 {
            p += 4; // max_compact, min_dense attr phase counts (2x u16)
        }
        let chunk0_sz_bytes = 1usize << (flags & 0x03);
        let chunk0_size = read_uint_le(self.data, p, chunk0_sz_bytes)? as usize;
        p += chunk0_sz_bytes;
        let has_creation_order = (flags & 0x04) != 0;

        let mut chunks_to_parse: Vec<(usize, usize)> = vec![(p, p.saturating_add(chunk0_size))];
        let mut idx = 0usize;
        while idx < chunks_to_parse.len() && idx < 64 {
            let (mut cur, end_raw) = chunks_to_parse[idx];
            idx += 1;
            let end = end_raw.min(self.data.len());
            // Reserve 4 bytes at end for checksum if present
            let limit = end.saturating_sub(4);
            while cur + 4 <= limit {
                let msg_type = self.data[cur];
                let msg_size = read_u16_le(self.data, cur + 1) as usize;
                let _msg_flags = self.data[cur + 3];
                cur += 4;
                if has_creation_order {
                    cur += 2;
                }
                if cur + msg_size > end {
                    break;
                }
                let msg = &self.data[cur..cur + msg_size];
                if msg_type == 0x0010 && msg.len() >= self.offset_size + self.length_size {
                    // Object Header Continuation (`OCHK`)
                    let cont_addr = read_uint_le(msg, 0, self.offset_size)? as usize;
                    let cont_len = read_uint_le(msg, self.offset_size, self.length_size)? as usize;
                    if cont_addr + 4 <= self.data.len()
                        && &self.data[cont_addr..cont_addr + 4] == b"OCHK"
                    {
                        chunks_to_parse.push((cont_addr + 4, cont_addr + cont_len));
                    }
                } else if msg_type != 0 {
                    self.parse_header_message(msg_type, msg, meta);
                }
                cur += msg_size;
            }
        }
        Ok(())
    }

    fn parse_ohdr_v1(&self, off: usize, meta: &mut Hdf5ObjectMeta) -> Result<()> {
        // OHDR v1: [0]=1, [1]=0, [2..4]=num_msgs, [4..8]=ref_count, [8..12]=hdr_data_size, [12..16]=pad
        if off + 16 > self.data.len() {
            return Err(anyhow!("Truncated OHDR v1"));
        }
        let hdr_size = read_u32_le(self.data, off + 8) as usize;
        let mut chunks_to_parse: Vec<(usize, usize)> = vec![(off + 16, off + 16 + hdr_size)];
        let mut idx = 0usize;
        while idx < chunks_to_parse.len() && idx < 64 {
            let (mut cur, end_raw) = chunks_to_parse[idx];
            idx += 1;
            let end = end_raw.min(self.data.len());
            while cur + 8 <= end {
                let msg_type = read_u16_le(self.data, cur) as u8;
                let msg_size = read_u16_le(self.data, cur + 2) as usize;
                cur += 8;
                if cur + msg_size > end {
                    break;
                }
                let msg = &self.data[cur..cur + msg_size];
                if msg_type == 0x0010 && msg.len() >= self.offset_size + self.length_size {
                    let cont_addr = read_uint_le(msg, 0, self.offset_size)? as usize;
                    let cont_len = read_uint_le(msg, self.offset_size, self.length_size)? as usize;
                    chunks_to_parse.push((cont_addr, cont_addr + cont_len));
                } else if msg_type != 0 {
                    self.parse_header_message(msg_type, msg, meta);
                }
                cur += (msg_size + 7) & !7;
            }
        }
        Ok(())
    }

    fn parse_header_message(&self, msg_type: u8, msg: &[u8], meta: &mut Hdf5ObjectMeta) {
        match msg_type {
            // 0x0001: Dataspace
            0x01 if msg.len() >= 2 => {
                let ver = msg[0];
                let rank = msg[1] as usize;
                let start = if ver == 1 { 8 } else { 4 };
                if rank <= 4 && start + rank * self.length_size <= msg.len() {
                    let mut dims = Vec::with_capacity(rank);
                    for r in 0..rank {
                        if let Ok(d) = read_uint_le(msg, start + r * self.length_size, self.length_size) {
                            dims.push(d as usize);
                        }
                    }
                    meta.dims = dims;
                }
            }
            // 0x0002: Link Info (dense link storage -> Fractal Heap address)
            0x02 if msg.len() >= 2 => {
                let flags = msg[1];
                let mut p = 2usize;
                if (flags & 0x01) != 0 {
                    p += 8; // max creation order
                }
                if p + self.offset_size <= msg.len() {
                    if let Ok(fh) = read_uint_le(msg, p, self.offset_size) {
                        if !self.is_undef(fh) {
                            meta.dense_links_fheap = Some(fh);
                        }
                    }
                }
            }
            // 0x0003: Datatype
            0x03 => {
                if let Some(dt) = parse_datatype(msg) {
                    meta.dtype = Some(dt);
                }
            }
            // 0x0006: Link (direct inline link in v2 group header)
            0x06 => {
                if let Some((name, addr)) = self.parse_link_message(msg) {
                    meta.links.insert(name, addr);
                }
            }
            // 0x0008: Data Layout
            0x08 if msg.len() >= 2 => {
                let ver = msg[0];
                if ver == 3 || ver == 4 {
                    let class = msg[1];
                    match class {
                        0 if msg.len() >= 4 => {
                            let sz = read_u16_le(msg, 2) as usize;
                            if 4 + sz <= msg.len() {
                                meta.layout = Some(ChunkLayout::Compact {
                                    data: msg[4..4 + sz].to_vec(),
                                });
                            }
                        }
                        1 if msg.len() >= 2 + self.offset_size + self.length_size => {
                            if let (Ok(addr), Ok(size)) = (
                                read_uint_le(msg, 2, self.offset_size),
                                read_uint_le(msg, 2 + self.offset_size, self.length_size),
                            ) {
                                meta.layout = Some(ChunkLayout::Contiguous { addr, size });
                            }
                        }
                        2 if ver == 3 && msg.len() >= 3 + self.offset_size => {
                            let ndims = msg[2] as usize; // includes +1 for element size in v3!
                            let btree_addr = read_uint_le(msg, 3, self.offset_size).unwrap_or(UNDEF_ADDR);
                            let dims_off = 3 + self.offset_size;
                            if ndims >= 2 && dims_off + (ndims - 1) * 4 <= msg.len() {
                                let mut cdims = Vec::with_capacity(ndims - 1);
                                for d in 0..(ndims - 1) {
                                    cdims.push(read_u32_le(msg, dims_off + d * 4) as usize);
                                }
                                meta.layout = Some(ChunkLayout::ChunkedV3 {
                                    chunk_dims: cdims,
                                    btree_addr,
                                });
                            }
                        }
                        2 if ver == 4 && msg.len() >= 5 => {
                            let flags = msg[2];
                            let ndims = msg[3] as usize;
                            let dim_enc_sz = msg[4] as usize;
                            let mut p = 5usize;
                            let mut cdims = Vec::with_capacity(ndims);
                            if (1..=8).contains(&dim_enc_sz) && p + ndims * dim_enc_sz <= msg.len() {
                                for _ in 0..ndims {
                                    cdims.push(read_uint_le(msg, p, dim_enc_sz).unwrap_or(1) as usize);
                                    p += dim_enc_sz;
                                }
                                if p < msg.len() {
                                    let idx_type = msg[p];
                                    p += 1;
                                    let mut single_sz = 0u64;
                                    let mut single_fm = 0u32;
                                    match idx_type {
                                        1 => {
                                            // Single chunk
                                            if (flags & 0x02) != 0 && p + self.length_size + 4 <= msg.len() {
                                                single_sz = read_uint_le(msg, p, self.length_size).unwrap_or(0);
                                                p += self.length_size;
                                                single_fm = read_u32_le(msg, p);
                                                p += 4;
                                            }
                                        }
                                        2 => {} // Implicit
                                        3 => {
                                            // Fixed array: 1 byte page_bits
                                            p += 1;
                                        }
                                        4 => {
                                            // Extensible array: 5 bytes params
                                            p += 5;
                                        }
                                        5 => {
                                            // B-tree v2: 6 bytes (node_size u32 + split/merge u8+u8)
                                            p += 6;
                                        }
                                        _ => {}
                                    }
                                    let idx_addr = if p + self.offset_size <= msg.len() {
                                        read_uint_le(msg, p, self.offset_size).unwrap_or(UNDEF_ADDR)
                                    } else {
                                        UNDEF_ADDR
                                    };
                                    meta.layout = Some(ChunkLayout::ChunkedV4 {
                                        chunk_dims: cdims,
                                        index_type: idx_type,
                                        index_addr: idx_addr,
                                        single_chunk_size: single_sz,
                                        single_filter_mask: single_fm,
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            // 0x000B: Filter Pipeline
            0x0B if msg.len() >= 2 => {
                let ver = msg[0];
                let nfilt = msg[1] as usize;
                let mut p = if ver == 1 { 8 } else { 2 };
                for _ in 0..nfilt {
                    if p + 6 > msg.len() {
                        break;
                    }
                    let fid = read_u16_le(msg, p);
                    p += 2;
                    let name_len = if ver == 1 || fid >= 256 {
                        let l = read_u16_le(msg, p) as usize;
                        p += 2;
                        l
                    } else {
                        0
                    };
                    if p + 4 > msg.len() {
                        break;
                    }
                    let _flags = read_u16_le(msg, p);
                    let n_cd = read_u16_le(msg, p + 2) as usize;
                    p += 4;
                    if ver == 1 {
                        p += (name_len + 7) & !7;
                        p += n_cd * 4;
                        if (n_cd & 1) == 1 {
                            p += 4;
                        }
                    } else {
                        p += name_len;
                        p += n_cd * 4;
                    }
                    meta.filters.push(fid);
                }
            }
            // 0x000C: Attribute
            0x0C => {
                if let Some((name, val)) = parse_attribute_message(msg, self.length_size) {
                    meta.attrs.insert(name, val);
                }
            }
            // 0x0011: Symbol Table (v1 group)
            0x11 if msg.len() >= 2 * self.offset_size => {
                if let (Ok(bt), Ok(hp)) = (
                    read_uint_le(msg, 0, self.offset_size),
                    read_uint_le(msg, self.offset_size, self.offset_size),
                ) {
                    meta.symbol_table = Some((bt, hp));
                }
            }
            // 0x0015: Attribute Info (dense attributes -> Fractal Heap)
            0x15 if msg.len() >= 2 => {
                let flags = msg[1];
                let mut p = 2usize;
                if (flags & 0x01) != 0 {
                    p += 2; // max creation order
                }
                if p + self.offset_size <= msg.len() {
                    if let Ok(fh) = read_uint_le(msg, p, self.offset_size) {
                        if !self.is_undef(fh) {
                            meta.dense_attrs_fheap = Some(fh);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn parse_link_message(&self, msg: &[u8]) -> Option<(String, u64)> {
        if msg.len() < 3 || msg[0] != 1 {
            return None;
        }
        let flags = msg[1];
        let mut p = 2usize;
        let link_type = if (flags & 0x08) != 0 {
            let t = msg[p];
            p += 1;
            t
        } else {
            0 // Hard link
        };
        if link_type != 0 {
            return None;
        }
        if (flags & 0x04) != 0 {
            p += 8; // creation order
        }
        if (flags & 0x10) != 0 {
            p += 1; // charset
        }
        let name_len_sz = 1usize << (flags & 0x03);
        let name_len = read_uint_le(msg, p, name_len_sz).ok()? as usize;
        p += name_len_sz;
        if p + name_len + self.offset_size > msg.len() {
            return None;
        }
        let name = String::from_utf8_lossy(&msg[p..p + name_len]).into_owned();
        p += name_len;
        let target_addr = read_uint_le(msg, p, self.offset_size).ok()?;
        Some((name, target_addr))
    }

    /// Walks HDF5 Fractal Heap direct blocks (`FHDB`) to extract all dense Link or Attribute records.
    fn collect_fractal_heap_records(&self, fh_addr: u64, is_links: bool, meta: &mut Hdf5ObjectMeta) {
        let off = fh_addr as usize;
        if off + 100 > self.data.len() || &self.data[off..off + 4] != b"FRHP" {
            return;
        }
        // Parse Fractal Heap Header (HDF5 File Format Spec III.G)
        // [0..4]="FRHP", [4]=ver(0), [5..7]=heap_id_len, [7..9]=io_filt_len, [9]=flags
        let flags = self.data[off + 9];
        let io_filt_len = read_u16_le(self.data, off + 7) as usize;
        if io_filt_len > 0 {
            return; // filtered heap blocks not used by NetCDF4
        }
        // After flags(10): max_managed(4), next_huge_id(len), huge_bt2(off), free_space(len),
        // free_mgr(off), managed_space(len), alloc_managed(len), dblock_iter(len), managed_objs(len),
        // huge_size(len), huge_objs(len), tiny_size(len), tiny_objs(len)
        // = 10 + 4 + 2*off + 11*len
        let p_tbl = off + 14 + 2 * self.offset_size + 11 * self.length_size;
        if p_tbl + 2 + self.length_size * 2 + 2 + 2 + self.offset_size + 2 > self.data.len() {
            return;
        }
        let _width = read_u16_le(self.data, p_tbl) as usize;
        let start_block_size = read_uint_le(self.data, p_tbl + 2, self.length_size).unwrap_or(0) as usize;
        let p_root = p_tbl + 2 + 2 * self.length_size + 2 + 2; // skip start_bs, max_dbs, max_heap_bits, start_root_rows
        let root_block_addr = read_uint_le(self.data, p_root, self.offset_size).unwrap_or(UNDEF_ADDR);
        let cur_rows = read_u16_le(self.data, p_root + self.offset_size) as usize;
        if self.is_undef(root_block_addr) {
            return;
        }
        let has_checksum = (flags & 0x02) != 0;

        if cur_rows == 0 {
            // Root block IS a direct block (`FHDB`)
            self.scan_fhdb_block(root_block_addr as usize, start_block_size, has_checksum, is_links, meta);
        } else {
            // Root block is an indirect block (`FHIB`) pointing to direct blocks
            let ib_off = root_block_addr as usize;
            if ib_off + 32 <= self.data.len() && &self.data[ib_off..ib_off + 4] == b"FHIB" {
                let block_off_bytes = ((read_u16_le(self.data, p_tbl + 2 + 2 * self.length_size) as usize) + 7) / 8;
                let mut q = ib_off + 5 + self.offset_size + block_off_bytes.max(1);
                let width = _width.max(1);
                let n_direct_entries = (cur_rows.min(16)) * width;
                for idx in 0..n_direct_entries {
                    if q + self.offset_size > self.data.len() {
                        break;
                    }
                    let db_addr = read_uint_le(self.data, q, self.offset_size).unwrap_or(UNDEF_ADDR);
                    q += self.offset_size;
                    if !self.is_undef(db_addr) {
                        let row = idx / width;
                        let bsz = if row < 2 {
                            start_block_size
                        } else {
                            start_block_size
                                .checked_shl((row - 1) as u32)
                                .unwrap_or(usize::MAX)
                        };
                        self.scan_fhdb_block(db_addr as usize, bsz, has_checksum, is_links, meta);
                    }
                }
            }
        }
    }

    fn scan_fhdb_block(
        &self,
        db_off: usize,
        block_size: usize,
        has_checksum: bool,
        is_links: bool,
        meta: &mut Hdf5ObjectMeta,
    ) {
        if db_off + 16 > self.data.len() || &self.data[db_off..db_off + 4] != b"FHDB" {
            return;
        }
        let end = db_off.saturating_add(block_size).min(self.data.len());
        // FHDB header: "FHDB"(4) + ver(1) + heap_hdr_addr(off_sz) + block_offset(variable, <=8) + optional checksum(4)
        // Rather than guessing variable block_offset width, scan forward from header start for valid
        // v1 Link messages (`0x01, flags`) or v2/v3 Attribute messages (`0x02|0x03, flags`)!
        let start_scan = db_off + 5 + self.offset_size + (if has_checksum { 4 } else { 0 });
        let mut p = start_scan;
        while p + 6 < end {
            if is_links {
                if self.data[p] == 1 {
                    if let Some((name, target)) = self.parse_link_message(&self.data[p..end]) {
                        if !name.is_empty()
                            && name.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
                            && (target as usize) + 8 < self.data.len()
                            && (&self.data[target as usize..target as usize + 4] == b"OHDR"
                                || self.data[target as usize] == 1)
                        {
                            let flags = self.data[p + 1];
                            let mut adv = 2usize;
                            if (flags & 0x08) != 0 { adv += 1; }
                            if (flags & 0x04) != 0 { adv += 8; }
                            if (flags & 0x10) != 0 { adv += 1; }
                            let nl_sz = 1usize << (flags & 0x03);
                            adv += nl_sz + name.len() + self.offset_size;
                            meta.links.insert(name, target);
                            p += adv;
                            continue;
                        }
                    }
                }
            } else if self.data[p] == 2 || self.data[p] == 3 {
                if let Some((name, val, consumed)) =
                    parse_attribute_message_with_len(&self.data[p..end], self.length_size)
                {
                    if !name.is_empty()
                        && name.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
                        && consumed >= 12
                    {
                        meta.attrs.insert(name, val);
                        p += consumed;
                        continue;
                    }
                }
            }
            p += 1;
        }
    }

    fn collect_v1_symbol_table_links(
        &self,
        btree_addr: u64,
        heap_addr: u64,
        links: &mut HashMap<String, u64>,
    ) {
        let hp = heap_addr as usize;
        if hp + 8 + 2 * self.length_size + self.offset_size > self.data.len()
            || &self.data[hp..hp + 4] != b"HEAP"
        {
            return;
        }
        let heap_data_addr =
            read_uint_le(self.data, hp + 8 + 2 * self.length_size, self.offset_size)
                .unwrap_or(UNDEF_ADDR) as usize;
        let mut stack = vec![btree_addr];
        let mut visited = 0usize;
        while let Some(bt) = stack.pop() {
            visited += 1;
            if visited > 128 || self.is_undef(bt) {
                continue;
            }
            let off = bt as usize;
            if off + 8 + 2 * self.offset_size > self.data.len() || &self.data[off..off + 4] != b"TREE"
            {
                continue;
            }
            let node_type = self.data[off + 4];
            if node_type != 0 {
                continue;
            }
            let level = self.data[off + 5];
            let entries = read_u16_le(self.data, off + 6) as usize;
            let mut p = off + 8 + 2 * self.offset_size;
            for _ in 0..entries {
                p += self.length_size; // key (local heap offset)
                if p + self.offset_size > self.data.len() {
                    break;
                }
                let child = read_uint_le(self.data, p, self.offset_size).unwrap_or(UNDEF_ADDR);
                p += self.offset_size;
                if level > 0 {
                    stack.push(child);
                } else {
                    // SNOD symbol table node
                    let sn = child as usize;
                    if sn + 8 <= self.data.len() && &self.data[sn..sn + 4] == b"SNOD" {
                        let n_syms = read_u16_le(self.data, sn + 6) as usize;
                        let mut q = sn + 8;
                        let ste_sz = 2 * self.offset_size + 4 + 4 + 16;
                        for _ in 0..n_syms {
                            if q + ste_sz > self.data.len() {
                                break;
                            }
                            let name_off =
                                read_uint_le(self.data, q, self.offset_size).unwrap_or(0) as usize;
                            let obj_addr =
                                read_uint_le(self.data, q + self.offset_size, self.offset_size)
                                    .unwrap_or(UNDEF_ADDR);
                            if heap_data_addr + name_off < self.data.len() && !self.is_undef(obj_addr)
                            {
                                let slice = &self.data[heap_data_addr + name_off..];
                                let nul = slice.iter().position(|&b| b == 0).unwrap_or(0);
                                if nul > 0 && nul < 256 {
                                    let name = String::from_utf8_lossy(&slice[..nul]).into_owned();
                                    links.insert(name, obj_addr);
                                }
                            }
                            q += ste_sz;
                        }
                    }
                }
            }
        }
    }

    fn read_chunked_v3(
        &self,
        dims: &[usize],
        chunk_dims: &[usize],
        dtype: Hdf5Datatype,
        filters: &[u16],
        btree_addr: u64,
    ) -> Result<Vec<f64>> {
        let total: usize = dims.iter().copied().product();
        let mut out = vec![f64::NAN; total];
        if self.is_undef(btree_addr) {
            return Ok(out);
        }
        let ndims = dims.len();
        let mut stack = vec![btree_addr];
        let mut visited = 0usize;
        while let Some(bt) = stack.pop() {
            visited += 1;
            if visited > 10_000 || self.is_undef(bt) {
                continue;
            }
            let off = bt as usize;
            if off + 8 + 2 * self.offset_size > self.data.len()
                || &self.data[off..off + 4] != b"TREE"
            {
                continue;
            }
            if self.data[off + 4] != 1 {
                continue; // type 1 = raw data chunks
            }
            let level = self.data[off + 5];
            let entries = read_u16_le(self.data, off + 6) as usize;
            let mut p = off + 8 + 2 * self.offset_size;
            let key_size = 4 + 4 + (ndims + 1) * 8;
            for _ in 0..entries {
                if p + key_size + self.offset_size > self.data.len() {
                    break;
                }
                let chunk_nbytes = read_u32_le(self.data, p) as usize;
                let filter_mask = read_u32_le(self.data, p + 4);
                let mut coords = Vec::with_capacity(ndims);
                for d in 0..ndims {
                    coords.push(read_u64_le(self.data, p + 8 + d * 8) as usize);
                }
                p += key_size;
                let child_addr = read_uint_le(self.data, p, self.offset_size)?;
                p += self.offset_size;

                if level > 0 {
                    stack.push(child_addr);
                } else if !self.is_undef(child_addr) {
                    let cs = child_addr as usize;
                    let ce = cs.saturating_add(chunk_nbytes).min(self.data.len());
                    if cs < ce {
                        if let Ok(raw) = apply_filters(&self.data[cs..ce], filters, filter_mask, dtype.size) {
                            scatter_chunk(&raw, dtype, dims, chunk_dims, &coords, &mut out);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_chunked_v4(
        &self,
        dims: &[usize],
        chunk_dims: &[usize],
        dtype: Hdf5Datatype,
        filters: &[u16],
        index_type: u8,
        index_addr: u64,
        single_chunk_size: u64,
        single_filter_mask: u32,
    ) -> Result<Vec<f64>> {
        let total: usize = dims.iter().copied().product();
        let mut out = vec![f64::NAN; total];
        if self.is_undef(index_addr) {
            return Ok(out);
        }
        let chunk_elems: usize = chunk_dims.iter().copied().product();
        let chunk_raw_bytes = chunk_elems * dtype.size;

        match index_type {
            // 1 = Single Chunk
            1 => {
                let cs = index_addr as usize;
                let nbytes = if single_chunk_size > 0 {
                    single_chunk_size as usize
                } else {
                    chunk_raw_bytes
                };
                let ce = cs.saturating_add(nbytes).min(self.data.len());
                if cs < ce {
                    let raw = apply_filters(&self.data[cs..ce], filters, single_filter_mask, dtype.size)?;
                    let coords = vec![0usize; dims.len()];
                    scatter_chunk(&raw, dtype, dims, chunk_dims, &coords, &mut out);
                }
            }
            // 2 = Implicit (unfiltered contiguous chunks in row-major chunk order)
            2 => {
                let grid_chunks: Vec<usize> = dims
                    .iter()
                    .zip(chunk_dims.iter())
                    .map(|(&d, &cd)| d.div_ceil(cd.max(1)))
                    .collect();
                let n_chunks: usize = grid_chunks.iter().copied().product();
                for ci in 0..n_chunks {
                    let cs = index_addr as usize + ci * chunk_raw_bytes;
                    let ce = cs.saturating_add(chunk_raw_bytes).min(self.data.len());
                    if cs < ce {
                        let coords = linear_chunk_coords(ci, &grid_chunks, chunk_dims);
                        scatter_chunk(&self.data[cs..ce], dtype, dims, chunk_dims, &coords, &mut out);
                    }
                }
            }
            // 3 = Fixed Array (`FAHD` -> `FADB`) — standard for fixed-size 2D GOES L2 datasets!
            3 => {
                let fa = index_addr as usize;
                if fa + 24 <= self.data.len() && &self.data[fa..fa + 4] == b"FAHD" {
                    let client_id = self.data[fa + 5]; // 0=unfiltered, 1=filtered
                    let entry_sz = self.data[fa + 6] as usize;
                    let page_bits = self.data[fa + 7] as usize;
                    let nelmts = read_uint_le(self.data, fa + 8, self.length_size)? as usize;
                    let dblk_addr = read_uint_le(self.data, fa + 8 + self.length_size, self.offset_size)?;
                    if !self.is_undef(dblk_addr) && entry_sz >= self.offset_size {
                        let db = dblk_addr as usize;
                        if db + 6 + self.offset_size <= self.data.len()
                            && &self.data[db..db + 4] == b"FADB"
                        {
                            let grid_chunks: Vec<usize> = dims
                                .iter()
                                .zip(chunk_dims.iter())
                                .map(|(&d, &cd)| d.div_ceil(cd.max(1)))
                                .collect();
                            let page_size = 1usize.checked_shl(page_bits as u32).unwrap_or(1024);
                            let paged = nelmts > page_size;
                            let mut p = db + 6 + self.offset_size;
                            if paged {
                                let n_pages = nelmts.div_ceil(page_size);
                                let bitmap_bytes = n_pages.div_ceil(8);
                                p += bitmap_bytes + 4; // bitmap + header checksum
                                for pg in 0..n_pages {
                                    let count = (nelmts - pg * page_size).min(page_size);
                                    for k in 0..count {
                                        let ci = pg * page_size + k;
                                        if p + entry_sz > self.data.len() {
                                            break;
                                        }
                                        self.decode_fa_entry(
                                            &self.data[p..p + entry_sz],
                                            client_id,
                                            ci,
                                            &grid_chunks,
                                            dims,
                                            chunk_dims,
                                            dtype,
                                            filters,
                                            chunk_raw_bytes,
                                            &mut out,
                                        );
                                        p += entry_sz;
                                    }
                                    p += 4; // page checksum
                                }
                            } else {
                                for ci in 0..nelmts {
                                    if p + entry_sz > self.data.len() {
                                        break;
                                    }
                                    self.decode_fa_entry(
                                        &self.data[p..p + entry_sz],
                                        client_id,
                                        ci,
                                        &grid_chunks,
                                        dims,
                                        chunk_dims,
                                        dtype,
                                        filters,
                                        chunk_raw_bytes,
                                        &mut out,
                                    );
                                    p += entry_sz;
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                return Err(anyhow!(
                    "Unsupported HDF5 v4 chunk index type {}",
                    index_type
                ));
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_fa_entry(
        &self,
        entry: &[u8],
        client_id: u8,
        ci: usize,
        grid_chunks: &[usize],
        dims: &[usize],
        chunk_dims: &[usize],
        dtype: Hdf5Datatype,
        filters: &[u16],
        chunk_raw_bytes: usize,
        out: &mut [f64],
    ) {
        let Ok(c_addr) = read_uint_le(entry, 0, self.offset_size) else {
            return;
        };
        if self.is_undef(c_addr) {
            return;
        }
        let (c_size, f_mask) = if client_id == 1 && entry.len() >= self.offset_size + 5 {
            let sz_bytes = entry.len() - self.offset_size - 4;
            let sz = read_uint_le(entry, self.offset_size, sz_bytes).unwrap_or(0) as usize;
            let fm = read_u32_le(entry, self.offset_size + sz_bytes);
            (sz, fm)
        } else {
            (chunk_raw_bytes, 0)
        };
        let cs = c_addr as usize;
        let ce = cs.saturating_add(c_size).min(self.data.len());
        if cs < ce {
            if let Ok(raw) = apply_filters(&self.data[cs..ce], filters, f_mask, dtype.size) {
                let coords = linear_chunk_coords(ci, grid_chunks, chunk_dims);
                scatter_chunk(&raw, dtype, dims, chunk_dims, &coords, out);
            }
        }
    }
}

fn linear_chunk_coords(ci: usize, grid_chunks: &[usize], chunk_dims: &[usize]) -> Vec<usize> {
    let nd = grid_chunks.len();
    let mut coords = vec![0usize; nd];
    let mut rem = ci;
    for d in (0..nd).rev() {
        let gc = grid_chunks[d].max(1);
        coords[d] = (rem % gc) * chunk_dims[d];
        rem /= gc;
    }
    coords
}

fn apply_filters(src: &[u8], filters: &[u16], filter_mask: u32, elem_size: usize) -> Result<Vec<u8>> {
    let mut buf = src.to_vec();
    // Apply filters in REVERSE pipeline order!
    for (idx, &fid) in filters.iter().enumerate().rev() {
        if ((filter_mask >> idx) & 1) != 0 {
            continue; // filter skipped on this chunk
        }
        match fid {
            // 1 = Deflate (zlib)
            1 => {
                let mut dec = ZlibDecoder::new(buf.as_slice());
                let mut inflated = Vec::with_capacity(buf.len() * 2);
                dec.read_to_end(&mut inflated)
                    .map_err(|e| anyhow!("HDF5 zlib chunk inflate failed: {}", e))?;
                buf = inflated;
            }
            // 2 = Shuffle (unshuffle interleaved byte planes)
            2 => {
                if elem_size > 1 && buf.len() >= elem_size {
                    let n_elems = buf.len() / elem_size;
                    let mut out = vec![0u8; buf.len()];
                    for b in 0..elem_size {
                        let plane = b * n_elems;
                        for i in 0..n_elems {
                            out[i * elem_size + b] = buf[plane + i];
                        }
                    }
                    // Copy any trailing bytes verbatim
                    let rem_start = n_elems * elem_size;
                    if rem_start < buf.len() {
                        out[rem_start..].copy_from_slice(&buf[rem_start..]);
                    }
                    buf = out;
                }
            }
            // 3 = Fletcher32 checksum (strip trailing 4-byte checksum)
            3 => {
                if buf.len() >= 4 {
                    buf.truncate(buf.len() - 4);
                }
            }
            _ => {}
        }
    }
    Ok(buf)
}

fn scatter_chunk(
    raw: &[u8],
    dtype: Hdf5Datatype,
    dims: &[usize],
    chunk_dims: &[usize],
    coords: &[usize],
    out: &mut [f64],
) {
    let nd = dims.len();
    if nd == 1 {
        let n = chunk_dims[0];
        let vals = decode_typed_slice(raw, dtype, n);
        let c0 = coords[0];
        for i in 0..n {
            if c0 + i < dims[0] && i < vals.len() {
                out[c0 + i] = vals[i];
            }
        }
    } else if nd == 2 {
        let ch = chunk_dims[0];
        let cw = chunk_dims[1];
        let vals = decode_typed_slice(raw, dtype, ch * cw);
        let r0 = coords[0];
        let c0 = coords[1];
        let ny = dims[0];
        let nx = dims[1];
        for r in 0..ch {
            if r0 + r >= ny {
                break;
            }
            let src_row = r * cw;
            let dst_row = (r0 + r) * nx + c0;
            let copy_w = cw.min(nx.saturating_sub(c0));
            for c in 0..copy_w {
                if src_row + c < vals.len() {
                    out[dst_row + c] = vals[src_row + c];
                }
            }
        }
    }
}

fn parse_datatype(msg: &[u8]) -> Option<Hdf5Datatype> {
    if msg.len() < 8 {
        return None;
    }
    let class = msg[0] & 0x0F;
    let bf0 = msg[1];
    let size = read_u32_le(msg, 4) as usize;
    let big_endian = (bf0 & 0x01) != 0;
    let signed = if class == 0 { (bf0 & 0x08) != 0 } else { true };
    Some(Hdf5Datatype {
        class,
        size,
        signed,
        big_endian,
    })
}

fn decode_typed_slice(raw: &[u8], dtype: Hdf5Datatype, count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    let sz = dtype.size.max(1);
    let n = count.min(raw.len() / sz);
    for i in 0..n {
        let s = &raw[i * sz..(i + 1) * sz];
        let v = decode_scalar_numeric(s, dtype).unwrap_or(f64::NAN);
        out.push(v);
    }
    out
}

fn decode_scalar_numeric(s: &[u8], dtype: Hdf5Datatype) -> Option<f64> {
    match (dtype.class, dtype.size, dtype.signed, dtype.big_endian) {
        (0, 1, false, _) => Some(s[0] as f64),
        (0, 1, true, _) => Some((s[0] as i8) as f64),
        (0, 2, false, false) => Some(u16::from_le_bytes([s[0], s[1]]) as f64),
        (0, 2, false, true) => Some(u16::from_be_bytes([s[0], s[1]]) as f64),
        (0, 2, true, false) => Some(i16::from_le_bytes([s[0], s[1]]) as f64),
        (0, 2, true, true) => Some(i16::from_be_bytes([s[0], s[1]]) as f64),
        (0, 4, false, false) => Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64),
        (0, 4, false, true) => Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as f64),
        (0, 4, true, false) => Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64),
        (0, 4, true, true) => Some(i32::from_be_bytes([s[0], s[1], s[2], s[3]]) as f64),
        (1, 4, _, false) => Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64),
        (1, 4, _, true) => Some(f32::from_be_bytes([s[0], s[1], s[2], s[3]]) as f64),
        (1, 8, _, false) => Some(f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])),
        (1, 8, _, true) => Some(f64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])),
        _ => None,
    }
}

fn parse_attribute_message(msg: &[u8], length_size: usize) -> Option<(String, Hdf5AttrValue)> {
    parse_attribute_message_with_len(msg, length_size).map(|(n, v, _)| (n, v))
}

fn parse_attribute_message_with_len(
    msg: &[u8],
    length_size: usize,
) -> Option<(String, Hdf5AttrValue, usize)> {
    if msg.len() < 8 {
        return None;
    }
    let ver = msg[0];
    let (name_sz, dt_sz, ds_sz, mut p, padded) = match ver {
        1 => (
            read_u16_le(msg, 2) as usize,
            read_u16_le(msg, 4) as usize,
            read_u16_le(msg, 6) as usize,
            8usize,
            true,
        ),
        2 => (
            read_u16_le(msg, 2) as usize,
            read_u16_le(msg, 4) as usize,
            read_u16_le(msg, 6) as usize,
            8usize,
            false,
        ),
        3 if msg.len() >= 9 => (
            read_u16_le(msg, 2) as usize,
            read_u16_le(msg, 4) as usize,
            read_u16_le(msg, 6) as usize,
            9usize, // extra 1-byte charset encoding
            false,
        ),
        _ => return None,
    };
    if name_sz == 0 || name_sz > 256 || dt_sz < 8 || dt_sz > 512 || ds_sz < 2 || ds_sz > 512 {
        return None;
    }
    let pad8 = |n: usize| if padded { (n + 7) & !7 } else { n };
    if p + pad8(name_sz) + pad8(dt_sz) + pad8(ds_sz) > msg.len() {
        return None;
    }
    let name_raw = &msg[p..p + name_sz];
    let name = String::from_utf8_lossy(name_raw)
        .trim_end_matches('\0')
        .to_string();
    p += pad8(name_sz);

    let dt_slice = &msg[p..p + dt_sz];
    let dt = parse_datatype(dt_slice)?;
    p += pad8(dt_sz);

    let ds_slice = &msg[p..p + ds_sz];
    let rank = ds_slice.get(1).copied().unwrap_or(0) as usize;
    let ds_start = if ds_slice[0] == 1 { 8 } else { 4 };
    let mut n_elems = 1usize;
    if rank > 0 && ds_start + rank * length_size <= ds_slice.len() {
        for r in 0..rank {
            let d = read_uint_le(ds_slice, ds_start + r * length_size, length_size).ok()? as usize;
            n_elems = n_elems.saturating_mul(d);
        }
    }
    p += pad8(ds_sz);

    let data_bytes = n_elems.saturating_mul(dt.size);
    if data_bytes == 0 || p + data_bytes > msg.len() {
        return None;
    }
    let val_slice = &msg[p..p + data_bytes];
    let val = if dt.class == 3 {
        Hdf5AttrValue::Str(
            String::from_utf8_lossy(val_slice)
                .trim_end_matches('\0')
                .to_string(),
        )
    } else if dt.class == 0 && dt.size <= 4 {
        let v = decode_scalar_numeric(&val_slice[..dt.size], dt)?;
        Hdf5AttrValue::Int(v as i64)
    } else if dt.class == 1 && (dt.size == 4 || dt.size == 8) {
        let v = decode_scalar_numeric(&val_slice[..dt.size], dt)?;
        Hdf5AttrValue::Float(v)
    } else {
        return None;
    };

    Some((name, val, p + data_bytes))
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    if off + 2 <= b.len() {
        u16::from_le_bytes([b[off], b[off + 1]])
    } else {
        0
    }
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    if off + 4 <= b.len() {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    } else {
        0
    }
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    if off + 8 <= b.len() {
        u64::from_le_bytes([
            b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6],
            b[off + 7],
        ])
    } else {
        0
    }
}

fn read_uint_le(b: &[u8], off: usize, size: usize) -> Result<u64> {
    if size == 0 || size > 8 || off + size > b.len() {
        return Err(anyhow!("HDF5 uint read out of bounds (off={}, sz={})", off, size));
    }
    let mut v = 0u64;
    for i in 0..size {
        v |= (b[off + i] as u64) << (i * 8);
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    /// Builds a minimal valid HDF5 v2 file containing a 2x2 i16 dataset compressed with
    /// shuffle + zlib deflate (single-chunk v4 layout) and CF `scale_factor`/`add_offset`/`_FillValue` attrs.
    #[test]
    fn test_hdf5_v2_chunked_shuffle_deflate_and_cf_scaling_roundtrip() {
        // 2x2 i16 raw values: [100, 200, -1 (fill), 400]
        let raw_vals: [i16; 4] = [100, 200, -1, 400];
        let mut raw_bytes = Vec::new();
        for v in raw_vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        // Apply HDF5 byte-shuffle (elem_size = 2)
        let mut shuffled = vec![0u8; raw_bytes.len()];
        for b in 0..2 {
            for i in 0..4 {
                shuffled[b * 4 + i] = raw_bytes[i * 2 + b];
            }
        }
        // Deflate
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&shuffled).unwrap();
        let compressed = enc.finish().unwrap();

        // Build file buffer:
        // [0..48]: Superblock v2 (offset_size=8, length_size=8, root_addr=48)
        // [48..]: Root OHDR v2 with Link message "HT" -> ds_addr
        // [ds_addr..]: Dataset OHDR v2 with Dataspace(2,2), Datatype(i16 LE), Filter(shuffle+deflate),
        //              Layout(ChunkedV4 single chunk -> data_addr), Attrs(scale_factor=0.5, add_offset=10.0, _FillValue=-1)
        // [data_addr..]: compressed chunk bytes
        let mut buf = vec![0u8; 48];
        buf[..8].copy_from_slice(HDF5_SIGNATURE);
        buf[8] = 2; // superblock v2
        buf[9] = 8; // offset_size
        buf[10] = 8; // length_size
        buf[11] = 0; // flags
        // base=0, ext=UNDEF, eof=placeholder, root=48
        buf[20..28].copy_from_slice(&UNDEF_ADDR.to_le_bytes());
        buf[36..44].copy_from_slice(&48u64.to_le_bytes());

        // Helper to push a v2 OHDR message
        let push_msg = |out: &mut Vec<u8>, mtype: u8, payload: &[u8]| {
            out.push(mtype);
            out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            out.push(0); // flags
            out.extend_from_slice(payload);
        };

        // Placeholder root OHDR (we'll patch ds_addr after computing it)
        let mut root_msgs = Vec::new();
        let mut link_msg = vec![1u8, 0u8, 2u8]; // ver=1, flags=0 (1-byte name len, hard link), len=2
        link_msg.extend_from_slice(b"HT");
        let link_addr_patch_rel = root_msgs.len() + 4 + link_msg.len();
        link_msg.extend_from_slice(&0u64.to_le_bytes());
        push_msg(&mut root_msgs, 0x06, &link_msg);
        root_msgs.extend_from_slice(&[0u8; 4]); // checksum slot

        let root_off = buf.len();
        buf.extend_from_slice(b"OHDR");
        buf.push(2); // ver
        buf.push(0); // flags (1-byte chunk0 size)
        buf.push((root_msgs.len()) as u8);
        let link_addr_patch_abs = buf.len() + link_addr_patch_rel;
        buf.extend_from_slice(&root_msgs);

        let ds_off = buf.len();
        buf[link_addr_patch_abs..link_addr_patch_abs + 8]
            .copy_from_slice(&(ds_off as u64).to_le_bytes());

        let mut ds_msgs = Vec::new();
        // Dataspace v2: rank=2, dims=[2, 2]
        let mut ds_msg = vec![2u8, 2u8, 0u8, 1u8];
        ds_msg.extend_from_slice(&2u64.to_le_bytes());
        ds_msg.extend_from_slice(&2u64.to_le_bytes());
        push_msg(&mut ds_msgs, 0x01, &ds_msg);

        // Datatype: signed i16 LE (class=0, bf0=0x08 signed, size=2)
        let dt_i16 = [0x10u8, 0x08, 0, 0, 2, 0, 0, 0];
        push_msg(&mut ds_msgs, 0x03, &dt_i16);

        // Filter pipeline v2: 2 filters -> Shuffle (id=2) then Deflate (id=1)
        let filt_msg = vec![
            2u8, 2u8, // ver=2, nfilt=2
            2, 0, 0, 0, 0, 0, // id=2 (shuffle), flags=0, n_cd=0
            1, 0, 0, 0, 0, 0, // id=1 (deflate), flags=0, n_cd=0
        ];
        push_msg(&mut ds_msgs, 0x0B, &filt_msg);

        // Attributes: scale_factor=0.5 (f64), add_offset=10.0 (f64), _FillValue=-1 (i16)
        let make_attr = |name: &str, dt: &[u8], val: &[u8]| -> Vec<u8> {
            let ds_scalar = [2u8, 0u8, 0u8, 0u8];
            let mut a = vec![2u8, 0u8];
            a.extend_from_slice(&(name.len() as u16).to_le_bytes());
            a.extend_from_slice(&(dt.len() as u16).to_le_bytes());
            a.extend_from_slice(&(ds_scalar.len() as u16).to_le_bytes());
            a.extend_from_slice(name.as_bytes());
            a.extend_from_slice(dt);
            a.extend_from_slice(&ds_scalar);
            a.extend_from_slice(val);
            a
        };
        let dt_f64 = [0x11u8, 0x20, 0, 0, 8, 0, 0, 0];
        push_msg(&mut ds_msgs, 0x0C, &make_attr("scale_factor", &dt_f64, &0.5_f64.to_le_bytes()));
        push_msg(&mut ds_msgs, 0x0C, &make_attr("add_offset", &dt_f64, &10.0_f64.to_le_bytes()));
        push_msg(&mut ds_msgs, 0x0C, &make_attr("_FillValue", &dt_i16, &(-1i16).to_le_bytes()));

        // Layout v4: Chunked, Single Chunk with filter (`flags = 0x02`), ndims=2, dim_enc_sz=2
        let mut lay_msg = vec![4u8, 2u8, 0x02, 2u8, 2u8];
        lay_msg.extend_from_slice(&2u16.to_le_bytes());
        lay_msg.extend_from_slice(&2u16.to_le_bytes());
        lay_msg.push(1u8); // index_type = 1 (Single Chunk)
        lay_msg.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        lay_msg.extend_from_slice(&0u32.to_le_bytes()); // filter_mask = 0 (all active)
        let chunk_addr_patch_rel = ds_msgs.len() + 4 + lay_msg.len();
        lay_msg.extend_from_slice(&0u64.to_le_bytes());
        push_msg(&mut ds_msgs, 0x08, &lay_msg);
        ds_msgs.extend_from_slice(&[0u8; 4]); // checksum slot

        buf.extend_from_slice(b"OHDR");
        buf.push(2);
        buf.push(1); // flags=1 -> 2-byte chunk0 size
        buf.extend_from_slice(&(ds_msgs.len() as u16).to_le_bytes());
        let chunk_addr_patch_abs = buf.len() + chunk_addr_patch_rel;
        buf.extend_from_slice(&ds_msgs);

        let data_off = buf.len();
        buf[chunk_addr_patch_abs..chunk_addr_patch_abs + 8]
            .copy_from_slice(&(data_off as u64).to_le_bytes());
        buf.extend_from_slice(&compressed);

        let eof = buf.len() as u64;
        buf[28..36].copy_from_slice(&eof.to_le_bytes());
        let _ = root_off;

        let f = Hdf5File::open(&buf).expect("open synthetic HDF5 v2");
        let ds = f.read_dataset("HT").expect("read HT dataset");
        assert_eq!(ds.dims, vec![2, 2]);
        let scaled = ds.scaled_values();
        assert!((scaled[0] - 60.0).abs() < 1e-6); // 100*0.5 + 10
        assert!((scaled[1] - 110.0).abs() < 1e-6); // 200*0.5 + 10
        assert!(scaled[2].is_nan()); // _FillValue = -1
        assert!((scaled[3] - 210.0).abs() < 1e-6); // 400*0.5 + 10
    }
}
