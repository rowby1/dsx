//! Single-token decode work split with a verified peer GPU.
//!
//! Every feature is off unless its switch is set: `auto` needs confirmed NVLink, `1` also allows
//! other verified links and `0` disables it. `DSX_P2P=0` disables all of them. The main GPU keeps
//! KV, the indexer and the canonical activations. The peer runs on its parallel stream because its
//! main stream waits for routed experts.
use super::prefill::peer_auto::PeerLink;
use super::{Arg, Buf, GType, GpuModel, Kernel, Result};
use crate::gpu::Event;

/// Off when unset. Otherwise the shared peer decision and the switch's own mode decide.
pub(super) fn requested(link: Option<PeerLink>, name: &str) -> bool {
    if std::env::var_os(name).is_none() {
        return false;
    }
    let ok = link.is_some_and(|l| l.allows(name));
    if !ok {
        eprintln!("{name}: off (disabled, no verified peer path or no NVLink)");
    }
    ok
}

/// An optional size override such as DSX_DECODE_PEER_QB_HEADS.
fn size(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(v) => v.parse().map_err(|_| anyhow::anyhow!("{name}={v}: expected an integer")),
        Err(_) => Ok(default),
    }
}

const QB_WIDTH: usize = 1280;
const HEAD: usize = 512;
const HEADS: usize = 64;

fn query_rows(heads: usize) -> Result<usize> {
    anyhow::ensure!((1..HEADS).contains(&heads), "DSX_DECODE_PEER_QB_HEADS={heads}: expected 1..=63");
    Ok(heads * HEAD)
}

/// Q-B for the last `rows / 512` heads on the peer: the same one-token Q8 GEMV and RoPE as the main
/// GPU's default path, so every value of Q is bit-identical. The peer writes straight into the main
/// GPU's Q buffer, and the main stream waits for it only before sparse attention.
pub(super) struct DecodeQuery {
    weights: Vec<Buf>,
    freqs: [Buf; 2],
    input: Buf,
    ready: Event,
    pub(super) done: Event,
    gemv: Kernel,
    rope: Kernel,
    /// the main GPU's fused Q-B + RoPE kernels, run on the peer's heads when the main GPU uses them
    fused: Vec<(&'static str, Kernel)>,
    /// rows the peer computes; the main GPU keeps [0, 32768 - rows)
    rows: usize,
}

impl DecodeQuery {
    pub(super) fn new(gm: &GpuModel<'_>) -> Result<Self> {
        let rows = query_rows(size("DSX_DECODE_PEER_QB_HEADS", 24)?)?;
        let c = &gm.m.cfg;
        anyhow::ensure!(
            gm.aux.len() == 1
                && gm.q8r1
                && gm.lp.is_none()
                && (c.n_heads, c.head_dim, c.q_lora) == (HEADS, HEAD, QB_WIDTH)
                && gm.layers.iter().all(|l| {
                    let q = &l.q_b;
                    q.q8r && q.ty == GType::Q8_0 && q.q6.is_none() && !q.act_fp8 && (q.rows, q.cols) == (HEADS * HEAD, QB_WIDTH)
                }),
            "needs one auxiliary GPU and repacked Q8_0 Q-B of the 64 x 512 shape"
        );
        let g = &gm.g;
        let h = &gm.aux[0].g;
        g.sync()?;
        let bytes = rows * QB_WIDTH;
        let stride = bytes + bytes / 16;
        let need = stride * gm.layers.len() + (256 << 20);
        let free = h.mem_info()?.0;
        anyhow::ensure!(free >= need, "{} MiB free on the peer, {} MiB needed", free >> 20, need >> 20);
        let mut weights = Vec::with_capacity(gm.layers.len());
        for l in &gm.layers {
            let (w, s, _) = l.q_b.ptrs(HEADS * HEAD - rows);
            let local = h.alloc(stride)?;
            h.peer_copy(g, false, local.ptr, w, bytes)?;
            h.peer_copy(g, false, local.ptr + bytes as u64, s, bytes / 16)?;
            weights.push(local);
        }
        let copy = |src: &Buf| -> Result<Buf> {
            let b = h.alloc(src.bytes)?;
            h.peer_copy(g, false, b.ptr, src.ptr, src.bytes)?;
            Ok(b)
        };
        let freqs = [copy(&gm.freqs.0)?, copy(&gm.freqs.1)?];
        let input = h.alloc(QB_WIDTH * 4)?;
        let (gemv, rope, done) = (h.kernel("gemv_q8r1")?, h.kernel("rope")?, h.event()?);
        let fused = ["gemv_q8r1_rope", "gemv_q8r1_rope_256"].into_iter().filter_map(|n| Some((n, h.kernel(n).ok()?))).collect();
        h.sync()?;
        g.bind();
        let ready = g.event()?;
        eprintln!("decode peer Q-B: GPU{} {} heads + GPU{} {} heads, {} MiB on the peer",
                  g.ordinal, HEADS - rows / HEAD, h.ordinal, rows / HEAD, (stride * weights.len()) >> 20);
        Ok(Self { weights, freqs, input, ready, done, gemv, rope, fused, rows })
    }

    /// Rows the main GPU computes.
    pub(super) fn main_rows(&self) -> usize {
        HEADS * HEAD - self.rows
    }

    /// With `qr` complete on the main stream, queue the peer's heads into the tail of the main Q. `fused` names the
    /// main GPU's Q-B + RoPE kernel and its warps per block, or None for its separate GEMV and RoPE.
    pub(super) fn launch(&self, gm: &GpuModel<'_>, li: usize, compressed: bool, fused: Option<(&str, u32)>) -> Result<()> {
        let g = &gm.g;
        let h = &gm.aux[0].g;
        let rd = gm.m.cfg.rope_dim;
        let heads = self.rows / HEAD;
        let w = self.weights[li].ptr;
        let tail = gm.q.ptr + (self.main_rows() * 4) as u64;
        g.record(self.ready, false)?;
        h.par_read_after(self.ready, g, self.input.ptr, gm.qr.ptr, QB_WIDTH * 4)?;
        if let Some((name, warps)) = fused {
            let kernel = self.fused.iter().find(|(n, _)| *n == name).map(|&(_, k)| k)
                .ok_or_else(|| anyhow::anyhow!("decode peer Q-B: {name} is not loaded on the peer"))?;
            // (qs, x, y, rows, k, d, freqs, hd, rd, pos), as the main GPU's launch
            h.launch_par(kernel, (self.rows as u32 / warps, 1, 1), 32 * warps, 0, &[
                Arg::P(w), Arg::P(self.input.ptr), Arg::P(tail), Arg::I(self.rows as i32), Arg::I(QB_WIDTH as i32),
                Arg::P(w + (self.rows * QB_WIDTH) as u64), Arg::P(self.freqs[compressed as usize].ptr), Arg::I(HEAD as i32),
                Arg::I(rd as i32), Arg::I(gm.pos as i32),
            ])?;
            h.record_par(self.done)?;
            g.bind();
            return Ok(());
        }
        // gemv_q8r1 (qs, x, y, rows, k, T, ldx, ldy, d), four rows per block like the main GPU's launch
        h.launch_par(self.gemv, ((self.rows / 4) as u32, 1, 1), 128, 0, &[
            Arg::P(w), Arg::P(self.input.ptr), Arg::P(tail), Arg::I(self.rows as i32), Arg::I(QB_WIDTH as i32),
            Arg::I(1), Arg::I(QB_WIDTH as i32), Arg::I(self.rows as i32), Arg::P(w + (self.rows * QB_WIDTH) as u64),
        ])?;
        // rope (x, freqs, heads, hd, rd, stride, pos, inverse) over the peer's heads only
        h.launch_par(self.rope, (1, ((heads * rd / 2) as u32).div_ceil(256), 1), 256, 0, &[
            Arg::P(tail), Arg::P(self.freqs[compressed as usize].ptr), Arg::I(heads as i32), Arg::I(HEAD as i32),
            Arg::I(rd as i32), Arg::I(self.rows as i32), Arg::I(gm.pos as i32), Arg::I(0),
        ])?;
        h.record_par(self.done)?;
        g.bind();
        Ok(())
    }
}

const DIM: usize = 5120;
const GROUP: usize = 1024; // O-A rows per group
const GROUP_IN: usize = 4096; // 8 heads x 512
const OB_K: usize = 8192;

fn o_split(groups: usize) -> Result<(usize, usize)> {
    anyhow::ensure!((1..8).contains(&groups), "DSX_DECODE_PEER_O_GROUPS={groups}: expected 1..=7");
    Ok((OB_K - groups * GROUP, groups * GROUP))
}

struct OLayer {
    oa: Buf, // [peer_rows][4096] int8, then f16 scales
    ob: Buf, // [5120][peer_rows] int8 (O-B columns [main_rows, 8192)), then f16 scales
}

/// The last O-A groups and the matching O-B input columns on the peer. The attention merge writes
/// the peer's heads over the link and raises a flag in peer memory. The peer runs the main GPU's
/// grouped O-A kernel on its rows, then a one-token GEMV over its O-B columns into a buffer on the
/// main GPU, and raises a flag there. The main GPU adds that partial before hc_post. O-A rows are
/// bit-identical. O-B is summed in two parts, which reassociates floating-point addition.
pub(super) struct DecodeO {
    layers: Vec<OLayer>,
    /// O-A rows and O-B input columns kept on the main GPU
    pub(super) main_rows: usize,
    peer_rows: usize,
    o: Buf,
    r: Buf,
    /// main GPU: the peer's O-B partial [5120]
    pub(super) partial: Buf,
    flag_peer: Buf,
    flag_main: Buf,
    counter: Buf,
    seq: std::cell::Cell<u32>,
    oa: Kernel,
    ob: Kernel,
    merge: Kernel,
    /// main GPU: O-B over its columns (gemv_q8r1_part), then adding the peer's partial (ob_add_post)
    pub(super) part: Kernel,
    pub(super) add: Kernel,
}

impl DecodeO {
    pub(super) fn new(gm: &GpuModel<'_>) -> Result<Self> {
        let (main_rows, peer_rows) = o_split(size("DSX_DECODE_PEER_O_GROUPS", 4)?)?;
        let c = &gm.m.cfg;
        let ok = |m: &super::DMat, rows, cols| m.q8r && m.ty == GType::Q8_0 && m.q6.is_none() && !m.act_fp8 && (m.rows, m.cols) == (rows, cols);
        anyhow::ensure!(
            gm.aux.len() == 1
                && gm.q8r1
                && gm.fuse2
                && gm.fuse3
                && gm.lp.is_none()
                && (c.n_heads, c.head_dim, c.dim, c.o_groups, c.o_lora) == (HEADS, HEAD, DIM, 8, GROUP)
                && gm.layers.iter().all(|l| ok(&l.o_a, 8 * GROUP, GROUP_IN) && ok(&l.o_b, DIM, OB_K)),
            "needs one auxiliary GPU, the fused decode kernels and repacked Q8_0 O-A / O-B of the 64 x 512 shape"
        );
        let g = &gm.g;
        let h = &gm.aux[0].g;
        g.sync()?;
        let (oa_bytes, ob_bytes) = (peer_rows * GROUP_IN, DIM * peer_rows);
        let per_layer = (oa_bytes + ob_bytes) * 17 / 16;
        let stage_bytes = DIM * OB_K * 17 / 16;
        let need = per_layer * gm.layers.len() + stage_bytes + (256 << 20);
        let free = h.mem_info()?.0;
        anyhow::ensure!(free >= need, "{} MiB free on the peer, {} MiB needed", free >> 20, need >> 20);
        let copy_cols = h.kernel("copy_cols_u8")?;
        let stage = h.alloc(stage_bytes)?;
        let mut layers = Vec::with_capacity(gm.layers.len());
        for l in &gm.layers {
            let oa = h.alloc(oa_bytes * 17 / 16)?;
            let (w, s, _) = l.o_a.ptrs(main_rows);
            h.peer_copy(g, false, oa.ptr, w, oa_bytes)?;
            h.peer_copy(g, false, oa.ptr + oa_bytes as u64, s, oa_bytes / 16)?;
            let (w, s, _) = l.o_b.ptrs(0);
            h.peer_copy(g, false, stage.ptr, w, DIM * OB_K)?;
            h.peer_copy(g, false, stage.ptr + (DIM * OB_K) as u64, s, DIM * OB_K / 16)?;
            let ob = h.alloc(ob_bytes * 17 / 16)?;
            // copy_cols_u8 (dst, src, src_ld, dst_ld, c0, n): int8 columns, then their f16 scales (2 bytes per 32)
            h.launch(copy_cols, ((peer_rows as u32).div_ceil(256), DIM as u32, 1), 256, 0, &[
                Arg::P(ob.ptr), Arg::P(stage.ptr), Arg::I(OB_K as i32), Arg::I(peer_rows as i32), Arg::I(main_rows as i32), Arg::I(peer_rows as i32),
            ])?;
            let (sl, sc0, sn) = (OB_K / 16, main_rows / 16, peer_rows / 16);
            h.launch(copy_cols, ((sn as u32).div_ceil(256), DIM as u32, 1), 256, 0, &[
                Arg::P(ob.ptr + ob_bytes as u64), Arg::P(stage.ptr + (DIM * OB_K) as u64), Arg::I(sl as i32), Arg::I(sn as i32), Arg::I(sc0 as i32), Arg::I(sn as i32),
            ])?;
            h.sync()?;
            layers.push(OLayer { oa, ob });
        }
        drop(stage);
        let o = h.alloc(peer_rows / GROUP * GROUP_IN * 4)?;
        let r = h.alloc(peer_rows * 4)?;
        let (oa, ob) = (h.kernel("gemv_q8g_bf")?, h.kernel("gemv_q8r1")?);
        let flag_peer = h.alloc(256)?;
        h.memset(flag_peer.ptr, 256)?;
        h.sync()?;
        g.bind();
        let partial = g.alloc(DIM * 4)?;
        let flag_main = g.alloc(256)?;
        let counter = g.alloc(256)?;
        g.memset(flag_main.ptr, 256)?;
        g.memset(counter.ptr, 256)?;
        let (merge, part, add) = (g.kernel("sparse_attn_merge_rf_peer")?, g.kernel("gemv_q8r1_part")?, g.kernel("ob_add_post")?);
        g.sync()?;
        eprintln!("decode peer O: GPU{} {} groups + GPU{} {} groups, {} MiB on the peer",
                  g.ordinal, main_rows / GROUP, h.ordinal, peer_rows / GROUP, (per_layer * layers.len()) >> 20);
        Ok(Self { layers, main_rows, peer_rows, o, r, partial, flag_peer, flag_main, counter, seq: std::cell::Cell::new(0), oa, ob, merge, part, add })
    }

    /// The attention merge (`args` as sparse_attn_merge_rf's) that also releases the peer's O-A and O-B.
    pub(super) fn merge(&self, gm: &GpuModel<'_>, li: usize, args: &[Arg]) -> Result<()> {
        let g = &gm.g;
        let h = &gm.aux[0].g;
        let l = &self.layers[li];
        // Each wait completes before the next value is written, so equality survives wrap-around.
        let seq = self.seq.get().wrapping_add(1);
        self.seq.set(seq);
        let mut a = args.to_vec();
        a.extend([Arg::P(self.o.ptr), Arg::I((self.main_rows / GROUP * 8) as i32), Arg::P(self.counter.ptr), Arg::P(self.flag_peer.ptr), Arg::I(seq as i32)]);
        g.launch(self.merge, (1, HEADS as u32, 1), (HEAD / 2) as u32, 0, &a)?;
        h.wait_value_eq(true, self.flag_peer.ptr, seq)?;
        // gemv_q8g_bf (qs, x, y, rows, k, rows per group, x group stride, d), as the main GPU's O-A launch
        let oa_bytes = self.peer_rows * GROUP_IN;
        h.launch_par(self.oa, ((self.peer_rows as u32).div_ceil(4), 1, 1), 128, 0, &[
            Arg::P(l.oa.ptr), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(self.peer_rows as i32), Arg::I(GROUP_IN as i32),
            Arg::I(GROUP as i32), Arg::I(GROUP_IN as i32), Arg::P(l.oa.ptr + oa_bytes as u64),
        ])?;
        // gemv_q8r1 (qs, x, y, rows, k, T, ldx, ldy, d) over the peer's O-B columns, into the main GPU's buffer
        let ob_bytes = DIM * self.peer_rows;
        h.launch_par(self.ob, ((DIM / 4) as u32, 1, 1), 128, 0, &[
            Arg::P(l.ob.ptr), Arg::P(self.r.ptr), Arg::P(self.partial.ptr), Arg::I(DIM as i32), Arg::I(self.peer_rows as i32),
            Arg::I(1), Arg::I(self.peer_rows as i32), Arg::I(DIM as i32), Arg::P(l.ob.ptr + ob_bytes as u64),
        ])?;
        h.write_value_par(self.flag_main.ptr, seq)?;
        g.bind();
        Ok(())
    }

    /// The main stream waits for the partial of the last `merge`.
    pub(super) fn join(&self, gm: &GpuModel<'_>) -> Result<()> {
        gm.g.wait_value_eq(false, self.flag_main.ptr, self.seq.get())
    }
}

fn head_split(rows: usize, percent: usize) -> Result<(usize, usize)> {
    anyhow::ensure!((1..100).contains(&percent), "DSX_DECODE_PEER_HEAD_SHARE={percent}: expected 1..=99");
    let peer = rows * percent / 100 / 64 * 64;
    Ok((rows - peer, peer))
}

/// The last LM head rows on the peer with the main GPU's one-token Q8 GEMV, written straight into
/// the main logits buffer. Every logit is computed as on one GPU, so logits are bit-identical.
pub(super) struct DecodeHead {
    pub(super) main_rows: usize,
    peer_rows: usize,
    w: Buf,
    x: Buf,
    ready: Event,
    pub(super) done: Event,
    gemv: Kernel,
}

impl DecodeHead {
    pub(super) fn new(gm: &GpuModel<'_>) -> Result<Self> {
        let head = &gm.head;
        let (main_rows, peer_rows) = head_split(head.rows, size("DSX_DECODE_PEER_HEAD_SHARE", 50)?)?;
        anyhow::ensure!(
            gm.aux.len() == 1 && gm.q8r1 && gm.lp.is_none() && head.q8r && head.ty == GType::Q8_0 && head.q6.is_none() && !head.act_fp8
                && main_rows >= 2048 && peer_rows >= 2048,
            "needs one auxiliary GPU and a repacked Q8_0 head"
        );
        let g = &gm.g;
        let h = &gm.aux[0].g;
        g.sync()?;
        let k = head.cols;
        let bytes = peer_rows * k;
        let need = bytes * 17 / 16 + (256 << 20);
        let free = h.mem_info()?.0;
        anyhow::ensure!(free >= need, "{} MiB free on the peer, {} MiB needed", free >> 20, need >> 20);
        let w = h.alloc(bytes * 17 / 16)?;
        let (wp, sp, _) = head.ptrs(main_rows);
        h.peer_copy(g, false, w.ptr, wp, bytes)?;
        h.peer_copy(g, false, w.ptr + bytes as u64, sp, bytes / 16)?;
        let x = h.alloc(k * 4)?;
        let (gemv, done) = (h.kernel("gemv_q8r1")?, h.event()?);
        h.sync()?;
        g.bind();
        let ready = g.event()?;
        eprintln!("decode peer head: GPU{} {main_rows} rows + GPU{} {peer_rows} rows, {} MiB on the peer",
                  g.ordinal, h.ordinal, (bytes * 17 / 16) >> 20);
        Ok(Self { main_rows, peer_rows, w, x, ready, done, gemv })
    }

    /// With the head's input `x` complete on the main stream, queue the peer's rows into `logits`.
    pub(super) fn launch(&self, gm: &GpuModel<'_>, x: u64, logits: u64) -> Result<()> {
        let g = &gm.g;
        let h = &gm.aux[0].g;
        let k = gm.head.cols;
        g.record(self.ready, false)?;
        h.par_read_after(self.ready, g, self.x.ptr, x, k * 4)?;
        let bytes = self.peer_rows * k;
        // gemv_q8r1 (qs, x, y, rows, k, T, ldx, ldy, d), four rows per block like the main GPU's launch
        h.launch_par(self.gemv, ((self.peer_rows as u32).div_ceil(4), 1, 1), 128, 0, &[
            Arg::P(self.w.ptr), Arg::P(self.x.ptr), Arg::P(logits + (self.main_rows * 4) as u64), Arg::I(self.peer_rows as i32),
            Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(self.peer_rows as i32), Arg::P(self.w.ptr + bytes as u64),
        ])?;
        h.record_par(self.done)?;
        g.bind();
        Ok(())
    }
}

#[test]
fn o_and_head_splits() {
    assert!(o_split(0).is_err() && o_split(8).is_err());
    assert_eq!(o_split(4).unwrap(), (4096, 4096));
    assert_eq!(o_split(1).unwrap(), (7168, 1024));
    assert!(head_split(129280, 0).is_err() && head_split(129280, 100).is_err());
    let (m, p) = head_split(129280, 50).unwrap();
    assert_eq!((m + p, p % 64), (129280, 0));
}

#[test]
fn query_split_keeps_whole_heads() {
    assert!(query_rows(0).is_err() && query_rows(64).is_err());
    for n in 1..64 {
        let rows = query_rows(n).unwrap();
        assert_eq!(rows % HEAD, 0);
        assert_eq!(HEADS * HEAD - rows, (64 - n) * HEAD);
    }
}
