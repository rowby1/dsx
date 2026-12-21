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

#[test]
fn query_split_keeps_whole_heads() {
    assert!(query_rows(0).is_err() && query_rows(64).is_err());
    for n in 1..64 {
        let rows = query_rows(n).unwrap();
        assert_eq!(rows % HEAD, 0);
        assert_eq!(HEADS * HEAD - rows, (64 - n) * HEAD);
    }
}
