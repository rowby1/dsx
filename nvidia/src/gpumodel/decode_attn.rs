//! Single-token decode O projection split across two NVLink GPUs (DSX_DECODE_O_GROUPS=G, 1..=7).
//!
//! The main GPU still computes sparse attention for all 64 heads (its tile kernel is latency bound: 64 heads cost
//! barely more than 32, while gathering the attended KV rows over the link cost the peer 17 us a layer). The peer then
//! takes O-A groups 8-G..8 (it copies their 8 heads each of the attention output, 16 KB a group) and O-B over the
//! matching input columns, and writes its O-B partial sum into a main-GPU buffer. The main GPU computes the other
//! groups and columns and adds the partial before the attention half's hc_post. Each O-A row and each O-B partial is
//! the single-GPU kernel's arithmetic; only O-B's sum is split in two (float reassociation, not an approximation).
//! Joins use stream memory flags (`cuStreamWaitValue32`) on the critical path. Combine with DSX_DECODE_Q_HEADS for Q-B.
use super::{Arg, Buf, GType, Gpu, GpuModel, Kernel, Result};
use crate::gpu::Event;

const DIM: usize = 5120;
const GROUP: usize = 1024; // o_lora rows per group
const GROUP_IN: usize = 4096; // 8 heads x 512
const OB_K: usize = 8192;

struct Layer {
    oa: Buf, // [G * 1024][4096] int8 then f16 scales
    ob: Buf, // [5120][G * 1024] int8 then f16 scales
}

pub(super) struct DecodeAttn {
    layers: Vec<Layer>,
    /// O-A rows kept on the main GPU, also O-B input columns kept there
    pub(super) main_rows: usize,
    peer_rows: usize,
    o: Buf,
    r: Buf,
    /// main GPU: the peer's O-B partial [5120] f32
    pub(super) ob_peer: Buf,
    flag_peer: Buf,
    flag_main: Buf,
    seq: std::cell::Cell<u32>,
    k_oa: Kernel,
    k_ob: Kernel,
    k_merge: Kernel,
    counter: Buf,
    /// DSX_EVPROF: timed events on the peer's par stream, [layer][EV_TP]
    pub(super) ev: Vec<Event>,
}
pub(super) const EV_TP: usize = 4;
pub(super) const EV_TP_NAMES: [&str; 3] = ["tp: peer (none)", "tp: peer o_a", "tp: peer o_b"];

impl DecodeAttn {
    pub(super) fn new(gm: &GpuModel<'_>, groups: usize) -> Result<Self> {
        let c = &gm.m.cfg;
        anyhow::ensure!((1..8).contains(&groups), "DSX_DECODE_O_GROUPS={groups}: 1..=7 groups go to the peer");
        anyhow::ensure!(gm.aux.len() == 1 && gm.q8r1 && gm.fuse2 && gm.lp.is_none()
            && (c.n_heads, c.head_dim, c.dim, c.o_groups, c.o_lora) == (64, 512, DIM, 8, GROUP)
            && gm.layers.iter().all(|l| {
                let ok = |m: &super::DMat, rows, cols| m.q8r && m.ty == GType::Q8_0 && !m.act_fp8 && (m.rows, m.cols) == (rows, cols);
                ok(&l.o_a, 8 * GROUP, GROUP_IN) && ok(&l.o_b, DIM, OB_K)
            }), "decode O TP requires two GPUs and repacked Q8 O-A / O-B of the V4 shape");
        let g = &gm.g;
        let h = &gm.aux[0].g;
        g.probe_peer(h, true)?;
        g.bind();
        g.sync()?;
        let peer_rows = groups * GROUP;
        let main_rows = OB_K - peer_rows;
        let oa_bytes = peer_rows * GROUP_IN;
        let ob_bytes = DIM * peer_rows;
        let per_layer = (oa_bytes + ob_bytes) * 17 / 16;
        let need = per_layer * gm.layers.len() + DIM * OB_K * 17 / 16 + (256 << 20);
        let free = h.mem_info()?.0;
        anyhow::ensure!(free >= need, "decode O TP: {} MB free on the peer, {} MB needed", free >> 20, need >> 20);
        let copy_cols = h.kernel("copy_cols_u8")?;
        let stage = h.alloc(DIM * OB_K * 17 / 16)?;
        let mut layers = Vec::new();
        for l in &gm.layers {
            let oa = h.alloc(oa_bytes * 17 / 16)?;
            let (w, s, _) = l.o_a.ptrs(main_rows);
            h.peer_copy(g, false, oa.ptr, w, oa_bytes)?;
            h.peer_copy(g, false, oa.ptr + oa_bytes as u64, s, oa_bytes / 16)?;
            let (w, s, _) = l.o_b.ptrs(0);
            h.peer_copy(g, false, stage.ptr, w, DIM * OB_K)?;
            h.peer_copy(g, false, stage.ptr + (DIM * OB_K) as u64, s, DIM * OB_K / 16)?;
            let ob = h.alloc(ob_bytes * 17 / 16)?;
            // int8 columns [main_rows, 8192) of each row, and their f16 scales (2 bytes per 32 columns)
            h.launch(copy_cols, ((peer_rows as u32).div_ceil(256), DIM as u32, 1), 256, 0, &[
                Arg::P(ob.ptr), Arg::P(stage.ptr), Arg::I(OB_K as i32), Arg::I(peer_rows as i32), Arg::I(main_rows as i32), Arg::I(peer_rows as i32)])?;
            let (sl, sc0, sn) = (OB_K / 16, main_rows / 16, peer_rows / 16);
            h.launch(copy_cols, ((sn as u32).div_ceil(256), DIM as u32, 1), 256, 0, &[
                Arg::P(ob.ptr + ob_bytes as u64), Arg::P(stage.ptr + (DIM * OB_K) as u64), Arg::I(sl as i32), Arg::I(sn as i32), Arg::I(sc0 as i32), Arg::I(sn as i32)])?;
            h.sync()?;
            layers.push(Layer { oa, ob });
        }
        drop(stage);
        let o = h.alloc(groups * GROUP_IN * 4)?;
        let r = h.alloc(peer_rows * 4)?;
        let k_oa = h.kernel("qe_oa_rows_64_1")?;
        let k_ob = h.kernel("q8_ob_cols_512")?;
        let mut ev = vec![];
        if std::env::var_os("DSX_EVPROF").is_some() {
            for _ in 0..gm.layers.len() * EV_TP {
                ev.push(h.timed_event()?);
            }
        }
        let flag_peer = h.alloc(256)?;
        h.memset(flag_peer.ptr, 256)?;
        g.bind();
        let ob_peer = g.alloc(DIM * 4)?;
        let flag_main = g.alloc(256)?;
        let counter = g.alloc(256)?;
        g.memset(counter.ptr, 256)?;
        let k_merge = g.kernel("sparse_attn_merge_rf_tp")?;
        g.memset(flag_main.ptr, 256)?;
        g.sync()?;
        h.sync()?;
        g.bind();
        eprintln!("decode O TP groups={}+{groups} peer_bytes={}", 8 - groups, per_layer * layers.len());
        Ok(Self { layers, main_rows, peer_rows, o, r, ob_peer, flag_peer, flag_main, seq: std::cell::Cell::new(0), k_oa, k_ob, k_merge, counter, ev })
    }

    /// The attention merge on the main stream (`args` as sparse_attn_merge_rf's, H = 64): it also writes the peer's
    /// heads into the peer's buffer and releases the peer, which then computes its O-A groups and O-B partial.
    pub(super) fn merge(&self, gm: &GpuModel<'_>, li: usize, args: &[Arg]) -> Result<()> {
        let g = &gm.g;
        let h = &gm.aux[0].g;
        let l = &self.layers[li];
        let seq = self.seq.get() + 1;
        self.seq.set(seq);
        let mut a = args.to_vec();
        a.extend([Arg::P(self.o.ptr), Arg::I((self.main_rows / GROUP * 8) as i32), Arg::P(self.counter.ptr), Arg::P(self.flag_peer.ptr), Arg::I(seq as i32)]);
        g.launch(self.k_merge, (1, 64, 1), 256, 0, &a)?;
        h.bind();
        h.wait_value_par(self.flag_peer.ptr, seq)?;
        self.mark(h, li, 0)?;
        self.mark(h, li, 1)?;
        let oa_bytes = self.peer_rows * GROUP_IN;
        h.launch_par(self.k_oa, ((self.peer_rows / 2) as u32, 1, 1), 64, 0, &[
            Arg::P(l.oa.ptr), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::P(l.oa.ptr + oa_bytes as u64), Arg::I(self.peer_rows as i32)])?;
        self.mark(h, li, 2)?;
        let ob_bytes = DIM * self.peer_rows;
        h.launch_par(self.k_ob, ((DIM / 16) as u32, 1, 1), 512, 0, &[
            Arg::P(l.ob.ptr), Arg::P(self.r.ptr), Arg::P(self.ob_peer.ptr), Arg::P(l.ob.ptr + ob_bytes as u64), Arg::I(self.peer_rows as i32)])?;
        self.mark(h, li, 3)?;
        h.write_value_par(self.flag_main.ptr, seq)?;
        g.bind();
        Ok(())
    }

    /// the main stream waits for the peer's partial of the last `launch`
    pub(super) fn join(&self, g: &Gpu) -> Result<()> {
        g.wait_value(self.flag_main.ptr, self.seq.get())
    }

    fn mark(&self, h: &Gpu, li: usize, k: usize) -> Result<()> {
        if self.ev.is_empty() { Ok(()) } else { h.record_par(self.ev[li * EV_TP + k]) }
    }
}
