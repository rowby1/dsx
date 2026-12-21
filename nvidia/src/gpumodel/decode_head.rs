//! Single-token LM head split by rows across two NVLink GPUs (DSX_DECODE_HEAD_SPLIT=R, the peer's share in percent).
//!
//! The peer keeps a copy of the head's last rows and runs the same one-token kernel (gemv_q8r1) on them, writing its
//! logits straight into the main GPU's logits buffer; every logit is computed by the single-GPU arithmetic, so the
//! logits are bit-identical to the unsplit head.
use super::{Arg, Buf, GType, GpuModel, Kernel, Result};
use crate::gpu::Event;

pub(super) struct DecodeHead {
    /// rows the main GPU computes; the peer computes [main_rows, vocab)
    pub(super) main_rows: usize,
    peer_rows: usize,
    w: Buf, // [peer_rows][k] int8 then [peer_rows][k / 32] f16
    x: Buf,
    ready: Event,
    pub(super) done: Event,
    k_gemv: Kernel,
}

impl DecodeHead {
    pub(super) fn new(gm: &GpuModel<'_>, percent: usize) -> Result<Self> {
        let head = &gm.head;
        anyhow::ensure!((1..100).contains(&percent), "DSX_DECODE_HEAD_SPLIT={percent}: 1..=99 percent of the rows go to the peer");
        anyhow::ensure!(gm.aux.len() == 1 && gm.q8r1 && head.q8r && head.ty == GType::Q8_0 && !head.act_fp8 && head.cols % 512 == 0,
            "decode head split requires two GPUs and a repacked Q8 head");
        let g = &gm.g;
        let h = &gm.aux[0].g;
        g.probe_peer(h, true)?;
        g.bind();
        g.sync()?;
        let (rows, k) = (head.rows, head.cols);
        let peer_rows = (rows * percent / 100) / 64 * 64;
        let main_rows = rows - peer_rows;
        let bytes = peer_rows * k;
        let need = bytes * 17 / 16 + (256 << 20);
        let free = h.mem_info()?.0;
        anyhow::ensure!(free >= need, "decode head split: {} MB free on the peer, {} MB needed", free >> 20, need >> 20);
        let w = h.alloc(bytes * 17 / 16)?;
        let (wp, sp, _) = head.ptrs(main_rows);
        h.peer_copy(g, false, w.ptr, wp, bytes)?;
        h.peer_copy(g, false, w.ptr + bytes as u64, sp, bytes / 16)?;
        let x = h.alloc(k * 4)?;
        let k_gemv = h.kernel("gemv_q8r1")?;
        let done = h.event()?;
        h.sync()?;
        g.bind();
        let ready = g.event()?;
        eprintln!("decode head split rows={main_rows}+{peer_rows} peer_bytes={}", bytes * 17 / 16);
        Ok(Self { main_rows, peer_rows, w, x, ready, done, k_gemv })
    }

    /// With the head's input `x` complete on the main stream: the peer's rows into `logits` (main GPU memory).
    pub(super) fn launch(&self, gm: &GpuModel<'_>, x: u64, logits: u64) -> Result<()> {
        let g = &gm.g;
        let h = &gm.aux[0].g;
        let k = gm.head.cols;
        g.record(self.ready, false)?;
        h.par_read_after(self.ready, g, self.x.ptr, x, k * 4)?;
        let bytes = self.peer_rows * k;
        // gemv_q8r1: (qs, x, y, rows, k, T, ldx, ldy, d); 4 rows per 128-thread block as the main GPU's launch
        h.launch_par(self.k_gemv, ((self.peer_rows as u32).div_ceil(4), 1, 1), 128, 0, &[
            Arg::P(self.w.ptr), Arg::P(self.x.ptr), Arg::P(logits + (self.main_rows * 4) as u64), Arg::I(self.peer_rows as i32),
            Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(self.peer_rows as i32), Arg::P(self.w.ptr + bytes as u64)])?;
        h.record_par(self.done)?;
        g.bind();
        Ok(())
    }
}
