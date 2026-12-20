//! Split the Q-B output heads during single-token decode. The auxiliary expert stream
//! waits for the router, so query work must use a separate stream.
use super::{Arg, Buf, GType, Gpu, GpuModel, Kernel, Result};
use crate::gpu::Event;

const WIDTH: usize = 1280;
const HEAD: usize = 512;
const HEADS: usize = 64;

pub(super) struct DecodeQuery {
    weights: Vec<Buf>,
    freqs: [Buf; 2],
    input: Buf,
    ready: Event,
    done: Event,
    kernel: Kernel,
    rows: usize,
}

fn split_rows(heads: usize) -> Result<usize> {
    anyhow::ensure!((1..HEADS).contains(&heads), "expected 1..63 auxiliary Q-B heads");
    Ok(heads * HEAD)
}

impl DecodeQuery {
    pub(super) fn new(gm: &GpuModel<'_>, heads: usize) -> Result<Self> {
        let rows = split_rows(heads)?;
        let c = &gm.m.cfg;
        anyhow::ensure!(gm.aux.len() == 1 && gm.qb_rotate && gm.q8r1 && gm.fuse3 && gm.lp.is_none()
            && (c.n_heads, c.head_dim, c.q_lora, c.rope_dim) == (HEADS, HEAD, WIDTH, 64)
            && gm.layers.iter().all(|l| {
                let q = &l.q_b;
                q.q8r && q.ty == GType::Q8_0 && !q.act_fp8 && (q.rows, q.cols) == (HEADS * HEAD, WIDTH)
            }), "decode query TP requires two GPUs and repacked Q8 Q-B");
        let g = &gm.g;
        let h = &gm.aux[0].g;
        g.probe_peer(h, true)?;
        g.bind();
        g.sync()?;
        let bytes = rows * WIDTH;
        let stride = bytes + bytes / 16;
        anyhow::ensure!(h.mem_info()?.0 >= stride * gm.layers.len() + (256 << 20), "insufficient memory for decode Q-B");
        let mut weights = Vec::new();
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
        h.sync()?;
        let input = h.alloc(WIDTH * 4)?;
        let kernel = h.kernel("q8_qb_rotate_256")?;
        let done = h.event()?;
        g.bind();
        let ready = g.event()?;
        eprintln!("decode query TP heads={}+{} weights_bytes={}", HEADS - heads, heads, weights.len() * stride);
        Ok(Self { weights, freqs, input, ready, done, kernel, rows })
    }

    pub(super) fn launch(&self, gm: &GpuModel<'_>, li: usize, compressed: bool) -> Result<(usize, Event)> {
        let g = &gm.g;
        let h = &gm.aux[0].g;
        let local = HEADS * HEAD - self.rows;
        let w = self.weights[li].ptr;
        g.record(self.ready, false)?;
        h.par_read_after(self.ready, g, self.input.ptr, gm.qr.ptr, WIDTH * 4)?;
        // Both launches own whole heads. Write the tail over peer access and
        // wait for it only when sparse attention consumes the complete Q.
        let tail = gm.q.ptr + (local * 4) as u64;
        h.launch_par(self.kernel, ((self.rows / 8) as u32, 1, 1), 256, 0, &[
            Arg::P(w), Arg::P(self.input.ptr), Arg::P(tail), Arg::I(self.rows as i32),
            Arg::I(WIDTH as i32), Arg::P(w + (self.rows * WIDTH) as u64),
            Arg::P(self.freqs[compressed as usize].ptr), Arg::I(HEAD as i32), Arg::I(64), Arg::I(gm.pos as i32)
        ])?;
        h.record_par(self.done)?;
        g.bind();
        Ok((local, self.done))
    }
}

#[test]
fn split_keeps_complete_heads_on_both_devices() {
    assert!(split_rows(0).is_err() && split_rows(64).is_err());
    for n in 1..64 {
        let rows = split_rows(n).unwrap();
        assert_eq!(rows % 512, 0);
        assert_eq!(32768 - rows, (64 - n) * 512);
    }
}
