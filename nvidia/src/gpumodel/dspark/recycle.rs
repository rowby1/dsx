//! Exclusive, pass-boundary sharing of a T16 store's tail with draft FP4 weights.
use super::*;
use crate::experts::Vacant;
use std::sync::atomic::Ordering::Relaxed;

pub(super) struct Loan {
    aux: usize,
    range: std::ops::Range<u64>,
    end: u64,
    vacant: Vec<Vacant>,
    active: bool,
    idle: usize,
}

fn carve(range: &mut std::ops::Range<u64>, bytes: usize) -> Result<u64> {
    let size = bytes.checked_next_multiple_of(256).context("draft size overflow")? as u64;
    anyhow::ensure!(size > 0 && size <= range.end - range.start, "draft exceeds auxiliary store");
    range.end -= size;
    Ok(range.end)
}

impl Loan {
    pub(super) fn new(gm: &GpuModel, ordinal: i32) -> Result<Self> {
        let aux = gm.aux.iter().position(|a| a.g.ordinal == ordinal && a.adaptive)
            .context("DSpark recycle needs an adaptive auxiliary GPU")?;
        anyhow::ensure!(gm.worker.is_some() && gm.arena.is_some_and(|a| a.len() == gm.m.cfg.n_layers * gm.m.cfg.n_experts),
            "DSpark recycle needs a full host arena and CPU worker");
        let range = gm.aux[aux].exp.draft_range().context("DSpark recycle needs a swappable T16 store")?;
        Ok(Self { aux, end: range.end, range, vacant: vec![], active: false, idle: 0 })
    }

    fn should_return(&mut self, finish: bool) -> bool {
        if !self.active {
            return false;
        }
        self.idle += 1;
        finish || self.idle >= 64
    }

    fn check(&self, gm: &GpuModel) -> Result<()> {
        let range = gm.aux.get(self.aux).and_then(|a| a.exp.draft_range());
        anyhow::ensure!(range == Some(self.range.start..self.end), "draft store changed");
        Ok(())
    }
}

/// Owned by the draft stack normally, or a non-owning range in the target store.
/// The pointer tables are not consumed until the loan has been activated.
pub(super) struct Weight {
    pub(super) ptr: u64,
    pub(super) scale: u64,
    size: (usize, usize),
    _owned: Option<DMat>,
}

impl Weight {
    pub(super) fn new(g: &Gpu, m: &Mat, loan: &mut Option<Loan>) -> Result<Self> {
        let size = (m.bytes().len(), m.scale_bytes().len());
        if let Some(l) = loan {
            let ptr = carve(&mut l.range, size.0)?;
            let scale = carve(&mut l.range, size.1)?;
            Ok(Self { ptr, scale, size, _owned: None })
        } else {
            let w = up(g, m)?;
            Ok(Self { ptr: w.buf.ptr, scale: w.scale.as_ref().unwrap().ptr, size, _owned: Some(w) })
        }
    }

    pub(super) fn upload(&self, g: &Gpu, m: &Mat) -> Result<()> {
        anyhow::ensure!(self.size == (m.bytes().len(), m.scale_bytes().len()), "draft slot shape mismatch");
        g.htod_sync(self.ptr, m.bytes())?;
        g.htod_sync(self.scale, m.scale_bytes())
    }
}

impl DsparkGpu {
    pub(crate) fn activate(&mut self, gm: &mut GpuModel) -> Result<()> {
        let Some(l) = &mut self.loan else { return Ok(()) };
        l.idle = 0;
        if l.active { return Ok(()); }
        let start = std::time::Instant::now();
        l.check(gm)?;
        gm.adapt_flush()?;
        let a = &mut gm.aux[l.aux];
        let w = gm.worker.as_ref().unwrap();
        for ((layer, e), slot) in a.exp.lend_tail(&a.g, l.range.end)? {
            w.on_cpu[layer * gm.m.cfg.n_experts + e].store(true, Relaxed);
            if let Some(t) = gm.tier {
                t.set_loc(layer, e, crate::tier::LOC_ARENA);
            }
            l.vacant.push(slot);
        }
        for layer in &self.layers {
            for (slot, &e) in layer.slots.iter().zip(&layer.who) {
                for (dst, src) in slot.iter().zip(&layer.host[e]) {
                    dst.upload(&a.g, src)?;
                }
            }
        }
        gm.g.bind();
        l.active = true;
        eprintln!("DSpark recycle active slots={} bytes={} aux={} ms={:.3}", l.vacant.len(), l.end-l.range.end, a.exp.residents().count(), start.elapsed().as_secs_f64()*1000.);
        Ok(())
    }

    /// Avoid ping-pong between consecutive verification passes. Always
    /// return the range before leaving a successful request.
    pub(crate) fn idle(&mut self, gm: &mut GpuModel, finish: bool) -> Result<()> {
        let Some(l) = &mut self.loan else { return Ok(()) };
        if !l.should_return(finish) { return Ok(()); }
        let start = std::time::Instant::now();
        l.check(gm)?;
        self.side.as_ref().unwrap().g.sync()?;
        gm.adapt_flush()?;
        let ne = gm.m.cfg.n_experts;
        let w = gm.worker.as_ref().unwrap();
        // An evicted expert may already have returned through another store.
        // Refill only from current CPU residents, in descending score order.
        let mut candidates: HashMap<_, Vec<_>> = HashMap::new();
        for i in 0..w.on_cpu.len() {
            if w.on_cpu[i].load(Relaxed) {
                let x = &gm.m.layers[i / ne].experts[i % ne];
                candidates.entry((x.gate.ty, x.down.ty)).or_default().push(i);
            }
        }
        for ids in candidates.values_mut() {
            ids.sort_unstable_by_key(|&i| (w.score[i].load(Relaxed), i));
        }
        let arena = gm.arena.unwrap();
        let a = &mut gm.aux[l.aux];
        let n = l.vacant.len();
        l.active = false;
        while let Some(slot) = l.vacant.pop() {
            let i = candidates.get_mut(&slot.types()).and_then(Vec::pop).context("missing matching CPU expert")?;
            let key = (i / ne, i % ne);
            let raw = arena.get(key.0, key.1).context("missing T16 arena weights")?;
            a.exp.refill(&a.g, key, slot, raw)?;
            w.on_cpu[i].store(false, Relaxed);
            if let Some(t) = gm.tier {
                t.set_loc(key.0, key.1, crate::tier::LOC_GPU + 1 + l.aux as u8);
            }
        }
        a.g.sync()?;
        gm.g.bind();
        eprintln!("DSpark recycle idle slots={n} aux={} ms={:.3}", a.exp.residents().count(), start.elapsed().as_secs_f64()*1000.);
        Ok(())
    }

    pub(super) fn ensure_active(&self) -> Result<()> {
        anyhow::ensure!(self.loan.as_ref().is_none_or(|l| l.active), "draft weights not loaded");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn idle_grace_and_request_boundary() {
        let mut loan = super::Loan {
            aux: 0, range: 0..1024, end: 2048, vacant: vec![], active: false, idle: 0,
        };
        assert!(!loan.should_return(true));
        loan.active = true;
        for _ in 1..64 {
            assert!(!loan.should_return(false));
        }
        assert!(loan.should_return(false));
        loan.idle = 0;
        assert!(loan.should_return(true));
    }

    #[test]
    fn draft_allocations_are_aligned_and_bounded() {
        let mut r = 1024..1792;
        assert_eq!(super::carve(&mut r, 12).unwrap(), 1536);
        assert!(super::carve(&mut r, 513).is_err());
        assert!(super::carve(&mut r, usize::MAX).is_err());
        assert_eq!(super::carve(&mut r, 511).unwrap(), 1024);
        assert!(super::carve(&mut r, 1).is_err());
    }
}
