//! Deterministic proposals share one target-side sampling and rollback path.
use super::{GpuModel, Result, Sampler};
use super::super::engine::Hesitation;

pub(super) fn penalized(raw: &[f32], hes: &Option<Hesitation>) -> Option<Vec<f32>> {
    let h = hes.as_ref()?;
    let mut sampling = raw.to_vec();
    for &i in h.ids.iter() {
        if let Some(l) = sampling.get_mut(i as usize) {
            *l -= h.lambda;
        }
    }
    Some(sampling)
}

pub(super) struct Pass {
    pub logits: Vec<Vec<f32>>,
    pub kept: usize,
    pub accepted: usize,
    pub pending: Option<u32>,
    pub stopped: bool,
}

// Row j predicts candidate j. The last kept row is the next raw distribution.
// Stop on the first mismatch and carry the residual draw into the next step.
fn select(
    logits: Vec<Vec<f32>>,
    candidates: &[u32],
    sampler: &mut Sampler,
    hes: &mut Option<Hesitation>,
    emit: &mut dyn FnMut(u32) -> bool,
) -> Pass {
    let mut accepted = 0;
    let mut pending = None;
    let mut trial = hes.clone();
    for (&id, row) in candidates.iter().zip(&logits) {
        let copy = penalized(row, &trial);
        let (ok, token) = sampler.accept_or_resample(copy.as_deref().unwrap_or(row), id);
        if !ok {
            pending = Some(token);
            break;
        }
        if trial.as_ref().is_some_and(|h| id == h.close) {
            trial = None;
        }
        accepted += 1;
    }
    let mut kept = 0;
    for &id in &candidates[..accepted] {
        if !emit(id) {
            break;
        }
        if hes.as_ref().is_some_and(|h| id == h.close) {
            *hes = None;
        }
        kept += 1;
    }
    Pass { logits, kept, accepted, pending, stopped: kept != accepted }
}

/// The seed was already emitted. Commit it and only the emitted proposal prefix,
/// including on EOS, length limits and stream cancellation.
pub(super) fn verify(
    gm: &mut GpuModel<'_>,
    seed: u32,
    candidates: &[u32],
    sampler: &mut Sampler,
    hes: &mut Option<Hesitation>,
    emit: &mut dyn FnMut(u32) -> bool,
) -> Result<Pass> {
    let mut tokens = vec![seed];
    tokens.extend_from_slice(candidates);
    let pb = gm.pb.take().expect("prefill buffers");
    let rows = gm.verify_spec(&pb, &tokens);
    gm.pb = Some(pb);
    let pass = select(rows?, candidates, sampler, hes, emit);
    gm.keep(1 + pass.kept)?;
    Ok(pass)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_rejection_carries_target_draw() {
        let mut s = Sampler::new(0., 1., Some(42));
        for n in 0..=3 {
            let rows = (0..4).map(|i| if i == n { vec![1., 0.] } else { vec![0., 1.] }).collect();
            let mut out = vec![];
            let p = select(rows, &[1; 3], &mut s, &mut None, &mut |t| { out.push(t); true });
            assert_eq!(out, vec![1; n]);
            assert_eq!(p.kept, n);
            assert_eq!(p.pending, (n < 3).then_some(0));
            assert_eq!(p.logits[p.kept], [1., 0.]);
            assert!(!p.stopped);
        }
    }

    #[test]
    fn interrupted_prefix_preserves_penalty_and_raw_logits() {
        let mut s = Sampler::new(0., 1., Some(42));
        let mut h = Some(Hesitation { ids: vec![1].into(), lambda: 3., close: 2 });
        let p = select(vec![vec![1., 2., 0.], vec![0., 0., 3.], vec![0., 1., 0.], vec![]],
            &[0, 2, 1], &mut s, &mut h, &mut |t| t != 2);
        assert_eq!((p.kept, p.accepted, p.stopped), (1, 3, true));
        assert!(h.is_some());
        assert_eq!(p.logits[0][1], 2.);
    }
}
