//! Request-local proposal pricing. The initial coefficients are for dual
//! 3090 / 1214 T16. CPU picks count routed slots, not elapsed GPU waits.
const LIMIT: usize = 5;

pub(super) struct Route {
    plain: Option<f64>,
    cpu: Option<f64>,
    scale: f64,
    hit: [[f64; LIMIT]; 2],
}

impl Default for Route {
    fn default() -> Self {
        Self { plain: None, cpu: None, scale: 1., hit: [[0.970; LIMIT], [0.980; LIMIT]] }
    }
}

impl Route {
    fn smooth(value: &mut Option<f64>, x: f64, weight: f64) {
        let old = value.unwrap_or(x);
        *value = Some(old + (x - old) * weight);
    }

    pub fn plain(&mut self, ms: f64, cpu: u64) {
        Self::smooth(&mut self.plain, ms, 0.12);
        Self::smooth(&mut self.cpu, cpu as f64, 0.22);
    }

    fn cost(rows: usize, picks: f64) -> f64 {
        17.0 + (7.8 + 0.17 * picks) * rows as f64
    }

    pub fn verified(&mut self, source: Option<usize>, offered: usize, accepted: usize, ms: f64, cpu: u64) {
        let rows = offered + 1;
        let picks = cpu as f64 / rows as f64;
        Self::smooth(&mut self.cpu, picks, 0.5);
        let ratio = (ms / Self::cost(rows, picks)).clamp(0.6, 2.);
        self.scale += 0.25 * (ratio - self.scale);
        if let Some(source) = source {
            // Positions beyond the first rejection were never sampled.
            for (i, p) in self.hit[source].iter_mut().take(offered.min(accepted + 1)).enumerate() {
                *p += 0.12 * ((i < accepted) as u8 as f64 - *p);
            }
        }
    }

    // Score all available prefixes by expected committed tokens / ms.
    // An unavailable or unprofitable proposal leaves the plain step in place.
    pub fn choose(&self, prompt: Option<&[u32]>, suffix: Option<&[u32]>) -> Option<(usize, Vec<u32>)> {
        let cpu = self.cpu?;
        // Each pass advances adaptive placement only once. When many
        // experts are still on CPU, leave room for more plain swaps.
        let margin = 1.035 + 0.003 * (cpu - 40.).max(0.);
        let mut rate = margin / self.plain?;
        let mut best = None;
        for (src, proposal) in [prompt, suffix].into_iter().enumerate() {
            let Some(ids) = proposal else { continue };
            let mut tokens = 1.0;
            let mut survival = 1.0;
            for (i, &p) in self.hit[src].iter().take(ids.len()).enumerate() {
                survival *= p;
                tokens += survival;
                let candidate = tokens / (self.scale * Self::cost(i + 2, cpu));
                if i >= 2 && candidate > rate {
                    best = Some((src, &ids[..=i]));
                    rate = candidate;
                }
            }
        }
        best.map(|(src, ids)| (src, ids.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_and_return_overhead_control_admission() {
        let ids = [1; 5];
        let mut cold = Route::default();
        assert!(cold.choose(Some(&ids), None).is_none());
        cold.plain(24., 110);
        assert!(cold.choose(Some(&ids), Some(&ids)).is_none());
        let mut hot = Route::default();
        hot.plain(21., 22);
        assert_eq!(hot.choose(Some(&ids), Some(&ids)).unwrap().0, 1);
        hot.verified(Some(1), 5, 0, 90., 132);
        assert_eq!(hot.choose(Some(&ids), Some(&ids)).unwrap().0, 0);
        for _ in 0..8 { hot.verified(None, 5, 5, 200., 132); }
        assert!(hot.choose(Some(&ids), None).is_none());
    }

    #[test]
    fn loss_at_tail_shortens_window() {
        let mut r = Route::default();
        r.plain(23., 19);
        for _ in 0..20 { r.verified(Some(0), 5, 3, 80., 114); }
        assert_eq!(r.choose(Some(&[1; 5]), None).unwrap().1.len(), 3);
        assert!(r.choose(None, Some(&[1; 2])).is_none());
    }
}
