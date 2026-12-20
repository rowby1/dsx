//! Request-local prompt lookup. No generated tokens are indexed as source text.
use std::collections::HashMap;

const KEY: usize = 5;
const HISTORY: usize = 32;
const MIN_DRAFT: usize = 3;

pub(super) struct Lookup<'a> {
    prompt: &'a [u32],
    last: HashMap<[u32; KEY], usize>,
    prev: Vec<usize>,
    tail: Vec<u32>,
}

impl<'a> Lookup<'a> {
    pub fn new(prompt: &'a [u32]) -> Self {
        let mut last = HashMap::new();
        let mut prev = vec![0; prompt.len()];
        for (i, window) in prompt.windows(KEY + MIN_DRAFT).enumerate() {
            let end = i + KEY;
            prev[end] = last.insert(window[..KEY].try_into().unwrap(), end).unwrap_or(0);
        }
        Self { prompt, last, prev, tail: Vec::with_capacity(HISTORY) }
    }

    pub fn observe(&mut self, token: u32) {
        if self.tail.len() == HISTORY {
            self.tail.remove(0);
        }
        self.tail.push(token);
    }

    pub fn propose(&self, room: usize) -> Option<&'a [u32]> {
        if self.tail.len() < KEY || room < MIN_DRAFT {
            return None;
        }
        let key = &self.tail[self.tail.len() - KEY..];
        let mut end = *self.last.get(key)?;
        let mut best = (0, 0);
        // Bound work on repetitive prompts. Prefer the most recent equal match.
        for _ in 0..32 {
            let matched = self.tail.iter().rev().zip(self.prompt[..end].iter().rev())
                .take_while(|(a, b)| a == b).count();
            if matched > best.0 {
                best = (matched, end);
            }
            end = self.prev[end];
            if end == 0 || matched == self.tail.len() {
                break;
            }
        }
        let rest = &self.prompt[best.1..];
        Some(&rest[..room.min(rest.len())])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_match_then_latest_and_budget() {
        let mut l = Lookup::new(&[9,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5,7,8,9]);
        for t in [9,1,2,3,4,5] { l.observe(t); }
        assert_eq!(l.propose(3), Some(&[6,7,8][..]));
        assert!(l.propose(2).is_none());
        l.observe(6);
        assert_eq!(l.propose(3), Some(&[7,8,9][..]));
        l.observe(42);
        assert!(l.propose(7).is_none());
        for t in [1,2,3,4,5] { l.observe(t); }
        assert_eq!(l.propose(7), Some(&[7,8,9][..]));
    }

    #[test]
    fn prompt_end_and_repeated_keys_are_bounded() {
        let mut l = Lookup::new(&[1; 7]);
        for _ in 0..KEY { l.observe(1); }
        assert!(l.propose(7).is_none());
        let mut l = Lookup::new(&[1; 1024]);
        for _ in 0..100 { l.observe(1); }
        assert_eq!(l.propose(7), Some(&[1; 3][..]));
        assert_eq!(l.tail.len(), HISTORY);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Sources {
    pub prompt: bool,
    pub suffix: bool,
    pub dynamic: bool,
}

impl Sources {
    pub fn enabled(self) -> bool {
        self.prompt || self.suffix
    }
}

#[derive(Default)]
struct Stats {
    passes: usize,
    offered: usize,
    kept: usize,
    ms: f64,
}

pub(super) struct TextDraft<'a> {
    prompt: Option<Lookup<'a>>,
    suffix: Option<super::suffix::Suffix>,
    stats: [Stats; 2],
}

impl<'a> TextDraft<'a> {
    pub fn new(sources: Sources, prompt: &'a [u32]) -> Self {
        Self {
            prompt: sources.prompt.then(|| Lookup::new(prompt)),
            suffix: sources.suffix.then(|| super::suffix::Suffix::new(prompt)),
            stats: Default::default(),
        }
    }

    pub fn observe(&mut self, id: u32) {
        if let Some(p) = &mut self.prompt { p.observe(id); }
        if let Some(s) = &mut self.suffix { s.observe(id); }
    }

    // Give direct prompt copies priority. Issue at most one target pass.
    pub fn propose(&self, room: usize, route: Option<&super::route::Route>) -> Option<(usize, Vec<u32>)> {
        let room = room.min(5);
        let prompt = self.prompt.as_ref().and_then(|p| p.propose(room));
        if let Some(route) = route {
            let suffix = self.suffix.as_ref().and_then(|s| s.propose(room));
            return route.choose(prompt, suffix.as_deref());
        }
        if let Some(d) = prompt {
            return Some((0, d.to_vec()));
        }
        self.suffix.as_ref()?.propose(room).map(|d| (1, d))
    }

    pub fn record(&mut self, source: usize, offered: usize, kept: usize, ms: f64) {
        let stats = &mut self.stats[source];
        stats.passes += 1;
        stats.offered += offered;
        stats.kept += kept;
        stats.ms += ms;
    }

    pub fn report(&self) {
        for (name, s) in ["prompt", "suffix"].iter().zip(&self.stats) {
            tracing::debug!(source = %name, passes = s.passes, offered = s.offered,
                kept = s.kept, verify_ms = s.ms, "text proposals");
        }
    }
}

#[test]
fn combined_prefers_prompt_and_falls_back_to_output() {
    let mut t = TextDraft::new(Sources { prompt: true, suffix: true, dynamic: false }, &[1,2,3,4,5,6,7,8,9,10,11]);
    for i in 1..=5 { t.observe(i); }
    assert_eq!(t.propose(7, None), Some((0, vec![6,7,8,9,10])));
    for _ in 0..10 { t.observe(42); }
    assert_eq!(t.propose(4, None), Some((1, vec![42; 4])));
}
