//! Online suffix matching within one request. Index only actual tokens, never
//! unverified proposals. Compare at most 64 recent matches of the final 4-gram.
use std::collections::HashMap;

const KEY: usize = 4;
const CONTEXT: usize = 32;
const MIN: usize = 3;

#[derive(Default)]
pub(super) struct Suffix {
    tokens: Vec<u32>,
    last: HashMap<[u32; KEY], usize>,
    prev: Vec<usize>,
}

impl Suffix {
    pub fn new(prompt: &[u32]) -> Self {
        let mut s = Self::default();
        for &id in prompt {
            s.observe(id);
        }
        s
    }

    pub fn observe(&mut self, token: u32) {
        self.tokens.push(token);
        let end = self.tokens.len();
        // Insert the context only when a continuation is available.
        let prev = if end > KEY {
            let key = self.tokens[end - 1 - KEY..end - 1].try_into().unwrap();
            self.last.insert(key, end - 1).unwrap_or(0)
        } else {
            0
        };
        self.prev.push(prev);
    }

    pub fn propose(&self, room: usize) -> Option<Vec<u32>> {
        let t = &self.tokens;
        if room < MIN || t.len() < KEY + MIN {
            return None;
        }
        let mut end = *self.last.get(&t[t.len() - KEY..])?;
        let mut longest = 0;
        let mut matches = Vec::new();
        for _ in 0..64 {
            let n = t.iter().rev().zip(t[..end].iter().rev()).take(CONTEXT)
                .take_while(|(a, b)| a == b).count();
            if n > longest {
                longest = n;
                matches.clear();
            }
            if n == longest {
                matches.push(end);
            }
            end = self.prev[end];
            if end == 0 {
                break;
            }
        }
        // A short context needs corroboration. Otherwise use the majority
        // continuation, stopping as soon as fewer than 2/3 support its prefix.
        if longest < 7 && matches.len() < 2 {
            return None;
        }
        let support = (2 * matches.len()).div_ceil(3);
        let mut draft = Vec::new();
        for i in 0..room {
            let mut counts = HashMap::new();
            let mut next = None;
            for &start in &matches {
                // Overlap repeats the observed period, including for short runs.
                let token = t[start + i % (t.len() - start)];
                let count = counts.entry(token).or_insert(0usize);
                *count += 1;
                if *count >= support {
                    next = Some(token);
                    break;
                }
            }
            let Some(token) = next else { break };
            draft.push(token);
            matches.retain(|&start| t[start + i % (t.len() - start)] == token);
        }
        (draft.len() >= MIN).then_some(draft)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continues_periodic_output_without_prompt_matches() {
        let mut s = Suffix::new(&[77]);
        for x in [1,2,3].into_iter().cycle().take(12) { s.observe(x); }
        assert_eq!(s.propose(5), Some(vec![1,2,3,1,2]));
        assert!(s.propose(2).is_none());
        s.observe(99);
        assert!(s.propose(5).is_none());
    }

    #[test]
    fn agreement_truncates_a_branch_and_ignores_weak_matches() {
        let s = Suffix::new(&[1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,9,1,2,3,4]);
        assert_eq!(s.propose(5), Some(vec![5,6,7]));
        assert!(Suffix::new(&[1,2,3,4,5,6,7,0,1,2,3,4]).propose(5).is_none());
    }
}
