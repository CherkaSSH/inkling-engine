//! Direct-mapped next-token cache. Only observed tokens enter the table;
//! speculative lookups advance a private copy of the key, not the live history.
const N: usize = 4;
const MAX_ENTRIES: usize = 1 << 18;

pub(super) struct Ngrams {
    rows: Vec<([i32; N], i32)>,
    tail: [i32; N],
}

impl Ngrams {
    pub fn new(prompt: &[i32], budget: usize) -> Self {
        let count = (prompt.len() + budget).clamp(256, MAX_ENTRIES).next_power_of_two();
        let mut table = Self { rows: vec![([-1; N], -1); count], tail: [-1; N] };
        for &id in prompt {
            table.push(id);
        }
        table
    }

    fn index(&self, key: &[i32; N]) -> usize {
        let hash = key.iter().fold(0u32, |h, &id| (h ^ id as u32).wrapping_mul(0x9e3779b1));
        (hash >> (u32::BITS - self.rows.len().ilog2())) as usize
    }

    pub fn push(&mut self, id: i32) {
        if self.tail[0] >= 0 {
            let index = self.index(&self.tail);
            self.rows[index] = (self.tail, id);
        }
        self.tail.rotate_left(1);
        self.tail[N - 1] = id;
    }

    pub fn propose(&self, limit: usize, out: &mut Vec<i32>) {
        let mut key = self.tail;
        if key[0] < 0 {
            return;
        }
        for _ in 0..limit {
            let (seen, id) = self.rows[self.index(&key)];
            if key != seen {
                break;
            }
            out.push(id);
            key.rotate_left(1);
            key[N - 1] = id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_across_occurrences_without_learning_rejected_tokens() {
        let mut t = Ngrams::new(&[1, 2, 3, 4, 5, 8, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4], 20);
        let mut draft = vec![];
        t.propose(2, &mut draft);
        assert_eq!(draft, [5, 6]);
        draft.clear();
        for id in [42, 1, 2, 3, 4] {
            t.push(id);
        }
        t.propose(1, &mut draft);
        assert_eq!(draft, [42]);
    }

    #[test]
    fn periodic_match_is_bounded_and_collisions_are_misses() {
        let mut t = Ngrams::new(&[262143; 6], 7);
        let mut draft = vec![];
        t.propose(7, &mut draft);
        assert_eq!(draft, [262143; 7]);
        let i = t.index(&t.tail);
        t.rows[i] = ([0; N], 77);
        draft.clear();
        t.propose(7, &mut draft);
        assert!(draft.is_empty());
    }
}
