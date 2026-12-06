//! Integer seed and bounded choice semantics shared with the pinned GEPA Python process.

use serde::{Deserialize, Serialize};

const WORDS: usize = 624;
const OFFSET: usize = 397;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct PythonRandom {
    words: Vec<u32>,
    cursor: usize,
}

impl PythonRandom {
    pub(crate) fn new(seed: u64) -> Self {
        let mut words = vec![19_650_218_u32; WORDS];
        for index in 1..WORDS {
            let previous = words[index - 1];
            words[index] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }
        let key = [seed as u32, (seed >> 32) as u32];
        let key = if key[1] == 0 { &key[..1] } else { &key[..] };
        let mut index = 1;
        for word in 0..WORDS {
            let previous = words[index - 1];
            let key_index = word % key.len();
            words[index] = (words[index] ^ (previous ^ (previous >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[key_index])
                .wrapping_add(key_index as u32);
            index = advance(&mut words, index);
        }
        for _ in 0..WORDS - 1 {
            let previous = words[index - 1];
            words[index] = (words[index]
                ^ (previous ^ (previous >> 30)).wrapping_mul(1_566_083_941))
            .wrapping_sub(index as u32);
            index = advance(&mut words, index);
        }
        words[0] = 0x8000_0000;
        Self {
            words,
            cursor: WORDS,
        }
    }

    pub(crate) fn valid(&self) -> bool {
        self.words.len() == WORDS
            && self.cursor <= WORDS
            && self.words.iter().any(|&word| word != 0)
    }

    pub(crate) fn below(&mut self, bound: usize) -> Result<usize, String> {
        if bound == 0 {
            return Err("GEPA strict sampling requires a positive bound".to_owned());
        }
        let bits = usize::BITS - bound.leading_zeros();
        for _ in 0..128 {
            let value = if bits <= 32 {
                u64::from(self.word() >> (32 - bits))
            } else {
                u64::from(self.word()) | (u64::from(self.word() >> (64 - bits)) << 32)
            };
            if value < bound as u64 {
                return Ok(value as usize);
            }
        }
        Err("GEPA strict sampling did not draw an in-range value after 128 attempts".to_owned())
    }

    fn word(&mut self) -> u32 {
        if self.cursor == WORDS {
            for index in 0..WORDS {
                let next = (index + 1) % WORDS;
                let combined = (self.words[index] & 0x8000_0000) | (self.words[next] & 0x7fff_ffff);
                self.words[index] = self.words[(index + OFFSET) % WORDS]
                    ^ (combined >> 1)
                    ^ if combined & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.cursor = 0;
        }
        let mut value = self.words[self.cursor];
        self.cursor += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }
}

fn advance(words: &mut [u32], index: usize) -> usize {
    if index + 1 == WORDS {
        words[0] = words[WORDS - 1];
        1
    } else {
        index + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_draws_match_cpython_random() -> Result<(), String> {
        let mut random = PythonRandom::new(2026);
        let actual = [1, 2, 6, 11, 9, 1 << 16, 17, 1 << 40]
            .into_iter()
            .map(|bound| random.below(bound))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(actual, vec![0, 1, 4, 8, 1, 29266, 13, 1081335821503]);
        Ok(())
    }
}
