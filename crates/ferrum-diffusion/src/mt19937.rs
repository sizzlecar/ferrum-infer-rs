//! Torch CPU MT19937 word stream with caller-owned, byte-aligned storage.

const STATE_WORDS: usize = 624;
const INDEX_OFFSET: usize = STATE_WORDS * 4;

/// Storage for the 624 MT state words and the next-word cursor.
pub const SCRATCH_BYTES: usize = INDEX_OFFSET + 4;

pub struct Mt19937<'a> {
    bytes: &'a mut [u8],
}

impl<'a> Mt19937<'a> {
    pub fn seeded(seed: u64, bytes: &'a mut [u8; SCRATCH_BYTES]) -> Self {
        let mut this = Self { bytes };
        // Torch retains the supplied u64 seed as metadata, but initializes its
        // 32-bit MT recurrence using only the low 32 bits.
        let mut word = seed as u32;
        this.set_word(0, word);
        for index in 1..STATE_WORDS {
            word = 1_812_433_253_u32
                .wrapping_mul(word ^ (word >> 30))
                .wrapping_add(index as u32);
            this.set_word(index, word);
        }
        this.set_word(STATE_WORDS, STATE_WORDS as u32);
        this
    }

    fn word(&self, index: usize) -> u32 {
        let start = index * 4;
        u32::from_le_bytes(self.bytes[start..start + 4].try_into().unwrap())
    }

    fn set_word(&mut self, index: usize, word: u32) {
        let start = index * 4;
        self.bytes[start..start + 4].copy_from_slice(&word.to_le_bytes());
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut index = self.word(STATE_WORDS) as usize;
        if index == STATE_WORDS {
            // In-place recurrence is intentional: wrapped references consume
            // the already-updated words, including state[0] in the last step.
            for i in 0..STATE_WORDS {
                let pair =
                    (self.word(i) & 0x8000_0000) | (self.word((i + 1) % STATE_WORDS) & 0x7fff_ffff);
                let twist = (pair >> 1) ^ if pair & 1 != 0 { 0x9908_b0df } else { 0 };
                self.set_word(i, self.word((i + 397) % STATE_WORDS) ^ twist);
            }
            index = 0;
        }
        let mut word = self.word(index);
        self.set_word(STATE_WORDS, (index + 1) as u32);
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c_5680;
        word ^= (word << 15) & 0xefc6_0000;
        word ^ (word >> 18)
    }
}
