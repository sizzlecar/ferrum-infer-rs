use super::*;
use crate::wan::animate2::INNER;
use std::num::NonZeroU32;

impl Builder {
    pub(super) fn feed_forward(
        &mut self,
        input: &Id,
        rows: u64,
        chunk_rows: Option<NonZeroU32>,
    ) -> Result<Id, VNextError> {
        let limit = chunk_rows.map_or(rows, |n| u64::from(n.get()));
        if rows <= limit {
            return self.feed_forward_rows(input, rows, "ffn_up", "ffn_down");
        }
        let mut offset = 0;
        let mut accumulated = None;
        while offset < rows {
            let len = limit.min(rows - offset);
            let name = format!("ffn_chunk_{offset}");
            let chunk = self.gather(
                &format!("{name}.input"),
                input.clone(),
                offset,
                len,
                1,
                WIDTH,
            )?;
            let output = self.feed_forward_rows(
                &chunk,
                len,
                &format!("{name}.up"),
                &format!("{name}.down"),
            )?;
            offset += len;
            accumulated = Some(match accumulated {
                None => output,
                Some(previous) => {
                    self.concat(&format!("{name}.joined"), previous, output, offset)?
                }
            });
        }
        accumulated.ok_or_else(|| invalid("empty feed-forward sequence"))
    }

    fn feed_forward_rows(
        &mut self,
        input: &Id,
        rows: u64,
        up: &str,
        down: &str,
    ) -> Result<Id, VNextError> {
        let intermediate = self.w8(up, "ffn.0", input, rows, WIDTH, INNER)?;
        self.w8_with_input(
            down,
            "ffn.2",
            &intermediate,
            rows,
            INNER,
            WIDTH,
            COMFY_CONVROT_GELU_TANH_W8A8_BIAS_BF16_OPERATION_ID,
        )
    }
}
