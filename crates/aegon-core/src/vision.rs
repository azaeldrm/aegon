//! Shared vision types: what a vision encoder returns and how image embeddings enter prefill.
//!
//! Every engine builds its input rows on the CPU, so a prompt is a list of [`PrefillSpan`]s that
//! [`flatten_spans`] turns into one row per KV slot: a token id or a ready embedding, plus the
//! rotary position of that row.

/// Text that callers put in a prompt where an image goes. The engine replaces each one, in order,
/// with the model's begin-image token, the image embeddings and the end-image token.
pub const IMAGE_MARKER: &str = "<__aegon_image__>";

/// Output of a vision encoder: `grid_w * grid_h` rows of `dim` values in row-major grid order.
/// Rows are ready to use as decoder inputs (never multiply them by the token embedding scale).
#[derive(Clone, Debug, PartialEq)]
pub struct ImageEmbeds {
    pub data: Vec<f32>,
    pub dim: usize,
    pub grid_w: usize,
    pub grid_h: usize,
}

impl ImageEmbeds {
    pub fn n_tokens(&self) -> usize {
        self.grid_w * self.grid_h
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    pub fn validate(&self, hidden_size: usize) -> Result<(), String> {
        if self.dim != hidden_size {
            return Err(format!("image embedding width {} does not match model width {hidden_size}", self.dim));
        }
        if self.n_tokens() == 0 || self.data.len() != self.n_tokens() * self.dim {
            return Err(format!(
                "image embeddings hold {} values, expected {}x{}x{}",
                self.data.len(), self.grid_w, self.grid_h, self.dim
            ));
        }
        Ok(())
    }
}

/// One piece of a prompt, in order.
#[derive(Clone, Copy, Debug)]
pub enum PrefillSpan<'a> {
    Tokens(&'a [u32]),
    Image(&'a ImageEmbeds),
}

/// Input of one KV slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrefillRow<'a> {
    Token(u32),
    /// Image row. Gemma 4 uses token id 0 (padding) for its per-layer embedding lookup.
    Embed(&'a [f32]),
}

/// Rotary position of one row as (temporal, height, width). All three are equal for text.
pub type RopePos = [u32; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillInput<'a> {
    pub row: PrefillRow<'a>,
    pub rope: RopePos,
}

/// Total KV slots used by `spans`.
pub fn spans_len(spans: &[PrefillSpan<'_>]) -> usize {
    spans
        .iter()
        .map(|s| match s {
            PrefillSpan::Tokens(t) => t.len(),
            PrefillSpan::Image(e) => e.n_tokens(),
        })
        .sum()
}

/// Expand `spans` into one input per KV slot, starting at rotary position `rope0`.
/// Returns the inputs and the rotary position of the next row.
///
/// With `mrope` (Qwen3.5) an image at position `p` uses `(p, p + row, p + col)` and the text after
/// it continues at `p + max(grid_w, grid_h)`, so the rotary position falls behind the KV slot.
/// Without it (Gemma 4) every row advances the position by one.
pub fn flatten_spans<'a>(spans: &[PrefillSpan<'a>], rope0: u32, mrope: bool) -> (Vec<PrefillInput<'a>>, u32) {
    let mut out = Vec::with_capacity(spans_len(spans));
    let mut p = rope0;
    for span in spans {
        match *span {
            PrefillSpan::Tokens(tokens) => {
                for &t in tokens {
                    out.push(PrefillInput { row: PrefillRow::Token(t), rope: [p; 3] });
                    p += 1;
                }
            }
            PrefillSpan::Image(e) => {
                for i in 0..e.n_tokens() {
                    let rope = if mrope {
                        [p, p + (i / e.grid_w) as u32, p + (i % e.grid_w) as u32]
                    } else {
                        [p + i as u32; 3]
                    };
                    out.push(PrefillInput { row: PrefillRow::Embed(e.row(i)), rope });
                }
                p += if mrope { e.grid_w.max(e.grid_h) } else { e.n_tokens() } as u32;
            }
        }
    }
    (out, p)
}

/// Which of the three [`RopePos`] values rotary pair `i` uses, for interleaved M-RoPE
/// (`sections` is `qwen35.rope.dimension_sections`, e.g. `[11, 11, 10]`).
pub fn mrope_axis(i: usize, sections: [usize; 3]) -> usize {
    match i % 3 {
        1 if i < 3 * sections[1] => 1,
        2 if i < 3 * sections[2] => 2,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embeds(grid_w: usize, grid_h: usize) -> ImageEmbeds {
        let dim = 2;
        ImageEmbeds { data: (0..grid_w * grid_h * dim).map(|x| x as f32).collect(), dim, grid_w, grid_h }
    }

    #[test]
    fn text_only_positions_match_slots_in_both_modes() {
        for mrope in [false, true] {
            let (rows, next) = flatten_spans(&[PrefillSpan::Tokens(&[7, 8, 9])], 5, mrope);
            assert_eq!(rows.iter().map(|r| r.rope).collect::<Vec<_>>(), [[5; 3], [6; 3], [7; 3]]);
            assert_eq!(rows[1].row, PrefillRow::Token(8));
            assert_eq!(next, 8);
        }
    }

    #[test]
    fn mrope_image_uses_grid_positions_and_advances_by_longest_side() {
        let e = embeds(3, 2);
        let spans = [PrefillSpan::Tokens(&[1]), PrefillSpan::Image(&e), PrefillSpan::Tokens(&[2])];
        let (rows, next) = flatten_spans(&spans, 10, true);
        assert_eq!(spans_len(&spans), 8);
        assert_eq!(rows[1].rope, [11, 11, 11]);
        assert_eq!(rows[3].rope, [11, 11, 13]);
        assert_eq!(rows[6].rope, [11, 12, 13]);
        assert_eq!(rows[6].row, PrefillRow::Embed(&[10.0, 11.0]));
        assert_eq!(rows[7].rope, [14; 3]);
        assert_eq!(next, 15);
    }

    #[test]
    fn plain_image_advances_one_position_per_row() {
        let e = embeds(3, 2);
        let (rows, next) = flatten_spans(&[PrefillSpan::Image(&e)], 4, false);
        assert_eq!(rows[5].rope, [9; 3]);
        assert_eq!(next, 10);
    }

    #[test]
    fn mrope_axes_fill_the_sections() {
        let axes: Vec<usize> = (0..32).map(|i| mrope_axis(i, [11, 11, 10])).collect();
        assert_eq!(&axes[..7], &[0, 1, 2, 0, 1, 2, 0]);
        assert_eq!((0..3).map(|a| axes.iter().filter(|&&x| x == a).count()).collect::<Vec<_>>(), [11, 11, 10]);
    }

    #[test]
    fn validate_rejects_wrong_shapes() {
        let mut e = embeds(3, 2);
        assert!(e.validate(2).is_ok());
        assert!(e.validate(4).is_err());
        e.data.pop();
        assert!(e.validate(2).is_err());
    }
}
