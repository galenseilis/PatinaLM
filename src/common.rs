use crate::math::softmax_slice;
use crate::{Config, Error, Result, Rng, TrainingSample};

pub(crate) fn validate_tokens(cfg: &Config, tokens: &[usize]) -> Result<()> {
    if tokens.is_empty() {
        return Err(Error::EmptySequence);
    }
    if tokens.len() > cfg.max_seq_len {
        return Err(Error::SequenceTooLong {
            got: tokens.len(),
            max: cfg.max_seq_len,
        });
    }
    for &id in tokens {
        if id >= cfg.vocab_size {
            return Err(Error::TokenOutOfRange {
                id,
                vocab_size: cfg.vocab_size,
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_sample(cfg: &Config, sample: &TrainingSample) -> Result<()> {
    if sample.tokens.len() < 2 {
        return Err(Error::EmptySequence);
    }
    if sample.tokens.len() - 1 > cfg.max_seq_len {
        return Err(Error::SequenceTooLong {
            got: sample.tokens.len(),
            max: cfg.max_seq_len,
        });
    }
    if sample.response_start >= sample.tokens.len() {
        return Err(Error::InvalidResponseStart {
            response_start: sample.response_start,
            len: sample.tokens.len(),
        });
    }
    for &id in &sample.tokens {
        if id >= cfg.vocab_size {
            return Err(Error::TokenOutOfRange {
                id,
                vocab_size: cfg.vocab_size,
            });
        }
    }
    Ok(())
}

/// Cross-entropy over response targets only.
///
/// `logits` has `tokens.len() - 1` rows: row `i` predicts `tokens[i + 1]`.
/// Targets at `i + 1 < response_start` (prompt and separator) are ignored.
/// When `d_logits` is provided, the normalized softmax gradient is written into it.
pub(crate) fn masked_cross_entropy(
    logits: &[f32],
    tokens: &[usize],
    response_start: usize,
    mut d_logits: Option<&mut [f32]>,
) -> f32 {
    let seq_len = tokens.len() - 1;
    let v_size = logits.len() / seq_len;
    let active_positions = (0..seq_len).filter(|&i| (i + 1) >= response_start).count();
    let inv_count = 1.0 / (active_positions.max(1) as f32);

    let mut total_loss = 0.0;
    for i in 0..seq_len {
        if (i + 1) < response_start {
            continue;
        }
        let row_logits = &logits[i * v_size..(i + 1) * v_size];
        let probs = softmax_slice(row_logits, 1.0);
        let target_tok = tokens[i + 1];
        total_loss -= probs[target_tok].max(1e-12).ln();

        if let Some(grad) = d_logits.as_deref_mut() {
            let d_row = &mut grad[i * v_size..(i + 1) * v_size];
            for c in 0..v_size {
                let target_ind = if c == target_tok { 1.0 } else { 0.0 };
                d_row[c] = (probs[c] - target_ind) * inv_count;
            }
        }
    }

    total_loss * inv_count
}

/// Number of supervised target positions for a sample.
#[cfg(feature = "gpu")]
pub(crate) fn active_positions(seq_len: usize, response_start: usize) -> usize {
    seq_len.saturating_sub(response_start.saturating_sub(1))
}

/// Samples a next token id from final-position logits; `0.0` means greedy argmax.
pub(crate) fn sample_next(
    last_logits: &[f32],
    temperature: f32,
    _eos_id: usize,
    rng: &mut Rng,
) -> usize {
    if temperature == 0.0 {
        last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    } else {
        let probs = softmax_slice(last_logits, temperature);
        rng.sample_categorical(&probs)
    }
}
