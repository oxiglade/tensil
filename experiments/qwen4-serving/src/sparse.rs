use tensil::{topk_into, Error};

const GROUP: usize = 4;
const BUDGET: usize = 2048;

/// KV indices for one unpadded Qwen4 row, in descending group score order
/// (earlier groups win ties), followed by the unfinished group outside the budget.
pub fn select_indices(scores: &[f32], valid_len: usize) -> Result<Vec<usize>, Error> {
    let complete = valid_len / GROUP;
    let visible = scores.get(..complete).ok_or(Error::Capacity {
        needed: complete,
        available: scores.len(),
    })?;
    let k = complete.min(BUDGET / GROUP);
    let mut indices = Vec::with_capacity(k * GROUP + valid_len % GROUP);
    if k > 0 {
        let mut groups = vec![0; k];
        let mut values = vec![0.0; k];
        topk_into(visible, &mut groups, &mut values)?;
        for (group, score) in groups.into_iter().zip(values) {
            if score == f32::NEG_INFINITY {
                break;
            }
            let start = group as usize * GROUP;
            indices.extend(start..start + GROUP);
        }
    }
    indices.extend(complete * GROUP..valid_len);
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourth_token_makes_the_tail_compete_for_a_slot() {
        let mut scores = vec![1.0; 513];
        scores[17] = 0.0;
        scores[512] = 2.0;
        let before = select_indices(&scores, 2051).unwrap();
        assert_eq!(&before[2044..], &[68, 69, 70, 71, 2048, 2049, 2050]);

        let after = select_indices(&scores, 2052).unwrap();
        let expected: Vec<_> = (2048..2052).chain(0..68).chain(72..2048).collect();
        assert_eq!(after, expected);

        scores[512] = 0.0;
        assert_eq!(select_indices(&scores, 2052).unwrap(), &before[..2048]);
    }

    #[test]
    fn tail_needs_no_score_and_future_groups_are_invisible() {
        for len in 0..4 {
            assert_eq!(
                select_indices(&[], len).unwrap(),
                (0..len).collect::<Vec<_>>()
            );
        }
        let scores = [f32::NEG_INFINITY, 1.0, 100.0];
        assert_eq!(select_indices(&scores, 10).unwrap(), [4, 5, 6, 7, 8, 9]);
        assert!(select_indices(&[], 4).is_err());
    }
}
