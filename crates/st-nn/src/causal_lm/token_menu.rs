//! A single next-token choice, in contrast to a menu of complete terminated answers.
use super::*;

/// One last-position readout. Menu logits retain the caller's sorted ID order.
#[derive(Debug, PartialEq, Serialize)]
pub struct CausalLmTokenMenuScore {
    pub gold_id: usize,
    pub menu_winner_id: usize,
    pub greedy_id: usize,
    pub gold_minus_best_rival: f64,
    pub choice_logits: Vec<f64>,
    #[serde(flatten)]
    pub loss: DeclaredSetNll,
}

impl NativeCausalLm {
    fn token_menu_size(
        &self,
        prompt: usize,
        choices: usize,
        gold: usize,
        mix: f64,
    ) -> CausalLmResult<()> {
        Self::validate_ranking(choices, gold, mix)?;
        if prompt == 0 || choices > MAX_LINE_MENU_CANDIDATES.min(self.config.vocabulary) {
            return Err("invalid next-token menu or empty prompt".into());
        }
        Ok(())
    }

    fn validate_token_choices(&self, choices: &[usize]) -> CausalLmResult<()> {
        if choices.windows(2).any(|p| p[0] >= p[1])
            || choices.iter().any(|&id| id >= self.config.vocabulary)
        {
            return Err("expected distinct sorted in-vocabulary next-token choices".into());
        }
        Ok(())
    }

    /// Admit a last-only forward, including a full-length prompt, without a trainable adapter.
    pub fn token_menu_score_input_count(
        &self,
        prompt_len: usize,
        choices: usize,
        gold_index: usize,
    ) -> CausalLmResult<usize> {
        self.token_menu_size(prompt_len, choices, gold_index, 0.)?;
        self.input_count([1, prompt_len], true)
    }

    /// Score a declared menu in one forward without appending the gold token.
    /// Tied winners use the lowest ID; a tied gold has zero margin, not a strict win.
    pub fn score_token_menu(
        &self,
        prompt: &[usize],
        choices: &[usize],
        gold_index: usize,
    ) -> CausalLmResult<CausalLmTokenMenuScore> {
        self.token_menu_score_input_count(prompt.len(), choices.len(), gold_index)?;
        self.validate_token_choices(choices)?;
        let logits = self.next_token_logits(prompt)?;
        let gold = choices[gold_index];
        let rivals: Vec<_> = choices.iter().copied().filter(|&id| id != gold).collect();
        let loss = logits.declared_set_nll(
            &[gold as i64],
            &[DeclaredRivalRow {
                position: 0,
                target: gold,
                rivals,
            }],
        )?;
        let row = logits.data();
        let mut winner = choices[0];
        let mut best_rival = f64::NEG_INFINITY;
        let mut choice_logits = Vec::with_capacity(choices.len());
        for &id in choices {
            if row[id] > row[winner] {
                winner = id;
            }
            let logit = f64::from(row[id]);
            if id != gold {
                best_rival = best_rival.max(logit);
            }
            choice_logits.push(logit);
        }
        Ok(CausalLmTokenMenuScore {
            gold_id: gold,
            menu_winner_id: winner,
            greedy_id: greedy_id(row),
            gold_minus_best_rival: f64::from(row[gold]) - best_rival,
            choice_logits,
            loss,
        })
    }

    /// Admit lengths and the geometry owner before a client copies prompt or choice IDs.
    pub fn geometry_token_menu_shape(
        &self,
        prompt_len: usize,
        choices: usize,
        gold_index: usize,
        mix: f64,
    ) -> CausalLmResult<[usize; 2]> {
        self.validate_adaptation_mode(CausalLmAdaptationMode::Geometry)?;
        self.token_menu_size(prompt_len, choices, gold_index, mix)?;
        let width = prompt_len
            .checked_add(1)
            .ok_or("next-token window overflow")?;
        let shape = [1, width];
        self.adaptation_labeled_input_count(shape, true)?;
        Ok(shape)
    }

    /// Mix full-vocabulary gold CE with CE conditional on the supplied sorted token IDs.
    /// Exactly one prediction is supervised; neither the prompt nor any terminator is a target.
    pub fn geometry_token_menu_gradients(
        &self,
        prompt: &[usize],
        choices: &[usize],
        gold_index: usize,
        mix: f64,
    ) -> CausalLmResult<NativeCausalLmAdaptationGradients> {
        let shape = self.geometry_token_menu_shape(prompt.len(), choices.len(), gold_index, mix)?;
        self.validate_token_choices(choices)?;
        let gold = choices[gold_index];
        let mut window = Vec::with_capacity(shape[1]);
        window.extend_from_slice(prompt);
        window.push(gold);
        let mut labels = vec![-100; shape[1]];
        labels[prompt.len()] = gold as i64;
        let contrast = DeclaredRivalRow {
            position: prompt.len(),
            target: gold,
            rivals: choices.iter().copied().filter(|&id| id != gold).collect(),
        };
        self.geometry_declared_rival_gradients(&window, shape, Some(&labels), &[contrast], mix)
    }
}
