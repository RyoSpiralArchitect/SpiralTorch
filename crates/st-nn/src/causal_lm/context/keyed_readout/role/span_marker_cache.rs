//! Bounded final-normalized decoder rows, owned by a single immutable prefix/model view.
use super::*;
use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};

/// Values are FP32 payload counts, excluding token keys and allocator overhead.
/// Misses count lookup misses, including concurrent requests for the same cold key.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct CausalLmSpanMarkerCacheReport {
    pub capacity_rows: usize,
    pub resident_rows: usize,
    pub width: usize,
    pub resident_values: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[derive(Default)]
struct State {
    rows: VecDeque<(Vec<usize>, Vec<f32>)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

pub(super) struct Local {
    capacity: usize,
    width: usize,
    state: Mutex<State>,
}
impl Local {
    pub(super) fn new(capacity: usize, width: usize) -> CausalLmResult<Self> {
        if !(1..=64).contains(&capacity) || !(1..=4096).contains(&width) {
            return Err("marker cache requires 1..=64 rows and width 1..=4096".into());
        }
        Ok(Self {
            capacity,
            width,
            state: Mutex::new(State::default()),
        })
    }
    fn lock(&self) -> CausalLmResult<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| "span marker cache lock poisoned".into())
    }
    pub(super) fn get(&self, key: &[usize]) -> CausalLmResult<Option<Vec<f32>>> {
        let mut s = self.lock()?;
        if let Some(i) = s.rows.iter().position(|(k, _)| k == key) {
            let entry = s.rows.remove(i).expect("matched LRU index");
            let result = entry.1.clone();
            s.rows.push_back(entry);
            s.hits = s.hits.saturating_add(1);
            Ok(Some(result))
        } else {
            s.misses = s.misses.saturating_add(1);
            Ok(None)
        }
    }
    pub(super) fn store(&self, key: &[usize], row: &[f32]) -> CausalLmResult<()> {
        if key.is_empty()
            || key.len() > 8
            || row.len() != self.width
            || row.iter().any(|v| !v.is_finite())
        {
            return Err("invalid normalized span marker cache row".into());
        }
        let mut s = self.lock()?;
        // Decoding happens outside the lock. A concurrent successful fill is already sufficient.
        if s.rows.iter().any(|(k, _)| k == key) {
            return Ok(());
        }
        if s.rows.len() == self.capacity {
            s.rows.pop_front();
            s.evictions = s.evictions.saturating_add(1);
        }
        s.rows.push_back((key.to_vec(), row.to_vec()));
        Ok(())
    }
    pub(super) fn report(&self) -> CausalLmResult<CausalLmSpanMarkerCacheReport> {
        let s = self.lock()?;
        Ok(CausalLmSpanMarkerCacheReport {
            capacity_rows: self.capacity,
            resident_rows: s.rows.len(),
            width: self.width,
            resident_values: s.rows.len() * self.width,
            hits: s.hits,
            misses: s.misses,
            evictions: s.evictions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_rows_are_exact_lru_and_separate_from_other_views() {
        let c = Local::new(2, 2).unwrap();
        let fresh = Local::new(2, 2).unwrap();
        let exact = [f32::from_bits(1), -0.];
        assert!(c.get(&[3]).unwrap().is_none());
        c.store(&[3], &exact).unwrap();
        c.store(&[4, 5], &[9., 1.]).unwrap();
        let v = c.get(&[3]).unwrap().unwrap();
        assert_eq!(
            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [1, (-0_f32).to_bits()]
        );
        c.store(&[3], &exact).unwrap();
        c.store(&[5, 4], &[8., 1.]).unwrap();
        assert!(c.get(&[4, 5]).unwrap().is_none());
        assert_eq!(
            c.report().unwrap(),
            CausalLmSpanMarkerCacheReport {
                capacity_rows: 2,
                resident_rows: 2,
                width: 2,
                resident_values: 4,
                hits: 1,
                misses: 2,
                evictions: 1
            }
        );
        assert!(fresh.get(&[3]).unwrap().is_none());
        assert!(c.store(&[0], &[1., f32::NAN]).is_err());
        assert!(c.store(&[0; 9], &exact).is_err());
        assert!(
            Local::new(65, 4).is_err() && Local::new(0, 4).is_err() && Local::new(1, 4097).is_err()
        );
    }
}
