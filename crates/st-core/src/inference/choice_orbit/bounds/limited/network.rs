// SPDX-License-Identifier: AGPL-3.0-or-later

//! Integer primal-dual flow on the small (at most 130 vertices) inventory
//! graph. The count range never determines an allocation or a loop bound.

use std::collections::VecDeque;

struct Arc {
    residual: u64,
    cost: i32,
}

pub(super) struct Network {
    arcs: Vec<Vec<Arc>>,
    pub potentials: Vec<i32>,
    source: usize,
    sink: usize,
}

impl Network {
    pub fn new(source: usize) -> Self {
        let n = source + 2;
        let arcs = (0..n)
            .map(|_| {
                (0..n)
                    .map(|_| Arc {
                        residual: 0,
                        cost: 0,
                    })
                    .collect()
            })
            .collect();
        Self {
            arcs,
            potentials: vec![0; n],
            source,
            sink: source + 1,
        }
    }

    pub fn link(&mut self, u: usize, v: usize, capacity: u64, cost: i32) {
        self.arcs[u][v] = Arc {
            residual: capacity,
            cost,
        };
        self.arcs[v][u].cost = -cost;
    }

    pub fn used(&self, u: usize, v: usize) -> u64 {
        self.arcs[v][u].residual
    }

    fn slack(&self, u: usize, v: usize) -> i32 {
        self.arcs[u][v].cost + self.potentials[u] - self.potentials[v]
    }

    fn tight(&self, u: usize, v: usize) -> bool {
        self.arcs[u][v].residual > 0 && self.slack(u, v) == 0
    }

    fn layers(&self, level: &mut [usize]) {
        level.fill(usize::MAX);
        level[self.source] = 0;
        let mut queue = VecDeque::from([self.source]);
        while let Some(u) = queue.pop_front() {
            for v in 0..level.len() {
                if level[v] == usize::MAX && self.tight(u, v) {
                    level[v] = level[u] + 1;
                    queue.push_back(v);
                }
            }
        }
    }

    // Blocking flow over tight arcs. The level strictly increases, even
    // when an earlier match must be undone via its reverse arc.
    fn send(&mut self, u: usize, limit: u64, level: &[usize], next: &mut [usize]) -> u64 {
        if u == self.sink {
            return limit;
        }
        let mut sent = 0;
        while sent < limit && next[u] < level.len() {
            let v = next[u];
            if level[v] == level[u] + 1 && self.tight(u, v) {
                let cap = self.arcs[u][v].residual.min(limit - sent);
                let pushed = self.send(v, cap, level, next);
                self.arcs[u][v].residual -= pushed;
                self.arcs[v][u].residual += pushed;
                sent += pushed;
                if sent == limit {
                    break;
                }
            }
            next[u] += 1;
        }
        sent
    }

    /// Either ship everything at minimum cost or return the residual
    /// source side of a cut and its capacity.
    pub fn solve(&mut self, required: u64) -> Result<(), (Vec<bool>, u64)> {
        let mut sent = 0;
        let mut level = vec![0; self.arcs.len()];
        let mut next = vec![0; self.arcs.len()];
        while sent < required {
            self.layers(&mut level);
            if level[self.sink] != usize::MAX {
                next.fill(0);
                let delta = self.send(self.source, required - sent, &level, &mut next);
                debug_assert!(delta > 0);
                sent += delta;
                continue;
            }

            // All residual slacks stay nonnegative. Raise the unreachable
            // side until the cheapest outgoing arc becomes tight. Whenever
            // a residual s-t path exists, its simple cost bounds p[t] by
            // the vertex count, independently of the size of the inventory.
            let mut delta = i32::MAX;
            for (u, &du) in level.iter().enumerate() {
                if du == usize::MAX {
                    continue;
                }
                for (v, &dv) in level.iter().enumerate() {
                    if dv == usize::MAX && self.arcs[u][v].residual > 0 {
                        delta = delta.min(self.slack(u, v));
                    }
                }
            }
            if delta == i32::MAX {
                return Err((level.iter().map(|&d| d != usize::MAX).collect(), sent));
            }
            debug_assert!(delta > 0);
            for (p, &d) in self.potentials.iter_mut().zip(&level) {
                if d == usize::MAX {
                    *p += delta;
                }
            }
        }
        Ok(())
    }
}
