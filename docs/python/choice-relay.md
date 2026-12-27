# Follow a changing reference

A person moves. Now send their parcel to the next person. Looking up
the **original** seats would move the wrong parcels. A relay reads
addresses from a field of the *current prediction*, then writes to a
payload at those addresses. Later errors can train earlier writes.

```python
import spiraltorch as st

A = st.AutogradTensor

def constant(n, xs):
    return A.constant(st.Tensor(n, len(xs) // n, xs))

# Rows = seats, columns = identities. Initially person i is at seat i.
people = constant(4, [int(i == j) for i in range(4) for j in range(4)])
parcels = constant(4, [7, 9, 11, 13])
cycle = constant(1, [0, 0, 0, 1, 0, 0])  # role 0 -> 1 -> 2 -> 0
move = people.transpose().gather_rows([0, 1, 2]).choice_relay(cycle)
now = move.matmul(people)

def deliver(state):
    keys = state.transpose().gather_rows([0, 1, 3])
    return keys.choice_relay(cycle).matmul(parcels).value().tolist()

assert deliver(people) == [[13], [7], [11], [9]]  # stale
assert deliver(now) == [[7], [13], [9], [11]]     # seats 1, 2 and 3
```

[Train from the final ledger only](../../bindings/st-py/examples/choice_relay_memory.py):

```sh
python bindings/st-py/examples/choice_relay_memory.py
```

The example learns a finite codebook, **not** a parser. A signal supplies
the reference field and three labels, not the current addresses or the
correct permutation. All fields see all six actions. Resolve the references
once per step, **before** updating any payload. Use fresh keys on the next
step. The same relation can be both a payload and a later reference.

## Routing

- Keys: three rows of nonnegative weights on the same 3..64 slots.
  Routes: one row of six nonnegative weights. Both must be finite.
  These are **not logits**. For scores, try `scores.row_softmax()` or
  `scores.row_entmax15()`. The latter computes
  `p[i] = max(score[i] / 2 - tau, 0)^2` with tau chosen for unit mass.
  Excluded actions have zero derivative. A margin of 2 or more gives
  a one-hot row and no local training signal, even at a wrong action.
  If inactive choices should be able to return, try learning a probability
  leaf with a [mirror step](choice-weave.md#updating-probabilities-directly).
- The six routes, in order, send each **old role** to a new one:
  `012, 021, 102, 120, 201, 210`. For example `120` sends the payload
  at role 0's slot to role 1's slot. The result is a square matrix
  `M[destination, source]`. Apply it on the **left**: `M.matmul(payload)`.
- Each ordered triple of distinct slots `(i,j,k)` has mass
  `keys[0,i] * keys[1,j] * keys[2,k]`. Normalize over valid triples;
  normalize the routes separately. Average the corresponding permutation
  matrices, leaving all other slots fixed in each permutation. Empty
  support on either side is an error, not a fallback or a no-op.
- The matrix is doubly stochastic up to rounding, not necessarily
  a permutation. A slot outside all key supports is untouched. Check
  a full row, not just its largest entry: even a rounded 1 may coexist
  with small nonzero values elsewhere. Gradients are first-order; the
  continuous extension at zero input weight is one-sided.
- A soft reference is a marginal, **not** a shared history. In the example
  above, mix the first move and identity equally. The second lookup admits
  triples `(0,1,3), (0,2,3), (1,2,3)` with equal conditional weight.
  The result is `[11, 29/3, 9, 31/3]`. Averaging the two complete histories
  instead gives `[10, 10, 10, 10]`. Even three copies of the same soft key
  can bind to three different slots. To keep correlated branches, use
  [choice paths](choice-paths.md) on explicit alternatives. For known
  addresses and categorical logits, use a [choice patch](choice-patch.md).
- For shared references, prefer a single `gather_rows` with repeated
  indices, before or after row-wise softmax or entmax. The graph combines
  tied contributions before rounding each role, including across scale,
  ReLU, GELU, and row log-softmax. This is not general symbolic alias
  detection: arbitrary equivalent subgraphs still use normal f32 edges.
  A source-only VJP can fit when a full backward would require storing an
  unrepresentable intermediate; full backward then fails atomically.
- CPU Rust: `Tensor` and `AutogradTensor` expose `row_entmax15` and
  `choice_relay`. WASM: `scores.rowEntmax15()`, `keys.choiceRelay(weights)`;
  free returned graph handles when finished. Python uses the same native
  operators. No custom Python backward or external ML runtime is required.

When two uncertain signals are linked, keep distinct histories through
lookup and train a [coupling of the signals](choice-weave.md) instead of
assuming independence.
