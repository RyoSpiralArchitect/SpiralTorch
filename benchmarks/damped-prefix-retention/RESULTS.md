# First GPT-2 small run: the scalar moved, the color choices did not

One local CPU attempt completed all 144 planned AdamW updates and 128
held-out scores, with no retries or foreign ML runtime loaded. The
[protocol](README.md) and runner were committed at `773fefb` before
scoring. All three orders used the same 24 training and 16 evaluation
prompts. Lower full-vocabulary NLL is better.

| Training order | Fixed NLL | Learned NLL | Learned minus fixed | Final learned retention |
| --- | ---: | ---: | ---: | ---: |
| 13 | 3.250770 | 3.250568 | -0.000202 | 0.758444 |
| 29 | 3.249712 | 3.249410 | -0.000302 | 0.761308 |
| 61 | 3.253080 | 3.252856 | -0.000223 | 0.758383 |

Fixed retention stayed at 0.750000004. Mean paired change was **-0.000242
nats**, below the preregistered 0.001-nat floor in every order. The bare
model scored 3.266876 NLL; the common initial geometry scored 3.275509.
Bare, initial, and all six trained models got **8/16** gold-versus-foil
choices right. These are not full-vocabulary top-1 counts. This is not a
quality win or a comparison with conventional full fine-tuning.

## Where did the NLL difference go?

After the primary result, we decomposed the existing gold NLL into the
cost of assigning probability to either color and the cost of choosing
gold conditional on those two colors. No model calls were made. Averaged
over orders, learning retention changed the first term by **-0.000270**
nats and the second by **+0.000028**. The within-pair term worsened in
all three orders. In each model, changing *which object* was queried
while holding both facts fixed changed the winning color in **0/8**
pairs. That is a ranking result, not evidence that the logits were
insensitive to the query. A candidate next control is to hold the
recurrence fixed and train the within-pair objective on fresh examples.
That [separate registered experiment](objective/RESULTS.md) uses new prompts
and identical parameter travel for both objectives.

## Evidence

[All score rows](scores.jsonl) include the key, owner, margin, gold
full-vocabulary NLL/rank and the complete logit-row digest.
[Results](results.json) contain the per-order and per-distance effects,
the trained retentions, and the input, journal, runner, and extension
digests. The private local originals also contain the full update chain
and both initial and all six endpoint adapters, not the pretrained
weights. Score-only verification neither trains nor runs the model:

```sh
python -I -B readback.py verify-scores scores.jsonl results.json
```

Score rows SHA-256: `7e89f9bbccd6b4017867b2d6a4d6d7c7388500058e4b59cdace209c30ba9956b`.
The CPU wheel used for this run was
`112ee0f744af0983d0141e616ffb9aaffc3d49c71eba0de72ab46b6122e0e4be`.
