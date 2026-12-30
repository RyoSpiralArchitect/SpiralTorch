"""Print native Rust reference cases for repetition_scope.cjs (no model needed)."""
import json

import spiraltorch as st


def cases():
    ids = [1, 2, 1, 2, 1, 3, 1, 2, 1, 4]
    for width in (6, 8, 10):
        for order in (2, 3):
            seq = {"token_ids": ids[:width], "token_mask": [True] * width,
                   "label_mask": [False] + [True] * (width - 1)}
            config = {"strength": 0.25, "context_window": 16,
                      "candidate_source": {"kind": "prior_continuation", "ngram_order": order},
                      "max_candidates_per_position": 3}
            request = {"config": config, "sequences": [seq]}
            for normalization in ("original_active", "retained_active"):
                for filter_ in [
                    {"kind": "exempt_target", "token_id": 3},
                    {"kind": "exempt_target", "token_id": 42},
                    {"kind": "target_mask", "penalty_mask": [[False] * width]},
                    {"kind": "target_mask", "penalty_mask": [seq["label_mask"]]},
                    {"kind": "target_mask", "penalty_mask": [[i % 2 == 1 for i in range(width)]]},
                ]:
                    item = dict(request=request, filter=filter_, normalization=normalization)
                    yield {"request": item, "expected": st.zspace_repetition_scope(**item)}


if __name__ == "__main__":
    print(json.dumps(list(cases()), allow_nan=False, separators=(",", ":")))
