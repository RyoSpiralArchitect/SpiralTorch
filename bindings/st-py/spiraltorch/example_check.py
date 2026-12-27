"""Offline example surface checks. Also runnable by path against older wheels.

Only inspect documented symbols and explicit keyword names. Never run the
example, create a trainer, probe a device, load weights or contact a provider.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import inspect
import json
from pathlib import Path
import re
import sys
from typing import Any, Literal
import unicodedata

# Each line names one required callable and any explicit keyword arguments.
# Keep the lists small and scoped to the named recipe, not an entire chapter.
_RECIPES = {
    "autograd": (
        "Tensor", "AutogradTensor.variable", "AutogradTensor.hadamard",
        "AutogradTensor.sum", "AutogradTensor.backward", "AutogradTensor.grad",
        "Tensor.tolist", "_rs.AutogradTensor",
    ),
    "linear-fit": (
        "LinearTrainer input_dim output_dim", "_rs.LinearTrainer",
        "LinearTrainer.train_epoch learning_rate", "LinearTrainer.predict",
        "Tensor.tolist", "Tensor.shape",
    ),
    "trainers": (
        "LinearTrainer input_dim output_dim", "NetworkTrainer backend",
        "_rs.LinearTrainer", "_rs.NetworkTrainer", "ModuleTrainer", "nn.ModuleTrainer",
    ),
    "training-basics": (
        "Tensor", "Tensor.tolist", "nn.Linear name", "nn.Sequential", "nn.Relu", "nn.MeanSquaredError",
        "nn.ModuleTrainer backend curvature hyper_learning_rate fallback_learning_rate",
        "nn.Sequential.add", "nn.ModuleTrainer.prepare", "nn.ModuleTrainer.roundtable",
        "nn.ModuleTrainer.train_epoch", "nn.ModuleTrainer.evaluate_epoch", "_rs.nn.ModuleTrainer",
    ),
    "sgd": (
        "tensor", "AutogradTensor.variable", "AutogradTensor.constant", "AutogradTensor.matmul",
        "AutogradTensor.add_row", "AutogradTensor.mean_squared_error", "AutogradTensor.backward",
        "AutogradTensor.tolist", "AutogradSgd learning_rate",
        "AutogradSgd.step_and_parameters", "_rs.AutogradSgd.step_and_parameters",
    ),
    "native-generation": (
        "NativeCausalLm.from_gpt2", "NativeCausalLmContext.logits",
        "NativeCausalLmGenerator.step", "_rs.NativeCausalLm.from_gpt2",
    ),
    "keyed-prefix-transport": (
        "NativeCausalLm.with_damped_prefix_transport",
        "NativeCausalLm.with_keyed_damped_prefix_transport",
        "NativeCausalLm.geometry_token_menu_gradients gold_index mix",
        "NativeCausalLm.step_adaptation_sgd mode learning_rate",
        "NativeCausalLm.geometry_artifact", "NativeCausalLmContext.logits",
        "NativeCausalLmContext.keyed_prefix_width", "NativeCausalLmContext.read_keyed_prefix",
        "save_native_geometry", "restore_native_geometry expected_id",
        "_rs.NativeCausalLm.with_keyed_damped_prefix_transport",
    ),
    "choice-orbit": (
        "choice_orbit_views mirrored", "choice_orbit_orders mirrored",
        "zspace_choice_orbit orders", "_rs._zspace_choice_orbit", "_rs._choice_orbit_orders mirrored",
    ),
    "choice-trace": (
        "choice_trace width paths watch", "ChoiceTrace.advance shared maps holders",
        "ChoiceTrace.outcomes include_hits", "ChoiceTrace.readout include_hits",
        "_rs._ChoiceTrace.advance", "_rs._ChoiceTrace.outcomes", "_rs._ChoiceTrace.readout",
        "AutogradTensor", "ChoiceTrace.frame", "_rs._ChoiceTrace.frame",
    ),
    "choice-patch": (
        "choice_patch write_mask geometry", "AutogradTensor", "_rs._choice_patch",
        "AutogradTensor.variable", "AutogradTensor.constant", "AutogradTensor.tolist",
        "AutogradTensor.cross_entropy_with_logits", "AutogradTensor.backward",
        "AutogradTensor.grad", "tensor", "Tensor.tolist",
    ),
    "choice-ledger": (
        "tensor", "choice_ledger write_mask", "ChoiceLedger.advance geometry", "ChoiceLedger.state",
        "ChoiceLedger.detach", "ChoiceLedger.write_mask", "_rs._ChoiceLedger.advance",
        "_rs._ChoiceLedger.state", "_rs._ChoiceLedger.detach", "_rs._ChoiceLedger.write_mask",
        "AutogradTensor.constant", "AutogradTensor.tolist",
    ),
    "choice-credit": (
        "tensor", "choice_ledger write_mask", "ChoiceLedger.advance event_mask",
        "ChoiceLedger.route_history", "ChoiceLedger.detach", "AutogradTensor.constant",
        "AutogradTensor.variable", "_rs._ChoiceLedger.advance", "_rs._ChoiceLedger.route_history",
        "_rs._ChoiceLedger.detach",
    ),
    "choice-sensitivity": (
        "tensor", "choice_ledger write_mask", "ChoiceLedger.advance geometry",
        "ChoiceLedger.state", "ChoiceLedger.route_history", "AutogradTensor.constant",
        "AutogradTensor.variable", "AutogradTensor.vector_jacobian_product",
        "AutogradTensor.grad", "Tensor.tolist", "_rs._ChoiceLedger.advance",
        "_rs._ChoiceLedger.route_history", "_rs.AutogradTensor.vector_jacobian_product",
        "_rs._ChoiceLedger.state",
    ),
    "choice-handoff": (
        "tensor", "choice_ledger write_mask", "ChoiceLedger.snapshot row_ids column_ids",
        "ChoiceLedger.from_snapshot row_ids column_ids write_mask", "ChoiceLedger.restrict write_mask",
        "_rs._ChoiceLedger.snapshot", "_rs._ChoiceLedger.from_snapshot", "_rs._ChoiceLedger.restrict",
        "ChoiceLedger.write_mask", "_rs._ChoiceLedger.write_mask", "AutogradTensor.constant",
    ),
    "choice-weighted": (
        "tensor", "choice_trace width paths", "ChoiceTrace.advance maps", "ChoiceTrace.weighted include_hits",
        "_rs._ChoiceTrace.advance", "_rs._ChoiceTrace.weighted", "AutogradTensor.constant",
    ),
    "choice-event-bounds": ("choice_event_bounds", "_rs._choice_event_bounds"),
    "choice-limits": ("choice_event_bounds limits", "_rs._choice_limited_event_bounds"),
    "choice-question": (
        "choice_event_question threshold questions limits", "_rs._choice_event_question",
    ),
    "choice-probes": ("choice_probe_plan budget geometry ridge", "_rs._choice_probe_plan"),
    "choice-target": ("choice_target_plan budget geometry ridge", "_rs._choice_target_plan"),
    "choice-decide": ("choice_decision mistake_cost hold_cost", "_rs._choice_decision"),
    "poincare-rows": (
        "tensor", "Tensor.clip_to_poincare", "Tensor.poincare_distances", "Tensor.tolist",
        "Hypergrad", "Hypergrad.apply_projected", "_rs.Tensor.clip_to_poincare",
        "_rs.Tensor.poincare_distances", "_rs.Hypergrad.apply_projected",
    ),
    "choice-weave": (
        "choice_weave orders", "choice_weave_plan orders",
        "AutogradTensor.choice_mirror_step geometry",
        "_rs._choice_weave", "_rs._choice_weave_plan", "AutogradTensor.constant",
        "AutogradTensor.tolist", "tensor",
    ),
    "zspace-text": (
        "encode_zspace_batch width normalization", "inspect_zspace_texts width normalization",
        "z.encode_many width normalization", "z.inspect_texts width normalization",
        "_rs._inspect_zspace_texts", "_rs._encode_zspace_batch",
    ),
    "zspace-lifted": (
        "z.encode_many width normalization encoding", "z.inspect_texts width normalization encoding",
        "_rs._inspect_zspace_texts", "_rs._encode_zspace_batch",
    ),
    "usage-provenance": ("api_llm_usage_from_response derive_total",),
}

# Keep search separate from checking the installed runtime. A package
# without the native extension must still explain what an example does.
_GUIDE = {
    "autograd": "Build a tensor, differentiate a scalar loss and read its gradient.",
    "linear-fit": "Fit linear regression on CPU and predict new points with LinearTrainer.",
    "trainers": "Compare ModuleTrainer names: LinearTrainer vs NetworkTrainer.",
    "training-basics": "Train a small neural network with a schedule on CPU.",
    "sgd": "Write a regression loop with plain SGD, gradients and fresh parameters.",
    "native-generation": "Generate text with local GPT-2 weights and cached decoding.",
    "keyed-prefix-transport": "Adapt a frozen language model with keyed prefix geometry.",
    "choice-orbit": "Compare rotated multiple-choice answers and ties.",
    "choice-trace": "Track alternative paths and remember first visits.",
    "choice-patch": "Edit a relation while protecting an earlier receipt.",
    "choice-ledger": "Keep row permissions across repeated ledger edits.",
    "choice-credit": "Skip a temporary correction and inspect route history.",
    "choice-sensitivity": "Probe a late correction with a VJP; distinguish history from a gradient.",
    "choice-handoff": "Snapshot a ledger and restore row permissions without gradients.",
    "choice-weighted": "Read probabilities together with outcomes and path IDs.",
    "choice-event-bounds": "Bound event counts for lost inventory pairings with fixed margins.",
    "choice-limits": "Require or prohibit a pairing and diagnose impossible inventory counts.",
    "choice-question": "Find a decisive follow-up question for an inventory pairing threshold.",
    "choice-probes": "Design binary questions to distinguish hypotheses.",
    "choice-target": "Choose binary probes for a particular prediction target.",
    "choice-decide": "Resolve answers or abstain on missing, conflicting or tied evidence.",
    "choice-weave": "Learn dependence between two choices with fixed marginal counts.",
    "poincare-rows": "Measure hyperbolic distance and project rows into the Poincare ball.",
    "zspace-text": "Encode a batch of Unicode text and inspect normalization collisions.",
    "zspace-lifted": "Separate high Unicode bits without increasing text width.",
    "usage-provenance": "Distinguish reported API token usage from derived totals.",
}


# Only the descriptions change with language. Recipes, their stable keys,
# checks and executable snippets are shared with the English guide.
_GUIDE_JA = {
    "autograd": "テンソルの損失を自動微分して勾配を読む。",
    "linear-fit": "組み込みの線形回帰を学習して、未知の入力を予測する。",
    "trainers": "線形回帰の学習器と、自分のネットワークを渡す学習器を見分ける。",
    "training-basics": "小さなニューラルネットワークを学習し、予測を確かめる。",
    "sgd": "回帰の学習ループを自作し、勾配で更新した重みを受け取る。",
    "native-generation": "手元の言語モデルの重みで、キャッシュを使って文章を生成する。",
    "keyed-prefix-transport": "言語モデルの重みを固定し、識別子付きの接頭辞の幾何を学習する。",
    "choice-orbit": "複数の視点から候補への配点を比べ、選択肢の順序や重心、同点を確認する。",
    "choice-trace": "複数の経路で、指定した場所に初めて到達した時点を記録する。",
    "choice-patch": "以前の領収書を保護し、対象の関係だけを変更する。",
    "choice-ledger": "台帳を繰り返し編集しても、行ごとの書き込み権限を保つ。",
    "choice-credit": "今回の訂正から一部の行を外し、経路の履歴を確かめる。",
    "choice-sensitivity": "後から届いた訂正で、履歴の有無と実際の勾配による感度を区別する。",
    "choice-handoff": "台帳を保存し、勾配を切って行の権限と値を復元する。",
    "choice-weighted": "経路の番号、結果と確率を対応させて読む。",
    "choice-event-bounds": "在庫の組み合わせを失ったとき、残った合計から個数の上限と下限を求める。",
    "choice-limits": "在庫の組み合わせに制約を加え、記録の矛盾を調べる。",
    "choice-question": "在庫の個数が閾値（しきい値）に届くか判断を保留したとき、決め手になる質問を探す。",
    "choice-probes": "仮説を区別するための二択の質問を選ぶ。",
    "choice-target": "特定の予測対象に合わせて二択の質問を選ぶ。",
    "choice-decide": "回答の欠測や矛盾、誤答と保留の費用が同点のときに判断を保留する。",
    "choice-weave": "周辺の個数を固定して、二つの選択の依存関係を学習する。",
    "poincare-rows": "ポアンカレ球への射影と、双曲距離の計算を分ける。",
    "zspace-text": "複数の文字列を一括で符号化し、正規化による衝突を調べる。",
    "zspace-lifted": "符号化に文字の上位ビットを使い、同じ幅で衝突の変化を見る。",
    "usage-provenance": "報告されたトークン使用量と、計算で補った合計を区別する。",
}


def _words(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    return unicodedata.normalize("NFKC", query).casefold().replace("_", " ").replace("-", " ")


def find_examples(
    query: str = "", *, language: Literal["en", "ja"] | None = None,
) -> list[dict[str, Any]]:
    """Match all words in the offline English and Japanese catalogue.

    language controls descriptions only. By default an ASCII query (after
    NFKC normalization) gets English descriptions; other queries get Japanese.
    """
    words = _words(query)
    if language is not None and language not in ("en", "ja"):
        raise ValueError("language must be 'en' or 'ja'")
    terms = words.split()
    guide = _GUIDE_JA if language == "ja" or (language is None and not words.isascii()) else _GUIDE
    rows = []
    for name in sorted(_RECIPES):
        text = unicodedata.normalize("NFKC", f"{name} {_GUIDE[name]} {_GUIDE_JA[name]}").casefold()
        if all(term in text for term in terms):
            rows.append({"example": name, "description": guide[name], "has_source": name in _SOURCES})
    return rows


# Only include independently useful search terms. For example, "new" and
# "未知" occur in the linear regression recipe but are not useful hints.
_HINT_TERMS = frozenset("""
    autograd tensor gradient gradients loss differentiate sgd parameters
    linear regression lineartrainer moduletrainer networktrainer network neural
    gpt generate cached language frozen geometry prefix ledger edit edits
    permissions receipt correction history vjp sensitivity snapshot restore
    orbit ties paths weighted probabilities outcomes inventory pairing threshold
    limits questions probes target abstain weave hyperbolic poincare distance
    unicode normalization collisions usage token api
    テンソル 自動微分 勾配 損失 回帰 学習器 ネットワーク ループ
    キャッシュ 言語 生成 幾何 接頭辞 配点 候補 選択肢 重心 順序 同点
    経路 到達 領収書 保護 台帳 権限 履歴 訂正 感度 保存 復元 確率
    在庫 組み合わせ 個数 上限 下限 制約 閾値 しきい値 質問 仮説
    予測 二択 費用 誤答 保留 矛盾 欠測 依存関係 周辺 記録
    双曲 距離 ポアンカレ 射影 文字 符号化 正規化 衝突 トークン 使用量
""".split())


def suggest_example_terms(query: str) -> list[str]:
    """Offer up to three shorter catalogue terms after a miss, never a guess at intent.

    Only return words found in the offline catalogue. More specific terms
    (fewer matching examples) come first. A successful search needs no hint.
    """
    if find_examples(query):
        return []
    words = _words(query)
    # Match whole English tokens but allow Japanese without inserted spaces.
    tokens = set(re.findall("[a-z0-9]+", words))
    terms = [t for t in _HINT_TERMS if (t in tokens if t.isascii() else t in words)]
    return sorted(terms, key=lambda t: (len(find_examples(t)), words.index(t), t))[:3]


_ALTERNATIVES = {
    "trainers": ("linear-fit", "Fit the built-in linear model only; no external network."),
    "keyed-prefix-transport": ("native-generation", "Ordinary decoding only; no keyed read."),
    "zspace-text": ("encode_zspace", "Encode a single string without batch collision checks."),
    "choice-trace": ("choice_paths", "Inspect bounded, explicit histories without a cursor."),
    "choice-weave": ("choice_paths", "Enumerate a supplied menu without learning its law."),
}

_FALLBACKS = {
    "choice_paths": ("choice_paths", "_rs._choice_paths"),
    "encode_zspace": ("encode_zspace", "_rs.Tensor", "_rs.LanguageWaveEncoder",
                      "_rs.LanguageWaveEncoder.encode_z_space"),
}

# Literal snippets keep this file usable by path against older distributions.
# No snippet, string from the command line, or third-party file is executed.
_SOURCES = {
    "autograd": """x = st.AutogradTensor.variable(st.Tensor(1, 2, [1., -2.]))
x.hadamard(x).sum().backward()
print(x.grad().tolist())  # [[2.0, -4.0]]
""",
    "trainers": """# Two different trainers, not two spellings of the same constructor.
assert st.LinearTrainer is st.ModuleTrainer
assert st.NetworkTrainer is st.nn.ModuleTrainer
fit = st.LinearTrainer(input_dim=1, output_dim=1)  # see linear-fit
trainer = st.NetworkTrainer(backend="cpu")  # see training-basics
print(type(fit).__module__, type(trainer).__module__)
""",
    "linear-fit": """fit = st.LinearTrainer(input_dim=1, output_dim=1)
for _ in range(64):
    fit.train_epoch([[-1.], [0.], [1.]], [[-1.], [1.], [3.]], learning_rate=.25)
predicted = fit.predict([[-.5], [1.5]])
assert predicted.shape() == (2, 1)
yp = predicted.tolist()
assert abs(yp[0][0]) < .01 and abs(yp[1][0] - 4.) < .01
print("linear predictions", yp)
""",
    "training-basics": """model = st.nn.Sequential()
model.add(st.nn.Linear(1, 1, name="head"))
trainer = st.nn.ModuleTrainer(backend="cpu", hyper_learning_rate=.1, fallback_learning_rate=.1)
# Use a fresh model WITHOUT prepare() for an unconstrained slope of 2.
# The roundtable and spectral adjustments still run. See sgd for plain SGD.
x = st.Tensor(3, 1, [-1., 0., 1.])
y = st.Tensor(3, 1, [-1., 1., 3.])
batches = [(x, y)]
loss = st.nn.MeanSquaredError()
schedule = trainer.roundtable(3, 1)  # batch rows, output columns
before = trainer.evaluate_epoch(model, loss, batches).average_loss
for _ in range(24):
    trainer.train_epoch(model, loss, batches, schedule)
after = trainer.evaluate_epoch(model, loss, batches).average_loss
print("training MSE", before, "->", after)
predicted = model(st.Tensor(2, 1, [-.5, 1.5])).tolist()
print("unseen predictions; targets 0 and 4:", predicted)
assert abs(predicted[0][0]) < .03 and abs(predicted[1][0] - 4.) < .03
""",
    "sgd": """A = st.AutogradTensor
x = A.constant(st.tensor([[-1.], [0.], [1.]]))
y = A.constant(st.tensor([[-1.], [1.], [3.]]))
w, b = [A.variable(st.tensor([[0.]])) for _ in range(2)]
opt = st.AutogradSgd([w, b], learning_rate=.25)
for _ in range(12):
    x.matmul(w).add_row(b).mean_squared_error(y).backward()
    w, b = opt.step_and_parameters()  # new immutable leaves
test = A.constant(st.tensor([[-.5], [1.5]]))
pred = test.matmul(w).add_row(b).tolist()
print("unseen predictions; targets 0 and 4:", pred)
assert abs(pred[0][0]) < .03 and abs(pred[1][0] - 4.) < .03
""",
    "usage-provenance": """reply = {"usage": {"input_tokens": 4, "output_tokens": 2}}
raw = st.api_llm_usage_from_response(reply, derive_total=False)
assert "total_tokens" not in raw
print(raw, st.api_llm_usage_from_response(reply)["total_tokens"])  # derived: 6
""",
    "choice-orbit": """# A scorer that always favors the first displayed slot.
votes = [[1, 0, 0]] * 3
fixed = st.zspace_choice_orbit(votes, orders=[[0,1,2]]*3)
rotated = st.zspace_choice_orbit(votes)
print(fixed["selected"], rotated["selected"])  # 0, None
assert fixed["selected"] == 0 and rotated["selected"] is None
""",
    "choice-patch": """A = st.AutogradTensor
state = A.constant(st.tensor([[4., 0.], [4., 0.]]))
scores = A.variable(st.tensor([[0., 0.]]))
after = st.choice_patch(state, scores, [[0, 1], [1, 0]], write_mask=[False, True])
assert after.tolist()[0] == [4., 0.]  # preserve the receipt
after.cross_entropy_with_logits([0, 1]).backward()
print(scores.grad().tolist())  # the swap should get more weight
assert scores.grad().tolist()[0][1] < 0
""",
    "choice-trace": """a, b = [1,0,2], [2,1,0]
start = st.choice_trace([0], width=3, paths=4, watch=1)
one = start.advance(maps=[a,a,b,b])
end = one.advance(maps=[a,b,a,b]).frame()
print(end["positions"], end["first_hits"])
assert end["positions"] == [[0], [1], [2], [0]]
assert end["first_hits"] == [[1], [1], [None], [None]]
""",
    "choice-weave": """# Equal marginals do not specify which turns occur together.
plan = st.choice_weave_plan([1, 1], [1, 1])
print(plan["basis"])
law = st.AutogradTensor.constant(st.tensor([[.75, .25]]))
joint = st.choice_weave(law, [1, 1], [1, 1])
assert joint.tolist() == [[.375, .125, .125, .375]]
print(joint.tolist())  # LL, LR, RL, RR
""",
    "choice-ledger": """A = st.AutogradTensor
book = st.choice_ledger(A.constant(st.tensor([[6., 0.], [6., 0.]])), write_mask=[False, True])
route = A.constant(st.tensor([[0.]]))
for _ in range(3):
    book = book.advance(route, [[1, 0]])
    assert book.state().tolist()[0] == [6., 0.]
print(book.state().tolist())  # the receipt stays; only the second row moves
""",
    "choice-credit": """A = st.AutogradTensor
book = st.choice_ledger(A.constant(st.tensor([[4., 0.]] * 3)),
                        write_mask=[False, True, True])
route = A.variable(st.tensor([[.25, 0.]]))
menu = [[0, 1], [1, 0]]
one = book.advance(route, menu, event_mask=[True, True, False])
two = one.advance(route, menu, event_mask=[False, False, True])
assert one.route_history() == (False, True, False)
assert two.route_history() == (False, True, True)
assert two.detach().route_history() == (False, False, False)
print(two.route_history())  # potential credit, not a promise of nonzero gradients
""",
    "choice-sensitivity": """A = st.AutogradTensor
book = st.choice_ledger(A.constant(st.tensor([[4., 0.], [2., 2.]])),
                        write_mask=[True, True])
votes = A.variable(st.tensor([[0., 1.], [0., 1.]]))
after = book.advance(votes, [[0, 1], [1, 0]], geometry="probability")
assert after.route_history() == (True, True)
# Pull the right-minus-left logit margin back to the votes.
seed = st.tensor([[-1., 1.], [-1., 1.]])
slope = after.state().vector_jacobian_product(votes, seed).tolist()
assert slope[0][1] > 0 and slope[1] == [0., 0.]  # tied row is insensitive
assert votes.grad() is None  # inspecting did not accumulate a gradient
print("history", after.route_history(), "sensitivity", slope)
""",
    "choice-handoff": """import json
axes = dict(row_ids=["receipt", "current"], column_ids=["left", "right"])
values = st.AutogradTensor.constant(st.tensor([[1., -0.], [1., 0.]]))
book = st.choice_ledger(values, write_mask=[False, True])
saved = json.loads(json.dumps(book.snapshot(**axes)))
next_book = st.ChoiceLedger.from_snapshot(saved, **axes, write_mask=[False, True])
assert next_book.snapshot(**axes) == saved
print(next_book.restrict(write_mask=[False, False]).write_mask())
""",
    "choice-weighted": """t = st.choice_trace([0], width=2, paths=3)
t = t.advance(maps=[[1, 0], [1, 0], [0, 1]])
laws = st.AutogradTensor.constant(st.tensor([[.5, .375, .125]]))
for row in t.weighted(laws, [0]):
    print(row["outcome"]["positions"], row["paths"], row["probabilities"])
# Position 1 combines paths 0 and 1; total probability .875.
""",
    "choice-probes": """questions = [[1,1,0,0], [1,1,0,0], [1,0,1,0], [0,0,0,0]]
plan = st.choice_probe_plan(questions, budget=2)
print(plan["selected"], plan["inert"])  # [0, 2] [3]
""",
    "choice-target": """dock, shift, seal = [0,0,1,1], [0,1,0,1], [1,0,0,1]
cold = [0,1,1,0]  # possible need for cold storage by hypothesis
p = st.choice_target_plan([dock, shift, seal], [cold], budget=1)
assert p["selected"] == [2]
print(p["selected"], p["risk_before"], p["risk_after"])  # design scores
""",
    "choice-decide": """checks = [[0,0,0,1], [0,0,1,1]]
failure = [0,0,1,1]
assert st.choice_decision(checks, failure, [1], [0])["decision"] == 0
assert st.choice_decision(checks, failure, [1,0], [1,None])["reason"] == "missing"
assert st.choice_decision(checks, failure, [1,0], [0,1])["reason"] == "contradiction"
review = st.choice_decision(checks, failure, [0], [0], mistake_cost=3, hold_cost=1)
assert review["decision"] is None
print(review["reason"], review["costs"])
""",
    "choice-question": """# Seven matches; call another referee for >=5 cross-club matches.
clubs = range(3)
report = st.choice_event_question(
    [3, 2, 2], [2, 3, 2], [[i != j for j in clubs] for i in clubs],
    threshold=5, questions=[dict(row=i, column=i, at_least=1) for i in clubs],
    limits=[dict(row=0, column=2, upper=0), dict(row=1, column=2, lower=1)],
)
assert report["before"]["decision"] is None  # do not act yet
assert report["resolving"] == [1]  # ask whether club B plays itself
print("if observed:", report["branches"][report["selected"]])
""",
    "choice-event-bounds": """event = [[False, True], [True, False], [False, False]]
b = st.choice_event_bounds([1, 2, 1], [2, 2], event)
for side in ("minimum", "maximum"):
    print(side, b[side]["count"], b[side]["table"])  # 0 or 3 with identical inventories
""",
    "choice-limits": """up = [[i < j for j in range(3)] for i in range(3)]
cell = dict(row=1, column=2, upper=0)
r = st.choice_event_bounds([2,2,2], [1,2,3], up, limits=[cell])
assert r["feasible"] and (r["minimum"]["count"], r["maximum"]["count"]) == (1,2)
print(r["minimum"]["table"], r["maximum"]["table"])
""",
    "poincare-rows": """points = st.tensor([[.75], [2.]])
weights = points.clip_to_poincare(-1.)
tape = st.Hypergrad(-1., .1, 2, 1)
before = weights.tolist()
tape.apply_projected(weights)  # zero gradient, no momentum
assert before == weights.tolist() and before[0] == [.75]
print(weights.poincare_distances(st.tensor([[0.]]), -1.))
""",
    "zspace-text": r"""names = ["a", "a\u0301", "\u00e1"]
batch = st.z.encode_many(names, width=4, normalization="nfc")
print(batch.report["normalized_collisions"])  # [[1, 2]]
print(batch.report["coordinate_collisions"])
""",
    "zspace-lifted": r"""names = ["\u661f", "\u821f", "a\u0301", "\u00e1"]
for mode in ("bucket", "lifted"):
    b = st.z.encode_many(names, width=2, normalization="nfc", encoding=mode)
    print(mode, b.report["symbol_collisions"], b.report["coordinate_collisions"])
# Lifting separates the first pair; NFC still joins the last pair.
""",
}


def example_source(name: str) -> str:
    """Return a self-contained offline snippet as text. Never execute it."""
    if name not in _SOURCES:
        raise ValueError(f"no offline source for {name!r}; choose from: {', '.join(sorted(_SOURCES))}")
    return "import spiraltorch as st\n\n" + _SOURCES[name]


def _lookup(package: Any, path: str) -> Any:
    try:
        for name in path.split("."):
            package = getattr(package, name)
        return package
    except (AttributeError, ImportError):
        return None


def _probe(package: Any, name: str) -> tuple[list[str], list[str]]:
    missing, unknown = [], []
    for requirement in _RECIPES[name]:
        path, *keywords = requirement.split()
        op = _lookup(package, path)
        if not callable(op):
            missing.append(path)
        elif keywords:
            try:
                signature = inspect.signature(op)
                params = signature.parameters
            except (TypeError, ValueError):
                unknown.append(path)
                continue
            variadic = any(p.kind == p.VAR_KEYWORD for p in params.values())
            for keyword in keywords:
                if keyword not in params:
                    (unknown if variadic else missing).append(f"{path}({keyword}=)")
                elif params[keyword].kind not in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
                ):
                    missing.append(f"{path}({keyword}=)")
                elif path == "nn.Linear" and keyword == "name":
                    # A legacy name-first constructor may expose the keyword
                    # but consume it with the first positional dimension.
                    try:
                        signature.bind(1, 1, name="head")
                    except TypeError:
                        missing.append("nn.Linear(name=)")
    if name == "choice-patch":
        # Also works as a standalone file against an older installation.
        version = _lookup(package, "_rs.CHOICE_PATCH_WRITE_MASK_VERSION")
        if type(version) is not int or version != 1:
            missing.append("_rs.CHOICE_PATCH_WRITE_MASK_VERSION=1")
    if name == "zspace-lifted" and _lookup(package, "_rs.ZSPACE_TEXT_LIFTED_VERSION") != 1:
        missing.append("_rs.ZSPACE_TEXT_LIFTED_VERSION=1")
    return missing, unknown


def _location(module: Any) -> Path | None:
    name = getattr(module, "__file__", None)
    return Path(name).resolve() if name else None


def check_example(name: str, *, include_paths: bool = False) -> dict[str, Any]:
    """Report surface availability, not correctness or permission to run."""
    if name not in _RECIPES:
        raise ValueError(f"unknown example {name!r}; choose from: {', '.join(sorted(_RECIPES))}")
    import spiraltorch as st

    missing, unknown = _probe(st, name)
    native = getattr(st, "_rs", None)
    source, binary = _location(st), _location(native)
    try:
        dist = metadata.distribution("spiraltorch")
        version = dist.version
        dist_file = Path(dist.locate_file("spiraltorch/__init__.py")).resolve()
    except metadata.PackageNotFoundError:
        version = dist_file = None
    info = getattr(native, "build_info", None)
    compiled = info().get("version") if callable(info) else None
    warnings = []
    if source and dist_file and source != dist_file:
        warnings.append("Python source is not at the installed distribution path")
    if binary and source and binary.parent != source.parent:
        warnings.append("Native extension is outside the Python package directory")
    if version and compiled and version != compiled:
        warnings.append("Distribution and native versions differ")
    report = {
        "example": name,
        "has_source": name in _SOURCES,
        "scope": "symbols_and_keywords_only",
        "status": "missing" if missing else "unverified" if unknown else "available",
        "missing": missing, "unverified": unknown, "warnings": warnings,
        "distribution_version": version, "module_version": getattr(st, "__version__", None),
        "native_version": compiled, "native_loaded": native is not None,
        "alternative": None,
    }
    if include_paths:
        report["paths"] = {"python": sys.executable, "facade": str(source) if source else None,
                           "extension": str(binary) if binary else None,
                           "installed_facade": str(dist_file) if dist_file else None}
    if (missing or unknown) and name in _ALTERNATIVES:
        other, note = _ALTERNATIVES[name]
        if other in _RECIPES:
            present = not any(_probe(st, other))
        else:
            present = all(callable(_lookup(st, path)) for path in _FALLBACKS[other])
        if present:
            report["alternative"] = {"name": other, "limit": note}
    return report


def _utf8(stream: Any) -> bool:
    encoding = getattr(stream, "encoding", None) or "utf-8"
    return encoding.lower().replace("-", "").replace("_", "") == "utf8"


class _SearchParser(argparse.ArgumentParser):
    searching = False

    def error(self, message):
        # argparse can include unquoted search words as invalid positional
        # arguments. Describe the valid forms without printing those words.
        if self.searching:
            super().error('quote multiple words: --find "history VJP" [--language en|ja] '
                          'or --suggest "my inventory"; no example name or other options')
        super().error("invalid arguments; use --help for examples and options")


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    parser = _SearchParser(description=__doc__, allow_abbrev=False)
    parser.searching = any(arg.partition("=")[0] in ("--find", "--suggest") for arg in argv)
    parser.add_argument("name", nargs="?", choices=sorted(_RECIPES))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--all", action="store_true", help="Check all named examples")
    actions.add_argument("--find", metavar="WORDS",
                         help='Search descriptions offline, e.g. --find "history VJP"')
    actions.add_argument("--suggest", metavar="WORDS",
                         help='Suggest shorter terms after a miss, e.g. --suggest "my inventory"')
    # Preserve the previously unambiguous abbreviation for --show.
    actions.add_argument("--show", "--s", action="store_true",
                         help="Print source only for: " + ", ".join(sorted(_SOURCES)))
    parser.add_argument("--language", choices=("en", "ja"),
                        help="Description language for --find, independent of the search terms")
    parser.add_argument("--paths", action="store_true", help="Include local file paths")
    args = parser.parse_args(argv)
    if args.language is not None and args.find is None:
        parser.error("--language requires --find")
    if args.find is not None or args.suggest is not None:
        if args.name or args.paths:
            parser.error("--find and --suggest do not take a name or --paths")
        if args.suggest is not None:
            matches = suggest_example_terms(args.suggest)
        else:
            matches = find_examples(args.find, language=args.language)
        # A legacy code page can represent some Japanese text but still
        # produce invalid UTF-8 JSON when the user redirects the output.
        print(json.dumps(matches, indent=2, ensure_ascii=not _utf8(sys.stdout)))
        if not matches and args.find is not None and getattr(sys.stderr, "isatty", lambda: False)():
            hints = suggest_example_terms(args.find)
            japanese = args.language == "ja" or (args.language is None and not _words(args.find).isascii())
            readable = _utf8(sys.stderr)
            if japanese and readable:
                tip = '該当なし。一覧は --find "" --language ja。'
                if hints:
                    tip += " 一語ずつ試す: " + " / ".join(hints)
            else:
                tip = 'No match. List examples: --find "" (add --language ja for Japanese).'
                if hints:
                    tip += " Try one term: " + json.dumps(hints, ensure_ascii=not readable)
            print(tip, file=sys.stderr)
        return 0
    if args.all:
        if args.name:
            parser.error("--all does not take a name")
        results = [check_example(k, include_paths=args.paths) for k in sorted(_RECIPES)]
        print(json.dumps(results, indent=2))
        return 0 if all(r["status"] == "available" for r in results) else 1
    if args.show:
        if args.paths or args.name not in _SOURCES:
            parser.error("--show needs a supported name and cannot be used with --paths")
        print(example_source(args.name), end="")
        return 0
    if args.name is None:
        if args.paths:
            parser.error("--paths needs a name or --all")
        print("\n".join(sorted(_RECIPES)))
        return 0
    report = check_example(args.name, include_paths=args.paths)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "available" else 1


if __name__ == "__main__":
    # Direct execution puts the package directory ahead of site-packages.
    # Don't import a sibling spiraltorch.abi3.so as the whole package.
    if not __package__:
        import os

        # Non-strict realpath tolerates unrelated dangling and cyclic
        # search entries, including on Python versions before 3.13.
        checker_dir = os.path.normcase(os.path.dirname(os.path.realpath(__file__)))
        # PYTHONPATH may also include this directory. Keep the parent
        # package roots, in order, even when the path occurs twice.
        sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.realpath(p)) != checker_dir]
    raise SystemExit(main())
