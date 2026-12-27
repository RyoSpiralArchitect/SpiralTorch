# 在庫・訂正・配点から始める

[作例の探し方](example-check.md) / [Pythonの入口](../../bindings/st-py/README.md)

Python版SpiralTorchの開発版向け。CPU上の小さな例で、モデルも外部接続も不要です。
検索結果は仕様の案内で、動作保証ではありません。手元の版に必要な名前と引数があるかは
`st.check_example("choice-question")` などで確かめます。

## 在庫のうち、一か所だけ聞く

数の範囲だけなら `choice_event_bounds`。例えば特定の組を禁止するなら
`limits` を使います。次に聞く質問を決めるなら `choice_event_question` です。

赤いペン4本・黒いペン2本を、大箱に4本、小箱に2本しまいました。
大箱に赤が3本以上あれば十分。小箱だけを見せてもらえるなら、何を確認しますか？

```python
import spiraltorch as st

# 行は赤・黒、列は大箱・小箱。数えたいのは大箱の赤だけ。
r = st.choice_event_question(
    [4, 2], [4, 2], [[True, False], [False, False]],
    threshold=3,
    questions=[dict(row=0, column=1, at_least=2)],
)
assert r["before"] == {"minimum": 2, "maximum": 4, "decision": None}
assert r["selected"] == 0  # 最初の質問。「小箱に赤が2本以上ありますか？」
branches = r["branches"][0]
assert branches["yes"]["decision"] is False
assert branches["no"]["decision"] is True
print(r["before"], branches)
```

まだ答えを受け取っていないので、今の判断は保留です。枝そのものが `None` なら
記録と矛盾します。成立する枝の中で `decision` だけが `None` なら、証拠が足りません。
[数え方の詳細](choice-event-bounds.md)

## 一行を訂正し、ほかの値も確かめる

伝票の行は「封印済み」「今回の対象」「次回分」。列は倉庫の東と西です。
書き込みの許可 `write_mask` と今回の指定 `event_mask` の両方を満たす行だけが変わります。

```python
import spiraltorch as st

a = st.AutogradTensor
start = [[3., 1.], [3., 1.], [1., 3.]]
book = st.choice_ledger(a.constant(st.tensor(start)), write_mask=[False, True, True])
first = a.variable(st.tensor([[0., 1.]]))
maps = [[0, 1], [1, 0]]  # 旧番号から新番号へ。維持または交換。
one = book.advance(first, maps, geometry="probability", event_mask=[True, True, False])
equal = a.constant(st.tensor([[0., 0.]]))
two = one.advance(equal, maps, geometry="probability", event_mask=[True, True, False])
for step in (book, one, two):
    rows = step.state().tolist()
    assert rows[0] == start[0] and rows[2] == start[2]
    print(rows[1], step.route_history())
assert one.state().tolist()[1][1] > one.state().tolist()[1][0]
assert two.route_history() == (False, True, False)
seed = st.tensor([[0., 0.], [-1., 1.], [0., 0.]])
slope = two.state().vector_jacobian_product(first, seed).tolist()
assert slope == [[0., 0.]]
```

対象の行には履歴があります。それでも2回目に維持と交換を等分すると、
最終的な西と東の得点差については、最初の票への感度がゼロになりました。
行の保護は学習した能力ではなく、こちらが与えた制約です。[台帳と勾配](choice-patch.md)

## 配点から候補を選ぶ

掲示用の図案を同じ並びで二人に示し、各10点を配ってもらいました。
図案の意味を読んだわけではなく、数値だけで選んでいます。

```python
import spiraltorch as st

labels = ["線", "円", "点"]
cases = [([[2, 8, 0], [4, 0, 6]], (1, 0)), ([[5, 5, 0], [5, 5, 0]], (None, None))]
for points, expected in cases:
    r = st.zspace_choice_orbit(points, orders=[[0, 1, 2]] * 2)
    i = r["selected"]
    assert (r["arithmetic_selected"], i) == expected
    print("算術平均:", r["arithmetic_selected"], "重心:", "保留" if i is None else labels[i])
```

1組目は合計なら「円」ですが、二乗ヘリンガー距離の重心では二人とも配点した
「線」を選びます。2組目はどちらも保留です。`0` は先頭の「線」、`None` は同点による保留です。
`if i` では区別できません。[順序と重心](choice-orbit.md)
