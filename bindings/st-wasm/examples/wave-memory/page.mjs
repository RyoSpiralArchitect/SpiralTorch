// SPDX-License-Identifier: AGPL-3.0-or-later
import { init, st } from "../wave-heads/runtime.mjs";
import { run } from "./experiment.mjs";
import { fixture } from "./fixture.mjs";

const field = id => document.getElementById(id);
const form = document.querySelector("form");
const columns = [...document.querySelectorAll("input[name=column]")];
const names = {history: "履歴", question: "問い", all: "全文"};
const queryName = id => id === 3 ? "中央" : "左寄り";
const sign = (v, d = 5) => v === 0 ? (0).toFixed(d) : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
function textNode(tag, text, cls) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
const show = (id, value) => { field(id).textContent = value; };
let live;

function stripe(value) {
  if (!Number.isFinite(value) || Math.abs(value) > 2) throw new RangeError("Gradient outside scale");
  const wrap = textNode("div", "", "zero");
  wrap.setAttribute("aria-hidden", "true");
  const svg = name => document.createElementNS("http://www.w3.org/2000/svg", name);
  const plot = svg("svg"), end = 200 + value * 100;
  plot.setAttribute("viewBox", "0 0 400 70");
  plot.setAttribute("preserveAspectRatio", "none");
  if (value !== 0) {
    // All contours share the measured endpoint. Curvature is decorative.
    for (let i = -5; i <= 5; i++) {
      const curve = svg("path");
      const y = 35 + i * 6;
      curve.setAttribute("d", `M200 35 C${200 + value * 40} ${y} ${end - value * 30} ${y} ${end} 35`);
      curve.setAttribute("stroke", "currentColor");
      curve.setAttribute("fill", "none");
      curve.setAttribute("opacity", String(1 - Math.abs(i) * .14));
      curve.setAttribute("vector-effect", "non-scaling-stroke");
      plot.append(curve);
    }
  }
  const dot = textNode("span", "", "marker");
  dot.style.left = (end / 4) + "%";
  wrap.append(plot, dot);
  return wrap;
}

function drawGradients({ gradients, span, coefficients }) {
  const column = Number(columns.find(el => el.checked).value);
  field("plot").replaceChildren(...Object.entries(names).map(([key, title]) => {
    const value = gradients[key][column];
    const row = textNode("div", "", "lane");
    row.setAttribute("role", "listitem");
    row.setAttribute("aria-current", String(span === key));
    row.dataset.active = String(span === key);
    row.append(textNode("span", title, "row"), stripe(value), textNode("output", sign(value, 6)));
    return row;
  }));
  const h = gradients.history[column], q = gradients.question[column];
  show("interpretation", (h === 0 && q === 0)
    ? "この列の勾配はどの行でもゼロです。列の切り替えは観測だけで、学習には3列とも使います。"
    : h * q < 0
      ? "履歴と問いが逆向きに引いています。全文の勾配では、2つの作用が一部打ち消し合います。"
      : "問いの勾配はゼロ。答えを予測するのは最後の行でも、この列を動かすのは履歴です。");
  show("delta", sign(coefficients[column], 6));
}

function measure(title, value) {
  if (!Number.isFinite(value) || Math.abs(value) > 2) throw new RangeError("Effect outside scale");
  const line = textNode("div", "", "measure");
  const scale = textNode("div", "", "scale");
  const bar = textNode("i", "", value < 0 ? "neg" : "pos");
  bar.style.width = Math.abs(value) * 25 + "%";
  bar.style.left = 50 + Math.min(0, value) * 25 + "%";
  scale.append(bar);
  line.append(textNode("span", title), scale, textNode("output", sign(value, 4)));
  return line;
}

function reading(r) {
  const box = textNode("div", "", "read");
  const title = textNode("h3", queryName(r.query) + "の問い");
  title.append(textNode("span", "差 " + sign(r.gap, 4)));
  box.append(title, measure("全文の効果", r.whole), measure("問いの効果", r.suffix));
  return box;
}

function table(r) {
  const t = document.createElement("table");
  t.createCaption().textContent = queryName(r.query) + "の問い";
  const header = t.createTHead().insertRow();
  for (const name of ["有効な列", "全文", "問いだけ"]) header.append(textNode("th", name));
  const body = t.createTBody();
  for (const [i, span] of r.wholeMargins.entries()) {
    const row = body.insertRow();
    const label = ["W", "I", "W×I"].filter((_, j) => i & (1 << j)).join(" + ") || "なし";
    row.append(textNode("th", label), textNode("td", sign(span, 6)), textNode("td", sign(r.suffixMargins[i], 6)));
  }
  return t;
}

function draw(result) {
  const { query, reads, decision: d } = result;
  const deployed = reads[query - 3];
  drawGradients(result);
  field("outcome").dataset.live = String(d.accepted);
  show("verdict", d.accepted ? "採用" : "却下");
  show("winner", "予測 " + d.edit_before.greedy_id + " → " + deployed.greedy);
  const reason = d.accepted
    ? "答え6が相対的に強まり、保護入力の全ロジットは不変です。"
    : !d.edit_improved ? "答え6と7の差が改善しないため、元の重みを維持しました。"
      : "差は改善しましたが、保護入力の予測分布が変わるため元の重みを維持しました。";
  show("reason", reason);
  show("start", sign(d.edit_before.target_minus_alternative, 4));
  show("proposal", sign(d.edit_candidate.target_minus_alternative, 4));
  show("actual", sign(deployed.gap, 4));
  field("readings").replaceChildren(...reads.map(reading));
  field("tables").replaceChildren(...reads.map(table));
  show("control", "候補での保護入力の Fisher–Rao 距離は " + d.control_fisher_rao.toFixed(7) +
    "。採用には保護入力の全ロジットのビット一致が必要です。確定した更新回数は幾何 " +
    result.geometrySteps + "、QKV " + result.qkvSteps + " です。");
}

function stop(error) {
  live = null;
  field("controls").disabled = true;
  field("export").disabled = true;
  columns.forEach(input => { input.disabled = true; });
  show("health", "停止中");
  show("failure", "計算を停止しました: " + String(error));
  field("failure").hidden = false;
  for (const selector of [".scope", "#outcome", ".readout", "details"]) {
    document.querySelector(selector).style.display = "none";
  }
}

function update() {
  try {
    const data = new FormData(form);
    const result = run(st, {
      query: Number(data.get("query")), span: data.get("span"),
      protect: data.get("protect"), rate: Number(data.get("rate")),
    });
    draw(result);
    live = result;
  } catch (e) {
    stop(e);
  }
}

function download() {
  if (!live) return;
  const { shape, config } = fixture();
  const report = {schema: "spiraltorch.wave-memory.v1", synthetic: true, shape, config, result: live};
  const link = document.createElement("a");
  link.download = "wave-memory-" + [live.query, live.span, live.protect, live.rate].join("-") + ".json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

try {
  await init();
  field("controls").disabled = false;
  field("export").disabled = false;
  form.addEventListener("change", update);
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("reset", event => {
    // Reset controls and exported observations in the same event, even
    // when the next animation frame is suspended in a background tab.
    event.preventDefault();
    for (const input of [...form.querySelectorAll("input"), ...columns]) {
      input.checked = input.defaultChecked;
    }
    update();
  });
  for (const input of columns) {
    input.disabled = false;
    input.addEventListener("change", () => {
      try { drawGradients(live); } catch (e) { stop(e); }
    });
  }
  field("export").addEventListener("click", download);
  show("health", "WASM · ローカル");
  update();
} catch (e) {
  stop(e);
}
