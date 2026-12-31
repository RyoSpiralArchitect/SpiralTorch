// SPDX-License-Identifier: AGPL-3.0-or-later
import { init, st } from "./runtime.mjs";
import { run } from "./experiment.mjs";

const el = id => document.getElementById(id);
const form = document.querySelector("form");
const labels = ["Wave", "Index", "W × I"];
const fmt = n => (n !== 0 && Math.abs(n) < .0005 ? n.toExponential(2) : n.toFixed(3));
const signed = value => (value > 0 ? "+" : "") + fmt(value);
const node = (tag, text) => {
  const part = document.createElement(tag);
  part.textContent = text;
  return part;
};

function row(body, cells) {
  const line = node("tr", "");
  cells.forEach((value, i) => line.append(node(i ? "td" : "th", value)));
  body.append(line);
}

function svg(tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k,v] of Object.entries(attributes)) element.setAttribute(k, v);
  return element;
}

function plot(id, input, goal, entries, scale, accepted) {
  const label = node("div", input);
  label.append(node("small", "目標 " + goal));
  const graph = svg("svg", { viewBox:"0 0 600 60", preserveAspectRatio:"none", "aria-hidden":"true" });
  graph.append(svg("line", { x1:0, y1:30, x2:600, y2:30, class:"zero" }));
  const points = entries.map(({gap}, i) => [100 + 200*i, 30 - 23*gap/scale]);
  for (let i=0; i<2; i++) {
    const [x,y] = points[i], [u,v] = points[i+1];
    graph.append(svg("path", {
      d: "M " + x + " " + y + " C " + (x+90) + " " + y + ", " + (u-90) + " " + v + ", " + u + " " + v,
      class: i === 1 && !accepted ? "rollback" : "path",
    }));
  }
  // The text stays legible at narrow widths; dots stay circular while
  // the diagram stretches to fill the three columns.
  const strip = node("div", "");
  strip.append(graph);
  points.forEach(([x, y], i) => {
    const dot = node("i", "");
    dot.style.left = x / 6 + "%";
    dot.style.top = (y / 60) * 100 + "%";
    if (i===1 && !accepted) dot.className = "open";
    strip.append(dot);
  });
  const result = node("ol", "");
  entries.forEach(({argmax, gap}, i) => {
    const cell = node("li", "");
    cell.append(node("span", ["更新前", "提案", "判定後"][i]),
                node("b", "ID " + argmax), node("small", signed(gap)));
    result.append(cell);
  });
  el(id).replaceChildren(label, strip, result);
}

function render(data) {
  const {before, after, report, decision, step, norm, rate, matched} = data;
  const {accepted, edit_candidate: e, control_candidate: c} = decision;
  const edit = [before[0], {argmax:e.greedy_id, gap:e.target_minus_alternative}, after[0]];
  const keep = [before[1], {argmax:c.greedy_id, gap:c.target_minus_alternative}, after[1]];
  const scale = Math.max(...[...edit, ...keep].map(d => Math.abs(d.gap)));
  plot("edit", "ab?", 6, edit, scale, accepted);
  plot("control", "cd?", 7, keep, scale, accepted);
  el("chart").dataset.state = accepted ? "commit" : "hold";
  el("verdict").textContent = accepted ? "採用" : "見送り";
  el("outcome").textContent = accepted
    ? after[0].argmax === 6 ? "ab? は 6 に、cd? は 7 のまま。" : "目標に近づいた。答えはまだ 7。"
    : !decision.edit_improved ? "スコア差が改善せず、更新なし。" : "cd? にも影響するため、更新なし。";
  el("reason").textContent = accepted
    ? "cd? は8候補のスコアが全ビット一致。"
    : !decision.edit_improved ? "今回は係数も更新回数も元のままです。"
    : "提案では cd? のスコア差も " + signed(decision.control_change) + " 変わります。採用せず、元の係数を保ちます。";
  el("method").textContent = matched
    ? norm ? "提案の長さを 0.25 に揃えます。" : "勾配がゼロなので歩幅もゼロです。"
    : "学習率を 0.25 に固定します。";
  el("reverse").replaceChildren();
  row(el("reverse"), ["ba?", 6, after[2].argmax, signed(after[2].gap)]);
  row(el("reverse"), ["dc?", 7, after[3].argmax, signed(after[3].gap)]);
  const contributions = report.margin_contributions;
  const max = Math.max(.001, ...contributions.map(Math.abs));
  const terms = el("contributions");
  terms.replaceChildren();
  contributions.forEach((value,i) => {
    const number = node("dd", signed(value));
    const fill = node("i", "");
    fill.style.width = 100 * Math.abs(value) / max + "%";
    if (value < 0) fill.className="minus";
    const rail = node("span", "");
    rail.append(fill);
    number.prepend(rail);
    terms.append(node("dt", labels[i]), number);
  });
  el("metrics").textContent = "提案時の cd? の分布の距離 " + fmt(decision.control_fisher_rao)
    + "。判定後の cd? は全スコアが更新前と全ビット一致。";
  el("motion").textContent = "学習率 " + fmt(Math.fround(rate)) + " ／ 判定後の変位 " + fmt(step)
    + " ／ 幾何 " + report.geometry_steps + " 更新 ／ QKV " + report.qkv_steps + " 更新";
  el("arms").replaceChildren();
  for (const {mask, contrast, target_nll, fisher_rao_from_zero} of report.arms) {
    row(el("arms"), [labels.filter((_,i) => mask & (1 << i)).join(" + ") || "なし",
      contrast.greedy_id, signed(contrast.target_minus_alternative), fmt(target_nll), fmt(fisher_rao_from_zero)]);
  }
  el("evidence").hidden = false;
  el("chart").setAttribute("aria-busy","false");
}

function fail(error) {
  el("failure").textContent = "計算を停止しました。 " + String(error);
  el("failure").hidden = false;
  el("evidence").hidden = true;
  el("chart").hidden = true;
  el("controls").disabled = true;
  el("health").textContent = "停止中";
}

function update() {
  if (el("controls").disabled) return;
  try {
    const values = new FormData(form);
    const heads = values.get("head").split(",").map(Number);
    const mask = values.getAll("axis").reduce((n, bit) => n | Number(bit), 0);
    render(run(st, { heads, mask, matched: values.get("scale") === "matched" }));
  } catch (error) {
    fail(error);
  }
}

try {
  await init();
  form.addEventListener("change", update);
  // A user-initiated reset can run microtasks before the default form action.
  form.addEventListener("reset", () => setTimeout(update, 0));
  el("controls").disabled = false;
  el("health").textContent = "ローカル実行";
  update();
} catch (error) {
  fail(error);
}
