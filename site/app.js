// Everything shown here comes from data/results.json (generated from real recorded runs).
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + " %");
const ms = (x) => (x == null ? "–" : x >= 1000 ? (x / 1000).toFixed(2) + " s" : x.toFixed(0) + " ms");
const usd = (x) => (x == null ? "–" : "$" + x.toFixed(4));
const $ = (id) => document.getElementById(id);
const CHEAP = "qwen2.5:0.5b", STRONG = "llama3.2:3b";

function table(rows, cols, hl) {
  const h = "<tr>" + cols.map((c) => `<th>${c[1]}</th>`).join("") + "</tr>";
  const b = rows.map((r) => `<tr class="${hl && hl(r) ? "hl" : ""}">` +
    cols.map((c) => `<td>${c[2] ? c[2](r[c[0]], r) : r[c[0]] ?? "–"}</td>`).join("") + "</tr>").join("");
  return `<table>${h}${b}</table>`;
}

fetch("data/results.json").then((r) => r.json()).then((D) => {
  const S = D.summary;
  $("datasets").innerHTML = table(Object.entries(D.datasets).map(([k, v]) => ({ k, ...v })),
    [["k", "benchmark"], ["source", "source"], ["full_size", "full test split"], ["sampled", "sampled (seed 7)"]]) +
    `<p class="note">Assumed prices (USD per 1M tokens): ${Object.entries(S.price_assumption_usd_per_mtok).map(([m, p]) => m + " $" + p).join(", ")}.
     The compute column is tokens × billions of parameters, a price-free proxy.</p>`;

  const keep = (s) => !s.includes("[") && (s.startsWith("cheap_only") || s.startsWith("mid_only") || s.startsWith("strong_only") ||
    s.startsWith("oracle") || s.includes("qwen2.5:0.5b->llama3.2:3b_logprob") || s.includes("llama3.2:1b->llama3.2:3b_logprob"));
  const st = D.strategies.filter((r) => keep(r.strategy));
  $("strategies").innerHTML = table(st, [["strategy", "strategy"], ["budget", "ε", (v) => (v == null ? "–" : pct(v, 0))],
    ["accuracy", "accuracy", pct], ["escalation_rate", "escalated", pct], ["ms", "mean latency", ms],
    ["usd_per_1k_req", "est. $ / 1k req*", usd], ["compute", "compute proxy", (v) => (v == null ? "–" : v.toFixed(0))]],
    (r) => r.strategy.startsWith("cascade_qwen"));

  $("cascade").innerHTML = table(D.cascade_summary, [["cascade", "cascade"], ["scorer", "scorer"], ["budget", "ε", (v) => pct(v, 0)],
    ["threshold", "τ (mean)", (v) => (v > 1e8 ? "∞" : v.toFixed(3))], ["accuracy", "test acc.", pct], ["strong_accuracy", "strong-only acc.", pct],
    ["regret", "regret (mean)", (v) => pct(v, 2)], ["violation_rate", "splits over ε", pct], ["escalation_rate", "escalated", pct],
    ["usd_per_1k_req", "est. $ / 1k*", usd], ["random_accuracy", "random routing acc.", pct]],
    (r) => r.scorer === "logprob" && r.cascade.startsWith("qwen"));

  if (D.bench) {
    const P = D.bench.phases;
    $("bench").innerHTML = table(Object.entries(P).map(([k, v]) => ({ k, ...v })), [["k", "phase"], ["accuracy", "accuracy", pct],
      ["escalation_rate", "escalated", pct], ["latency_p50_ms", "p50 latency", ms], ["latency_p95_ms", "p95 latency", ms],
      ["total_s", "total time", (v) => v.toFixed(0) + " s"]]) +
      `<p class="note">${D.bench.n_questions} ARC questions sent one by one to the running proxy (ε = ${pct(D.bench.budget, 0)}).
       chain_pass1/2 = VeraCache in front of Routelligence: the second pass is answered from the cache.</p>`;
    const c = P.cascade, s = P.strong_only;
    const st_ = (v, l) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
    $("headline").innerHTML = st_(pct(c.accuracy), "cascade accuracy, live run") + st_(pct(s.accuracy), "strong-only accuracy, live run") +
      st_(pct(c.escalation_rate), "requests escalated") + st_((s.total_s / c.total_s).toFixed(2) + "×", "faster than strong-only (total time)");
  }

  // client-side what-if over recorded per-question outputs
  const Q = D.questions;
  $("nq").textContent = Q.length;
  const draw = () => {
    const t = +$("tslider").value; $("tval").textContent = t.toFixed(2);
    let ok = 0, esc = 0, msum = 0;
    for (const q of Q) {
      const e = (q[CHEAP + "|logprob"] ?? 0) < t;
      esc += e; msum += q[CHEAP + "|ms"] + (e ? q[STRONG + "|ms"] : 0);
      ok += (e ? q[STRONG + "|letter"] : q[CHEAP + "|letter"]) === q.answer;
    }
    const sOk = Q.filter((q) => q[STRONG + "|letter"] === q.answer).length / Q.length;
    const sMs = Q.reduce((a, q) => a + q[STRONG + "|ms"], 0) / Q.length;
    const bar = (lab, v, w, bad) => `<div class="bar ${bad ? "bad" : ""}"><div class="lbl">${lab}: <b>${v}</b></div>
      <div class="track"><div class="fill" style="width:${Math.min(100, 100 * w)}%"></div></div></div>`;
    $("tbars").innerHTML = bar("accuracy", pct(ok / Q.length), ok / Q.length) +
      bar("strong-only accuracy (reference)", pct(sOk), sOk) +
      bar("escalated to llama3.2:3b", pct(esc / Q.length), esc / Q.length, true) +
      bar("mean latency per request (measured)", ms(msum / Q.length) + " vs " + ms(sMs) + " strong-only", msum / Q.length / Math.max(sMs, 1));
  };
  $("tslider").oninput = draw; draw();
  const show = () => {
    const f = $("filt").value, pool = Q.filter((q) => f === "all" || q.split === f);
    const q = pool[Math.floor(Math.random() * pool.length)], t = +$("tslider").value;
    const conf = q[CHEAP + "|logprob"] ?? 0, e = conf < t;
    const mark = (l) => (l === q.answer ? "✅" : "❌");
    $("qcard").innerHTML = `<p><b>${q.split}</b> · ${q.question}</p>
      <p>qwen2.5:0.5b answered <b>${q[CHEAP + "|letter"] ?? "?"}</b> ${mark(q[CHEAP + "|letter"])} with confidence <b>${conf.toFixed(3)}</b>
      (${ms(q[CHEAP + "|ms"])}) → at τ=${t.toFixed(2)} this is <b>${e ? "ESCALATED" : "KEPT"}</b>.</p>
      <p>llama3.2:3b answered <b>${q[STRONG + "|letter"] ?? "?"}</b> ${mark(q[STRONG + "|letter"])} (${ms(q[STRONG + "|ms"])}). Correct answer: <b>${q.answer}</b>.</p>`;
  };
  $("next").onclick = show; show();
}).catch((e) => document.body.insertAdjacentHTML("afterbegin", `<p style="color:red">Could not load results: ${e}</p>`));
