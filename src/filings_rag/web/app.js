"use strict";
const $ = (id) => document.getElementById(id);
const FIGURE = /\d[\d,]*(?:\.\d+)?/g;
const names = {};

function setPart(node, part) {
  node.style.setProperty("--part", part);
  return node;
}

// All text from the server is added as text, never as HTML.
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showSource(n) {
  document.querySelectorAll(".source.active").forEach((s) => s.classList.remove("active"));
  const source = $("source-" + n);
  if (!source) return;
  const details = source.closest("details");
  if (details) details.open = true;
  source.classList.add("active");
  source.focus({ preventScroll: true });
  source.scrollIntoView({ block: "nearest" });
}

function renderAnswer(text, count) {
  const target = $("answer");
  target.replaceChildren();
  // Turn [1] and [1, 2] into buttons that open the source.
  for (const part of text.split(/(\[\d+(?:\s*,\s*\d+)*\])/)) {
    if (!/^\[\d/.test(part)) { target.append(part); continue; }
    for (const n of part.match(/\d+/g).map(Number)) {
      if (n < 1 || n > count) continue;
      const button = el("button", String(n), "cite");
      button.type = "button";
      button.setAttribute("aria-label", "Show source " + n);
      button.addEventListener("click", () => showSource(n));
      target.append(button);
    }
  }
}

function addMarked(node, text, figures) {
  let last = 0;
  for (const match of text.matchAll(FIGURE)) {
    if (!figures.has(match[0])) continue;
    node.append(text.slice(last, match.index), el("mark", match[0]));
    last = match.index + match[0].length;
  }
  node.append(text.slice(last));
}

const wordsIn = (text) => new Set(text.toLowerCase().match(/[a-z]{4,}|\d[\d,.]*\d/g) || []);
const sentencesIn = (line) => line.match(/.+?(?:[.!?](?=\s+[A-Z])\s+|$)/g) || [];

// The sentence sharing the most words with the answer, if it shares at least half.
function closestSentence(text, answer) {
  const wanted = [...wordsIn(answer)];
  let best = null, most = wanted.length / 2;
  for (const line of text.split("\n")) {
    if (line.includes(" | ")) continue;
    for (const sentence of sentencesIn(line)) {
      const has = wordsIn(sentence);
      const shared = wanted.filter((w) => has.has(w)).length;
      if (shared >= most && shared > 2) { best = sentence; most = shared + 0.1; }
    }
  }
  return best;
}

function renderExcerpt(text, figures, sentence) {
  const box = el("div", undefined, "excerpt");
  let table = null;
  const lines = text.split("\n");
  for (const [i, line] of lines.entries()) {
    if (line.includes(" | ")) {
      if (!table) { table = el("table"); box.append(table); }
      const row = table.insertRow();
      for (const cell of line.split(" | ")) addMarked(row.insertCell(), cell, figures);
      // A heading row has no label, so it needs a blank first cell.
      const next = lines[i + 1] || "";
      if ((row.rowIndex === 0 || /^\d{4} \| /.test(line)) && next.split(" | ").length === row.cells.length + 1) row.insertCell(0);
    } else {
      table = null;
      const p = el("p");
      const at = sentence ? line.indexOf(sentence) : -1;
      if (at >= 0) {
        p.append(line.slice(0, at), el("mark", sentence.trim()), " " + line.slice(at + sentence.length));
      } else {
        addMarked(p, line, figures);
      }
      box.append(p);
    }
  }
  return box;
}

function renderSource(passage, figures, data) {
  const item = el("li", undefined, "source");
  item.id = "source-" + passage.n;
  item.tabIndex = -1;
  const tag = passage.place.match(/^XBRL (.+)/);
  item.append(
    el("h3", `${passage.n}. ${names[data.company] || passage.company}, ${passage.year} Form 10-K`),
    el("p", tag ? "Tagged in the SEC data as " + tag[1] : passage.place.split(" > ").slice(0, 2).join(", "), "place"),
    renderExcerpt(passage.text, passage.cited ? figures : new Set(),
      passage.cited && !tag ? closestSentence(passage.text, data.answer) : null),
  );
  const link = el("a", "Open in the SEC filing");
  link.href = passage.link;
  link.target = "_blank";
  link.rel = "noopener";
  item.append(link);
  return item;
}

// Exact answers arrive with passages like "Revenue, 2024: $63,627 million".
function renderFigures(data) {
  const chart = $("chart"), headline = $("headline");
  chart.replaceChildren();
  headline.textContent = "";
  if (data.source !== "facts") return;
  const rows = data.passages.map((p) => p.text.match(/^(.+), (\d{4}): (.+)$/)).filter(Boolean)
    .map(([, label, year, shown]) => ({ label, year, shown, value: parseFloat(shown.replace(/[$,]/g, "")) }));
  const change = data.answer.match(/ (rose|fell) from .*\(([\d.,]+%)\)/);
  const ratio = data.answer.match(/as a percentage of .*? ([\d.]+%) in \d{4} \([^)]*\)\./);
  if (change) headline.textContent = (change[1] === "rose" ? "+" : "\u2212") + change[2];
  else if (ratio && rows.length === 2) headline.textContent = ratio[1];
  else if (rows.length === 1) headline.textContent = rows[0].shown.replace(" million", "M");
  if (rows.length < 2 || rows.some((r) => !(r.value >= 0))) return;
  const top = Math.max(...rows.map((r) => r.value)) || 1;
  const sameMeasure = rows.every((r) => r.label === rows[0].label);
  const sameYear = rows.every((r) => r.year === rows[0].year);
  // For a ratio, show the whole first and the share of it last.
  if (!sameMeasure) rows.reverse();
  for (const r of rows) {
    const row = el("div", undefined, sameMeasure ? "figure" : "figure long");
    const bar = el("span", undefined, "bar");
    bar.append(setPart(el("i"), r.value / top), el("b", r.shown.replace(" million", "M")));
    row.append(el("span", sameMeasure ? r.year : sameYear ? r.label : `${r.label}, ${r.year}`), bar);
    chart.append(row);
  }
}

function render(data) {
  $("asked").textContent = data.question;
  const noModel = data.source === "passages";
  renderFigures(data);
  renderAnswer(
    noModel ? "These passages are the most likely to hold the answer." : data.answer.replace(/^- /gm, "\u2022 ").replace(/\*\*/g, ""),
    data.passages.length,
  );
  $("answer").classList.toggle("main", !$("headline").textContent && $("answer").textContent.length < 260);
  const methods = {
    facts: "Looked up in the company's structured SEC data. Any math was done in code, not by AI.",
    search: "Written by an AI model using only passages from the filing.",
    passages: "This demo runs without an AI model, so it doesn't write an answer here. Company-wide figures such as revenue or net income do get exact answers.",
  };
  $("method").textContent = (methods[data.source] || "") + (data.saved ? " Saved example." : "");
  $("warnings").replaceChildren(...data.warnings.map((w) => el("li", "Check this: " + w)));

  // Years are everywhere, so highlighting them would say nothing.
  const figures = new Set((data.answer.replace(/\[[\d,\s]+\]/g, "").match(FIGURE) || [])
    .map((f) => f.replace(/,$/, "")).filter((f) => !/^(19|20)\d\d$/.test(f) && f.length > 1));
  const main = noModel ? data.passages : data.passages.filter((p) => p.cited);
  const rest = data.passages.filter((p) => !main.includes(p));
  $("source-list").replaceChildren(...main.map((p) => renderSource(p, figures, data)));
  $("more-list").replaceChildren(...rest.map((p) => renderSource(p, figures, data)));
  $("sources-title").textContent = noModel ? "Closest passages" : main.length ? "Where it says so" : "No source cited";
  $("more").hidden = rest.length === 0;
  $("more").open = false;
  $("more").querySelector("summary").textContent = `Other passages it read (${rest.length})`;
  $("result").hidden = false;
  // Long passages open at the highlighted part.
  for (const box of document.querySelectorAll("#source-list .excerpt")) {
    const first = box.querySelector("mark");
    if (first) box.scrollTop += first.getBoundingClientRect().top - box.getBoundingClientRect().top - 48;
  }
  for (const button of document.querySelectorAll("#example-list button")) {
    if (button.textContent === data.question) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
}

async function ask(question, company, bringIntoView = true) {
  const status = $("status");
  status.className = "";
  status.textContent = "Reading the filing…";
  const slow = setTimeout(() => {
    status.textContent = "Still working. The first search after a quiet spell can take about a minute.";
  }, 6000);
  $("submit").disabled = true;
  $("result").setAttribute("aria-busy", "true");
  if (bringIntoView && innerWidth < 900) document.querySelector(".output").scrollIntoView();
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, company: company || null }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "Please check your question and try again.");
    }
    render(data);
    status.textContent = "";
  } catch (error) {
    $("result").hidden = true;
    status.className = "error";
    status.textContent = error instanceof TypeError ? "Can't reach the app. Check your connection and try again." : error.message;
  } finally {
    clearTimeout(slow);
    $("result").removeAttribute("aria-busy");
    $("submit").disabled = false;
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask($("question").value.trim(), new FormData($("form")).get("company"));
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("submit").disabled) $("form").requestSubmit();
  }
});

function companyOption(value, name) {
  const option = el("label", undefined, "company");
  const input = el("input");
  input.type = "radio";
  input.name = "company";
  input.value = value;
  input.checked = !value;
  option.append(input, el("span", name, "name"));
  return option;
}

function renderCompanies(companies) {
  const top = Math.max(...companies.map((c) => c.revenue || 0));
  companies.sort((a, b) => (b.revenue || 0) - (a.revenue || 0));
  for (const c of companies) {
    names[c.ticker] = c.name;
    const option = companyOption(c.ticker, c.name);
    if (c.revenue) {
      const bar = el("span", undefined, "bar");
      bar.append(setPart(el("i"), c.revenue / top), el("b", `$${Math.round(c.revenue / 1e9)}B`));
      option.append(bar);
    }
    option.addEventListener("change", () => {
      $("question").placeholder = `What was ${c.name}'s net income in ${c.year}?`;
    });
    $("companies").append(option);
  }
  $("companies").append(companyOption("", "Any company"));
  $("scale").hidden = !top;
}

function renderExamples(examples) {
  for (const example of examples) {
    const button = el("button", example.question);
    button.type = "button";
    button.addEventListener("click", () => {
      $("question").value = example.question;
      $("form").querySelector('input[value=""]').checked = true;
      ask(example.question, "");
    });
    const item = el("li");
    item.append(button);
    $("example-list").append(item);
  }
  $("examples").hidden = examples.length === 0;
  // Open on a finished answer. Saved examples don't count toward any limit.
  if (examples.length) ask(examples[0].question, "", false);
}

for (const cell of document.querySelectorAll("[data-score]")) {
  cell.append(setPart(el("i"), cell.dataset.score / 100));
}

fetch("/api/info").then((r) => r.json()).then((info) => {
  $("setup").textContent = info.model
    ? `This page is using ${info.model}.`
    : "This copy has no AI model turned on, so beyond standard figures and the examples it shows passages.";
  renderCompanies(info.companies);
  renderExamples(info.examples);
}).catch(() => {
  $("status").className = "error";
  $("status").textContent = "Can't reach the app. Refresh the page to try again.";
});
