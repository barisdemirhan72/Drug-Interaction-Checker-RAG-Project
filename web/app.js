/* Drug Interaction Checker: front end (no build step, no dependencies).
 * All text from the server (label passages, AI summaries) is inserted with textContent only. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const MAX_DRUGS = 12;
  const LDQ = "\u201c", RDQ = "\u201d";

  const SEVERITY = {
    major: { label: "Major", cls: "sev-major" },
    moderate: { label: "Moderate", cls: "sev-moderate" },
    minor: { label: "Minor", cls: "sev-minor" },
    unknown: { label: "Severity not rated", cls: "sev-unknown" },
    none: { label: "No interaction recorded", cls: "sev-none" },
  };
  const OVERALL_TEXT = {
    major: "At least one major interaction is recorded. Talk to a doctor or pharmacist before combining these medicines.",
    moderate: "At least one moderate interaction is recorded. Ask a pharmacist or doctor whether this combination is appropriate.",
    minor: "Only minor interactions are recorded. A pharmacist can confirm whether anything needs attention.",
    unknown: "Interactions are recorded but their severity is not rated. A pharmacist can help interpret them.",
    none_recorded: "No interaction is recorded for these medicines in our database. That does not mean the combination is safe.",
  };
  const SECTION_LABELS = {
    drug_interactions: "Drug interactions", contraindications: "Contraindications", warnings: "Warnings",
    warnings_and_cautions: "Warnings and precautions", boxed_warning: "Boxed warning",
    ask_doctor: "Ask a doctor before use", ask_doctor_or_pharmacist: "Ask a doctor or pharmacist",
    do_not_use: "Do not use", adverse_reactions: "Adverse reactions",
    mechanism_of_action: "Mechanism of action", clinical_pharmacology: "Clinical pharmacology",
  };
  const SOURCE_LABELS = { ddinter: "DDInter", drugbank: "DrugBank" };

  const state = { mode: "list", drugs: [], controller: null, lastDrugs: [], pairEls: [] };

  /* ---------- tiny DOM helper ---------- */
  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      node.append(c.nodeType ? c : document.createTextNode(String(c)));
    }
    return node;
  }
  const clear = (node) => { while (node.firstChild) node.removeChild(node.firstChild); };
  const sectionLabel = (s) => SECTION_LABELS[s] || s.replace(/_/g, " ");

  /* ---------- Server-Sent Events parsing ---------- */
  function parseSSE(buffer) {
    const events = [];
    const parts = buffer.split("\n\n");
    const rest = parts.pop();
    for (const block of parts) {
      let name = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) name = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length) {
        try { events.push({ name, data: JSON.parse(data.join("\n")) }); } catch (_) { /* ignore bad block */ }
      }
    }
    return { events, rest };
  }

  /* ---------- input: tabs, chips, autocomplete ---------- */
  function setMode(mode) {
    state.mode = mode;
    for (const m of ["list", "ask"]) {
      const selected = m === mode;
      $("tab-" + m).setAttribute("aria-selected", String(selected));
      $("tab-" + m).tabIndex = selected ? 0 : -1;
      $("panel-" + m).hidden = !selected;
    }
  }

  function renderChips() {
    const ul = $("chips");
    clear(ul);
    state.drugs.forEach((name, i) => {
      ul.append(el("li", { class: "chip" },
        el("span", { text: name }),
        el("button", { type: "button", "aria-label": "Remove " + name, text: "\u00d7",
          onclick: () => { state.drugs.splice(i, 1); renderChips(); $("drug-input").focus(); } })));
    });
  }

  function addDrug(raw) {
    let added = false;
    for (const part of String(raw).split(",")) {
      const name = part.trim().slice(0, 80);
      if (!name || state.drugs.length >= MAX_DRUGS) continue;
      if (state.drugs.some((d) => d.toLowerCase() === name.toLowerCase())) continue;
      state.drugs.push(name);
      added = true;
    }
    if (added) renderChips();
    return added;
  }

  function hideSuggestions() { const s = $("suggestions"); s.hidden = true; clear(s); }

  let suggestTimer = null;
  function onDrugInput() {
    const q = $("drug-input").value.trim();
    clearTimeout(suggestTimer);
    if (q.length < 2 || q.includes(",")) { hideSuggestions(); return; }
    suggestTimer = setTimeout(async () => {
      try {
        const res = await fetch("/api/drugs/search?q=" + encodeURIComponent(q));
        if (!res.ok || $("drug-input").value.trim() !== q) return;
        const names = (await res.json()).slice(0, 8);
        const ul = $("suggestions");
        clear(ul);
        names.forEach((n) => ul.append(el("li", {}, el("button", { type: "button", text: n,
          onclick: () => { addDrug(n); $("drug-input").value = ""; hideSuggestions(); $("drug-input").focus(); } }))));
        ul.hidden = names.length === 0;
      } catch (_) { hideSuggestions(); }
    }, 180);
  }

  function onDrugKeydown(ev) {
    const input = $("drug-input");
    if (ev.key === "Enter" || ev.key === ",") {
      if (input.value.trim()) { ev.preventDefault(); addDrug(input.value); input.value = ""; hideSuggestions(); }
      else if (ev.key === ",") ev.preventDefault();
    } else if (ev.key === "Backspace" && !input.value && state.drugs.length) {
      state.drugs.pop(); renderChips();
    } else if (ev.key === "ArrowDown") {
      const first = $("suggestions").querySelector("button");
      if (first) { ev.preventDefault(); first.focus(); }
    } else if (ev.key === "Escape") hideSuggestions();
  }

  function onSuggestionKeydown(ev) {
    const items = [...$("suggestions").querySelectorAll("button")];
    const i = items.indexOf(document.activeElement);
    if (ev.key === "ArrowDown" && i < items.length - 1) { ev.preventDefault(); items[i + 1].focus(); }
    else if (ev.key === "ArrowUp") { ev.preventDefault(); (i > 0 ? items[i - 1] : $("drug-input")).focus(); }
    else if (ev.key === "Escape") { hideSuggestions(); $("drug-input").focus(); }
  }

  /* ---------- status line ---------- */
  function setStatus(text, isError) {
    const s = $("status");
    s.textContent = text || "";
    s.classList.toggle("error", !!isError);
  }

  /* ---------- rendering results ---------- */
  function severityKey(pair) {
    if (pair.status !== "recorded") return "none";
    return SEVERITY[pair.severity] ? pair.severity : "unknown";
  }

    /* Split text into plain strings and <mark> elements around the given terms (no HTML parsing involved). */
  function highlightNodes(text, terms) {
    const words = [...new Set((terms || []).filter((t) => t && t.length >= 4))]
      .sort((a, b) => b.length - a.length);
    if (!words.length) return [text];
    // extend each hit to the whole word, so the stem "anticoagul" highlights "anticoagulation"
    const alternatives = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    const re = new RegExp("\\b\\w*(?:" + alternatives + ")\\w*", "gi");
    const out = [];
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) out.push(text.slice(last, m.index));
      out.push(el("mark", { text: m[0] }));
      last = m.index + m[0].length;
    }
    if (last < text.length) out.push(text.slice(last));
    return out;
  }

  function passageEl(chunk, showMatch, terms) {
    const text = String(chunk.text || "").split("\n").slice(1).join("\n").trim() || String(chunk.text || "");
    const meta = el("p", { class: "passage-meta", text: chunk.drug + " label \u00b7 " + sectionLabel(chunk.section) });
    if (showMatch && chunk.match_type) {
      meta.append(el("span", { class: "tag",
        text: chunk.match_type === "name" ? "names the other medicine" : "mentions its drug class" }));
    }
    return el("div", { class: "passage" }, meta,
      el("p", { class: "passage-text" }, highlightNodes(text, terms)));
  }

  function suggestionButtons(original, suggestions) {
    return suggestions.map((s) => el("span", { class: "sugg" },
      el("button", { type: "button", text: s, onclick: () => useSuggestion(original, s) })));
  }

  function renderEvidence(data) {
    const box = $("results");
    clear(box);
    box.hidden = false;
    state.pairEls = [];
    state.lastDrugs = data.drugs.map((d) => d.name);

    if (data.pairs.length) {
      const key = data.overall_severity === "none_recorded" ? "none" : data.overall_severity;
      box.append(el("p", { class: "lead", text: data.summary || "" }));
      box.append(el("div", { class: "overall " + (SEVERITY[key] || SEVERITY.unknown).cls, role: "note",
        text: OVERALL_TEXT[data.overall_severity] || OVERALL_TEXT.unknown }));
    }

    if (data.drugs.length) {
      box.append(el("ul", { class: "found", "aria-label": "Recognized medicines" },
        data.drugs.map((d) => {
          const li = el("li", { text: d.name });
          if (d.matched_text && d.matched_text.toLowerCase() !== d.name.toLowerCase()) {
            li.append(" ", el("small", { text: "(from " + LDQ + d.matched_text + RDQ + ")" }));
          }
          if (d.method === "fuzzy") li.append(" ", el("small", { text: "\u2013 interpreted, please verify" }));
          return li;
        })));
    }

    for (const u of data.unresolved) {
      const msg = u.reason === "ambiguous"
        ? LDQ + u.input + RDQ + " matches more than one medicine."
        : u.reason === "unrecognized"
          ? LDQ + u.input + RDQ + " looks like a medicine name but was not recognized, so it was left out."
          : LDQ + u.input + RDQ + " was not found.";
      const alert = el("div", { class: "alert", role: "alert" }, el("p", { text: msg }));
      if (u.suggestions && u.suggestions.length) {
        alert.append(el("p", {}, "Did you mean: ", suggestionButtons(u.input, u.suggestions)));
      }
      box.append(alert);
    }
    for (const n of data.notes) {
      // these two are already shown in a clearer form elsewhere on the page
      if (/^Some words look like drug names/.test(n) || /^At least two recognized/.test(n)) continue;
      box.append(el("div", { class: "alert", text: n }));
    }

    data.pairs.forEach((pair, i) => {
      const key = severityKey(pair);
      const sev = SEVERITY[key];
      const sources = [...new Set(pair.records.map((r) => SOURCE_LABELS[r.source] || r.source))];
      const explain = el("div", { class: "explain", "aria-busy": "true" },
        el("div", { class: "pending" }, el("span", { class: "spinner", "aria-hidden": "true" }),
          el("span", { text: "Writing an explanation from the label text\u2026" })));
      const evidence = pair.context.length
        ? el("details", {}, el("summary", { text: "Label passages (" + pair.context.length + ")" }),
            el("p", { class: "hint", text: "Highlighted: the names of these medicines and their drug classes." }),
            pair.context.map((c) => passageEl(c, true, pair.highlight)))
        : null; // the explanation box already says that no passage was found
      const card = el("article", { class: "pair-card " + sev.cls },
        el("div", { class: "pair-head" },
          el("h3", { text: pair.drug_a + " + " + pair.drug_b }),
          el("span", { class: "badge " + sev.cls, text: sev.label })),
        el("p", { class: "source", text: sources.length
          ? "Severity from " + sources.join(", ")
          : "No record for this pair in the interaction database" }),
        explain, evidence);
      box.append(card);
      state.pairEls[i] = { card, explain };
    });

    const ctxNames = Object.keys(data.drug_context || {}).filter((k) => data.drug_context[k].length);
    if (ctxNames.length) {
      box.append(el("details", { class: "card" },
        el("summary", { text: "More about each medicine (adverse reactions, how it works)" }),
        ctxNames.map((name) => el("div", {}, el("h4", { text: name }),
          data.drug_context[name].map((c) => passageEl(c, false))))));
    }
    if (!data.pairs.length) {
      box.append(el("p", { class: "muted", text: "Add at least two recognized medicines to see interactions." }));
    }
  }

    function renderExplanation(index, exp) {
    const slot = state.pairEls[index];
    if (!slot) return;
    const box = slot.explain;
    clear(box);
    box.removeAttribute("aria-busy");
    if (exp.status === "verified" || exp.status === "quotes_only") {
      if (exp.explanation) {
        box.append(el("span", { class: "ai-tag",
          text: "AI-written summary \u00b7 every sentence checked against the label's wording" }));
        box.append(el("p", { text: exp.explanation }));
      } else {
        box.append(el("p", { class: "muted",
          text: "An AI-written summary could not be checked against the label wording, so only the label's own sentences are shown." }));
      }
      if (exp.mechanism) box.append(el("p", {}, el("strong", { text: "How it works (per the label): " }), exp.mechanism));
      if (exp.management_notes) {
        box.append(el("p", {}, el("strong", { text: "What the label advises: " }), exp.management_notes));
      }
      if (exp.citations.length) {
        // one block per distinct quote; say which claims it supports
        const byQuote = new Map();
        for (const c of exp.citations) {
          const entry = byQuote.get(c.quote) || { c, supports: new Set() };
          if (c.supports && c.supports !== "explanation") entry.supports.add(c.supports === "management" ? "advice" : c.supports);
          byQuote.set(c.quote, entry);
        }
        box.append(el("h4", { text: exp.explanation ? "Quoted from the labels" : "What the labels say" }));
        for (const { c, supports } of byQuote.values()) {
          const extra = supports.size ? " \u00b7 supports: " + [...supports].join(", ") : "";
          box.append(el("blockquote", {}, LDQ + c.quote + RDQ,
            el("cite", { text: c.drug + " label \u00b7 " + sectionLabel(c.section) + extra })));
        }
      }
      exp.notes.filter((n) => !/^The AI-written summary could not be checked/.test(n))
        .forEach((n) => box.append(el("p", { class: "muted", text: n })));
    } else if (exp.status === "no_evidence" || exp.status === "not_addressed") {
      box.append(el("p", { class: "muted", text: exp.explanation }));
    } else if (exp.status === "unverified") {
      box.append(el("p", { class: "muted",
        text: "An AI-written explanation could not be verified against the label text, so it is not shown. Please read the label passages below." }));
    } else {
      box.append(el("p", { class: "muted", text: "No AI-written explanation is available right now. The label passages below are still shown." }));
      if (exp.notes && exp.notes.length) box.append(el("p", { class: "muted", text: exp.notes.join(" ") }));
    }
  }

  function finishPending(reason) {
    state.pairEls.forEach((slot, i) => {
      if (slot && slot.explain.getAttribute("aria-busy") === "true") {
        renderExplanation(i, { status: "unavailable", notes: reason ? [reason] : [], citations: [] });
      }
    });
  }

  /* ---------- talking to the server ---------- */
  async function errorMessage(res) {
    if (res.status === 503) return "The medicine database has not been built yet. See docs/DATA_SOURCES.md for setup.";
    try {
      const body = await res.json();
      if (res.status === 422 && Array.isArray(body.detail) && body.detail[0]) {
        return "Please check your input: " + String(body.detail[0].msg || "invalid request").replace(/^Value error, /, "");
      }
      if (typeof body.detail === "string") return body.detail;
    } catch (_) { /* not JSON */ }
    return "Something went wrong on the server (HTTP " + res.status + ").";
  }

  async function run(payload) {
    if (state.controller) state.controller.abort();
    const controller = new AbortController();
    state.controller = controller;
    const btn = $("submit");
    btn.disabled = true;
    btn.textContent = "Checking\u2026";
    setStatus("Looking up interactions\u2026");
    $("results").hidden = true;
    let sawDone = false;
    try {
      const res = await fetch("/api/analyze/stream", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload), signal: controller.signal,
      });
      if (!res.ok) { setStatus(await errorMessage(res), true); return; }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        const parsed = parseSSE(buffer);
        buffer = parsed.rest;
        for (const ev of parsed.events) {
          if (ev.name === "evidence") { setStatus(""); renderEvidence(ev.data); }
          else if (ev.name === "explanation") renderExplanation(ev.data.pair_index, ev.data.explanation);
          else if (ev.name === "error") finishPending("The explanation service reported an error.");
          else if (ev.name === "done") sawDone = true;
        }
      }
      if (!sawDone) finishPending("The connection ended early.");
    } catch (err) {
      if (err.name === "AbortError") return;
      setStatus("Could not reach the server. Please try again.", true);
      finishPending("The connection was lost.");
    } finally {
      if (state.controller === controller) {
        state.controller = null;
        btn.disabled = false;
        btn.textContent = "Check interactions";
      }
    }
  }

  function submit() {
    if (state.mode === "list") {
      const input = $("drug-input");
      if (input.value.trim()) { addDrug(input.value); input.value = ""; hideSuggestions(); }
      if (state.drugs.length < 2) { setStatus("Add at least two medicines to check.", true); return; }
      history.replaceState(null, "", "?drugs=" + encodeURIComponent(state.drugs.join(",")));
      run({ drugs: state.drugs.slice(), context_per_pair: 3 });
    } else {
      const q = $("question").value.trim();
      if (q.length < 5) { setStatus("Please type a question that names at least two medicines.", true); return; }
      history.replaceState(null, "", location.pathname);
      run({ question: q, context_per_pair: 3 });
    }
  }

  function useSuggestion(original, suggestion) {
    const low = original.toLowerCase();
    if (state.mode === "list") {
      const i = state.drugs.findIndex((d) => d.toLowerCase() === low);
      if (i >= 0) state.drugs[i] = suggestion; else addDrug(suggestion);
    } else {
      state.drugs = state.lastDrugs.slice();
      addDrug(suggestion);
      setMode("list");
    }
    renderChips();
    submit();
  }

  function reset() {
    if (state.controller) state.controller.abort();
    state.drugs = [];
    renderChips();
    $("drug-input").value = "";
    $("question").value = "";
    hideSuggestions();
    setStatus("");
    $("results").hidden = true;
    clear($("results"));
    history.replaceState(null, "", location.pathname);
  }

  /* ---------- wiring ---------- */
  function init() {
    $("tab-list").addEventListener("click", () => setMode("list"));
    $("tab-ask").addEventListener("click", () => setMode("ask"));
    for (const id of ["tab-list", "tab-ask"]) {
      $(id).addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          const next = state.mode === "list" ? "ask" : "list";
          setMode(next); $("tab-" + next).focus();
        }
      });
    }
    $("drug-input").addEventListener("input", onDrugInput);
    $("drug-input").addEventListener("keydown", onDrugKeydown);
    $("suggestions").addEventListener("keydown", onSuggestionKeydown);
    $("chips-box").addEventListener("click", (ev) => { if (ev.target === $("chips-box")) $("drug-input").focus(); });
    document.addEventListener("click", (ev) => {
      if (!ev.target.closest("#suggestions") && ev.target !== $("drug-input")) hideSuggestions();
    });
    $("form").addEventListener("submit", (ev) => { ev.preventDefault(); submit(); });
    $("clear").addEventListener("click", reset);

    const preset = new URLSearchParams(location.search).get("drugs");
    if (preset) { addDrug(preset); if (state.drugs.length >= 2) submit(); }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
