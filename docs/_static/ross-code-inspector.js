/* Shared right-side Code Inspector, equation hover tooltips, and ? Symbols drawer
   for docs/theory_and_code/*.md interactive walkthroughs. */

(function (global) {
  "use strict";

  const PY_KW = new Set([
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
  ]);

  const PY_BI = new Set([
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "getattr", "int",
    "isinstance", "len", "list", "max", "min", "range", "round", "set", "sorted",
    "str", "sum", "tuple", "type", "zip",
  ]);

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightPyLines(codeText) {
    const rawLines = codeText.split("\n");
    const tokenRe =
      /(#[^\n]*)|([furbFURB]{0,2}(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?j?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    let docDelim = null;
    return rawLines.map((line) => {
      if (docDelim) {
        const endIdx = line.indexOf(docDelim);
        if (endIdx === -1) return `<span class="tok-str">${esc(line)}</span>`;
        const head = line.slice(0, endIdx + 3);
        const tail = line.slice(endIdx + 3);
        docDelim = null;
        return `<span class="tok-str">${esc(head)}</span>${esc(tail)}`;
      }
      const trimmed = line.trimStart();
      if (
        trimmed.startsWith('"""') ||
        trimmed.startsWith("'''") ||
        trimmed.startsWith('r"""') ||
        trimmed.startsWith("r'''")
      ) {
        const d = trimmed.includes('"""') ? '"""' : "'''";
        const firstPos = line.indexOf(d);
        const prefixStart = firstPos > 0 && line[firstPos - 1] === "r" ? firstPos - 1 : firstPos;
        const secondPos = line.indexOf(d, firstPos + 3);
        if (secondPos === -1) {
          docDelim = d;
          return `${esc(line.slice(0, prefixStart))}<span class="tok-str">${esc(line.slice(prefixStart))}</span>`;
        }
        return `${esc(line.slice(0, prefixStart))}<span class="tok-str">${esc(line.slice(prefixStart, secondPos + 3))}</span>${esc(line.slice(secondPos + 3))}`;
      }
      let out = "";
      let last = 0;
      let m;
      tokenRe.lastIndex = 0;
      while ((m = tokenRe.exec(line)) !== null) {
        if (m.index > last) out += esc(line.slice(last, m.index));
        const [, cm, str, num, id] = m;
        if (cm) out += `<span class="tok-cm">${esc(cm)}</span>`;
        else if (str) out += `<span class="tok-str">${esc(str)}</span>`;
        else if (num) out += `<span class="tok-num">${esc(num)}</span>`;
        else if (id) {
          if (PY_KW.has(id)) out += `<span class="tok-kw">${id}</span>`;
          else if (PY_BI.has(id) || line[tokenRe.lastIndex] === "(") out += `<span class="tok-fn">${id}</span>`;
          else out += esc(id);
        }
        last = tokenRe.lastIndex;
      }
      if (last < line.length) out += esc(line.slice(last));
      return out || " ";
    });
  }

  function attachSymbolCodeRefs(codeDb, symbolDb) {
    if (!codeDb || !symbolDb) return;
    for (const [cid, entry] of Object.entries(codeDb)) {
      const links = entry.lineLinks || {};
      for (const [key, lns] of Object.entries(links)) {
        if (key.startsWith("sym-") && symbolDb[key] && !symbolDb[key].codeId && lns.length) {
          symbolDb[key].codeId = cid;
          symbolDb[key].codeLine = lns[0];
        }
      }
    }
  }

  function initMathHoverTooltips({ id, symbolDb, termDb, getInspectorApi }) {
    const tip = document.createElement("div");
    tip.className = "math-tooltip";
    tip.id = id || "ross-math-tooltip";
    tip.setAttribute("role", "tooltip");
    document.body.appendChild(tip);

    let activeEl = null;

    function extractKey(el, prefix) {
      if (!el || !el.classList) return null;
      for (const cls of el.classList) {
        if (cls.startsWith(prefix)) return cls;
      }
      return null;
    }

    function positionTooltip(targetEl) {
      const rect = targetEl.getBoundingClientRect();
      const tipRect = tip.getBoundingClientRect();
      const pad = 12;
      let left = rect.left + 0.5 * rect.width - 0.5 * tipRect.width;
      left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));
      let top = rect.top - tipRect.height - 10;
      if (top < pad) top = rect.bottom + 10;
      tip.style.left = `${left.toFixed(1)}px`;
      tip.style.top = `${top.toFixed(1)}px`;
    }

    function showFor(targetEl, symKey, termKey) {
      const entry = symKey ? symbolDb[symKey] : termDb[termKey];
      if (!entry) return;
      const parentEntry = symKey && termKey ? termDb[termKey] : null;

      let html = `
        <div class="math-tip-head">
          <span class="math-tip-sym">${entry.sym}</span>
          <span class="math-tip-unit">${entry.unit}</span>
        </div>
        <div class="math-tip-desc">${entry.desc}</div>
        <div class="math-tip-meta">
          ${entry.ideal ? `<span>${entry.ideal}</span>` : ""}
          ${entry.code ? `<span class="math-tip-code">${entry.code}</span>` : ""}
        </div>`;
      if (parentEntry) {
        html += `<div class="math-tip-parent">In term: <strong>${parentEntry.sym}</strong> — ${parentEntry.desc}</div>`;
      }
      tip.innerHTML = html;
      tip.classList.add("visible");
      positionTooltip(targetEl);
    }

    function clearHover() {
      if (activeEl) {
        activeEl.classList.remove("is-hovered");
        activeEl = null;
      }
      tip.classList.remove("visible");
      const api = getInspectorApi && getInspectorApi();
      if (api) api.clearLinkedLines();
    }

    document.addEventListener("mouseover", (e) => {
      const stationEl = e.target.closest && e.target.closest("[data-sym-tip]");
      if (stationEl) {
        if (activeEl && activeEl !== stationEl) activeEl.classList.remove("is-hovered");
        activeEl = stationEl;
        showFor(stationEl, stationEl.dataset.symTip, null);
        const api = getInspectorApi && getInspectorApi();
        if (api) api.highlightForKey(stationEl.dataset.symTip, null);
        return;
      }
      const symEl = e.target.closest && e.target.closest('[class*="sym-"]');
      const termEl = e.target.closest && e.target.closest('[class*="term-"]');
      const symKey = extractKey(symEl, "sym-");
      const termKey = extractKey(termEl, "term-");
      const chosen = symKey ? symEl : termKey ? termEl : null;
      if (!chosen) {
        if (activeEl) clearHover();
        return;
      }
      if (activeEl && activeEl !== chosen) activeEl.classList.remove("is-hovered");
      activeEl = chosen;
      activeEl.classList.add("is-hovered");
      showFor(chosen, symKey, termKey);
      const api = getInspectorApi && getInspectorApi();
      if (api) api.highlightForKey(symKey, termKey);
    });

    document.addEventListener(
      "scroll",
      () => {
        if (activeEl) clearHover();
      },
      { passive: true }
    );

    document.querySelectorAll("details.deriv-drawer").forEach((det) => {
      det.addEventListener("toggle", () => {
        if (det.open && !det.dataset.mjChecked) {
          det.dataset.mjChecked = "1";
          if (window.MathJax && window.MathJax.Hub) {
            window.MathJax.Hub.Queue(["Rerender", window.MathJax.Hub, det]);
          }
        }
      });
    });
  }

  function initSymbolDrawer({
    prefix,
    ariaLabel,
    noteBannerHtml,
    searchPlaceholder,
    categories,
    symbolDb,
  }) {
    const fab = document.createElement("button");
    fab.type = "button";
    fab.className = "sym-fab";
    fab.id = `${prefix}-sym-fab`;
    fab.setAttribute("aria-expanded", "false");
    fab.innerHTML = `<span>? Symbols &amp; Subscripts</span>`;

    const catButtonsHtml = categories
      .map((c, idx) => {
        const value = typeof c === "string" ? c : c.value;
        const label = typeof c === "string" ? c : c.label;
        const activeStyle =
          idx === 0 ? ' style="border-color:var(--accent);color:var(--text-strong);"' : "";
        return `<button type="button" class="preset-btn" data-scat="${esc(value)}"${activeStyle}>${esc(label)}</button>`;
      })
      .join("\n          ");

    const drawer = document.createElement("aside");
    drawer.className = "sym-drawer";
    drawer.id = `${prefix}-sym-drawer`;
    drawer.setAttribute("aria-label", ariaLabel || "Symbol and variable reference");
    drawer.innerHTML = `
      <div class="sym-drawer-head">
        <span class="sym-drawer-title">Notation, Subscripts &amp; Python Variables</span>
        <button type="button" class="copy-btn" id="${prefix}-sym-close" aria-label="Close symbol drawer">× Close</button>
      </div>
      <div class="sym-drawer-controls">
        ${noteBannerHtml ? `<div class="sym-note-banner">${noteBannerHtml}</div>` : ""}
        <input type="search" class="sym-search" id="${prefix}-sym-search" placeholder="${esc(searchPlaceholder || "Filter symbol, meaning, or Python variable…")}" />
        <div class="preset-row" style="margin-bottom:0;" id="${prefix}-sym-cats">
          ${catButtonsHtml}
        </div>
      </div>
      <div class="sym-list" id="${prefix}-sym-list"></div>`;

    document.body.appendChild(fab);
    document.body.appendChild(drawer);

    const listEl = drawer.querySelector(`#${prefix}-sym-list`);
    const searchEl = drawer.querySelector(`#${prefix}-sym-search`);
    const closeBtn = drawer.querySelector(`#${prefix}-sym-close`);
    const catBtns = drawer.querySelectorAll("[data-scat]");

    let activeCat = "All";

    function renderList() {
      const q = (searchEl.value || "").trim().toLowerCase();
      const entries = Object.values(symbolDb).filter((e) => {
        if (activeCat !== "All" && e.cat !== activeCat) return false;
        if (!q) return true;
        return (
          e.sym.toLowerCase().includes(q) ||
          e.desc.toLowerCase().includes(q) ||
          (e.code && e.code.toLowerCase().includes(q)) ||
          (e.ideal && e.ideal.toLowerCase().includes(q))
        );
      });

      if (entries.length === 0) {
        listEl.innerHTML = `<div style="padding:12px 0;color:var(--text-muted);font-size:var(--fs-xs);">No matching symbol found.</div>`;
        return;
      }

      listEl.innerHTML = entries
        .map((e) => {
          const codePart = e.codeId
            ? `<button type="button" class="sym-code-btn" data-code-id="${esc(e.codeId)}" data-code-line="${e.codeLine || ""}" title="Open in Code Inspector">${esc(e.code)}</button>`
            : `<span class="math-tip-code">${esc(e.code || "")}</span>`;
          return `
          <div class="sym-row">
            <div class="sym-key">${e.sym.split("=")[0].trim()}<span class="sym-unit-small">${e.unit}</span></div>
            <div>
              <div style="color:var(--text-body);line-height:1.4;">${e.desc}</div>
              <div style="margin-top:3px;font-family:var(--font-mono);font-size:var(--fs-micro);color:var(--text-muted);">
                ${e.ideal ? `<span>${e.ideal}</span> · ` : ""}${codePart}
              </div>
            </div>
          </div>`;
        })
        .join("");
    }

    function toggleDrawer(forceOpen) {
      const next = typeof forceOpen === "boolean" ? forceOpen : !drawer.classList.contains("open");
      drawer.classList.toggle("open", next);
      fab.classList.toggle("active", next);
      fab.setAttribute("aria-expanded", next ? "true" : "false");
      if (next) {
        renderList();
        setTimeout(() => searchEl.focus(), 30);
      }
    }

    fab.addEventListener("click", () => toggleDrawer());
    closeBtn.addEventListener("click", () => toggleDrawer(false));
    searchEl.addEventListener("input", renderList);

    catBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCat = btn.dataset.scat;
        catBtns.forEach((b) => {
          const on = b === btn;
          b.style.borderColor = on ? "var(--accent)" : "";
          b.style.color = on ? "var(--text-strong)" : "";
        });
        renderList();
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawer.classList.contains("open")) {
        e.stopImmediatePropagation();
        toggleDrawer(false);
      }
    });

    renderList();
    return drawer;
  }

  function initCodeInspector({ prefix, codeDb, symDrawerId }) {
    const panel = document.createElement("aside");
    panel.className = "code-inspector";
    panel.id = `${prefix}-code-inspector`;
    panel.setAttribute("role", "complementary");
    panel.setAttribute("aria-label", "ROSS Python source code inspector");
    panel.setAttribute("aria-hidden", "true");
    panel.innerHTML = `
      <div class="ci-head">
        <div class="ci-title-wrap">
          <span class="ci-eyebrow">ROSS Source Code Inspector</span>
          <span class="ci-filepath" id="${prefix}-ci-file">—</span>
        </div>
        <div class="ci-actions">
          <button type="button" class="copy-btn" id="${prefix}-ci-jump" title="Scroll to governing equation">Jump to Eq</button>
          <button type="button" class="copy-btn" id="${prefix}-ci-copy" title="Copy code slice">Copy</button>
          <button type="button" class="copy-btn" id="${prefix}-ci-close" aria-label="Close code inspector">× Close</button>
        </div>
      </div>
      <div class="ci-toolbar">
        <div class="seg-group" role="tablist" aria-label="Select inspector dock mode">
          <button type="button" class="seg-btn active" data-ci-mode="dock">Split-Dock</button>
          <button type="button" class="seg-btn" data-ci-mode="overlay">Overlay</button>
        </div>
        <span style="font-family:var(--font-mono);font-size:10.5px;color:var(--text-subtle);">Hover math ↔ code · Esc to close</span>
      </div>
      <div class="ci-pills" id="${prefix}-ci-pills" aria-label="Quick-switch cited code slices"></div>
      <div class="ci-meta" id="${prefix}-ci-meta"></div>
      <div class="ci-body" id="${prefix}-ci-body"></div>
      <div class="ci-foot">
        <span id="${prefix}-ci-badge">—</span>
        <span>Verbatim from ross/ source</span>
      </div>`;
    document.body.appendChild(panel);

    const fileEl = panel.querySelector(`#${prefix}-ci-file`);
    const pillsEl = panel.querySelector(`#${prefix}-ci-pills`);
    const metaEl = panel.querySelector(`#${prefix}-ci-meta`);
    const bodyEl = panel.querySelector(`#${prefix}-ci-body`);
    const badgeEl = panel.querySelector(`#${prefix}-ci-badge`);
    const jumpBtn = panel.querySelector(`#${prefix}-ci-jump`);
    const copyBtn = panel.querySelector(`#${prefix}-ci-copy`);
    const closeBtn = panel.querySelector(`#${prefix}-ci-close`);
    const modeBtns = panel.querySelectorAll("[data-ci-mode]");

    let activeId = null;
    let isOpen = false;
    let dockMode = window.innerWidth >= 1240 ? "dock" : "overlay";
    let expandedFolds = new Set();

    Object.entries(codeDb).forEach(([cid, entry]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ci-pill";
      b.dataset.ciPill = cid;
      b.textContent = entry.shortBadge;
      b.title = `${entry.symbol} (${entry.badge})`;
      b.addEventListener("click", () => openCode(cid, null));
      pillsEl.appendChild(b);
    });

    function syncDockClasses() {
      const effectiveDock = dockMode === "dock" && window.innerWidth >= 1240;
      document.body.classList.toggle("code-inspector-open", isOpen);
      document.body.classList.toggle("code-inspector-dock", isOpen && effectiveDock);
      modeBtns.forEach((b) =>
        b.classList.toggle("active", b.dataset.ciMode === (effectiveDock ? "dock" : "overlay"))
      );
    }

    function clearPageMathLinks() {
      document.querySelectorAll(".is-code-linked").forEach((el) => el.classList.remove("is-code-linked"));
    }

    function clearLinkedLines() {
      bodyEl.querySelectorAll(".ci-line.is-linked").forEach((el) => el.classList.remove("is-linked"));
    }

    function highlightPageForLine(ln) {
      clearPageMathLinks();
      if (!activeId || !codeDb[activeId]) return;
      const entry = codeDb[activeId];
      const keys = new Set();
      if (entry.lineNotes && entry.lineNotes[String(ln)]) {
        keys.add(entry.lineNotes[String(ln)][0]);
      }
      if (entry.lineLinks) {
        for (const [k, lns] of Object.entries(entry.lineLinks)) {
          if (lns.includes(ln)) keys.add(k);
        }
      }
      keys.forEach((k) => {
        document.querySelectorAll(`.MathJax .${k}`).forEach((el) => el.classList.add("is-code-linked"));
      });
    }

    function highlightForKey(symKey, termKey) {
      if (!isOpen || !activeId || !codeDb[activeId]) return;
      clearLinkedLines();
      const links = codeDb[activeId].lineLinks || {};
      const lns = new Set([
        ...(symKey && links[symKey] ? links[symKey] : []),
        ...(termKey && links[termKey] ? links[termKey] : []),
      ]);
      lns.forEach((ln) => {
        const el = bodyEl.querySelector(`.ci-line[data-ln="${ln}"]`);
        if (el) el.classList.add("is-linked");
      });
    }

    function renderActive(targetLine) {
      const entry = codeDb[activeId];
      if (!entry) return;

      fileEl.textContent = entry.file;
      fileEl.title = entry.file;
      badgeEl.textContent = entry.badge;
      metaEl.innerHTML = `
        <div class="ci-meta-top">
          <span class="ci-symbol">${esc(entry.symbol)}</span>
          <span class="ci-eq-label">${esc(entry.eqLabel)}</span>
        </div>
        <p class="ci-summary">${esc(entry.summary)}</p>`;

      pillsEl.querySelectorAll(".ci-pill").forEach((p) => {
        const on = p.dataset.ciPill === activeId;
        p.classList.toggle("active", on);
        if (on) p.scrollIntoView({ inline: "nearest", block: "nearest" });
      });

      document.querySelectorAll(".code-ref-btn, .inline-code-ref").forEach((btn) => {
        btn.classList.toggle("is-active", btn.dataset.codeId === activeId);
      });

      if (targetLine) {
        entry.hunks.forEach((h, hIdx) => {
          (h.folds || []).forEach((f, fIdx) => {
            if (targetLine >= f.start && targetLine <= f.end) {
              expandedFolds.add(`${activeId}:${hIdx}:${fIdx}`);
            }
          });
        });
      }

      const frag = document.createDocumentFragment();
      entry.hunks.forEach((h, hIdx) => {
        const hunkWrap = document.createElement("div");
        hunkWrap.className = "ci-hunk";
        const hlLines = highlightPyLines(h.code);
        const endLn = h.start + hlLines.length - 1;
        const focusSet = new Set(h.focus || []);
        const folds = h.folds || [];

        const head = document.createElement("div");
        head.className = "ci-hunk-head";
        head.innerHTML = `<span>${esc(h.label)}</span><span>L${h.start}–${endLn}</span>`;
        hunkWrap.appendChild(head);

        const table = document.createElement("div");
        table.className = "ci-code-table";

        let i = 0;
        while (i < hlLines.length) {
          const ln = h.start + i;
          const fIdx = folds.findIndex((f) => f.start === ln);
          if (fIdx !== -1) {
            const f = folds[fIdx];
            const fKey = `${activeId}:${hIdx}:${fIdx}`;
            const isExp = expandedFolds.has(fKey);
            const count = f.end - f.start + 1;
            const foldBtn = document.createElement("button");
            foldBtn.type = "button";
            foldBtn.className = "ci-fold-btn";
            foldBtn.textContent = isExp
              ? `▾ Hide ${count} lines (L${f.start}–${f.end}): ${f.label}`
              : `▸ Show ${count} folded lines (L${f.start}–${f.end}): ${f.label}`;
            foldBtn.addEventListener("click", () => {
              if (expandedFolds.has(fKey)) expandedFolds.delete(fKey);
              else expandedFolds.add(fKey);
              renderActive(null);
            });
            table.appendChild(foldBtn);
            if (!isExp) {
              i += count;
              continue;
            }
          }

          const row = document.createElement("div");
          row.className = "ci-line";
          row.dataset.ln = String(ln);
          if (focusSet.has(ln)) row.classList.add("is-focus");
          const note = entry.lineNotes && entry.lineNotes[String(ln)];
          if (note) row.classList.add("has-note");
          row.innerHTML = `<span class="ci-ln">${ln}</span><span class="ci-src">${hlLines[i]}</span>${note ? `<span class="ci-note">${esc(note[1])}</span>` : ""}`;
          row.addEventListener("mouseenter", () => highlightPageForLine(ln));
          row.addEventListener("mouseleave", clearPageMathLinks);
          if (note) {
            row.addEventListener("click", () => {
              const target =
                document.querySelector(`.MathJax .${note[0]}`) ||
                (entry.eqAnchor ? document.querySelector(entry.eqAnchor) : null);
              if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
            });
          }
          table.appendChild(row);
          i++;
        }

        hunkWrap.appendChild(table);
        frag.appendChild(hunkWrap);
      });

      bodyEl.innerHTML = "";
      bodyEl.appendChild(frag);

      if (targetLine) {
        const lineEl = bodyEl.querySelector(`.ci-line[data-ln="${targetLine}"]`);
        if (lineEl) {
          lineEl.classList.add("is-flash");
          setTimeout(() => lineEl.scrollIntoView({ behavior: "smooth", block: "center" }), 60);
          setTimeout(() => lineEl.classList.remove("is-flash"), 1600);
        }
      } else {
        bodyEl.scrollTop = 0;
      }
    }

    function openCode(cid, targetLine) {
      if (!codeDb[cid]) return;
      const changed = activeId !== cid;
      activeId = cid;
      if (changed) expandedFolds = new Set();
      isOpen = true;
      panel.classList.add("open");
      panel.setAttribute("aria-hidden", "false");
      syncDockClasses();
      renderActive(targetLine ? parseInt(targetLine, 10) : null);
    }

    function closeCode() {
      isOpen = false;
      panel.classList.remove("open");
      panel.setAttribute("aria-hidden", "true");
      clearPageMathLinks();
      clearLinkedLines();
      document
        .querySelectorAll(".code-ref-btn.is-active, .inline-code-ref.is-active")
        .forEach((b) => b.classList.remove("is-active"));
      syncDockClasses();
    }

    closeBtn.addEventListener("click", closeCode);

    jumpBtn.addEventListener("click", () => {
      if (!activeId || !codeDb[activeId]) return;
      const anchor = codeDb[activeId].eqAnchor
        ? document.querySelector(codeDb[activeId].eqAnchor)
        : null;
      if (anchor) anchor.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    copyBtn.addEventListener("click", () => {
      if (!activeId || !codeDb[activeId]) return;
      const entry = codeDb[activeId];
      const text = entry.hunks
        .map(
          (h) =>
            `# ${h.file || entry.file}:${h.start}-${h.start + h.code.split("\n").length - 1}\n${h.code}`
        )
        .join("\n\n");
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(() => {
          copyBtn.textContent = "Copied";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1200);
        });
      }
    });

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        dockMode = btn.dataset.ciMode;
        syncDockClasses();
      });
    });

    window.addEventListener("resize", () => {
      if (isOpen) syncDockClasses();
    });

    document.addEventListener("click", (e) => {
      const btn = e.target.closest && e.target.closest("[data-code-id]");
      if (!btn) return;
      e.preventDefault();
      e.stopPropagation();
      openCode(btn.dataset.codeId, btn.dataset.codeLine || null);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && isOpen) {
        const symDrawer = symDrawerId ? document.getElementById(symDrawerId) : null;
        if (symDrawer && symDrawer.classList.contains("open")) return;
        closeCode();
      }
    });

    return { openCode, closeCode, highlightForKey, clearLinkedLines };
  }

  function initWalkthroughUI({
    prefix,
    codeDb,
    symbolDb,
    termDb,
    symbolDrawer,
  }) {
    attachSymbolCodeRefs(codeDb, symbolDb);
    let inspectorApi = null;
    initMathHoverTooltips({
      id: `${prefix}-math-tooltip`,
      symbolDb,
      termDb,
      getInspectorApi: () => inspectorApi,
    });
    if (symbolDrawer) {
      initSymbolDrawer({
        prefix,
        symbolDb,
        ...symbolDrawer,
      });
    }
    if (codeDb) {
      inspectorApi = initCodeInspector({
        prefix,
        codeDb,
        symDrawerId: `${prefix}-sym-drawer`,
      });
    }
    return inspectorApi;
  }

  const api = {
    attachSymbolCodeRefs,
    initMathHoverTooltips,
    initSymbolDrawer,
    initCodeInspector,
    initWalkthroughUI,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (global) {
    global.RossCodeInspector = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
