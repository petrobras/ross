/* Reusable Pyodide (WebAssembly) Python runner for the ROSS Study Series.
   - Loads Pyodide + NumPy/SciPy/Pandas/Matplotlib + ROSS lazily on first Run.
   - Shims numba (@njit no-op) and ccp (placeholder) so core ROSS runs 100%
     in-browser with zero backend server (works on Read the Docs & localhost).
   - Intercepts Plotly fig.show() and renders interactive figures inline. */

(function () {
  const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/pyodide.js";
  const PYODIDE_INDEX = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
  const PLOTLY_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js";

  let pyodidePromise = null;
  let plotlyPromise = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[src="${src}"]`)) {
        resolve();
        return;
      }
      const s = document.createElement("script");
      s.src = src;
      s.crossOrigin = "anonymous";
      s.onload = () => resolve();
      s.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.appendChild(s);
    });
  }

  function ensurePlotly() {
    if (!plotlyPromise) {
      if (window.Plotly) {
        plotlyPromise = Promise.resolve();
      } else {
        // Sphinx loads RequireJS (AMD), which intercepts Plotly's UMD wrapper.
        // Temporarily disable define.amd so Plotly attaches to window.Plotly.
        plotlyPromise = new Promise((resolve, reject) => {
          const savedAmd = window.define && window.define.amd;
          if (savedAmd) window.define.amd = false;
          loadScript(PLOTLY_URL)
            .then(() => {
              if (savedAmd) window.define.amd = savedAmd;
              resolve();
            })
            .catch((err) => {
              if (savedAmd) window.define.amd = savedAmd;
              reject(err);
            });
        });
      }
    }
    return plotlyPromise;
  }

  function initPyodide(onStatus) {
    if (pyodidePromise) return pyodidePromise;

    pyodidePromise = (async () => {
      onStatus("Loading Pyodide runtime (WebAssembly)…");
      await loadScript(PYODIDE_URL);

      const pyodide = await window.loadPyodide({
        indexURL: PYODIDE_INDEX,
      });

      onStatus("Loading NumPy, SciPy, Pandas, Matplotlib, CoolProp, xlrd, Micropip…");
      await pyodide.loadPackage(["numpy", "scipy", "pandas", "matplotlib", "coolprop", "xlrd", "micropip"]);

      onStatus("Installing ROSS 3.2 & pure-Python dependencies via micropip…");
      await pyodide.runPythonAsync(`
import sys, types, micropip

# 1. Pure-Python dependencies of ross-rotordynamics
await micropip.install([
    "plotly",
    "pint",
    "toml",
    "methodtools",
    "prettytable",
    "control",
])

# 2. WebAssembly shim for numba (all ross uses are @njit decorators)
_numba = types.ModuleType("numba")
def _noop_jit(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    def _dec(fn):
        return fn
    return _dec
_numba.njit = _noop_jit
_numba.jit = _noop_jit
_numba.vectorize = _noop_jit
_numba.prange = range
sys.modules["numba"] = _numba

# 3. Lightweight stub for ccp (only needed for gas seal models)
_ccp = types.ModuleType("ccp")
class _CCPUnavailable:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("ccp / CoolProp gas seals are not available in browser WASM mode.")
_ccp.State = _CCPUnavailable
_ccp.__getattr__ = lambda name: _CCPUnavailable
sys.modules["ccp"] = _ccp

# 4. Install ross-rotordynamics without numba / ccp-performance
await micropip.install("ross-rotordynamics", deps=False)

# 5. Hook Plotly Figure.show() so plots render inline inside the HTML page
import plotly.graph_objects as _go
import plotly.io as _pio

_ROSS_CAPTURED_PLOTS = []

def _browser_show(self, *args, **kwargs):
    _ROSS_CAPTURED_PLOTS.append(self.to_json())

_go.Figure.show = _browser_show
`);

      onStatus("Importing ross…");
      await pyodide.runPythonAsync(`import ross as rs`);
      return pyodide;
    })().catch((err) => {
      pyodidePromise = null;
      throw err;
    });

    return pyodidePromise;
  }

  // Lightweight Python tokenizer using ROSS design-system syntax classes (.tok-*)
  const PY_KEYWORDS = new Set([
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
  ]);
  const PY_BUILTINS = new Set([
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
    "list", "max", "min", "print", "range", "round", "set", "sorted", "str",
    "sum", "tuple", "type", "zip",
  ]);

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightPython(code) {
    const tokenRe = /(#[^\n]*)|([furbFURB]{0,2}(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?j?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = tokenRe.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      const [full, cm, str, num, id] = m;
      if (cm) {
        out += `<span class="tok-cm">${escapeHtml(cm)}</span>`;
      } else if (str) {
        out += `<span class="tok-str">${escapeHtml(str)}</span>`;
      } else if (num) {
        out += `<span class="tok-num">${escapeHtml(num)}</span>`;
      } else if (id) {
        if (PY_KEYWORDS.has(id)) {
          out += `<span class="tok-kw">${id}</span>`;
        } else if (PY_BUILTINS.has(id) || code[tokenRe.lastIndex] === "(") {
          out += `<span class="tok-fn">${id}</span>`;
        } else {
          out += escapeHtml(id);
        }
      }
      last = tokenRe.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    // Trailing newline keeps <pre> scroll height aligned with <textarea>
    return out + "\n";
  }

  function wireRunner(container) {
    const title = container.dataset.title || "example.py";
    const initialCode = (container.querySelector("textarea")?.value || "").replace(/^\n/, "").trimEnd();

    container.innerHTML = `
      <div class="py-runner-header">
        <span class="py-runner-title">
          <span>${title}</span>
          <span class="pill-badge">Pyodide · Live Python</span>
        </span>
        <div class="py-runner-actions">
          <button class="copy-btn py-reset-btn" type="button" title="Restore original code">Reset</button>
          <button class="copy-btn py-copy-btn" type="button">Copy</button>
          <button class="py-run-btn" type="button" title="Run Python (Ctrl+Enter)">▶ Run</button>
        </div>
      </div>
      <div class="py-editor-wrap">
        <pre class="py-highlight" aria-hidden="true"><code></code></pre>
        <textarea class="py-editor" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off" aria-label="Editable Python code">${initialCode}</textarea>
      </div>
      <div class="py-output-bar">
        <span class="py-status">Idle · Click <strong>Run</strong> (or Ctrl+Enter) to execute in browser</span>
        <span class="py-hint">Ctrl+Enter to run</span>
      </div>
      <pre class="py-stdout"></pre>
      <div class="py-plots"></div>
    `;

    const editor = container.querySelector(".py-editor");
    const highlightPre = container.querySelector(".py-highlight");
    const highlightCode = highlightPre.querySelector("code");
    const runBtn = container.querySelector(".py-run-btn");
    const resetBtn = container.querySelector(".py-reset-btn");
    const copyBtn = container.querySelector(".py-copy-btn");
    const statusEl = container.querySelector(".py-status");
    const stdoutEl = container.querySelector(".py-stdout");
    const plotsEl = container.querySelector(".py-plots");

    function syncHighlight() {
      highlightCode.innerHTML = highlightPython(editor.value);
      highlightPre.scrollTop = editor.scrollTop;
      highlightPre.scrollLeft = editor.scrollLeft;
    }

    // Auto-size textarea height cleanly to line count
    const lines = initialCode.split("\n").length;
    editor.style.height = Math.min(520, Math.max(220, lines * 22 + 36)) + "px";
    syncHighlight();

    editor.addEventListener("input", syncHighlight);
    editor.addEventListener("scroll", () => {
      highlightPre.scrollTop = editor.scrollTop;
      highlightPre.scrollLeft = editor.scrollLeft;
    });

    // Tab inserts 4 spaces; Ctrl/Cmd+Enter runs
    editor.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const start = editor.selectionStart;
        const end = editor.selectionEnd;
        editor.value = editor.value.substring(0, start) + "    " + editor.value.substring(end);
        editor.selectionStart = editor.selectionEnd = start + 4;
        syncHighlight();
      } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runBtn.click();
      }
    });

    resetBtn.addEventListener("click", () => {
      editor.value = initialCode;
      syncHighlight();
    });

    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(editor.value).then(() => {
        copyBtn.textContent = "Copied";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1400);
      });
    });

    function setStatus(msg, cls) {
      statusEl.className = "py-status " + (cls || "");
      statusEl.textContent = msg;
    }

    runBtn.addEventListener("click", async () => {
      if (window.location.protocol === "file:") {
        setStatus("Blocked on file:// origin — serve over HTTP", "py-status-err");
        stdoutEl.className = "py-stdout visible is-error";
        stdoutEl.textContent =
          "Pyodide WebAssembly cannot run from a raw file:// URL due to browser CORS rules.\n\n" +
          "Run a local HTTP server in this folder:\n" +
          "  python -m http.server 8000\n\n" +
          "Then open:\n" +
          "  http://localhost:8000/" + window.location.pathname.split("/").pop();
        return;
      }

      runBtn.disabled = true;
      stdoutEl.className = "py-stdout";
      stdoutEl.textContent = "";
      plotsEl.className = "py-plots";
      plotsEl.innerHTML = "";

      const t0 = performance.now();
      try {
        const pyodide = await initPyodide((msg) => setStatus(msg, "py-status-busy"));
        setStatus("Running Python…", "py-status-busy");

        // Sync Plotly template with current light/dark page theme
        const isDark = document.documentElement.getAttribute("data-theme") === "dark";
        const templateName = isDark ? "ross_dark" : "ross";

        pyodide.globals.set("_USER_CODE", editor.value);
        pyodide.globals.set("_ROSS_TEMPLATE", templateName);

        const resultJson = await pyodide.runPythonAsync(`
import io, json, contextlib, traceback
import plotly.io as _pio

if _ROSS_TEMPLATE in _pio.templates:
    _pio.templates.default = _ROSS_TEMPLATE
elif _ROSS_TEMPLATE == "ross_dark":
    _pio.templates.default = "plotly_dark"
else:
    _pio.templates.default = "plotly_white"
_ROSS_CAPTURED_PLOTS.clear()

_buf = io.StringIO()
_err = None
_ns = {}
with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
    try:
        exec(_USER_CODE, _ns)
    except Exception:
        _err = traceback.format_exc()

json.dumps({
    "stdout": _buf.getvalue(),
    "error": _err,
    "plots": list(_ROSS_CAPTURED_PLOTS),
})
`);
        const res = JSON.parse(resultJson);
        const dt = ((performance.now() - t0) / 1000).toFixed(2);

        if (res.error) {
          setStatus(`Error (${dt}s)`, "py-status-err");
          stdoutEl.className = "py-stdout visible is-error";
          stdoutEl.textContent = (res.stdout ? res.stdout + "\n" : "") + res.error;
        } else {
          setStatus(`Completed in ${dt}s`, "py-status-ok");
          if (res.stdout) {
            stdoutEl.className = "py-stdout visible";
            stdoutEl.textContent = res.stdout;
          }
          if (res.plots && res.plots.length > 0) {
            await ensurePlotly();
            plotsEl.className = "py-plots visible";
            res.plots.forEach((pJson) => {
              const fig = JSON.parse(pJson);
              const div = document.createElement("div");
              div.className = "py-plot-item";
              plotsEl.appendChild(div);
              window.Plotly.newPlot(div, fig.data, fig.layout, { responsive: true });
            });
          }
        }
      } catch (err) {
        setStatus("Initialization error", "py-status-err");
        stdoutEl.className = "py-stdout visible is-error";
        stdoutEl.textContent = String(err);
      } finally {
        runBtn.disabled = false;
      }
    });
  }

  function initAllRunners() {
    document.querySelectorAll(".py-runner").forEach((el) => {
      if (!el.dataset.pyWired) {
        el.dataset.pyWired = "1";
        wireRunner(el);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAllRunners);
  } else {
    initAllRunners();
  }
})();
