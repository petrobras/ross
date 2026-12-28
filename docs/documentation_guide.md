# Documentation guide: tutorials, examples, and interactive walkthroughs

This page defines how ROSS tutorials, examples, and **Theory & Implementation**
walkthroughs are written, styled, and verified. The reference implementation
that puts every pattern below together is
`docs/theory_and_code/holepattern_seal.md` (`docs/_static/holepattern-seal.js`),
alongside `docs/theory_and_code/labyrinth_seal.md` and
`docs/theory_and_code/shaft_element_fem.md`.

---

## 1. Where each document belongs

ROSS splits documentation by the question the reader is asking:

| Surface | Location | Format | Purpose |
|---|---|---|---|
| **Tutorials & Examples** | `docs/user_guide/tutorial_*.ipynb`, `docs/user_guide/example_*.ipynb` | Jupyter notebook (`myst-nb`) | Task-oriented workflows showing **how to use** ROSS (`Elements -> Rotor -> run_* -> Results`). |
| **Theory & Implementation** | `docs/theory_and_code/<topic>.md` + `docs/_static/<topic>.js` | Native Sphinx MyST Markdown + external JS | Deep walkthroughs pairing **governing equations and derivations** line by line with the **Python implementation**. |
| **API Reference** | Docstrings in `ross/` + `docs/references/` | NumPy docstrings (`autodoc`) | Exact signatures, parameter meanings and units, return types, short doctests, and pointers to theory pages. |
| **Agent Skill Cookbook** | `ross/agent_skills/ross/*.md` + `SKILL.md` | Self-contained Markdown | Mirrors user-guide tutorials and theory pages for coding agents; update whenever a tutorial, theory page, or `run_*` method changes. |

### Choosing `.ipynb` vs. native MyST `.md`

- Keep **User Guide** tutorials and numbered examples as `.ipynb` notebooks when
  a linear sequence of code cells and stored Plotly outputs answers the user's
  task. Extend an existing tutorial before adding a new file.
- Write **Theory & Implementation** pages as **native Sphinx MyST Markdown**
  (`.md` + `docs/_static/<topic>.js`), never as standalone `.html` files or
  static notebooks. Native MyST pages keep the Sphinx Book Theme shell (left
  navigation tree, `Ctrl+K` search, right-hand `CONTENTS` rail, light/dark
  theme toggle), avoid noisy notebook JSON diffs, and allow interactive 3D
  models, SVG sandboxes, equation hover tooltips, and live Pyodide cells.

### Standard structure of a Theory & Implementation walkthrough

Follow the progression established in `holepattern_seal.md`:

1. **Physical anatomy & constitutive laws** — what the component physically
   does, paired with an interactive 3D cutaway and 2D schematic (`Figure 1`)
   plus interactive explorer cards for empirical or material closures.
2. **Property or closure models** — tables of exact code interfaces, domain
   bounds, and guard diagrams.
3. **Differential control volume / free-body balance -> steady or static system**
   — the parent physical conservation laws on a differential slice, followed by
   the zeroth-order or static solver and collapsed step-by-step algebra.
4. **First-order / dynamic system & matrix structure** — perturbation or finite
   element assembly, collapsed linearization steps, an interactive matrix
   inspector (`cof`, `M/K/C/G`), and validation plots against published data.
5. **Architecture & source-code map** — class hierarchy diagram and a table
   mapping every physical stage to exact methods and `file.py:start-end` lines.
6. **Live Python walkthrough (Pyodide)** — an editable script readers can run
   and modify in the browser.
7. **Changes from earlier versions & limitations** — resolved modelling issues,
   assumptions, clamping behaviour, and out-of-scope regimes.
8. **References** — BibTeX entries in `docs/references.bib`, rendered with
   `{bibliography}` filtered by `:filter: docname in docnames`, followed by the
   page scripts.

---

## 2. Design tokens, figure cards, and dark-theme parity

All interactive widgets share `docs/_static/study-ross.css` (loaded globally in
`docs/conf.py`), which is built strictly on `docs/_static/ross-tokens.css` (see
{doc}`design_system`).

- **Use semantic token aliases, never hex backgrounds or text colours.** Write
  CSS and inline SVG attributes with `var(--surface-card)`,
  `var(--surface-sunken)`, `var(--surface-tint)`, `var(--text-strong)`,
  `var(--text-body)`, `var(--text-muted)`, `var(--text-subtle)`,
  `var(--border-default)`, `var(--border-strong)`, `var(--accent)`, and the
  Tableau plot palette (`var(--plot-blue)`, `var(--plot-orange)`,
  `var(--plot-cyan)`, `var(--plot-red)`, `var(--plot-green)`,
  `var(--plot-purple)`). When `html[data-theme="dark"]` toggles, every card and
  SVG adapts automatically without dark-mode overrides.
- **Wrap every interactive figure in `<figure class="figure-card">`.** In
  `study-ross.css`, `.bd-article figure.figure-card` overrides Sphinx Book
  Theme's static white figure background so dark mode stays dark.

````markdown
```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Wall Friction Explorer</h3>
    <span class="pill-badge">holepattern_seal.py:32–320</span>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Literature presets">
      <button class="preset-btn" type="button" data-preset="cw020">Childs &amp; Wade 0.20 mm</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card">
        <div class="slider-card-head"><span>Clearance H</span><strong id="cr-val">0.20 mm</strong></div>
        <input id="cr-input" type="range" min="0.10" max="0.40" step="0.01" value="0.20" />
      </div>
    </div>
    <svg id="fric-svg" viewBox="0 0 760 268" width="100%" role="img" aria-label="Descriptive summary of plot"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Leakage</div><div class="stat-val" id="stat-leak">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Explain what physical effect to look for when moving the controls and how it connects to the code.
  </figcaption>
</figure>
```
````

---

## 3. 3D component models with Three.js

When a component's geometry lives on an internal bore, pocket array, pad, or
impeller passage that a 2D section cannot convey alone, pair the 2D schematic
with an interactive **Three.js 3D cutaway** (`3D Cutaway | 2D Section | Split`
view switcher in `.figure-header`).

### Visual and geometric consistency with `ross/interface`

Before building a 3D model for the documentation, inspect ROSS's built-in 3D
rotor viewer in `ross/interface/frontend/components/rotor3d_shapes.js`,
`rotor3d_parts.js`, `rotor3d_solids.js`, `core/rotor3d_views.js`, and
`features/rotor3d.js`. Keep the documentation model consistent with the web
interface:

- **Element colours and finishes:** Use ROSS's element colours (`0x77aca2` for
  seals, `0x355d7a` for bearings, `0x9aa7b4` for machined shafts, `0xb4bcc4` for
  `STEEL` bolts and honeycomb foil) with `FINISHES.metal`
  (`{ metalness: 0.78, roughness: 0.30 }`).
- **Lighting and outlines:** Light the scene with `RoomEnvironment` via
  `PMREMGenerator`, `ACESFilmicToneMapping` (`toneMappingExposure = 1.05`), a
  camera-mounted fill light, a key `DirectionalLight` casting onto a soft
  `ShadowMaterial` floor, and 28-degree `EdgesGeometry` outlines whose colour
  tracks `--text-strong` via `MutationObserver` on `document.documentElement`.
- **Left-to-right axial orientation:** Match `rotor3d_views.js` (`DIRECTIONS.iso`
  has `x < 0, y > 0, z < 0`) and `rotor3d_shapes.js`
  (`CUT = { from: Math.PI, to: 2.5 * Math.PI }`, opening the `x < 0, y > 0`
  quadrant toward the camera). That makes axial coordinate $z$ run **left to
  right** on screen, matching ROSS's 2D rotor plots and 2D SVG cross-sections.
- **Stator housing conventions:** Follow `cutAwayStator` (`80% / 20%`
  barrel-to-flange split `flangeFrom = mid + 0.3 * w`, stepped flange collar,
  `SEAL_FLANGE = 1.2 * R`, and 6 steel hex bolts on the outer flange face).

### Loading Three.js in Sphinx without AMD conflicts

Sphinx loads `require.min.js` (AMD), which intercepts UMD scripts. Load Three.js
and its addons lazily via dynamic ES module `import()` using jsDelivr `+esm`
URLs, which share one Three.js module instance without requiring an
`<importmap>` in `<head>`:

```javascript
let threeLibPromise = null;
function loadThreeLib() {
  if (!threeLibPromise) {
    threeLibPromise = Promise.all([
      import("https://cdn.jsdelivr.net/npm/three@0.175.0/+esm"),
      import("https://cdn.jsdelivr.net/npm/three@0.175.0/examples/jsm/controls/OrbitControls.js/+esm"),
      import("https://cdn.jsdelivr.net/npm/three@0.175.0/examples/jsm/environments/RoomEnvironment.js/+esm"),
    ]).then(([THREE, ctrl, env]) => ({
      THREE,
      OrbitControls: ctrl.OrbitControls,
      RoomEnvironment: env.RoomEnvironment,
    }));
  }
  return threeLibPromise;
}
```

### Close-up cutaway and cavity-mesh rules

1. **Inspection controls:** When a shaft sits inside a small radial clearance,
   it hides most of the inner bore. Provide rotor cutaway toggles (`Cutaway
   Shaft`, `Full Shaft`, `Ghost`, `Bore Only`) and camera presets (`3/4
   Cutaway`, `Bore Close-Up`, `Axial End`). State in the caption whenever tiny
   physical clearances ($H / R \sim 10^{-3}$) are radially exaggerated for
   visibility while keeping true physical values in `.stat-strip`.
2. **Watertight recessed cavities (no "transparent" walls):**
   - Check triangle winding explicitly with `(P1 - P0) x (P2 - P0)`: in
     cylindrical coordinates `(x = r sin t, z = r cos t)`, `t` runs clockwise in
     `(x, z)`, so inward-facing cavity walls require `(A, D, C)` and `(A, C, B)`
     winding; reversed winding culls the near wall and exposes neighbouring
     cavities behind it.
   - Project every recessed cavity rim onto the curved bore cylinder
     $y_{\text{mouth}}(x) = \sqrt{r_{\text{bore}}^2 - x^2} - r_{\text{mid}}$ so
     flat cup rims never leave a crescent gap at $\sqrt{r_{\text{bore}}^2 + x^2} > r_{\text{bore}}$,
     wrap each cup in an outward-facing stator-coloured shell, add radial
     ambient-occlusion vertex shading from mouth to floor, and place the backing
     inner radius slightly outside $\sqrt{r_{\text{back}}^2 + r_{\text{cell}}^2}$.
3. **GPU hygiene:** Track every `BufferGeometry`, `Material`, and
   `CanvasTexture` created during a slider rebuild and call `.dispose()` before
   replacing them. Pause rendering when scrolled off-screen via
   `IntersectionObserver` and resize via `ResizeObserver`.

---

## 4. Interactive 2D SVG figures, browser physics, and animations

- **Real physics over canned curves:** Whenever the 1-D or algebraic solver runs
  in a few milliseconds (such as `estimateHolePatternBlasius`, RK4 base-flow
  shooting, Heun perturbation marching, Vermes tooth-by-tooth labyrinth
  marching, or Timoshenko beam shape functions), port the exact equations to the
  page's `.js` file so sliders explore the true parameter space. Check numerical
  parity (`node` vs. Python `ross`) against published test cases. When a
  compiled library such as `ccp` / CoolProp HEOS is required, precompute exact
  reference curves from Python and store them as compact arrays in the script.
- **SVG layout hygiene:** Check rendered screenshots of every tab and preset to
  confirm that arrows, dimension lines, and text callouts never overlap across
  parameter ranges. Dedicate a separate callout box on one side of the `viewBox`
  when multiple vector annotations compete for space.
- **Motion and `prefers-reduced-motion`:**
  - Read `window.matchMedia("(prefers-reduced-motion: reduce)").matches` on load
    and start animations paused when true.
  - Provide a visible `Pause / Animate` toggle button (`aria-pressed`) on every
    continuous animation.
  - Clamp `dt = Math.min(0.05, (ts - lastTs) / 1000)` in
    `requestAnimationFrame`, and stop scheduling frames (`rafId = null`) while
    paused.

---

## 5. Governing equations, control-volume bridges, and derivations

Large post-algebra ODE or PDE systems are unreadable when introduced without the
physical balance they come from. Follow a three-layer progression:

### Layer 1 · Differential control-volume or free-body diagram

Before writing multi-term differential equations, draw the differential slice or
free-body element (for example, Figure 4's `dz x R dθ` fluid-film slice coupled
to a blind stator cell $H_d$ above and spinning rotor wall $R\omega$ below in
`holepattern_seal.md`):

- Give each conservation law its own tab (`1. Mass`, `2. Axial Mom.`,
  `3. Circumf. Mom.`, `4. Energy`) so the SVG highlights only the active fluxes,
  pressure pushes, wall shears, or shaft work for that balance rather than
  stacking 20 arrows at once.
- Below the SVG, show a 3-column `.cv-breakdown` strip connecting:
  1. **Parent slice balance** (divided by element volume/area),
  2. **Zeroth-order / static limit** (showing which derivatives vanish), and
  3. **Linearized / dynamic limit** (pointing to the exact matrix row and lines
     in Python).

### Layer 2 · State any basis or subscript switch explicitly

When two sections differentiate thermodynamic or mechanical quantities with
respect to different state vectors—for example, $(p, T)$ slopes
$(\rho_p, \rho_T, h_p, c_p)$ in steady RK4 marching vs. $(\rho, T)$ slopes
$(p_\rho, p_T, h_\rho, h_T, \mu_\rho, \mu_T)$ in perturbation marching—call out
that switch in one sentence right where the new state vector is defined. For
multi-station pressure or node sequences ($p_{\text{in}} \to p_2 \to p_3 \to
p_4 \to p_5$), include a visual `.station-strip` flow bar above the bullet list.

### Layer 3 · Collapsible `<details class="deriv-drawer">` derivations

Keep the main narrative concise by placing intermediate algebraic manipulations
(chain-rule substitutions, sonic determinant proofs, product-rule
linearizations, harmonic basis swaps) inside collapsed drawers using
`.deriv-drawer` and numbered `.derivation-step` cards from `study-ross.css`:

```markdown
<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: eliminating u' via the ρ(p, T) chain rule</span><span class="pill-badge">holepattern_seal.py:828–841</span></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Drop unsteady and circumferential derivatives</div>
  <p>With $\partial_t = \partial_\theta = 0$ and constant $H$, continuity reduces to $\rho u = G$.</p>

$$
G w' = -\frac{\tau_\theta}{H}, \qquad G u' + p' = -\frac{\tau_x}{H}.
$$
</div>

</div>
</details>
```

Leave blank lines around display math inside `<div class="deriv-body">` so MyST
parses the LaTeX blocks. On the first `toggle` open event, queue
`MathJax.Hub.Queue(["Rerender", MathJax.Hub, detailsEl])` so MathJax 2.7
measures equation widths while visible.

---

## 6. Equation hover tooltips and variable explanations

Readers should never have to scroll back to the top of a walkthrough or open the
Python source file just to decode a subscript or grouped term.

### Marking up equations with `\class{...}{...}`

ROSS uses MathJax 2.7 with the `TeX/HTML` extension enabled, which turns
`\class{name}{math}` inside `$...$` and `$$...$$` into DOM elements carrying CSS
class `name`:

- Wrap **individual variables and subscripted derivatives** in
  `\class{sym-<id>}{...}` (rendered with a subtle dotted underline).
- Wrap **physical equation chunks** in `\class{term-<id>}{...}` (highlighted as
  a soft tinted pill on hover). Symbols may be nested inside terms.
- **Full-page coverage:** Instrument **every equation on the page**—the opening
  **Notation** block, constitutive and friction laws in Section 1, property and
  closure tables in Section 2, parent and reduced ODE/PDE systems, intermediate
  equations inside `<details class="deriv-drawer">`, boundary/superposition
  relations, and dynamic-coefficient definitions—so readers never hit an
  unexplained formula halfway through the walkthrough.
- **Naming rule:** `<id>` must contain **only lowercase letters, digits, and
  hyphens** (`sym-rhop`, `term-s3-ax-lhs`)—never underscores `_` or spaces,
  which TeX interprets inside math mode.

```latex
$$
\class{term-s3-ax-lhs}{\left(1 - \class{sym-u}{u}^2 \class{sym-rhop}{\rho_p}\right) \class{sym-p}{p}' - \class{sym-u}{u}^2 \class{sym-rhot}{\rho_T}\, \class{sym-temp}{T}'}
= \class{term-s3-ax-rhs}{-\frac{\class{sym-taux}{\tau_x}}{\class{sym-h}{H}}}
$$
```

Place a short `.eq-hover-hint` banner right below the opening **Notation**
paragraph (before Section 1) so readers discover immediately that every
underlined symbol and highlighted equation term is interactive.

### What every variable and term entry must explain

Back every `sym-<id>` and `term-<id>` with a dictionary entry in the page script
(`SYMBOL_DB` and `TERM_DB` in `holepattern-seal.js`):

1. **`sym`**: Symbol and mathematical definition (`"ρ_p = (∂ρ/∂p)_T"`).
2. **`cat` & `unit`**: Grouping category (`"Geometry"`, `"Flow & Shear"`,
   `"Gas Slopes"`, `"Perturbation"`, `"Stations"`, `"Coefficients"`) and SI unit
   (`"s²/m²"`).
3. **`desc`**: One concise plain-English sentence stating what the quantity
   physically measures and where it is used. Whenever a letter is overloaded
   across domains on the same page (for example, specific-heat ratio
   $\gamma = c_p / c_v$ vs. stator hole area ratio $\gamma$, or specific gas
   constant $R = 8314 / M$ vs. rotor radius $R$), give each meaning its own
   `sym-*` key (`sym-gammagas` vs. `sym-gamma`, `sym-rgas` vs. `sym-r`) and note
   the distinction explicitly in `desc`.
4. **`ideal`**: Closed-form limiting or ideal-gas expression for physical
   intuition (`"Ideal gas: 1 / (R_gas · T)"`).
5. **`code`**: Exact Python attribute or variable name and `file.py:line`
   location (`"point.rho_p (gas_model.py:175)"`).

Use document-level event delegation (`document.addEventListener("mouseover", ...)`)
with `e.target.closest('[class*="sym-"]')` and
`e.target.closest('[class*="term-"]')`. When a symbol nested inside a term is
hovered, display the symbol's card at the top of `.math-tooltip` and append a
`.math-tip-parent` footer naming the enclosing physical term.

### Floating `? Symbols & Subscripts` quick-reference drawer

Feed the same `SYMBOL_DB` into a bottom-right floating toggle button (`.sym-fab`)
and searchable popover (`.sym-drawer`, closed with `Esc`) containing:

- A `.sym-note-banner` summarizing any subscript/basis conventions on the page,
- A live text filter matching symbol letters, English descriptions, or Python
  variable names, and
- Category filter pills (`All`, `Geometry`, `Flow & Shear`, …).

### Click-to-inspect source code citations (right-side Code Inspector)

Whenever an equation block, `.figure-header` / `.deriv-drawer` `.pill-badge`,
or inline prose sentence cites ROSS source code (`file.py:start-end`), make the
citation clickable so readers can inspect the exact lines beside the math
without leaving the page:

- **Clickable triggers:** Render equation/header/drawer citations as
  `<button type="button" class="pill-badge code-ref-btn" data-code-id="...">`
  and inline prose citations as
  `<button type="button" class="inline-code-ref" data-code-id="..." data-code-line="...">`.
  In `SYMBOL_DB`, optional `codeId` and `codeLine` fields turn the code badge
  inside the `? Symbols` drawer into a direct jump button to that line.
- **Right-side inspector drawer (`.code-inspector`):** Clicking any trigger opens
  a docked right-side panel (`~500 px` wide, built strictly on `ross-tokens.css`
  variables so light and dark themes stay in parity) with:
  - a **Split-Dock | Overlay** mode switch (`Split-Dock` pushes `.bd-article`
    left on wide desktop viewports so equations and Python sit side by side;
    `Overlay` slides over the right edge and is the automatic fallback on narrow
    screens);
  - quick-switch snippet pills, **Jump to Eq**, **Copy**, and `Esc` to close;
  - real file line numbers, syntax highlighting mapped to the ROSS token palette
    (`.tok-kw`, `.tok-fn`, `.tok-str`, `.tok-num`, `.tok-cm` in
    `study-ross.css`), and focus-line highlights.
- **Compact, deduplicated `CODE_DB` schema:** Store each cited slice once in a
  `CODE_DB` dictionary inside `docs/_static/<topic>.js` (or build-generated JSON)
  using one newline-joined `code` string per hunk (~45-50 bytes per line,
  negligible repository footprint) rather than full files:
  - `file`, `badge`, `shortBadge`, `symbol`, `eqLabel`, `summary`;
  - `hunks`: array of `{ label, start, focus, folds, code }` where `folds`
    (`[{ start, end, label }]`) collapses long leading docstrings or secondary
    branches so broad citations (such as `gas_model.py:160-260`) open directly
    on the equation lines with one-click expansion and real file line numbers;
  - `lineLinks` (`"sym-..."` / `"term-..." -> [lineNumbers]`) and `lineNotes`
    (`"lineNum": ["term-or-sym-key", "short formula note"]`) enabling
    bidirectional hover highlighting between math terms on the page and the
    implementing Python lines in the inspector.
- **Coexistence with existing page chrome:** Shift `.sym-fab` and `.sym-drawer`
  left whenever the inspector is open so floating controls never overlap, and
  keep `.code-inspector` above Sphinx Book Theme's right-hand `CONTENTS` rail
  while preserving `Esc` dismissal.

---

## 7. Code examples: live Pyodide runner and notebooks

### In-browser Python cells (`ross-pyodide.js`)

End every Theory & Implementation walkthrough with an editable `.py-runner`
block backed by `docs/_static/ross-pyodide.js`:

````markdown
```{raw} html
<div class="py-runner" data-title="walkthrough_example.py">
  <textarea>import ross as rs

rotor = rs.rotor_example()
modal = rotor.run_modal(speed=0)
print("First natural frequency (rad/s):", round(modal.wn[0], 2))
modal.plot_mode_2d(0).show()</textarea>
</div>
```
````

Include both scripts at the bottom of the MyST page:

````markdown
```{raw} html
<script src="../_static/<topic>.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
````

Keep three constraints in mind when writing `.py-runner` scripts:

- `ross-pyodide.js` loads Pyodide lazily on first **Run**, shims `numba.njit` as
  a no-op decorator, stubs `ccp`, installs `ross-rotordynamics` from PyPI, and
  hooks `plotly.graph_objects.Figure.show()` (disabling `define.amd` around the
  Plotly CDN load so Sphinx's RequireJS does not intercept it).
- Because `ccp` / REFPROP are unavailable in WebAssembly, use `"ideal"` gas or
  pure-Python solver paths inside `.py-runner` cells, and cover `"real"` gas EOS
  comparisons in precomputed tables or figures.
- Format every embedded script according to Ruff conventions and run it locally
  with Python to confirm both `stdout` and Plotly figure output.

### User Guide `.ipynb` notebooks

- After `import ross as rs` (which sets ROSS's Plotly theme), set
  `pio.renderers.default = "notebook_connected"` before the first plot so
  notebooks load `plotly.js` from CDN rather than embedding ~5 MB per figure.
- Re-execute modified notebooks from `docs/` via
  `python run_notebooks.py user_guide/<notebook>.ipynb` so stored outputs match
  current code (`tools/pr_facts.py` flags stale notebooks).

---

## 8. Writing style and pre-PR verification checklist

Follow the writing rules in `AGENTS.md`:

- Imperative NumPy docstrings with parameter meanings and SI units.
- Length follows content, with zero filler or promotional words (see the list in
  `AGENTS.md` under *Writing*), zero restated signatures, zero narration of how
  the change was produced, and **no emoji** (flagged automatically by
  `tools/pr_facts.py`).

Before opening or updating a documentation PR, run all five checks:

1. **JavaScript syntax & tooltip/code-citation coverage:** Run
   `node --check docs/_static/<topic>.js` and verify that every `\class{...}` in
   `<topic>.md` matches `(sym|term)-[a-z0-9-]+` and resolves to a defined key in
   `SYMBOL_DB` / `TERM_DB`, and every `data-code-id` resolves in `CODE_DB` with
   line numbers matching current `ross/` source.
2. **Python snippet & parity check:** Execute the `.py-runner` script against
   local ROSS, and compare any browser JS physics port against Python `ross` on
   reference cases.
3. **Repository lint & PR facts:** `python tools/pr_facts.py` (resolve every
   `writing`, `notebooks`, or `scope` flag).
4. **Sphinx build:**
   `sphinx-build -b html docs docs/_build/html docs/theory_and_code/<topic>.md`
   with zero warnings on modified documents.
5. **Browser / headless Chromium verification:** Serve `docs/_build/html` over
   HTTP and verify:
   - zero `pageerror` exceptions and zero `.MathJax_Error` / `.merror` nodes;
   - every `\class{sym-...}` and `\class{term-...}` displays its `.math-tooltip`
     on hover, every `<details class="deriv-drawer">` opens and typesets
     cleanly, `? Symbols` filters properly, and every `data-code-id` citation
     opens the right-side `.code-inspector` with live equation-to-line
     highlighting, clean `Esc` dismissal, and no overlap with `.sym-fab`;
   - 3D Three.js models orbit, switch presets, and dispose cleanly;
   - both `light` and `dark` themes (`html[data-theme="dark"]`) render every
     card, SVG label, and plot with legible contrast and zero overlapping text.
