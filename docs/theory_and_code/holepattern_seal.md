# How the `HolePatternSeal` Code Works

This walkthrough pairs the **bulk-flow compressible gas theory** of hole-pattern and honeycomb annular seals {cite}`nelson1984analysis,nelson1985rotordynamic,kleynhans1996acoustic,kleynhans1996,childs2004rotordynamic` with its **exact implementation** in `ross/seals/holepattern_seal.py` and `ross/seals/gas_model.py`. [tutorial_seals](../user_guide/tutorial_seals.ipynb) shows how to build and use the seal; this page explains the governing equations, friction laws, gas closures, base-flow and perturbation solvers, and coefficient conventions line by line.

**Notation.** $\class{sym-z}{z}$ axial coordinate, $\class{sym-theta}{\theta}$ circumferential angle, $\class{sym-h}{H}$ radial clearance, $\class{sym-r}{R}$ rotor radius, $\class{sym-omega}{\omega}$ rotor speed, $\class{sym-bigomega}{\Omega}$ whirl frequency, $\class{sym-u}{u}$ and $\class{sym-w}{w}$ axial and circumferential bulk velocities, $\class{sym-g}{G} = \class{sym-rho}{\rho} \class{sym-u}{u}$ mass flux, $\class{sym-d}{d}$ hole diameter, $\class{sym-hdepth}{h_d}$ physical hole depth, $\class{sym-gamma}{\gamma}$ hole area ratio, $\class{sym-hd}{H_d} = \class{sym-gamma}{\gamma} \class{sym-hdepth}{h_d}$ volume-equivalent cell depth, $\class{sym-xii}{\xi_i}$ and $\class{sym-xie}{\xi_e}$ entrance and exit loss coefficients. Subscript $0$ is the base flow, subscript $1$ the first-order perturbation.

```{raw} html
<div class="eq-hover-hint"><span>Hover any underlined symbol or equation term to inspect its meaning and units; click any <code>&lt;/&gt;</code> code citation to inspect the matching ROSS Python lines side by side (or open <strong>? Symbols &amp; Subscripts</strong> in the bottom-right corner).</span></div>
```

---

## 1. Physical Anatomy, Cell Storage & Wall Friction Laws

A **hole-pattern (or honeycomb) annular gas seal** pairs a smooth spinning rotor with a stator wall machined with an array of blind circular holes (or hexagonal cells). Unlike a labyrinth seal—which throttles flow across discrete teeth—a hole-pattern seal acts as a single continuous annular control volume with uniform radial clearance $\class{sym-h}{H}$ or a linearly tapered profile $H_0(\class{sym-z}{z}) = H_{\text{in}} + (H_{\text{out}} - H_{\text{in}})(\class{sym-z}{z}/\class{sym-l}{L})$ (constant mass flow per unit circumference $q_m = \class{sym-rho}{\rho}\class{sym-u}{u} H_0(\class{sym-z}{z})$ and total leakage $\class{sym-mdot}{\dot{m}} = 2\pi \class{sym-r}{R}\,q_m$), modified in two coupled ways by the stator holes:

1. **Steady flow (high stator roughness $\class{sym-fs}{f_s}$):** The blind holes carry no net axial through-flow. Instead, recirculating vortices at the hole mouths strongly retard the wall flow, increasing the stator Fanning friction factor $\class{sym-fs}{f_s}$ far above a smooth wall—cutting leakage and reducing circumferential swirl development.
2. **Whirling perturbation (acoustic gas storage $\class{sym-hd}{H_d}$):** When the rotor whirls off-center at frequency $\class{sym-bigomega}{\Omega}$, local pressure fluctuations $\class{sym-p1}{p_1}$ compress and expand gas into and out of the blind holes. Each unit area of stator stores $\class{sym-hd}{H_d} \class{sym-rho1}{\rho_1} = \class{sym-hd}{H_d} \class{sym-rho}{\rho_0} \class{sym-kappas}{\kappa_s} \class{sym-p1}{p_1}$, where $\class{sym-kappas}{\kappa_s} = 1 / (\class{sym-rho}{\rho} \class{sym-a}{a}^2)$ is the isentropic compressibility and $\class{sym-hd}{H_d} = \class{sym-gamma}{\gamma} \class{sym-hdepth}{h_d}$ is the volume-equivalent depth (`cell_depth = hole_depth * hole_area_ratio`; `cell_length` and `cell_width` are stored for backwards compatibility and not used by the solver). That phase-lagged acoustic breathing makes both stiffness $\class{sym-kxx}{K(\Omega)}$ and damping $\class{sym-cxx}{C(\Omega)}$ strongly frequency dependent.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · Interactive 3D &amp; 2D Hole-Pattern / Honeycomb Seal Anatomy &amp; Cell Breathing</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select 3D or 2D anatomy view">
        <button class="seg-btn active" data-hp-view="3d" type="button">3D Cutaway</button>
        <button class="seg-btn" data-hp-view="2d" type="button">2D Section</button>
        <button class="seg-btn" data-hp-view="both" type="button">Split (3D + 2D)</button>
      </div>
      <div class="seg-group" role="tablist" aria-label="Select flow regime animation">
        <button class="seg-btn" data-hp-mode="steady" type="button">Steady Base Flow</button>
        <button class="seg-btn active" data-hp-mode="whirl" type="button">Whirling Perturbation</button>
      </div>
      <button class="copy-btn" id="hp-anat-play" type="button">⏸ Pause</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Hole / cell depth h_d</span><strong id="hp-anat-hd-val">3.30 mm</strong></div><input id="hp-anat-hd" type="range" min="0.0" max="4.5" step="0.1" value="3.30" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Area ratio γ</span><strong id="hp-anat-gamma-val">0.68</strong></div><input id="hp-anat-gamma" type="range" min="0.0" max="0.86" step="0.02" value="0.68" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance H</span><strong id="hp-anat-cr-val">0.20 mm</strong></div><input id="hp-anat-cr" type="range" min="0.10" max="0.40" step="0.02" value="0.20" /></div>
    </div>

    <div class="seal3d-split">
      <div id="hp-3d-panel">
        <div class="seal3d-toolbar">
          <div class="seal3d-toolbar-group">
            <span class="seal3d-label">Stator:</span>
            <div class="seg-group" role="tablist" aria-label="Select stator bore texture">
              <button class="seg-btn active" data-hp3d-surf="hole_pattern" type="button">Hole-Pattern</button>
              <button class="seg-btn" data-hp3d-surf="honeycomb" type="button">Honeycomb</button>
            </div>
            <span class="seal3d-label" style="margin-left:4px;">Rotor:</span>
            <div class="seg-group" role="tablist" aria-label="Select rotor visibility">
              <button class="seg-btn active" data-hp3d-rotor="cut" type="button">Cutaway Shaft</button>
              <button class="seg-btn" data-hp3d-rotor="full" type="button">Full Shaft</button>
              <button class="seg-btn" data-hp3d-rotor="ghost" type="button">Ghost</button>
              <button class="seg-btn" data-hp3d-rotor="none" type="button">Bore Only</button>
            </div>
          </div>
          <div class="seal3d-toolbar-group">
            <span class="seal3d-label">Camera:</span>
            <button class="preset-btn" data-hp3d-cam="iso" type="button">3/4 Cutaway</button>
            <button class="preset-btn" data-hp3d-cam="bore" type="button">Bore Close-Up</button>
            <button class="preset-btn" data-hp3d-cam="axial" type="button">Axial End</button>
          </div>
        </div>
        <div class="seal3d-stage" id="hp-3d-stage" role="img" aria-label="Interactive Three.js 3D cutaway model of a hole-pattern or honeycomb annular gas seal">
          <div class="seal3d-status" id="hp-3d-status">Loading 3D seal geometry…</div>
          <div class="seal3d-hud">
            <div style="display:flex;gap:6px;flex-wrap:wrap;" id="hp-3d-legend">
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:#77ACA2;"></span>Stator (#77ACA2)</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>+p₁ compression</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-cyan);"></span>−p₁ expansion</span>
            </div>
            <span class="seal3d-chip">Drag: orbit · Scroll: zoom · Right-drag: pan</span>
          </div>
        </div>
      </div>

      <div id="hp-2d-panel" style="display:none;">
        <svg id="hp-anatomy-svg" viewBox="0 0 760 264" width="100%" role="img" aria-label="Animated cross-section of a hole-pattern annular gas seal showing rotor, clearance, stator holes, and cell breathing"></svg>
      </div>
    </div>

    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Equiv. Cell Depth H_d</div><div class="stat-val" id="hp-anat-cd">—</div></div>
      <div class="stat-box"><div class="stat-label">Annular Area 2πRH</div><div class="stat-val" id="hp-anat-area">—</div></div>
      <div class="stat-box"><div class="stat-label">Est. Stator (nₛ, mₛ)</div><div class="stat-val" id="hp-anat-nsms">—</div></div>
      <div class="stat-box"><div class="stat-label">Active Cell Physics</div><div class="stat-val" id="hp-anat-role">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    3D cutaway adapted from ROSS's 3D rotor view (<code>rotor3d_shapes.js</code>) with recessed blind cavities and thin-foil honeycomb walls (radial clearance exaggerated for visibility). Toggle between <strong>Hole-Pattern</strong> (Childs &amp; Wade, γ ≈ 0.68) and <strong>Honeycomb</strong> (D'Souza &amp; Childs, γ ≈ 0.84), switch rotor cutaway modes to inspect the textured bore, or compare with the <strong>2D Section</strong> schematic.
  </figcaption>
</figure>
```

### Wall Shear & Friction Models (`HolePatternSolver.shear`, <button type="button" class="inline-code-ref" data-code-id="wall-shear" data-code-line="796">holepattern_seal.py:765–845</button>)

Both friction models use the **Fanning shear stress** $\class{sym-tau}{\tau} = \frac{1}{2}\class{sym-rho}{\rho} \class{sym-f}{f} \class{sym-ubulk}{U \mathbf{U}}$ with hydraulic diameter $2\class{sym-h}{H}$, wall-relative bulk speeds $\class{sym-us}{U_s} = \sqrt{\class{sym-u}{u}^2 + \class{sym-w}{w}^2}$ and $\class{sym-ur}{U_r} = \sqrt{\class{sym-u}{u}^2 + (\class{sym-w}{w} - \class{sym-r}{R}\class{sym-omega}{\omega})^2}$, and local Reynolds numbers $\class{sym-res}{\mathrm{Re}_s} = 2\class{sym-rho}{\rho} \class{sym-us}{U_s} \class{sym-h}{H}/\class{sym-mu}{\mu}$ and $\class{sym-rer}{\mathrm{Re}_r} = 2\class{sym-rho}{\rho} \class{sym-ur}{U_r} \class{sym-h}{H}/\class{sym-mu}{\mu}$:

$$
\begin{aligned}
\class{sym-taux}{\tau_x} &= \tfrac{1}{2}\class{sym-rho}{\rho} \class{sym-u}{u} \left(\class{term-shear-tx-stat}{\class{sym-alphas}{\alpha_s} \class{sym-us}{U_s} \class{sym-fs}{f_s}} + \class{term-shear-tx-rot}{\class{sym-ur}{U_r} \class{sym-fr}{f_r}}\right), \qquad
\class{sym-taut}{\tau_\theta} = \tfrac{1}{2}\class{sym-rho}{\rho} \left(\class{term-shear-tt-stat}{\class{sym-alphas}{\alpha_s} \class{sym-w}{w} \class{sym-us}{U_s} \class{sym-fs}{f_s}} + \class{term-shear-tt-rot}{(\class{sym-w}{w} - \class{sym-r}{R}\class{sym-omega}{\omega}) \class{sym-ur}{U_r} \class{sym-fr}{f_r}}\right), \\
\class{sym-taurt}{\tau_{r\theta}} &= \class{term-shear-trt}{\tfrac{1}{2}\class{sym-rho}{\rho} (\class{sym-w}{w} - \class{sym-r}{R}\class{sym-omega}{\omega}) \class{sym-ur}{U_r} \class{sym-fr}{f_r}},
\end{aligned}
$$

```{raw} html
<div class="eq-code-bar" id="eq-wall-shear">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="wall-shear" data-code-line="796">holepattern_seal.py:796–845 · shear()</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="blasius-lookup" data-code-line="298">holepattern_seal.py:298–361 · estimate_hole_pattern_blasius</button>
</div>
```

where $\class{sym-alphas}{\alpha_s}$ is `stator_friction_scale` (default `1.0`). When `friction_model=None` (<button type="button" class="inline-code-ref" data-code-id="blasius-lookup" data-code-line="2311">holepattern_seal.py:2305–2345</button>), ROSS selects `"blasius"` automatically if any Blasius pair or hole geometry (`hole_diameter`, `hole_depth`, `hole_area_ratio`) is provided, and `"moody"` otherwise.

- **Blasius (`friction_model="blasius"`, <button type="button" class="inline-code-ref" data-code-id="wall-shear" data-code-line="799">lines 799–812</button>):** Per-surface power laws $\class{sym-fs}{f_s} = \class{sym-ns}{n_s} \class{sym-res}{\mathrm{Re}_s}^{\class{sym-ms}{m_s}}$ and $\class{sym-fr}{f_r} = \class{sym-nr}{n_r} \class{sym-rer}{\mathrm{Re}_r}^{\class{sym-mr}{m_r}}$, matching Hirs / ISOTSEAL {cite}`childs2004rotordynamic`. The smooth rotor defaults to Yamada's correlation $(\class{sym-nr}{n_r}, \class{sym-mr}{m_r}) = (0.0586, -0.217)$ {cite}`yamada1962resistance`. When `stator_blasius` is omitted and hole geometry is given, `estimate_hole_pattern_blasius()` (<button type="button" class="inline-code-ref" data-code-id="blasius-lookup" data-code-line="298">holepattern_seal.py:179–361</button>) estimates $(\class{sym-ns}{n_s}, \class{sym-ms}{m_s})$ from five primary-source ASME textured-stator datasets (`BLASIUS_LITERATURE_DATA`, lines 32–92) {cite}`childs1985analysis,ha1992friction,dsouza2002comparison,childs2004rotordynamic,vannarsdall2014static`:
  1. Each dataset is evaluated in $\log \class{sym-fs}{f_s}$ at reference Reynolds numbers $\class{sym-re12}{\mathrm{Re}_1} = 10^4$ and $\class{sym-re12}{\mathrm{Re}_2} = 10^5$.
  2. $\log \class{sym-fs}{f_s}$ is interpolated with inverse-distance-squared weights over normalized dimensionless coordinates $(\class{sym-gamma}{\gamma},\; \log(\class{sym-hdepth}{h_d}/\class{sym-d}{d}),\; \log(\class{sym-h}{H}/\class{sym-d}{d}))$, avoiding the parameter-correlation overshoot of interpolating $(\class{sym-ns}{n_s}, \class{sym-ms}{m_s})$ directly.
  3. Effective $(\class{sym-ns}{n_s}, \class{sym-ms}{m_s})$ are recovered from the two interpolated $\log \class{sym-fs}{f_s}$ values. Out-of-range ratios are clamped to the tabulated bounds with a `UserWarning`.
  4. When measured or vendor leakage is known, `HolePatternSeal.from_leakage()` (<button type="button" class="inline-code-ref" data-code-id="from-leakage" data-code-line="2724">lines 2548–2733</button>) uses Brent's method on steady base-state solves (reusing one gas object) to scale $\class{sym-ns}{n_s}$ at fixed $\class{sym-ms}{m_s}$ until leakage matches.
- **Moody (`friction_model="moody"`, <button type="button" class="inline-code-ref" data-code-id="wall-shear" data-code-line="814">lines 814–844</button>):** Fanning Moody formula on both walls,

$$
\begin{aligned}
\class{sym-fr}{f_r} &= 0.001375\left[1 + \left(\class{term-moody-rough-r}{10^4 \frac{\class{sym-er}{e_r}}{\class{sym-h}{H}}} + \class{term-moody-visc-r}{\frac{5\cdot 10^5 \class{sym-mu}{\mu}}{\class{sym-rho}{\rho} \class{sym-h}{H} \class{sym-ur}{U_r}}}\right)^{1/3}\right], \\
\class{sym-fs}{f_s} &= 0.001375\left[1 + \left(\class{term-moody-rough-s}{10^4 \frac{\class{sym-es}{e_s}}{\class{sym-h}{H}}} + \class{term-moody-visc-s}{\frac{5\cdot 10^5 \class{sym-mu}{\mu}}{\class{sym-rho}{\rho} \class{sym-h}{H} \class{sym-us}{U_s}}}\right)^{1/3}\right],
\end{aligned}
$$

with `relative_roughness` $= \class{sym-er}{e_r} / \bar{H}$ on the rotor and `stator_relative_roughness` $= \class{sym-es}{e_s} / \bar{H}$ on the stator (referenced to the mean clearance $\bar{H} = \tfrac{1}{2}(H_{\text{in}} + H_{\text{out}})$ and evaluated at the local clearance $\class{sym-h}{H}$ as $e/\class{sym-h}{H}$ in both the steady flow and the perturbation).

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Wall Friction (<code>Blasius</code> vs. <code>Moody</code>) &amp; Literature Lookup Explorer</h3>
    <button type="button" class="pill-badge code-ref-btn" data-code-id="blasius-lookup" data-code-line="298">holepattern_seal.py:298–361, 796–845</button>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Literature geometry presets">
      <button class="preset-btn" type="button" data-fpreset="cw020">Childs &amp; Wade 0.20 mm</button>
      <button class="preset-btn" type="button" data-fpreset="cw010">Childs &amp; Wade 0.10 mm</button>
      <button class="preset-btn" type="button" data-fpreset="vc12">Vannarsdall &amp; Childs</button>
      <button class="preset-btn" type="button" data-fpreset="hc025">D'Souza Honeycomb 0.25 mm</button>
      <button class="preset-btn" type="button" data-fpreset="smooth">Smooth Stator (h_d = 0)</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Hole dia. d</span><strong id="hp-f-d-val">3.18 mm</strong></div><input id="hp-f-d" type="range" min="1.20" max="14.00" step="0.01" value="3.18" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Hole depth h_d</span><strong id="hp-f-hd-val">3.30 mm</strong></div><input id="hp-f-hd" type="range" min="0.00" max="4.50" step="0.01" value="3.30" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Area ratio γ</span><strong id="hp-f-gamma-val">0.684</strong></div><input id="hp-f-gamma" type="range" min="0.000" max="0.900" step="0.001" value="0.684" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance H</span><strong id="hp-f-cr-val">0.200 mm</strong></div><input id="hp-f-cr" type="range" min="0.080" max="0.600" step="0.001" value="0.200" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Stator scale αₛ</span><strong id="hp-f-scale-val">1.00×</strong></div><input id="hp-f-scale" type="range" min="0.25" max="2.50" step="0.05" value="1.00" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Moody eₛ / H</span><strong id="hp-f-er-val">0.000</strong></div><input id="hp-f-er" type="range" min="0.0" max="0.50" step="0.01" value="0.0" /></div>
    </div>
    <svg id="hp-fric-svg" viewBox="0 0 760 268" width="100%" role="img" aria-label="Log-log Fanning friction factor curves comparing literature datasets, interpolated Blasius stator law, Yamada rotor law, and Moody formula"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Stator nₛ (eff.)</div><div class="stat-val" id="hp-f-ns">—</div></div>
      <div class="stat-box"><div class="stat-label">Stator mₛ</div><div class="stat-val" id="hp-f-ms">—</div></div>
      <div class="stat-box"><div class="stat-label">fₛ (Re = 10⁴ → 10⁵)</div><div class="stat-val" id="hp-f-f45">—</div></div>
      <div class="stat-box"><div class="stat-label">Lookup Status</div><div class="stat-val" id="hp-f-status">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact browser port of <code>estimate_hole_pattern_blasius()</code> and <code>HolePatternSolver.shear()</code>. Notice how a smooth Moody stator (e<sub>s</sub>/H = 0) sits ~3–4× below textured hole-pattern friction—explaining why smooth-wall Moody overpredicts Childs &amp; Wade leakage by 1.62×. Drag any geometry slider beyond the five ASME datasets to see clamping activate.
  </figcaption>
</figure>
```

---

## 2. Gas Closures (`ross/seals/gas_model.py`)

The solver is written entirely against the `StateGas` interface in `ross/seals/gas_model.py`, so Sections 3 and 4 run identically for both ideal and real gases:

| Method | Returns |
|---|---|
| `point(p, T)` | `GasPoint` holding $\class{sym-rho}{\rho}, \class{sym-rhop}{(\partial\rho/\partial p)_T}, \class{sym-rhot}{(\partial\rho/\partial T)_p}, \class{sym-henth}{h}, \class{sym-cp}{c_p}, \class{sym-hp}{(\partial h/\partial p)_T}, \class{sym-mu}{\mu}, \class{sym-mup}{(\partial\mu/\partial p)_T}, \class{sym-mutp}{(\partial\mu/\partial T)_p}$ |
| `entropy(p, T)` | Specific entropy $\class{sym-s}{s}$ (only differences enter the equations) |
| `temperature_ph(p, h, guess)` | Temperature inversion at constant $(\class{sym-p}{p}, \class{sym-henth}{h})$ |
| `temperature_ps(p, s, guess)` | Temperature inversion at constant $(\class{sym-p}{p}, \class{sym-s}{s})$ |
| `widened(error)` | A gas object covering a wider $(\class{sym-p}{p}, \class{sym-temp}{T})$ domain, or re-raises `GasRangeError` |

`GasPoint` (<button type="button" class="inline-code-ref" data-code-id="gas-point" data-code-line="229">gas_model.py:229–280</button>) derives all thermodynamic slopes used by the bulk-flow and perturbation equations:

| Quantity | General Expression | Perfect-Gas Limit |
|---|---|---|
| `rho_p_s` | $\class{sym-rhops}{(\partial\rho/\partial p)_s} = \class{sym-a}{a}^{-2} = \class{sym-rhop}{\rho_p} - \class{sym-temp}{T} \class{sym-rhot}{\rho_T}^2 / (\class{sym-rho}{\rho}^2 \class{sym-cp}{c_p})$ | $1 / (\class{sym-gammagas}{\gamma} \class{sym-rgas}{R} \class{sym-temp}{T})$ |
| `sound_speed` | $\class{sym-a}{a} = (\class{sym-rhop}{\rho_p} - \class{sym-temp}{T} \class{sym-rhot}{\rho_T}^2 / (\class{sym-rho}{\rho}^2 \class{sym-cp}{c_p}))^{-1/2}$ | $\sqrt{\class{sym-gammagas}{\gamma} \class{sym-rgas}{R} \class{sym-temp}{T}}$ |
| `kappa_s` | $\class{sym-kappas}{1 / (\rho a^2)}$ | $1 / (\class{sym-gammagas}{\gamma} \class{sym-p}{p})$ |
| `p_rho`, `p_t` | $\class{sym-prho}{1 / \rho_p}$, $\class{sym-pt}{-\rho_T / \rho_p}$ | $\class{sym-rgas}{R} \class{sym-temp}{T}$, $\class{sym-rho}{\rho} \class{sym-rgas}{R}$ |
| `h_rho`, `h_t` | $\class{sym-hrho}{h_p / \rho_p}$, $\class{sym-ht}{c_p - h_p \rho_T / \rho_p}$ | $0$, $\class{sym-cp}{c_p}$ |
| `mu_rho`, `mu_t` | $\class{sym-murho}{\mu_p / \rho_p}$, $\class{sym-mut}{\class{sym-mutp}{\mu_T} - \class{sym-mup}{\mu_p} \class{sym-rhot}{\rho_T} / \class{sym-rhop}{\rho_p}}$ | $0$, $d\class{sym-mu}{\mu}/d\class{sym-temp}{T}$ |

### 2.1 `gas_model="ideal"`: `SutherlandGas`

Models a perfect gas ($\class{sym-p}{p} = \class{sym-rho}{\rho} \class{sym-rgas}{R} \class{sym-temp}{T}$, $\class{sym-rgas}{R} = 8314 / \class{sym-molarmass}{M}$, constant $\class{sym-gammagas}{\gamma}$) with Sutherland viscosity $\class{sym-mu}{\mu} = \class{sym-suthb}{b} \class{sym-temp}{T}^{3/2} / (\class{sym-suths}{S} + \class{sym-temp}{T})$ in closed form (<button type="button" class="inline-code-ref" data-code-id="gas-point" data-code-line="451">gas_model.py:451–495</button>). When `gas_composition` is supplied, $\class{sym-molarmass}{M}$ comes from the mixture, $\class{sym-gammagas}{\gamma = c_p/c_v}$ is evaluated at the real inlet state, and $(\class{sym-suthb}{b}, \class{sym-suths}{S})$ are fitted to the equation-of-state viscosity at inlet pressure over 260–380 K (`holepattern_seal.py:2412–2442`). For dense gases the fit can yield $\class{sym-suths}{S} < 0$, placing a pole at $\class{sym-temp}{T} = -\class{sym-suths}{S}$; states at or below it raise `GasRangeError` and fail that speed with a warning.

### 2.2 `gas_model="real"`: `TabulatedGas`

Queries the `ccp` equation of state (`ccp.config.EOS`: CoolProp HEOS {cite}`bell2014pure` or REFPROP {cite}`lemmon2018refprop`) on a **41 × 41 bicubic spline grid** without extrapolation (<button type="button" class="inline-code-ref" data-code-id="tabulated-gas" data-code-line="1064">gas_model.py:1064–1129</button>):

- **Sheared along the inlet isentrope:** Node $(i, j)$ sits at $(\class{sym-p}{p_i},\; \class{sym-tlo}{T_{\text{lo}}}(\class{sym-p}{p_i}) + \class{sym-dtband}{\Delta T_j})$, where the cold edge $\class{sym-tlo}{T_{\text{lo}}}(\class{sym-p}{p})$ tracks the inlet isentrope **5 K colder** and the uniform band $\class{sym-dtband}{\Delta T}$ clears the warmer of inlet and isenthalpic temperature by 25 K at the lowest pressure. A constant-$\class{sym-temp}{T}$ rectangular grid would drop far below the isentrope at high pressure and clip the saturation dome between nodes.
- **Imposed phase vs. free flash:** Mixture tables fill via `ccp.State` with imposed `"supercritical_gas"` phase (much faster and free of spurious two-phase splits); pure-fluid tables fill by free flash. All single-phase guards use free flashes.
- **Floor raising & widening:** An inlet that is not single-phase gas raises `ValueError` immediately. If the cold edge hits two-phase states before $0.9\,\class{sym-pout}{p_{\text{out}}}$, 12 bisections raise the table floor (`floor_raised=True`). During a solve, leaving the table on the hot/high-$\class{sym-p}{p}$ side triggers `widened()` up to 5 times (`_solve_base`, <button type="button" class="inline-code-ref" data-code-id="tabulated-gas" data-code-line="847">holepattern_seal.py:847–857</button>); leaving a raised floor fails that speed with NaN and a warning.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 3 · Real-Gas Sheared Spline Table &amp; Phase-Boundary Guard (<code>TabulatedGas</code>)</h3>
    <div class="seg-group" role="tablist" aria-label="Select methane table scenario">
      <button class="seg-btn active" data-gascase="raised" type="button">20 → 1 MPa (Floor Raised)</button>
      <button class="seg-btn" data-gascase="safe" type="button">20 → 10 MPa (Safe)</button>
      <button class="seg-btn" data-gascase="rect" type="button">Why Not Rectangular?</button>
    </div>
  </div>
  <div class="figure-body">
    <svg id="hp-gas-svg" viewBox="0 0 760 260" width="100%" role="img" aria-label="Methane temperature-pressure diagram showing the saturation curve, inlet isentrope, sheared 41x41 table band, and raised pressure floor"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">floor_raised</div><div class="stat-val" id="hp-gas-floor">—</div></div>
      <div class="stat-box"><div class="stat-label">Lowest Table p_min</div><div class="stat-val" id="hp-gas-pmin">—</div></div>
      <div class="stat-box"><div class="stat-label">Cold Edge T_lo(p)</div><div class="stat-val" id="hp-gas-edge">—</div></div>
      <div class="stat-box"><div class="stat-label">Single-Phase Guard</div><div class="stat-val" id="hp-gas-guard">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact HEOS methane curves (20 MPa, 300 K inlet). At <code>p_out = 1 MPa</code>, the 5 K colder isentrope meets the saturation curve near 2.92 MPa, so <code>TabulatedGas</code> automatically raises its floor to keep every spline cell strictly single-phase. Switch to <strong>Why Not Rectangular?</strong> to see why a constant-T cold edge cuts across the two-phase dome.
  </figcaption>
</figure>
```

---

## 3. From Thin-Film Control Volume to Steady Base Flow (Zeroth Order)

Both the steady base-flow solver (Section 3) and the whirling perturbation solver (Section 4) come from **the same four thin-film conservation laws** on an infinitesimal slice $(\class{sym-z}{dz} \times \class{sym-r}{R}\,d\class{sym-theta}{\theta})$ of the annular clearance film $\class{sym-hfilm}{h}(z, \theta, t) = \class{sym-h}{H} + \class{sym-h1}{h_1}(\theta, t)$, coupled at the stator bore to blind cells of equivalent depth $\class{sym-hd}{H_d} = \class{sym-gamma}{\gamma}\class{sym-hdepth}{h_d}$ {cite}`nelson1985rotordynamic,kleynhans1996,childs2004rotordynamic`:

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 4 · Differential Control Volume (<code>dz × R dθ</code>) &amp; the 4 Conservation Laws</h3>
    <div class="seg-group" role="tablist" aria-label="Select conservation law on control volume">
      <button class="seg-btn active" data-cv-law="mass" type="button">1. Mass</button>
      <button class="seg-btn" data-cv-law="axial" type="button">2. Axial Mom.</button>
      <button class="seg-btn" data-cv-law="circumf" type="button">3. Circumf. Mom.</button>
      <button class="seg-btn" data-cv-law="energy" type="button">4. Energy</button>
    </div>
  </div>
  <div class="figure-body">
    <svg id="hp-cv-svg" viewBox="0 0 760 284" width="100%" role="img" aria-label="3D isometric thin-film control volume slice dz by R d-theta with blind stator hole storage above and spinning rotor wall below"></svg>
    <div class="cv-breakdown" id="hp-cv-breakdown"></div>
  </div>
  <figcaption class="figure-caption">
    Click each conservation law to highlight the fluxes, pressure forces, wall shears, or shaft windage work acting on one <code>dz × R dθ</code> slice. Blind stator cells have impermeable side walls (zero axial or circumferential through-flow) and exchange mass vertically only when pressure changes in time (<code>∂ₜp ≠ 0</code>).
  </figcaption>
</figure>
```

Dividing the balance on the $(dz \times R\,d\theta)$ slice by its footprint area $R\,d\theta\,dz$ gives the four parent PDEs (with material derivative $\frac{D}{Dt} = \partial_t + \frac{w}{R}\partial_\theta + u\,\partial_z$ and specific total enthalpy $\class{sym-etot}{E} = \class{sym-henth}{h_{\text{enth}}} + \tfrac{1}{2}(\class{sym-u}{u}^2 + \class{sym-w}{w}^2)$):

$$
\begin{aligned}
\text{Mass:}\quad &\class{term-cv-mass-stor}{\partial_t(\class{sym-rho}{\rho}\,\class{sym-hfilm}{h}) + \class{sym-hd}{H_d}\class{sym-rho}{\rho}\class{sym-kappas}{\kappa_s}\,\partial_t \class{sym-p}{p}} + \class{term-cv-mass-circ}{\frac{1}{\class{sym-r}{R}}\partial_\theta(\class{sym-rho}{\rho}\,\class{sym-hfilm}{h}\,\class{sym-w}{w})} + \class{term-cv-mass-ax}{\partial_z(\class{sym-rho}{\rho}\,\class{sym-hfilm}{h}\,\class{sym-u}{u})} = 0, \\
\text{Axial mom.:}\quad &\class{term-cv-ax-acc}{\class{sym-rho}{\rho}\,\class{sym-hfilm}{h}\left(\partial_t \class{sym-u}{u} + \frac{\class{sym-w}{w}}{\class{sym-r}{R}}\partial_\theta \class{sym-u}{u} + \class{sym-u}{u}\,\partial_z \class{sym-u}{u}\right)} + \class{term-cv-ax-pres}{\class{sym-hfilm}{h}\,\partial_z \class{sym-p}{p}} + \class{term-cv-ax-shear}{\class{sym-taux}{\tau_x}} = 0, \\
\text{Circumf. mom.:}\quad &\class{term-cv-circ-acc}{\class{sym-rho}{\rho}\,\class{sym-hfilm}{h}\left(\partial_t \class{sym-w}{w} + \frac{\class{sym-w}{w}}{\class{sym-r}{R}}\partial_\theta \class{sym-w}{w} + \class{sym-u}{u}\,\partial_z \class{sym-w}{w}\right)} + \class{term-cv-circ-pres}{\frac{\class{sym-hfilm}{h}}{\class{sym-r}{R}}\partial_\theta \class{sym-p}{p}} + \class{term-cv-circ-shear}{\class{sym-taut}{\tau_\theta}} = 0, \\
\text{Total energy:}\quad &\class{term-cv-en-conv}{\class{sym-rho}{\rho}\,\class{sym-hfilm}{h}\left(\partial_t \class{sym-etot}{E} + \frac{\class{sym-w}{w}}{\class{sym-r}{R}}\partial_\theta \class{sym-etot}{E} + \class{sym-u}{u}\,\partial_z \class{sym-etot}{E}\right)} - \class{term-cv-en-pwork}{\class{sym-hfilm}{h}\,\partial_t \class{sym-p}{p}} + \class{term-cv-en-wind}{\class{sym-r}{R}\class{sym-omega}{\omega}\,\class{sym-taurt}{\tau_{r\theta}}} = 0.
\end{aligned}
$$

### 3.1 Centered Steady Base Flow (`_HolePatternFlow.base_rhs`, <button type="button" class="inline-code-ref" data-code-id="base-rhs" data-code-line="896">holepattern_seal.py:896–923</button>)

When the rotor is centered and steady ($\partial_t = 0$, $\partial_\theta = 0$, $h = \class{sym-h}{H_0}(\class{sym-z}{z}) = H_{\text{in}} + \class{sym-hprime}{H_0'}\class{sym-z}{z}$, prime $(\cdot)' \equiv d/dz$), continuity integrates to constant mass flow per unit circumference $\class{sym-qm}{q_m} = \class{sym-rho}{\rho}\class{sym-u}{u}\class{sym-h}{H_0}(\class{sym-z}{z})$ (local mass flux $\class{sym-g}{G}(\class{sym-z}{z}) = \class{sym-qm}{q_m} / \class{sym-h}{H_0}(\class{sym-z}{z})$). Choosing $(\class{sym-p}{p}, \class{sym-temp}{T}, \class{sym-w}{w})$ as the axial state variables and eliminating $u' = -(u/\rho)(\class{sym-rhop}{\rho_p} p' + \class{sym-rhot}{\rho_T} T') - u \class{sym-hprime}{H_0'} / \class{sym-h}{H_0}$ yields the coupled 1-D ODE system integrated over `nz` intervals by classical RK4 (`_integrate`, lines 925–975):

$$
\begin{aligned}
\class{term-s3-swirl-lhs}{\class{sym-w}{w}'} &= \class{term-s3-swirl-rhs}{-\frac{\class{sym-taut}{\tau_\theta}}{\class{sym-qm}{q_m}}}, \\
\class{term-s3-ax-lhs}{\left(1 - \class{sym-u}{u}^2 \class{sym-rhop}{\rho_p}\right) \class{sym-p}{p}' - \class{sym-u}{u}^2 \class{sym-rhot}{\rho_T}\, \class{sym-temp}{T}'} &= \class{term-s3-ax-rhs}{-\frac{\class{sym-taux}{\tau_x}}{\class{sym-h}{H_0}}} + \class{sym-rho}{\rho}\class{sym-u}{u}^2 \frac{\class{sym-hprime}{H_0'}}{\class{sym-h}{H_0}}, \\
\class{term-s3-en-lhs}{\left(\class{sym-hp}{h_p} - \frac{\class{sym-u}{u}^2 \class{sym-rhop}{\rho_p}}{\class{sym-rho}{\rho}}\right) \class{sym-p}{p}' + \left(\class{sym-cp}{c_p} - \frac{\class{sym-u}{u}^2 \class{sym-rhot}{\rho_T}}{\class{sym-rho}{\rho}}\right) \class{sym-temp}{T}'} &= \class{term-s3-en-rhs}{-\frac{\class{sym-r}{R}\class{sym-omega}{\omega}\,\class{sym-taurt}{\tau_{r\theta}}}{\class{sym-qm}{q_m}} - \class{sym-w}{w}\class{sym-w}{w}'} + \class{sym-u}{u}^2 \frac{\class{sym-hprime}{H_0'}}{\class{sym-h}{H_0}}.
\end{aligned}
$$

```{raw} html
<div class="eq-code-bar" id="eq-base-rhs">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="base-rhs" data-code-line="911">holepattern_seal.py:896–923 · base_rhs &amp; taper</button>
</div>
```

When clearance is uniform ($\class{sym-hprime}{H_0'} = 0$, $\class{sym-qm}{q_m} = \class{sym-h}{H}\class{sym-g}{G}$), the area-change terms vanish. For convergent taper ($H_{\text{in}} > H_{\text{out}}$, $\class{sym-hprime}{H_0'} < 0$), the area-change acceleration carries higher pressure further along the land and increases static Lomakin direct stiffness $\class{sym-kxx}{K(0)}$ {cite}`nelson1985rotordynamic`. The walls are adiabatic; the spinning rotor does windage work $-\class{sym-r}{R}\class{sym-omega}{\omega}\class{sym-taurt}{\tau_{r\theta}}/\class{sym-qm}{q_m}$ per unit mass on the gas (positive whenever $\class{sym-w}{w} < \class{sym-r}{R}\class{sym-omega}{\omega}$, because $\class{sym-taurt}{\tau_{r\theta}} \propto \class{sym-w}{w} - \class{sym-r}{R}\class{sym-omega}{\omega} < 0$). Notice that all thermodynamic subscripts in Section 3 ($\class{sym-rhop}{\rho_p}, \class{sym-rhot}{\rho_T}, \class{sym-hp}{h_p}, \class{sym-cp}{c_p}$) are partial derivatives with respect to **$(p, T)$**, matching the RK4 state vector $(p, T, w)$.

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: from the 4 control-volume laws to the (p', T', w') RK4 system &amp; Mach-1 choking</span><button type="button" class="pill-badge code-ref-btn" data-code-id="base-rhs" data-code-line="914">holepattern_seal.py:896–923</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Drop unsteady and circumferential derivatives ($\partial_t = 0, \partial_\theta = 0, \class{sym-hfilm}{h} = \class{sym-h}{H}$)</div>
  <p>With $\partial_t = \partial_\theta = 0$ and constant $\class{sym-h}{H}$, blind-cell storage $\class{sym-hd}{H_d} \class{sym-rho}{\rho} \class{sym-kappas}{\kappa_s} \partial_t \class{sym-p}{p}$ vanishes identically, mass conservation reduces to $(\class{sym-h}{H}\class{sym-rho}{\rho} \class{sym-u}{u})' = 0 \implies \class{sym-rho}{\rho} \class{sym-u}{u} = \class{sym-g}{G} = \text{const}$, and the remaining three balances divide by $\class{sym-h}{H}$ to give:</p>

$$
\class{term-d3-swirl}{\class{sym-g}{G} \class{sym-w}{w}' = -\frac{\class{sym-taut}{\tau_\theta}}{\class{sym-h}{H}}}, \qquad \class{term-d3-axial}{\class{sym-g}{G} \class{sym-u}{u}' + \class{sym-p}{p}' = -\frac{\class{sym-taux}{\tau_x}}{\class{sym-h}{H}}}, \qquad \class{term-d3-energy}{\class{sym-g}{G}\left(\class{sym-henth}{h_{\text{enth}}}' + \class{sym-u}{u} \class{sym-u}{u}' + \class{sym-w}{w} \class{sym-w}{w}'\right) = -\frac{\class{sym-r}{R}\class{sym-omega}{\omega}\class{sym-taurt}{\tau_{r\theta}}}{\class{sym-h}{H}}}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Eliminate $\class{sym-u}{u}'$ and $\class{sym-henth}{h_{\text{enth}}}'$ using the equation-of-state slopes of $(\class{sym-p}{p}, \class{sym-temp}{T})$</div>
  <p>Because density $\class{sym-rho}{\rho}(\class{sym-p}{p}, \class{sym-temp}{T})$ and static enthalpy $\class{sym-henth}{h_{\text{enth}}}(\class{sym-p}{p}, \class{sym-temp}{T})$ are queried from <code>GasPoint</code>, the chain rule along $\class{sym-z}{z}$ gives $\class{sym-rho}{\rho}' = \class{sym-rhop}{\rho_p} \class{sym-p}{p}' + \class{sym-rhot}{\rho_T} \class{sym-temp}{T}'$ and $\class{sym-henth}{h_{\text{enth}}}' = \class{sym-hp}{h_p} \class{sym-p}{p}' + \class{sym-cp}{c_p} \class{sym-temp}{T}'$. Differentiating $\class{sym-u}{u} = \class{sym-g}{G} / \class{sym-rho}{\rho}$ yields:</p>

$$
\class{sym-u}{u}' = -\frac{\class{sym-g}{G}}{\class{sym-rho}{\rho}^2}\class{sym-rho}{\rho}' = -\frac{\class{sym-u}{u}}{\class{sym-rho}{\rho}}\left(\class{sym-rhop}{\rho_p} \class{sym-p}{p}' + \class{sym-rhot}{\rho_T} \class{sym-temp}{T}'\right) \quad\Longrightarrow\quad \class{term-d3-gu}{\class{sym-g}{G} \class{sym-u}{u}' = -\class{sym-u}{u}^2\class{sym-rhop}{\rho_p}\,\class{sym-p}{p}' - \class{sym-u}{u}^2\class{sym-rhot}{\rho_T}\,\class{sym-temp}{T}'}, \qquad \class{term-d3-uu}{\class{sym-u}{u} \class{sym-u}{u}' = -\frac{\class{sym-u}{u}^2\class{sym-rhop}{\rho_p}}{\class{sym-rho}{\rho}}\class{sym-p}{p}' - \frac{\class{sym-u}{u}^2\class{sym-rhot}{\rho_T}}{\class{sym-rho}{\rho}}\class{sym-temp}{T}'}.
$$

  <p>Substituting $\class{sym-g}{G} \class{sym-u}{u}'$ into $\class{sym-g}{G} \class{sym-u}{u}' + \class{sym-p}{p}' = -\class{sym-taux}{\tau_x}/\class{sym-h}{H}$ and $\class{sym-henth}{h_{\text{enth}}}' + \class{sym-u}{u} \class{sym-u}{u}'$ into the energy balance directly produces the $2\times 2$ linear system for $(\class{sym-p}{p}', \class{sym-temp}{T}')$ in <code>base_rhs()</code>.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Why the $2\times 2$ determinant vanishes at sonic speed ($\class{sym-u}{u} = \class{sym-a}{a}$)</div>
  <p>Using the general thermodynamic identity $\class{sym-hp}{h_p} = \frac{1}{\class{sym-rho}{\rho}}\left(1 + \frac{\class{sym-temp}{T}\class{sym-rhot}{\rho_T}}{\class{sym-rho}{\rho}}\right)$, the $2\times 2$ matrix determinant <code>det = a11 * a22 - a12 * a21</code> simplifies to:</p>

$$
\class{sym-det}{\det} = (1 - \class{sym-u}{u}^2\class{sym-rhop}{\rho_p})\left(\class{sym-cp}{c_p} - \frac{\class{sym-u}{u}^2\class{sym-rhot}{\rho_T}}{\class{sym-rho}{\rho}}\right) + \class{sym-u}{u}^2\class{sym-rhot}{\rho_T}\left(\class{sym-hp}{h_p} - \frac{\class{sym-u}{u}^2\class{sym-rhop}{\rho_p}}{\class{sym-rho}{\rho}}\right) = \class{sym-cp}{c_p}\left[1 - \class{sym-u}{u}^2\left(\class{sym-rhop}{\rho_p} - \frac{\class{sym-temp}{T}\class{sym-rhot}{\rho_T}^2}{\class{sym-rho}{\rho}^2 \class{sym-cp}{c_p}}\right)\right] = \class{term-d3-sonic}{\class{sym-cp}{c_p}\left(1 - \frac{\class{sym-u}{u}^2}{\class{sym-a}{a}^2}\right)}.
$$

  <p>As axial Mach number $\class{sym-mz}{M_z} = \class{sym-u}{u}/\class{sym-a}{a} \to 1$, $\class{sym-det}{\det} \to 0$ and $(\class{sym-p}{p}', \class{sym-temp}{T}')$ become singular—the exact Fanno-flow sonic choking limit guarded by <code>CHOKED_MZ2_LIMIT = 0.98</code>.</p>
</div>

</div>
</details>

### 3.2 Entrance, Exit & Outlet-Pressure Search (<button type="button" class="inline-code-ref" data-code-id="entrance-exit" data-code-line="1099">holepattern_seal.py:1099–1185</button>, <button type="button" class="inline-code-ref" data-code-id="base-search" data-code-line="1382">1382–1440</button>)

```{raw} html
<div class="station-strip" aria-label="Axial pressure station sequence from inlet reservoir to outlet plenum">
  <div class="station-node" data-sym-tip="sym-pin"><strong>p_in, T_in</strong> · Upstream reservoir</div>
  <span class="station-arrow">→ isentropic accel. →</span>
  <div class="station-node" data-sym-tip="sym-p2"><strong>p₂, u₂</strong> · Trial throat (G = ρ₂u₂)</div>
  <span class="station-arrow">→ loss ξᵢ →</span>
  <div class="station-node" data-sym-tip="sym-p3"><strong>p₃ = p[0]</strong> · Land start</div>
  <span class="station-arrow">→ RK4 (nz steps) →</span>
  <div class="station-node" data-sym-tip="sym-p4"><strong>p₄ = p[nz]</strong> · Land end</div>
  <span class="station-arrow">→ loss ξₑ →</span>
  <div class="station-node" data-sym-tip="sym-p5"><strong>p₅ vs. p_out</strong> · Exit plane</div>
</div>
```

- **Entrance (`entrance`, <button type="button" class="inline-code-ref" data-code-id="entrance-exit" data-code-line="1114">lines 1099–1133</button>):** Gas accelerates isentropically from $(\class{sym-pin}{p_{\text{in}}}, \class{sym-pin}{T_{\text{in}}})$ to trial entrance pressure $\class{sym-p2}{p_2}$, fixing mass flux $\class{sym-g}{G} = \class{sym-rho}{\rho_2} \class{sym-u}{u_2}$, then loses $\class{sym-xii}{\xi_i} \class{sym-rho}{\rho_2} \class{sym-u}{u_2}^2 / 2$ of total pressure. `_isentropic_flux_pressure()` (lines 977–1097) solves $\class{sym-rho}{\rho}\sqrt{2(\class{sym-h0stag}{h_0} - \class{sym-henth}{h})} = \class{sym-g}{G}$ on the reduced-total-pressure isentrope for station 0 $(\class{sym-p3}{p_3}, \class{sym-temp}{T_3}, \class{sym-u}{u_3})$, keeping flow angle via $\class{sym-w}{w_3} = \class{sym-preswirl}{\text{preswirl}}\cdot \class{sym-r}{R}\class{sym-omega}{\omega}\,\class{sym-u}{u_3}/\class{sym-u}{u_2}$.
- **Exit (`exit_pressure`, <button type="button" class="inline-code-ref" data-code-id="entrance-exit" data-code-line="1148">lines 1135–1185</button>):** Station `nz` $(\class{sym-p4}{p_4}, \class{sym-temp}{T_4}, \class{sym-u}{u_4})$ stagnates isentropically using axial kinetic energy only ($\class{sym-h40}{h_{40}} = \class{sym-henth}{h_4} + \class{sym-u}{u_4}^2/2$), loses $\class{sym-xie}{\xi_e} \class{sym-rho}{\rho_4} \class{sym-u}{u_4}^2 / 2$ of total pressure, and yields the exit static pressure $\class{sym-p5}{p_5}$ that carries $\class{sym-rho}{\rho_4} \class{sym-u}{u_4}$ at that total pressure.
- **Search & choking (`base_state`, <button type="button" class="inline-code-ref" data-code-id="base-search" data-code-line="1385">lines 1289–1440</button>):** Starting from $\class{sym-p2}{p_2} = (1 - \class{sym-delta0}{\Delta_0})\,\class{sym-pin}{p_{\text{in}}}$ (where $\class{sym-delta0}{\Delta_0}$ is `first_step_size`), the search brackets $\class{sym-p5}{p_5} = \class{sym-pout}{p_{\text{out}}}$ and converges with `brentq`. A trial is flagged choked if $\class{sym-u}{u}^2/\class{sym-a}{a}^2 > 0.98$ (`CHOKED_MZ2_LIMIT`) at any RK4 stage (`"land"`) or if no subsonic entrance/exit state exists (`"entrance"`, `"exit"`). When trials choke before $\class{sym-p5}{p_5}$ reaches $\class{sym-pout}{p_{\text{out}}}$, bisection locates the smallest unchoked $\class{sym-p2}{p_2}$ to $4\times 10^{-16} \class{sym-pin}{p_{\text{in}}}$—making the choked solution independent of iteration history. With $\class{sym-xie}{\xi_e} > 0$, choking occurs in the exit relation while $\class{sym-u}{u_4} / \class{sym-a}{a_4} < 1$.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 5 · Interactive Base-Flow RK4 March &amp; Choking Explorer</h3>
    <div class="seg-group" role="tablist" aria-label="Select friction model for base flow">
      <button class="seg-btn active" data-bf-fric="blasius" type="button">friction_model="blasius"</button>
      <button class="seg-btn" data-bf-fric="moody" type="button">friction_model="moody"</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>p_out / p_in</span><strong id="hp-bf-pr-val">0.49</strong></div><input id="hp-bf-pr" type="range" min="0.12" max="0.88" step="0.01" value="0.49" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance H</span><strong id="hp-bf-cr-val">0.21 mm</strong></div><input id="hp-bf-cr" type="range" min="0.10" max="0.40" step="0.01" value="0.21" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Inlet preswirl</span><strong id="hp-bf-pre-val">0.60</strong></div><input id="hp-bf-pre" type="range" min="-0.20" max="1.00" step="0.02" value="0.60" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Stator scale αₛ</span><strong id="hp-bf-scale-val">1.00×</strong></div><input id="hp-bf-scale" type="range" min="0.25" max="2.50" step="0.05" value="1.00" /></div>
    </div>
    <svg id="hp-base-svg" viewBox="0 0 760 262" width="100%" role="img" aria-label="Axial pressure distribution, Mach number, and swirl velocity ratio along a hole-pattern seal"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Leakage ṁ</div><div class="stat-val" id="hp-bf-leak">—</div></div>
      <div class="stat-box"><div class="stat-label">Flow Regime</div><div class="stat-val" id="hp-bf-regime">—</div></div>
      <div class="stat-box"><div class="stat-label">Exit Mach &amp; ΔT</div><div class="stat-val" id="hp-bf-mach">—</div></div>
      <div class="stat-box"><div class="stat-label">p₂ / p₅ (bar)</div><div class="stat-val" id="hp-bf-p25">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Live browser RK4 integration + Brent/bisection outlet search on the Childs &amp; Wade 70 bar air seal (20 200 rpm). Lower <code>p_out / p_in</code> below <code>0.20</code> to watch exit choking lock the upstream profile (red dots) while <code>p₅ &gt; p_out</code>. Toggle <code>blasius</code> vs. <code>moody</code> to see stator friction cut leakage from 0.66 to 0.41 kg/s and pull down swirl along the land.
  </figcaption>
</figure>
```

---

## 4. First Order: Linearized Perturbation, Two-Point Superposition & Dynamic Coefficients

Now let the rotor center whirl off-axis by a small orbit $(\class{sym-ex}{e_x}, \class{sym-ey}{e_y})$ at whirl frequency $\class{sym-bigomega}{\Omega}$, perturbing the clearance around $H$ as $\class{sym-h1}{h_1}(\theta, t) = -e_x\cos\theta - e_y\sin\theta$ and every flow variable around its Section 3 base profile as $f(z, \theta, t) = f_0(z) + f_1(z, \theta, t)$.

**Why the thermodynamic subscripts switch from $(p, T)$ to $(\rho, T)$:** Section 4 chooses the perturbation state vector $\class{sym-xvec}{X} = (\class{sym-rho1}{\rho_1}, \class{sym-t1}{T_1}, \class{sym-u1}{u_1}, \class{sym-w1}{w_1})$ (density rather than pressure, matching Kleynhans & Childs {cite}`kleynhans1996`). Therefore $p_1$, $E_1$, and $\mu_1$ are expanded using `GasPoint`'s **$(\rho, T)$ slopes** ($\class{sym-prho}{p_\rho}, \class{sym-pt}{p_T}, \class{sym-hrho}{h_\rho}, \class{sym-ht}{h_T}, \class{sym-murho}{\mu_\rho}, \class{sym-mut}{\mu_T}$):

$$
\class{sym-p1}{p_1} = \class{sym-prho}{p_\rho}\class{sym-rho1}{\rho_1} + \class{sym-pt}{p_T}\class{sym-t1}{T_1}, \qquad
\class{sym-e1}{E_1} = \class{sym-hrho}{h_\rho}\class{sym-rho1}{\rho_1} + \class{sym-ht}{h_T}\class{sym-t1}{T_1} + u_0\class{sym-u1}{u_1} + w_0\class{sym-w1}{w_1}, \qquad
\class{sym-mu1}{\mu_1} = \class{sym-murho}{\mu_\rho}\class{sym-rho1}{\rho_1} + \class{sym-mut}{\mu_T}\class{sym-t1}{T_1}.
$$

Linearizing the four control-volume equations of Figure 4 to first order in $(\cdot)_1$—with swirl-advection operator $\class{sym-dt}{D_t} \equiv \partial_t + (w_0/R)\partial_\theta$—yields four coupled linear PDEs (`_march`, <button type="button" class="inline-code-ref" data-code-id="perturbation-march" data-code-line="1609">holepattern_seal.py:1609–1719</button>):

$$
\begin{aligned}
&\class{term-s4-mass-stor}{\partial_t\left[\rho_0\left(\class{sym-h1}{h_1} + \class{sym-hd}{H_d} \class{sym-kappas}{\kappa_s} \class{sym-p1}{p_1}\right) + H\class{sym-rho1}{\rho_1}\right]}
 + \class{term-s4-mass-circ}{\frac{1}{R}\partial_\theta\left(w_0 H\class{sym-rho1}{\rho_1} + \rho_0 H \class{sym-w1}{w_1} + \rho_0 w_0 \class{sym-h1}{h_1}\right)} \\
&\qquad + \class{term-s4-mass-ax}{\partial_z\left(H u_0 \class{sym-rho1}{\rho_1} + H\rho_0 \class{sym-u1}{u_1} + \class{sym-g}{G} \class{sym-h1}{h_1}\right)} = 0, \\[3pt]
&\class{term-s4-en-conv}{\rho_0 H\,\class{sym-dt}{D_t} \class{sym-e1}{E_1} + \rho_0 u_0 H\,\partial_z \class{sym-e1}{E_1}}
 + \class{term-s4-en-base}{\class{sym-e0}{E_0}'\left(H u_0 \class{sym-rho1}{\rho_1} + \rho_0 H \class{sym-u1}{u_1} + \rho_0 u_0 \class{sym-h1}{h_1}\right)}
 - \class{term-s4-en-pwork}{H\,\partial_t \class{sym-p1}{p_1}} + \class{term-s4-en-wind}{R\omega\,\class{sym-taurt1}{\tau_{r\theta,1}}} = 0, \\[3pt]
&\class{term-s4-ax-conv}{\rho_0 H\left(\class{sym-dt}{D_t} \class{sym-u1}{u_1} + u_0 \class{sym-u1}{u_1}'\right) + u_0'\left(H u_0 \class{sym-rho1}{\rho_1} + H\rho_0 \class{sym-u1}{u_1} + \rho_0 u_0 \class{sym-h1}{h_1}\right)}
 + \class{term-s4-ax-pres}{H \class{sym-p1}{p_1}' + p_0' \class{sym-h1}{h_1}} + \class{term-s4-ax-shear}{\class{sym-taux1}{\tau_{x,1}}} = 0, \\[3pt]
&\class{term-s4-circ-conv}{\rho_0 H\left(\class{sym-dt}{D_t} \class{sym-w1}{w_1} + u_0 \class{sym-w1}{w_1}'\right) + w_0'\left(H u_0 \class{sym-rho1}{\rho_1} + H\rho_0 \class{sym-u1}{u_1} + \rho_0 u_0 \class{sym-h1}{h_1}\right)}
 + \class{term-s4-circ-pres}{\frac{H}{R}\partial_\theta \class{sym-p1}{p_1}} + \class{term-s4-circ-shear}{\class{sym-taut1}{\tau_{\theta,1}}} = 0.
\end{aligned}
$$

```{raw} html
<div class="eq-code-bar" id="eq-perturbation-pdes">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-march" data-code-line="1615">holepattern_seal.py:1609–1719 · 4×4 cof &amp; Heun _march</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-march" data-code-line="1514">holepattern_seal.py:1514–1537 · _shear_derivatives</button>
</div>
```

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: product-rule linearization of the 4 balances &amp; reduction to 4×4 axial ODEs</span><button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-march" data-code-line="1616">holepattern_seal.py:1514–1719</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Perturb products $(\class{sym-rho}{\rho} \class{sym-hfilm}{h})$, $(\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-u}{u})$, and $(\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-w}{w})$ to first order</div>
  <p>Substitute $\class{sym-hfilm}{h} = \class{sym-h}{H} + \class{sym-h1}{h_1}$, $\class{sym-rho}{\rho} = \class{sym-rho}{\rho_0} + \class{sym-rho1}{\rho_1}$, $\class{sym-u}{u} = \class{sym-u}{u_0} + \class{sym-u1}{u_1}$, $\class{sym-w}{w} = \class{sym-w}{w_0} + \class{sym-w1}{w_1}$, $\class{sym-p}{p} = \class{sym-p}{p_0} + \class{sym-p1}{p_1}$ into Figure 4's four parent PDEs, subtract the zeroth-order Section 3 base balance, and discard quadratic products like $\class{sym-rho1}{\rho_1} \class{sym-u1}{u_1}$:</p>

$$
\class{term-d4-rhoh}{(\class{sym-rho}{\rho} \class{sym-hfilm}{h})_1 = \class{sym-h}{H}\class{sym-rho1}{\rho_1} + \class{sym-rho}{\rho_0} \class{sym-h1}{h_1}}, \qquad
\class{term-d4-rhohu}{(\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-u}{u})_1 = \class{sym-h}{H} \class{sym-u}{u_0} \class{sym-rho1}{\rho_1} + \class{sym-h}{H}\class{sym-rho}{\rho_0} \class{sym-u1}{u_1} + \class{sym-g}{\underbrace{\rho_0 u_0}_{G}} \class{sym-h1}{h_1}}, \qquad
\class{term-d4-rhohw}{(\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-w}{w})_1 = \class{sym-w}{w_0} \class{sym-h}{H}\class{sym-rho1}{\rho_1} + \class{sym-rho}{\rho_0} \class{sym-h}{H} \class{sym-w1}{w_1} + \class{sym-rho}{\rho_0} \class{sym-w}{w_0} \class{sym-h1}{h_1}}.
$$

  <p>Notice how $(\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-u}{u})_1$ reappears identically inside all three convective equations—multiplying the base axial gradients $\class{sym-e0}{E_0}'$, $\class{sym-u}{u_0}'$, and $\class{sym-w}{w_0}'$—because perturbing $\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-u}{u}\,\partial_z f$ gives $(\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-u}{u})_0 \partial_z f_1 + (\class{sym-rho}{\rho} \class{sym-hfilm}{h} \class{sym-u}{u})_1 f_0'$.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Perturb pressure gradients and wall shear stresses</div>
  <p>In axial momentum, $(\class{sym-hfilm}{h}\,\partial_z \class{sym-p}{p})_1 = \class{sym-h}{H} \class{sym-p1}{p_1}' + \class{sym-p}{p_0}' \class{sym-h1}{h_1}$. In circumferential momentum, $\partial_\theta \class{sym-p}{p_0} = 0$ (axisymmetric base flow), so $(\frac{\class{sym-hfilm}{h}}{\class{sym-r}{R}}\partial_\theta \class{sym-p}{p})_1 = \frac{\class{sym-h}{H}}{\class{sym-r}{R}}\partial_\theta \class{sym-p1}{p_1}$. Each shear perturbation $\class{sym-tau1}{\tau_1}$ expands around the base state via station-local central differences (<code>_shear_derivatives</code>, <button type="button" class="inline-code-ref" data-code-id="perturbation-march" data-code-line="1514">lines 1514–1537</button>):</p>

$$
\class{sym-tau1}{\tau_1} = \class{term-d4-tauchain}{\frac{\partial\class{sym-tau}{\tau}}{\partial \class{sym-h}{H}}\class{sym-h1}{h_1} + \frac{\partial\class{sym-tau}{\tau}}{\partial\class{sym-rho}{\rho}}\class{sym-rho1}{\rho_1} + \frac{\partial\class{sym-tau}{\tau}}{\partial\class{sym-mu}{\mu}}\class{sym-mu1}{\mu_1} + \frac{\partial\class{sym-tau}{\tau}}{\partial \class{sym-u}{u}}\class{sym-u1}{u_1} + \frac{\partial\class{sym-tau}{\tau}}{\partial \class{sym-w}{w}}\class{sym-w1}{w_1}}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Separate $(\class{sym-theta}{\theta}, t)$ into 4 real harmonics so $\partial_t$ and $\partial_\theta$ become algebraic swaps</div>
  <p>For circular or planar rotor motion at frequency $\class{sym-bigomega}{\Omega}$, the first circumferential harmonic spans four real basis functions: $\cos\class{sym-theta}{\theta}\sin\class{sym-bigomega}{\Omega} t$, $\cos\class{sym-theta}{\theta}\cos\class{sym-bigomega}{\Omega} t$, $\sin\class{sym-theta}{\theta}\sin\class{sym-bigomega}{\Omega} t$, and $\sin\class{sym-theta}{\theta}\cos\class{sym-bigomega}{\Omega} t$. Differentiating in $t$ simply multiplies by $\pm\class{sym-bigomega}{\Omega}$ and swaps $\sin\class{sym-bigomega}{\Omega} t \leftrightarrow \cos\class{sym-bigomega}{\Omega} t$ (<code>i_t</code>, <code>sgn_t</code>), while differentiating in $\class{sym-theta}{\theta}$ swaps $\cos\class{sym-theta}{\theta} \leftrightarrow \sin\class{sym-theta}{\theta}$ (<code>i_th</code>, <code>sgn_th</code>). Only $\partial_z$ remains as a derivative, turning the 4 PDEs into $\class{sym-cof}{\mathbf{C}_{\text{of}}}(\class{sym-z}{z})\,\frac{d\class{sym-xvec}{X}}{d\class{sym-z}{z}} = \class{sym-rhs}{\mathbf{r}}(\class{sym-z}{z}, \class{sym-bigomega}{\Omega})$.</p>
</div>

</div>
</details>

At each station `i`, `_march()` (<button type="button" class="inline-code-ref" data-code-id="perturbation-march" data-code-line="1609">holepattern_seal.py:1539–1719</button>) evaluates the local base clearance $\class{sym-h}{H_0}(z_i)$ (retaining the taper derivatives $(\class{sym-h}{H_0} u_0)' = \class{sym-h}{H_0} u_0' + \class{sym-hprime}{H_0'} u_0$, $(\class{sym-h}{H_0} \rho_0)' = \class{sym-h}{H_0} \rho_0' + \class{sym-hprime}{H_0'} \rho_0$, and $(\rho_0 u_0)'$ in continuity while keeping cell storage $\class{sym-hd}{H_d}\class{sym-kappas}{\kappa_s}\partial_t \class{sym-p1}{p_1}$ unchanged), rearranges the axial derivatives into a compact **$4\times 4$ linear system** $\class{sym-cof}{\mathbf{C}_{\text{of}}}(i)\,\frac{d\class{sym-xvec}{X}}{d\class{sym-z}{z}} = \class{sym-rhs}{\mathbf{r}}(i, \class{sym-bigomega}{\Omega})$, and integrates from $\class{sym-z}{z}=0$ to $\class{sym-z}{z}=\class{sym-l}{L}$ with **Heun's method** across all whirl frequencies in one vectorized batch. The shear sensitivities $(\partial\class{sym-tau}{\tau}/\partial \class{sym-h}{H}, \partial\class{sym-tau}{\tau}/\partial\class{sym-rho}{\rho}, \partial\class{sym-tau}{\tau}/\partial\class{sym-mu}{\mu}, \partial\class{sym-tau}{\tau}/\partial \class{sym-u}{u}, \partial\class{sym-tau}{\tau}/\partial \class{sym-w}{w})$ are computed once per station at $\class{sym-h}{H_0}(z_i)$ by central differences (`_shear_derivatives`, <button type="button" class="inline-code-ref" data-code-id="perturbation-march" data-code-line="1514">lines 1514–1537</button>).

### Two-Point Boundary Relations (`_boundary_relations` & `forces`, <button type="button" class="inline-code-ref" data-code-id="superposition-coefs" data-code-line="1821">holepattern_seal.py:1721–1843</button>)

Because the perturbed entrance state varies along the mass-flux family $\class{sym-xvec}{X}(0) \propto (d\class{sym-rho}{\rho_3}/d\class{sym-u}{u_3},\; d\class{sym-temp}{T_3}/d\class{sym-u}{u_3},\; 1,\; d\class{sym-w}{w_3}/d\class{sym-u}{u_3})$, ROSS does not impose $\class{sym-xvec}{X}(0) = 0$:

1. **1 forced march:** $\class{sym-h1}{h_1} \ne 0$, $\class{sym-xvec}{X}(0) = 0$ → gives forced exit residual $\class{sym-m0}{\mathbf{m}_0}$ and force $\class{sym-f0}{\mathbf{f}_0}$.
2. **4 free marches:** $\class{sym-h1}{h_1} = 0$, unit amplitude on each of the 4 harmonic entrance modes → gives $4\times 4$ exit response $\class{sym-mfree}{\mathbf{M}_{\text{free}}}$ and forces $\class{sym-ffree}{\mathbf{f}_{1..4}}$.
3. **Exit superposition:** Solving $\class{sym-mfree}{\mathbf{M}_{\text{free}}}^T \class{sym-avec}{\mathbf{a}} = -\class{sym-m0}{\mathbf{m}_0}$ enforces the linearized quasi-steady exit condition ($\delta \class{sym-p5}{p_5} = 0$ unchoked, $\delta(\class{sym-u}{u_4}/\class{sym-a}{a_4}) = 0$ land-choked, or constant sonic exit flux ratio $\delta(\class{sym-rho}{\rho_4} \class{sym-u}{u_4} / \class{sym-gstar}{G^*}) = 0$ exit-choked), and the final force is $\class{sym-fvec}{\mathbf{f}} = \class{sym-f0}{\mathbf{f}_0} + \class{sym-avec}{\mathbf{a}}\cdot\class{sym-ffree}{\mathbf{f}_{1..4}}$.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 6 · Interactive 4×4 Station Matrix <code>cof</code> &amp; Two-Point Superposition</h3>
    <button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-march" data-code-line="1616">holepattern_seal.py:1609–1719, 1788–1843</button>
  </div>
  <div class="figure-body">
    <div class="matrix-layout">
      <div>
        <div id="hp-cof-grid" class="matrix-grid" aria-label="4 by 4 linearized station coefficient matrix"></div>
        <div class="legend-row">
          <span class="legend-item"><span class="legend-swatch" style="background: var(--surface-tint); border-color: var(--plot-blue)"></span> Continuity</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--warning-100); border-color: var(--plot-orange)"></span> Energy</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--info-100); border-color: var(--plot-cyan)"></span> Axial Mom.</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--danger-100); border-color: var(--plot-red)"></span> Circumf. Mom.</span>
        </div>
      </div>
      <div class="matrix-inspector" id="hp-cof-inspector">
        <h4>Click any cell to inspect</h4>
        <p><code>cof</code> multiplies <code>d(ρ₁, T₁, u₁, w₁)/dz</code> at every station inside <code>_march()</code>. Notice that <code>cof</code> depends <strong>only on the base flow</strong>—whirl frequency Ω and cell storage <code>H_d·κₛ·∂ₜp₁</code> enter exclusively through <code>rhs</code>, so all whirl frequencies and all 5 superposition marches share one station matrix.</p>
      </div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Every frequency solves <code>cof · dX/dz = rhs</code> across <code>nz</code> Heun steps for 1 forced + 4 free marches, then combines them with a 4×4 solve at <code>z = L</code> to satisfy the exit relation. Trapezoidal integration of <code>−p₁</code> and rotor shear perturbation <code>τ_rθ,1</code> over the rotor surface gives <code>(fx_sin, fx_cos, fy_sin, fy_cos)</code>.
  </figcaption>
</figure>
```

### Frequency-Dependent Coefficients & Why `mxx = 0` (`coefficients`, <button type="button" class="inline-code-ref" data-code-id="superposition-coefs" data-code-line="1845">holepattern_seal.py:1845–1878</button>)

At each tabulated `(speed ω, whirl frequency Ω)` point, ROSS stores the stiffness and damping directly at $\class{sym-bigomega}{\Omega}$:

$$
\begin{aligned}
\class{term-coef-kxx}{\class{sym-kxx}{k_{xx}} = \class{sym-kxx}{k_{yy}} = -\class{sym-fxcos}{f_{x,\cos}}(\class{sym-bigomega}{\Omega})}, &\qquad
\class{term-coef-kxy}{\class{sym-kxy}{k_{xy}} = -\class{sym-kxy}{k_{yx}} = \class{sym-fycos}{f_{y,\cos}}(\class{sym-bigomega}{\Omega})}, \\[4pt]
\class{term-coef-cxx}{\class{sym-cxx}{c_{xx}} = \class{sym-cxx}{c_{yy}} = \frac{\class{sym-fxsin}{f_{x,\sin}}(\class{sym-bigomega}{\Omega})}{\class{sym-bigomega}{\Omega}}}, &\qquad
\class{term-coef-cxy}{\class{sym-cxy}{c_{xy}} = -\class{sym-cxy}{c_{yx}} = -\frac{\class{sym-fysin}{f_{y,\sin}}(\class{sym-bigomega}{\Omega})}{\class{sym-bigomega}{\Omega}}},
\end{aligned}
$$

```{raw} html
<div class="eq-code-bar" id="eq-hp-coefficients">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="superposition-coefs" data-code-line="1862">holepattern_seal.py:1778–1878 · forces() &amp; coefficients()</button>
</div>
```

and sets all added-mass terms to zero (`mxx = myy = mxy = myx = 0.0`):

- **Why no mass terms:** Cell gas storage makes $\class{sym-kxx}{K(\Omega)}$ rise steeply with whirl frequency (from $0.41\text{ MN/m}$ at $\class{sym-bigomega}{\Omega} = 0$ to $35.9\text{ MN/m}$ at synchronous speed on the Childs & Wade 0.20 mm seal). Writing $\class{sym-kxx}{K(\Omega)} = K(0) - \class{sym-mvirt}{M}\class{sym-bigomega}{\Omega}^2$ produces a large negative virtual mass ($\class{sym-mvirt}{M} \approx -7.92\text{ kg}$). In modal analysis the rotor multiplies $\class{sym-mvirt}{M}$ by $\class{sym-lambda}{\lambda}^2$ instead of $-\class{sym-bigomega}{\Omega}^2$, which introduces spurious eigenvalues and can make the mass matrix indefinite. Storing $\class{sym-kxx}{K(\Omega)}$ and $\class{sym-cxx}{C(\Omega)}$ is exact at every grid point and matches `LabyrinthSeal`, so `HybridSeal` sums both stages cleanly.
- **Effective damping & crossover frequency:** Stability of a forward-whirling mode depends on the net tangential damping $\class{sym-ceff}{C_{\text{eff}}(\Omega)} = \class{sym-cxx}{C(\Omega)} - \class{sym-kxy}{k(\Omega)}/\class{sym-bigomega}{\Omega}$. Below the **crossover frequency** $\class{sym-fcross}{f_x}$ where $\class{sym-ceff}{C_{\text{eff}}}(2\pi \class{sym-fcross}{f_x}) = 0$, swirl-driven cross-coupling destabilizes the rotor; above $\class{sym-fcross}{f_x}$, direct damping dominates.
- **1-D vs. 2-D tables:** Without `frequency=`, the element builds a 1-D table over `speed` evaluated at $\class{sym-bigomega}{\Omega} = \class{sym-rexc}{r_e}\,\class{sym-omega}{\omega}$ (`excitation_ratio`). Frequency-dependent analyses (`run_freq_response`, `run_modal(..., matched_whirl=True)`) require passing `frequency=`. For $|\class{sym-bigomega}{\Omega}| < 10^{-9}\max(|\class{sym-omega}{\omega}|, 1)$, ROSS evaluates at that floor to obtain the smooth zero-frequency limit.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 7 · Interactive <code>K(Ω), k(Ω), C(Ω), C_eff(Ω)</code>, Childs &amp; Wade (2004) Validation &amp; Animated Whirl Forces</h3>
    <button class="copy-btn" id="hp-fq-play" type="button">⏸ Pause Orbit</button>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Childs and Wade validation presets">
      <button class="preset-btn" type="button" data-freq-preset="fig4_blasius">Childs &amp; Wade Fig. 4 (0.20 mm, Blasius)</button>
      <button class="preset-btn" type="button" data-freq-preset="fig6_blasius">Childs &amp; Wade Fig. 6 (0.10 mm, Blasius)</button>
      <button class="preset-btn" type="button" data-freq-preset="fig4_moody">Fig. 4 with Smooth Moody</button>
      <button class="preset-btn" type="button" data-freq-preset="smooth">Zero Cell Depth (Smooth Annular)</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Cell depth H_d</span><strong id="hp-fq-hd-val">2.26 mm</strong></div><input id="hp-fq-hd" type="range" min="0.00" max="4.00" step="0.01" value="2.26" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Inlet preswirl</span><strong id="hp-fq-pre-val">0.598</strong></div><input id="hp-fq-pre" type="range" min="0.000" max="0.800" step="0.002" value="0.598" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Whirl freq. Ω</span><strong id="hp-fq-hz-val">150 Hz</strong></div><input id="hp-fq-hz" type="range" min="15" max="300" step="5" value="150" /></div>
    </div>
    <svg id="hp-orbit-svg" viewBox="0 0 760 195" width="100%" role="img" aria-label="Animated whirling rotor orbit showing radial restoring force, cross-coupled follower force, and direct damping force"></svg>
    <svg id="hp-freq-svg" viewBox="0 0 760 228" width="100%" role="img" aria-label="Frequency-dependent direct stiffness, cross-coupled stiffness, direct damping, and effective damping compared with Childs and Wade 2004 measurements"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Leakage (Model vs Meas.)</div><div class="stat-val" id="hp-fq-leak">—</div></div>
      <div class="stat-box"><div class="stat-label">K(Ω) · C(Ω)</div><div class="stat-val" id="hp-fq-kc">—</div></div>
      <div class="stat-box"><div class="stat-label">C_eff(Ω)</div><div class="stat-val" id="hp-fq-ceff">—</div></div>
      <div class="stat-box"><div class="stat-label">Crossover Freq f_x</div><div class="stat-val" id="hp-fq-cross">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Full linearized Heun perturbation solver running live in the browser against digitized Childs &amp; Wade (2004) measurements (open circles). With Blasius hole-pattern friction on the 0.20 mm seal, leakage matches Table 5 within 1% (0.412 vs. 0.409 kg/s), <code>k</code> within 10%, <code>C</code> within 17%, and the <code>C_eff</code> crossover lands at 92 Hz vs. 95 Hz measured. Drag <strong>Whirl freq. Ω</strong> across 92 Hz to watch the net tangential force flip from destabilizing (red) to stabilizing (green), or click <strong>Zero Cell Depth</strong> to see K(Ω) collapse flat.
  </figcaption>
</figure>
```

---

## 5. Architecture & Code Map

`HolePatternSeal` separates user-facing element construction and unit conversion from the picklable solver and per-solve flow state:

```text
Element               (ross/element.py)
 └─ BearingElement    (ross/bearing_seal_element.py — 1-D/2-D K/C/M tables)
     └─ SealElement   (ross/bearing_seal_element.py — leakage & pressure plot)
         └─ HolePatternSeal   (ross/seals/holepattern_seal.py — API, from_leakage)
              ├─ .gas    : SutherlandGas | TabulatedGas  (ross/seals/gas_model.py)
              └─ .solver : HolePatternSolver (picklable across process pool)
                    └─ _HolePatternFlow → HolePatternBaseState + coefficients()
```

| Stage / Object | Key Methods & Responsibility | Source Lines |
|---|---|---|
| **Friction lookup** | `BLASIUS_LITERATURE_DATA`, `estimate_hole_pattern_blasius()` — $\log f_s$ IDW² lookup & clamping | <button type="button" class="inline-code-ref" data-code-id="blasius-lookup" data-code-line="298">holepattern_seal.py:298–361</button> |
| **Gas closures** | `GasPoint`, `SutherlandGas`, `TabulatedGas.from_composition()` — $(p, T) \leftrightarrow (\rho, T)$ slopes & sheared spline | <button type="button" class="inline-code-ref" data-code-id="gas-point" data-code-line="229">gas_model.py:229–495</button>, <button type="button" class="inline-code-ref" data-code-id="tabulated-gas" data-code-line="1064">1064–1129</button> |
| **Base-state & solver** | `HolePatternBaseState`, `HolePatternSolver` — `clearance_at`, `shear`, `_solve_base` widening | <button type="button" class="inline-code-ref" data-code-id="wall-shear" data-code-line="796">holepattern_seal.py:756–857</button> |
| **Steady RK4 & choke** | `_HolePatternFlow` — `base_rhs`, `entrance`, `exit_pressure`, `base_state` | <button type="button" class="inline-code-ref" data-code-id="base-rhs" data-code-line="896">holepattern_seal.py:896–923</button>, <button type="button" class="inline-code-ref" data-code-id="entrance-exit" data-code-line="1099">1099–1185</button>, <button type="button" class="inline-code-ref" data-code-id="base-search" data-code-line="1382">1382–1440</button> |
| **Perturbation & forces** | `_shear_derivatives`, `_march` (Heun), `_boundary_relations`, `forces`, `coefficients` | <button type="button" class="inline-code-ref" data-code-id="perturbation-march" data-code-line="1609">holepattern_seal.py:1514–1719</button>, <button type="button" class="inline-code-ref" data-code-id="superposition-coefs" data-code-line="1778">1778–1878</button> |
| **Element & calibration** | `HolePatternSeal.__init__` (taper & friction resolution) and `HolePatternSeal.from_leakage()` | <button type="button" class="inline-code-ref" data-code-id="blasius-lookup" data-code-line="2305">holepattern_seal.py:2305–2345</button>, <button type="button" class="inline-code-ref" data-code-id="from-leakage" data-code-line="2684">2684–2733</button> |

`seal.p[k]` stores `nz + 4` pressures $[\class{sym-pin}{p_{\text{in}}}, \class{sym-p2}{p_2}, \class{sym-p3}{p_0} \ldots \class{sym-p4}{p_{nz}}, \class{sym-p5}{p_5}]$ for `plot_pressure_distribution()`.

### Ideal vs. Real Dense-Gas Comparison

At high pressure, real-gas compressibility ($\class{sym-zcomp}{Z} < 1$) and viscosity alter both leakage and stiffness. On the 0.20 mm Childs & Wade geometry running pure methane from 20 to 10 MPa at 300 K (`preswirl=0.2`, 15 200 rpm, HEOS):

| `gas_model` | Leakage (kg/s) | $\class{sym-kxx}{k_{xx}}$ (MN/m) | $\class{sym-kxy}{k_{xy}}$ (MN/m) | $\class{sym-cxx}{c_{xx}}$ (kN·s/m) |
|---|---:|---:|---:|---:|
| `"ideal"` (`SutherlandGas`) | 0.9423 | 53.40 | 14.17 | 54.30 |
| `"real"` (`TabulatedGas`, HEOS) | 1.0904 | 64.10 | 14.31 | 55.79 |

---

## 6. Live Python Walkthrough (In Browser via Pyodide)

Edit the script below and click **▶ Run** (or press `Ctrl+Enter`) to run `HolePatternSeal`, automatic Blasius literature lookup, `HolePatternSeal.from_leakage()`, and a Blasius vs. Moody frequency sweep directly in your browser.

```{raw} html
<div class="py-runner" data-title="walkthrough_holepattern_seal.py">
  <textarea>import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ross.seals.holepattern_seal import HolePatternSeal
from ross.units import Q_

# Childs & Wade (2004) 0.20 mm hole-pattern seal (Fig. 4 conditions, air)
air = dict(molar_mass=28.97, gamma=1.4, sutherland_b=1.458e-6, sutherland_s=110.4)
common = dict(
    n=0,
    shaft_diameter=114.721e-3,
    radial_clearance=0.5 * (0.2115 + 0.2102) * 1e-3,
    axial_length=85.7e-3,
    inlet_pressure=70e5,
    outlet_pressure=0.49 * 70e5,
    inlet_temperature=292.21,
    speed=Q_([20200], "RPM"),
    preswirl=0.598,
    **air,
)
freqs_hz = np.arange(20.0, 301.0, 20.0)
omega_whirl = 2 * np.pi * freqs_hz

# 1. Blasius friction resolved automatically from hole geometry
seal_blasius = HolePatternSeal(
    **common,
    hole_diameter=3.18e-3,
    hole_depth=3.30e-3,
    hole_area_ratio=0.684,
    frequency=omega_whirl,
)

# 2. Same seal with smooth-wall Moody friction for comparison
seal_moody = HolePatternSeal(
    **common,
    cell_depth=3.30e-3 * 0.684,
    friction_model="moody",
    frequency=omega_whirl,
)

# 3. Calibrate stator friction to measured Table 5 leakage (0.409 kg/s)
seal_cal = HolePatternSeal.from_leakage(
    0.409,
    **common,
    hole_diameter=3.18e-3,
    hole_depth=3.30e-3,
    hole_area_ratio=0.684,
)

speed = Q_(20200, "RPM").to("rad/s").m
base = seal_blasius.solver.base_state(speed)
static = seal_blasius.solver.solve(speed, 0.0)
sync = seal_blasius.solver.solve(speed, speed)

print(
    f"Auto-resolved model : {seal_blasius.friction_model}, "
    f"stator_blasius = {tuple(round(v, 4) for v in seal_blasius.stator_blasius)}"
)
print(
    f"Base state (Blasius): leakage = {base.leakage:.4f} kg/s (Table 5: 0.409), "
    f"choked = {base.choked}, p2 = {base.p2 / 1e5:.2f} bar, p5 = {base.p5 / 1e5:.2f} bar"
)
print(f"Base state (Moody)  : leakage = {seal_moody.seal_leakage[0]:.4f} kg/s")
print(
    f"from_leakage(0.409) : stator_blasius = "
    f"{tuple(round(v, 4) for v in seal_cal.stator_blasius)}, "
    f"leakage = {seal_cal.seal_leakage[0]:.4f} kg/s"
)
print(
    f"Frequency effect    : K(0) = {static['kxx'] / 1e6:.2f} MN/m -> "
    f"K(omega) = {sync['kxx'] / 1e6:.2f} MN/m  "
    f"(apparent M = {(static['kxx'] - sync['kxx']) / speed**2:.2f} kg, "
    f"stored mxx = {sync['mxx']})"
)

# 4. Plot K(Omega), k(Omega), and effective damping Ceff(Omega)
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=("Direct K (MN/m)", "Cross-Coupled k (MN/m)", "Effective Damping Ceff (kN·s/m)"),
)
for label, s in [("Blasius (hole geometry)", seal_blasius), ("Moody (smooth stator)", seal_moody)]:
    kxx = np.asarray(s.kxx)[0] / 1e6
    kxy = np.asarray(s.kxy)[0] / 1e6
    ceff = (np.asarray(s.cxx)[0] - np.asarray(s.kxy)[0] / omega_whirl) / 1e3
    fig.add_trace(go.Scatter(x=freqs_hz, y=kxx, mode="lines+markers", name=label, legendgroup=label), row=1, col=1)
    fig.add_trace(go.Scatter(x=freqs_hz, y=kxy, mode="lines+markers", name=label, legendgroup=label, showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=freqs_hz, y=ceff, mode="lines+markers", name=label, legendgroup=label, showlegend=False), row=1, col=3)
fig.add_hline(y=0, line_dash="dot", row=1, col=3)
fig.update_xaxes(title_text="Whirl frequency (Hz)")
fig.update_layout(height=360, title="HolePatternSeal Frequency-Dependent Coefficients (Childs & Wade, 0.20 mm)")
fig.show()</textarea>
</div>
```

---

## 7. Changes from Earlier Versions & Limitations

### Fixes from earlier ROSS versions ([petrobras/ross#1475](https://github.com/petrobras/ross/issues/1475))

| Item | Resolution in Current Implementation |
|---|---|
| **D1–D5** | Circumferential pressure gradient carries $\class{sym-h}{H}/\class{sym-r}{R}$; exact Sutherland viscosity temperature derivative; station-local friction derivatives; complete rotor shear force perturbation; exact stator viscosity derivative. |
| **D6–D10** | Base flow conserves total enthalpy including swirl; entrance/exit relations converged with sonic limit located; choking is a deterministic limit; exit uses local total enthalpy; force integral includes station 0. |
| **M1–M3** | Two-point boundary superposition replaces initial-value march; cells act as gas storage ($\class{sym-hd}{H_d} \class{sym-kappas}{\kappa_s} \class{sym-p1}{p_1}$) rather than effective clearance; full linearized energy equation replaces frozen total enthalpy. |
| **M4** | Per-surface Fanning Blasius friction law, literature lookup (`estimate_hole_pattern_blasius`), leakage calibration (`from_leakage`), and corrected Moody stator factor (PR #1537). |
| **Convention** | Stored `kxx`, `kxy` are the stiffness at whirl frequency $\class{sym-bigomega}{\Omega}$ with zero mass terms (`mxx = 0`). |

### Limitations & Open Questions

- **Stator friction database:** `estimate_hole_pattern_blasius` interpolates five published textured-stator datasets in $\log \class{sym-fs}{f_s}$ space and clamps with a warning outside their dimensionless bounds. For untested hole patterns or clearances, pass explicit `stator_blasius=(ns, ms)` or calibrate against measured/vendor leakage with `HolePatternSeal.from_leakage()`.
- **Ideal-gas viscosity (M5):** The Sutherland fit at inlet pressure over 260–380 K can have a pole ($\class{sym-suths}{S} < 0$) for dense gases, and $\class{sym-gammagas}{\gamma = c_p/c_v}$ at the real inlet state governs the gap between `"ideal"` and `"real"` predictions.
- **Cell thermodynamics:** Cells are compressed isentropically ($\class{sym-kappas}{\kappa_s}$) and exchange gas at local total enthalpy; isothermal cell compression {cite}`kleynhans1996acoustic` gives lower stiffness and damping.
- **Exit recovery & near-choke band:** Only axial kinetic energy is recovered before the exit loss. Within roughly $10^{-3}$ of the choked $\class{sym-p5}{p_5}$, an unchoked seal switches to the sonic-exit perturbation row, causing a small step at the band edge.
- **Geometry & single-phase scope:** Linear axial clearance profiles (`inlet_clearance` to `outlet_clearance`) and single-phase gas only; nonlinear (e.g., stepped or parabolic) clearance profiles are not modeled. The raised floor (isentrope 5 K colder) is conservative, mixture guards sample the cold edge at pressure nodes, near-critical splines can lose thermodynamic stability, and HEOS viscosity fails at some cold, dense natural-gas states (REFPROP builds them).

---

## 8. References

```{bibliography}
:filter: docname in docnames
```

```{raw} html
<script src="../_static/ross-code-inspector.js"></script>
<script src="../_static/holepattern-seal.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
