# How the Fluid-Film Journal Bearing Solver Works

This walkthrough pairs the **thermo-elasto-hydrodynamic (TEHD) lubrication, mass-conserving cavitation, and frequency-dependent pad-condensation theory** of hydrodynamic journal bearings {cite}`safar1974,allaire1977,lund1964,dimond2011,wilkes2012,elrod1981,giacopini2010,woloszynski2015` with its **exact implementation** in `ross/bearings/fluid_film_bearing.py`, `ross/bearings/fluid_film/`, and `ross/bearings/film/`. How to construct and attach these elements to a rotor is covered in the [fluid-film bearings tutorial](../user_guide/tutorial_bearings_part_2); this page traces what `FluidFilmBearing` and its configuration subclasses (`PlainJournal`, `TiltingPad`, `EllipticalBearing`, …) compute between the bearing description and the coefficient table that `Rotor` consumes.

**Notation.** $\class{sym-r}{R}$ journal radius ($\class{sym-d}{D}/2$), $\class{sym-l}{L}$ pad axial length, $\class{sym-cb}{C_b}$ assembled radial clearance, $\class{sym-cp}{C_p} = \class{sym-cb}{C_b}/(1 - \class{sym-mp}{m_p})$ pad machined clearance, $\class{sym-mp}{m_p}$ preload, $\class{sym-tpad}{t}$ pad thickness, $\class{sym-beta}{\beta_k}$ pad arc, $\class{sym-offset}{\mathrm{offset}_k}$ pivot offset fraction, $\class{sym-thetale}{\theta_{\text{LE},k}}$ pad leading-edge angle, $\class{sym-thetap}{\theta_{p,k}}$ pivot angle from leading edge, $\class{sym-thetaang}{\theta}$ local pad angle, $\class{sym-thetag}{\theta_g} = \class{sym-thetale}{\theta_{\text{LE},k}} + \class{sym-thetaang}{\theta}$ global angle, $(\class{sym-xj}{x_j}, \class{sym-yj}{y_j})$ journal center position, $\class{sym-ecc}{\varepsilon}$ eccentricity ratio, $\class{sym-phiatt}{\phi}$ attitude angle from $-y$ toward $+x$, $\class{sym-delta}{\delta_k}$ pad tilt angle, $\class{sym-vk}{v_k}$ radial pivot deflection, $\class{sym-h}{h}$ local film thickness, $\class{sym-p}{p}$ gauge film pressure, $\class{sym-pcav}{p_{\text{cav}}}$ cavitation pressure, $\class{sym-thetaff}{\theta}$ Elrod–Adams liquid film fraction (distinct from angle $\class{sym-thetaang}{\theta}$), $\class{sym-temp}{T}$ lubricant temperature, $\class{sym-bigomega}{\Omega}$ rotor speed, $\class{sym-u}{U} = \class{sym-bigomega}{\Omega}\class{sym-r}{R}$ journal surface speed, $\class{sym-omega}{\omega}$ whirl frequency, $\class{sym-svar}{s}$ complex Laplace eigenvalue, $\class{sym-mu}{\mu}$ dynamic viscosity, $\class{sym-nu}{\nu}$ kinematic viscosity, $\class{sym-rho}{\rho}$ oil density, $\class{sym-gamma}{\Gamma}$ and $\class{sym-gfunc}{G}$ Safar–Szeri cross-film viscosity integrals, and $\class{sym-zmat}{Z_k(s)}, \class{sym-dmat}{D(s)}, \class{sym-kmat}{K(\omega)}, \class{sym-cmat}{C(\omega)}$ pad and condensed dynamic matrices.

```{raw} html
<div class="eq-hover-hint"><span>Hover any underlined symbol or equation term to inspect its meaning and units; click any <code>&lt;/&gt;</code> code citation to inspect the matching ROSS Python lines side by side (or open <strong>? Symbols &amp; Subscripts</strong> in the bottom-right corner).</span></div>
```

---

## 1. Physical Anatomy, Film Geometry & Coordinate Conventions

A **fluid-film journal bearing** supports a spinning rotor on a pressurized wedge of oil sheared into a converging radial gap between the journal (radius $\class{sym-r}{R}$, surface speed $\class{sym-u}{U} = \class{sym-bigomega}{\Omega}\class{sym-r}{R}$) and one or more stationary or pivoting **pads** (lands) lined with babbitt white metal:

1. **Fixed-geometry bearings** (`PlainJournal`, `PartialArcBearing`, `EllipticalBearing`, `OffsetHalvesBearing`, `MultiLobeBearing`, `PressureDamBearing`, or custom `FixedGeometryBearing`) hold their lands rigid in the housing. Oil sheared past the minimum film generates a hydrodynamic pressure lobe offset from the load line, producing both direct stiffness and cross-coupled stiffness ($k_{xy} \ne k_{yx}$) that can drive oil whirl at high speed.
2. **Tilting-pad bearings** (`TiltingPad`, supporting conventional flooded, leading-edge-groove, and spray-bar lubrication) mount each pad $k$ on a pivot at radius $\class{sym-rp}{r_P}$ so the pad tilts freely by $\class{sym-delta}{\delta_k}$ until its hydrodynamic pivot moment $\class{sym-mpiv}{M_k} = 0$. Because each pad aligns itself with the local film wedge, cross-coupled stiffness nearly vanishes, suppressing oil whirl while introducing genuine whirl-frequency dependence through pad inertia and pivot flexibility (Section 4).

**Coordinate and sign conventions (`FluidFilmBearingResults.operating_results`, <button type="button" class="inline-code-ref" data-code-id="operating-results" data-code-line="834">bearing_results.py:827–897</button>).** Journal displacements $(\class{sym-xj}{x_j}, \class{sym-yj}{y_j})$ lie along the bearing $+x$ and $+y$ axes (gravity acts along $-y$). Circumferential angles ($\class{sym-thetale}{\theta_{\text{LE},k}}$, `pivot_angle`) are measured counter-clockwise from $+x$ toward $+y$, matching the direction of journal rotation $\class{sym-bigomega}{\Omega}$. Pad $k$ spans arc $\class{sym-beta}{\beta_k}$ from leading edge $\class{sym-thetale}{\theta_{\text{LE},k}} = \text{pivot\_angle}_k - \class{sym-offset}{\mathrm{offset}_k}\,\class{sym-beta}{\beta_k}$ to trailing edge, with local pivot position $\class{sym-thetap}{\theta_{p,k}} = \class{sym-offset}{\mathrm{offset}_k}\,\class{sym-beta}{\beta_k}$. Positive pad tilt $\class{sym-delta}{\delta_k} > 0$ rotates the pad counter-clockwise in the direction of rotation—closing the trailing edge and opening the leading edge.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · Interactive 3D &amp; 2D Fluid-Film Journal Bearing Anatomy &amp; Oil-Wedge Explorer</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select 3D or 2D anatomy view">
        <button class="seg-btn active" data-ff-view="3d" type="button">3D Cutaway</button>
        <button class="seg-btn" data-ff-view="2d" type="button">2D Section</button>
        <button class="seg-btn" data-ff-view="both" type="button">Split (3D + 2D)</button>
      </div>
      <div class="seg-group" role="tablist" aria-label="Select operating animation mode">
        <button class="seg-btn active" data-ff-mode="steady" type="button">Steady Equilibrium</button>
        <button class="seg-btn" data-ff-mode="whirl" type="button">Whirling Orbit</button>
      </div>
      <button class="copy-btn" id="ff-anat-play" type="button">Pause</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Eccentricity ε</span><strong id="ff-anat-ecc-val">0.34</strong></div><input id="ff-anat-ecc" type="range" min="0.05" max="0.72" step="0.01" value="0.34" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Preload mₚ</span><strong id="ff-anat-mp-val">0.50</strong></div><input id="ff-anat-mp" type="range" min="0.00" max="0.65" step="0.05" value="0.50" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Pivot Offset</span><strong id="ff-anat-off-val">0.50</strong></div><input id="ff-anat-off" type="range" min="0.50" max="0.62" step="0.02" value="0.50" /></div>
    </div>

    <div class="seal3d-split">
      <div class="seal3d-toolbar">
        <div class="seal3d-toolbar-group">
          <span class="seal3d-label">Bearing:</span>
          <div class="seg-group" role="tablist" aria-label="Select bearing configuration">
            <button class="seg-btn active" data-brgtype="tilting_pad" type="button">TiltingPad (5-Pad)</button>
            <button class="seg-btn" data-brgtype="plain" type="button">PlainJournal (2-Groove)</button>
            <button class="seg-btn" data-brgtype="elliptical" type="button">EllipticalBearing</button>
          </div>
        </div>
        <div class="seal3d-toolbar-group">
          <span class="seal3d-label">Journal:</span>
          <div class="seg-group" role="tablist" aria-label="Select journal visibility">
            <button class="seg-btn active" data-ff3d-rotor="cut" type="button">Cutaway Shaft</button>
            <button class="seg-btn" data-ff3d-rotor="full" type="button">Full Shaft</button>
            <button class="seg-btn" data-ff3d-rotor="ghost" type="button">Ghost</button>
            <button class="seg-btn" data-ff3d-rotor="none" type="button">Bore Only</button>
          </div>
        </div>
        <div class="seal3d-toolbar-group">
          <span class="seal3d-label">Camera:</span>
          <button class="preset-btn" data-ff3d-cam="iso" type="button">3/4 Cutaway</button>
          <button class="preset-btn" data-ff3d-cam="wedge" type="button">Wedge Close-Up</button>
          <button class="preset-btn" data-ff3d-cam="axial" type="button">Axial End</button>
        </div>
      </div>

      <div id="ff-3d-panel">
        <div class="seal3d-stage" id="ff-3d-stage" role="img" aria-label="Interactive Three.js 3D cutaway model of a tilting-pad, plain cylindrical, or elliptical fluid-film journal bearing">
          <div class="seal3d-status" id="ff-3d-status">Loading 3D bearing geometry…</div>
          <div class="seal3d-hud">
            <div style="display:flex;gap:6px;flex-wrap:wrap;" id="ff-3d-legend">
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:#355d7a;"></span>Housing (#355D7A)</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:#c9c2a8;"></span>Babbitt Pad (#C9C2A8)</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>Hydrodynamic Pressure</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-cyan);"></span>Cavitated / Striated Film</span>
            </div>
            <span class="seal3d-chip">Drag: orbit · Scroll: zoom · Right-drag: pan</span>
          </div>
        </div>
      </div>

      <div id="ff-2d-panel" style="display:none;">
        <svg id="ff-anatomy-svg" viewBox="0 0 760 284" width="100%" role="img" aria-label="2D cross-section of fluid-film journal bearing showing coordinate frame, pads, pivots, film thickness wedge, and circumferential pressure profile"></svg>
      </div>
    </div>

    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Pad Clearance Cₚ</div><div class="stat-val" id="ff-anat-cp">—</div></div>
      <div class="stat-box"><div class="stat-label">Min Film h_min</div><div class="stat-val" id="ff-anat-hmin">—</div></div>
      <div class="stat-box"><div class="stat-label">Assembled Ratio C_b/R</div><div class="stat-val" id="ff-anat-cbr">—</div></div>
      <div class="stat-box"><div class="stat-label">Pad Kinematics</div><div class="stat-val" id="ff-anat-kin">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    3D cutaway matching ROSS's rotor viewer (<code>rotor3d_shapes.js</code> <code>tiltingPad</code>, housing <code>#355D7A</code>, babbitt <code>#C9C2A8</code>, steel pivots <code>#B4BCC4</code>, machined shaft <code>#9AA7B4</code>; front pad omitted in the 3D cutaway). Radial clearance and tilting-pad equilibrium angles (solved live from the 1-D hydrodynamic moment balance M<sub>k</sub>(δ<sub>k</sub>) = 0) are scaled together for visibility while true physical clearances (R = 50.8 mm, C<sub>b</sub> = 74.9 µm) appear in the readout strip. Switch bearing geometries or toggle <strong>Whirling Orbit</strong> to watch a smooth closed orbit around static equilibrium with synchronized 3D and 2D pad tilting.
  </figcaption>
</figure>
```

### Local Film Thickness Formula (`film_thickness_jit`, `_numba_kernels.py:2084–2118`)

At local angle $\class{sym-thetaang}{\theta}$ from the leading edge of pad $k$ (global angle $\class{sym-thetag}{\theta_g} = \class{sym-thetale}{\theta_{\text{LE},k}} + \class{sym-thetaang}{\theta}$), the solver evaluates the local film thickness $\class{sym-h}{h}$ by combining the machined pad clearance $\class{sym-cp}{C_p} = \class{sym-cb}{C_b}/(1 - \class{sym-mp}{m_p})$, journal eccentricity $(\class{sym-xj}{x_j}, \class{sym-yj}{y_j})$, preload offset, pad tilt $\class{sym-delta}{\delta_k}$, pivot deflection $\class{sym-vk}{v_k}$, and structural/thermal deformation $\class{sym-dhdef}{\Delta h_{\text{def}}}$:

$$
\class{sym-h}{h}(\class{sym-thetaang}{\theta})
= \class{term-film-ecc}{\class{sym-cp}{C_p} - \class{sym-xj}{x_j}\cos\class{sym-thetag}{\theta_g} - \class{sym-yj}{y_j}\sin\class{sym-thetag}{\theta_g}}
\class{term-film-preload}{- \left(\class{sym-cp}{C_p} - \class{sym-cb}{C_b}\right)\cos(\class{sym-thetaang}{\theta} - \class{sym-thetap}{\theta_{p,k}})}
\class{term-film-tilt}{- \left(\class{sym-r}{R} + \class{sym-cb}{C_b} + \class{sym-tpad}{t}\right)\class{sym-delta}{\delta_k}\sin(\class{sym-thetaang}{\theta} - \class{sym-thetap}{\theta_{p,k}})}
\class{term-film-def}{+ \class{sym-vk}{v_k}\cos(\class{sym-thetaang}{\theta} - \class{sym-thetap}{\theta_{p,k}}) + \class{sym-dhdef}{\Delta h_{\text{def}}}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-film-thickness">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="film-thickness" data-code-line="2083">_numba_kernels.py:2082–2118 · film_thickness_jit</button>
</div>
```

When a pressure-dam pocket or leading-/trailing-edge taper is present, `film_thickness_jit` adds the pocket depth and linear ramp profiles to $\class{sym-h}{h}$ before rebuilding the radial coordinates of the 3-D film and energy meshes (`film_thickness_rebuild_jit`). A trial tilt whose minimum film drops at or below `CLOSED_FILM * C_b` ($10^{-9}\class{sym-cb}{C_b}$) is rejected as a closed film so the flow-regime kernel never divides by a zero thickness.

---

## 2. Lubricant Laws & Turbulence Closures (`ross/bearings/film/lubricant.py`, `hydrodynamics.py`)

### 2.1 Viscosity, Density & Thermal Property Closures (`Lubricant`)

Every journal bearing resolves its `lubricant` argument through `_resolve_lubricant()` (<button type="button" class="inline-code-ref" data-code-id="resolve-lubricant" data-code-line="184">fluid_film_bearing.py:170–215</button>) into a `ross.bearings.film.lubricant.Lubricant`. Two viscosity-temperature laws pass through two table points $(\class{sym-temp}{T_1}, \class{sym-mu}{\mu_1})$ and $(\class{sym-temp}{T_2}, \class{sym-mu}{\mu_2})$:

| Interface (`lubricant.py`) | Role & Domain |
|---|---|
| `Lubricant.from_name(name, viscosity_model)` | Resolves a key of `ross.bearings.lubricants.lubricants_dict` (`"ISOVG32"`, `"ISOVG46"`, `"ISOVG68"`, `"SEAWATER"`, …). |
| `Lubricant.from_dict(data, viscosity_model)` | Builds from a SI dictionary; honors an embedded `"viscosity_model"` key if `viscosity_model=None`. |
| `Lubricant.from_datasheet(nu40, nu100, rho15)` | Fits 40 °C and 100 °C kinematic viscosities (ISO 3104) with Walther (default), API density linearized at 40 °C, and Cragoe $c_p, k$. |
| `viscosity(T)`, `density_at(T)`, `specific_heat_at(T)` | Evaluates $\class{sym-mu}{\mu}(\class{sym-temp}{T})$, linear $\class{sym-rho}{\rho}(\class{sym-temp}{T})$, and linear $\class{sym-cph}{c_p}(\class{sym-temp}{T})$ for scalar or array $\class{sym-temp}{T} > 0\text{ K}$. |

- **Exponential (`viscosity_model="exponential"`, default for a name or dict and the law of every result before ROSS 3.2):**

$$
\class{sym-mu}{\mu}(\class{sym-temp}{T}) = \class{term-visc-exp}{\class{sym-mu}{\mu_1}\exp\!\left[\class{sym-betaexp}{\beta_{\text{exp}}}(\class{sym-temp}{T} - \class{sym-temp}{T_1})\right]},
\qquad
\class{sym-betaexp}{\beta_{\text{exp}}} = \frac{\ln(\class{sym-mu}{\mu_2}/\class{sym-mu}{\mu_1})}{\class{sym-temp}{T_2} - \class{sym-temp}{T_1}}.
$$

- **Walther, ASTM D341 {cite}`astm_d341` (`viscosity_model="walther"`):** Requires kinematic viscosity above $0.3\text{ cSt}$ at both table points and fits $\class{sym-walta}{A, B}$ on $\class{sym-nu}{\nu_i} = \class{sym-mu}{\mu_i}/\class{sym-rho}{\rho}(\class{sym-temp}{T_i})$ in $\text{mm}^2/\text{s}$ ($\text{cSt}$) with $\class{sym-temp}{T}$ in $\text{K}$:

$$
\class{term-visc-walther}{\log_{10}\!\log_{10}(\class{sym-nu}{\nu} + 0.7) = \class{sym-walta}{A} - \class{sym-walta}{B}\log_{10}\class{sym-temp}{T}},
\qquad
\class{sym-mu}{\mu}(\class{sym-temp}{T}) = 10^{-6}\,\class{sym-nu}{\nu}(\class{sym-temp}{T})\,\class{sym-rho}{\rho}(\class{sym-temp}{T}).
$$

A `Lubricant` instance passed directly as `lubricant` (or a dict containing `"viscosity_model"`) keeps its own law; passing a conflicting `viscosity_model` emits a `UserWarning` and is ignored. Density and specific heat are linear in temperature about $\class{sym-temp}{T_1}$ (constant by default when $\class{sym-av}{a_v} = \class{sym-sc}{s_c} = 0$):

$$
\class{sym-rho}{\rho}(\class{sym-temp}{T}) = \class{term-prop-lin}{\class{sym-rho}{\rho_1}\!\left[1 - \class{sym-av}{a_v}(\class{sym-temp}{T} - \class{sym-temp}{T_1})\right]},
\qquad
\class{sym-cph}{c_p}(\class{sym-temp}{T}) = \class{term-prop-lin}{\class{sym-cph}{c_1} + \class{sym-sc}{s_c}(\class{sym-temp}{T} - \class{sym-temp}{T_1})}.
$$

The journal energy equation takes $\class{sym-rho}{\rho}$, $\class{sym-cph}{c_p}$, and $\class{sym-kcond}{k}$ as constants evaluated at `oil_supply_temperature`.

- **Oil datasheet constructor (`Lubricant.from_datasheet`, <button type="button" class="inline-code-ref" data-code-id="lubricant-laws" data-code-line="614">lubricant.py:607–640</button>):**
  - Density follows the lubricating-oil expansion form of API MPMS 11.1 {cite}`api_mpms_11_1`, linearized at $40\,^\circ\text{C}$ ($\Delta T = \class{sym-temp}{T} - 288.15\text{ K}$, $K_1 = 0.6278\text{ kg/(m}^3\text{ K)}$), staying within $0.3\%$ of the nonlinear curve across $15\text{–}120\,^\circ\text{C}$ (the form and $K_1$ have not been checked against a copy of the standard):

$$
\class{sym-rho}{\rho}(\class{sym-temp}{T}) = \class{term-api-rho}{\class{sym-rho15}{\rho_{15}}\exp\!\left[-\class{sym-a15}{a_{15}}\Delta T\left(1 + 0.8\,\class{sym-a15}{a_{15}}\Delta T\right)\right]},
\qquad
\class{sym-a15}{a_{15}} = \frac{0.6278}{\class{sym-rho15}{\rho_{15}}}.
$$

  - Specific heat and thermal conductivity follow Cragoe {cite}`cragoe1929` (equations 5 and 4 converted to SI and rounded, with $\class{sym-tc}{t_{\text{C}}}$ in $^\circ\text{C}$ and specific gravity $\class{sym-sgrav}{d} = \class{sym-rho15}{\rho_{15}}/999$; estimated accuracy $5\%$ and $10\%$):

$$
\class{sym-cph}{c_p} = \class{term-cragoe-cp}{\frac{1684 + 3.39\,\class{sym-tc}{t_{\text{C}}}}{\sqrt{\class{sym-sgrav}{d}}}},
\qquad
\class{sym-kcond}{k} = \class{term-cragoe-k}{\frac{0.1172\left(1 - 0.00054\,\class{sym-tc}{t_{\text{C}}}\right)}{\class{sym-sgrav}{d}}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-lubricant-laws">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="lubricant-laws" data-code-line="176">film/lubricant.py:147–324, 607–640 · viscosity, API &amp; Cragoe</button>
</div>
```

Between the $40\,^\circ\text{C}$ and $100\,^\circ\text{C}$ table points, the exponential fit lies $11\text{–}18\%$ above Walther, so a thermal solve with Walther runs a cooler film with lower power loss (for the 5-pad tilting-pad benchmark at $4000\text{ rpm}$ with `thermal_type="adiabatic"`, peak film temperature drops from $60.66\,^\circ\text{C}$ to $59.78\,^\circ\text{C}$ and power loss drops $7.1\%$ from $1763.6\text{ W}$ to $1639.0\text{ W}$). Outside the table points the sign reverses:

| $T$ (°C) | Exponential (mPa·s) | Walther (mPa·s) | exp / Walther − 1 | Datasheet 32/5.4 cSt (mPa·s) |
|---:|---:|---:|---:|---:|
| 20 | 50.80 | 76.11 | −33.3 % | 74.79 |
| 30 | 37.69 | 44.43 | −15.2 % | 43.57 |
| 40 | 27.97 | 27.97 | 0.0 % | 27.34 |
| 50 | 20.75 | 18.73 | +10.8 % | 18.23 |
| 60 | 15.40 | 13.20 | +16.7 % | 12.78 |
| 70 | 11.42 | 9.70 | +17.7 % | 9.34 |
| 80 | 8.48 | 7.39 | +14.7 % | 7.07 |
| 100 | 4.67 | 4.67 | 0.0 % | 4.41 |
| 120 | 2.57 | 3.21 | −20.1 % | 2.99 |

The specific heat of the `ISOVG32` table entry ($1948.8\text{ J/(kg·K)}$) matches Cragoe at $\class{sym-sgrav}{d} = 0.8718$ ($1948.8\text{ J/(kg·K)}$), and its conductivity ($0.13126\text{ W/(m·K)}$) differs from Cragoe ($0.13153\text{ W/(m·K)}$) by $0.2\%$, so the built-in table and the correlations are consistent rather than independent.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Lubricant Viscosity (<code>exponential</code> vs. <code>walther</code>) &amp; Datasheet Explorer</h3>
    <button type="button" class="pill-badge code-ref-btn" data-code-id="lubricant-laws" data-code-line="176">lubricant.py:147–640</button>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Lubricant presets">
      <button class="preset-btn" type="button" data-oilpreset="ISOVG32">ISOVG32 Table</button>
      <button class="preset-btn" type="button" data-oilpreset="ISOVG46">ISOVG46 Table</button>
      <button class="preset-btn" type="button" data-oilpreset="ISOVG68">ISOVG68 Table</button>
      <button class="preset-btn" type="button" data-oilpreset="datasheet">Datasheet 32 / 5.4 cSt</button>
      <button class="preset-btn" type="button" data-oilpreset="SEAWATER">SEAWATER (20–100 °C)</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>ν₄₀ (cSt)</span><strong id="ff-oil-nu40-val">32.0 cSt</strong></div><input id="ff-oil-nu40" type="range" min="10.0" max="100.0" step="0.5" value="32.0" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>ν₁₀₀ (cSt)</span><strong id="ff-oil-nu100-val">5.34 cSt</strong></div><input id="ff-oil-nu100" type="range" min="2.5" max="18.0" step="0.1" value="5.34" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>ρ₁₅ (kg/m³)</span><strong id="ff-oil-rho15-val">874 kg/m³</strong></div><input id="ff-oil-rho15" type="range" min="820" max="920" step="1" value="874" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Probe Temp T</span><strong id="ff-oil-temp-val">70 °C</strong></div><input id="ff-oil-temp" type="range" min="20" max="120" step="1" value="70" /></div>
    </div>
    <svg id="ff-lube-svg" viewBox="0 0 760 258" width="100%" role="img" aria-label="Log-scale dynamic viscosity and relative percentage gap between exponential and ASTM D341 Walther laws across 20 to 120 degrees Celsius"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label"><span style="text-transform:none">μ_exp(T)</span></div><div class="stat-val" id="ff-oil-muexp">—</div></div>
      <div class="stat-box"><div class="stat-label"><span style="text-transform:none">μ_Walther(T)</span></div><div class="stat-val" id="ff-oil-muwal">—</div></div>
      <div class="stat-box"><div class="stat-label">exp / Walther − 1</div><div class="stat-val" id="ff-oil-gap">—</div></div>
      <div class="stat-box"><div class="stat-label">API <span style="text-transform:none">ρ(40 °C)</span> · Cragoe <span style="text-transform:none">cₚ / k</span></div><div class="stat-val" id="ff-oil-props">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact browser port of <code>exponential_viscosity()</code>, <code>walther_viscosity()</code>, <code>api_density()</code>, and Cragoe's correlations. Both laws match identically at the two reference temperatures (green dots), but exponential stays up to +18% higher across typical bearing operating temperatures (50–80 °C) and drops sharply below Walther in cold starts (&lt; 30 °C).
  </figcaption>
</figure>
```

### 2.2 Turbulence Onset & Reichardt Eddy-Viscosity Law (`hydrodynamics.py:2332–2608`)

At every Reynolds node, `flow_regime_jit()` computes the radially averaged molecular viscosity $\bar{\mu}$ and local film Reynolds number $\mathrm{Re}_n = \class{sym-rho}{\rho}\class{sym-u}{U}\class{sym-h}{h}/\bar{\mu}$, recording each pad's peak $\class{sym-remax}{\mathrm{Re}_{\max}} = \max \mathrm{Re}_n$. `operating_results` reports $\class{sym-remax}{\mathrm{Re}_{\max}}$ alongside the nominal clearance Reynolds number $\class{sym-recb}{\mathrm{Re}_{C_b}} = \class{sym-rho}{\rho}\class{sym-u}{U}\class{sym-cb}{C_b}/\mu_{\text{sup}}$ and Taylor's vortex onset {cite}`taylor1923`:

$$
\class{sym-retaylor}{\mathrm{Re}_{\text{Taylor}}} = \class{term-re-taylor}{41.2\sqrt{\frac{\class{sym-r}{R}}{\class{sym-cb}{C_b}}}},
\qquad
\class{sym-sturb}{s_{\text{turb}}} = \class{term-turb-blend}{\begin{cases}
0, & \class{sym-remax}{\mathrm{Re}_{\max}} < \class{sym-relam}{\mathrm{Re}_{\text{lower}}} \\[4pt]
1 - \left(\dfrac{\class{sym-relam}{\mathrm{Re}_{\text{upper}}} - \class{sym-remax}{\mathrm{Re}_{\max}}}{\class{sym-relam}{\mathrm{Re}_{\text{upper}}} - \class{sym-relam}{\mathrm{Re}_{\text{lower}}}}\right)^{\alpha}, & \class{sym-relam}{\mathrm{Re}_{\text{lower}}} \le \class{sym-remax}{\mathrm{Re}_{\max}} < \class{sym-relam}{\mathrm{Re}_{\text{upper}}} \\[8pt]
1, & \class{sym-remax}{\mathrm{Re}_{\max}} \ge \class{sym-relam}{\mathrm{Re}_{\text{upper}}}
\end{cases}}
$$

Inside the 3-D cross-film grid, `effective_viscosity_jit()` adds Reichardt's wall eddy viscosity {cite}`reichardt1951` (using $\kappa = 0.4$, $\delta^+ = 10.7$, and wall distance $\class{sym-yplus}{y^+} = y_{\text{wall}}\sqrt{\tau_w \class{sym-rho}{\rho}} / \bar{\mu}$ measured from the closer of the pad or journal surface):

$$
\class{sym-mueff}{\mu_{\text{eff}}}(\class{sym-ycoord}{y}) = \class{term-reichardt}{\class{sym-mu}{\mu}(\class{sym-ycoord}{y})\left[1 + \class{sym-sturb}{s_{\text{turb}}}\,\kappa\left(\class{sym-yplus}{y^+} - \delta^+\tanh\frac{\class{sym-yplus}{y^+}}{\delta^+}\right)\right]}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-turbulence">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="turbulence-reichardt" data-code-line="2937">_numba_kernels.py:2936–2976, 3045–3089 · flow_regime &amp; Reichardt</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="turbulence-limits" data-code-line="262">fluid_film_bearing.py:218–273 · _turbulence_limits</button>
</div>
```

**Limit selection (`_turbulence_limits`, <button type="button" class="inline-code-ref" data-code-id="turbulence-limits" data-code-line="255">fluid_film_bearing.py:218–273</button>).** The defaults are `re_laminar=500` and `re_turbulent=None` (resolving to `1000`). Passing `re_laminar="taylor"` sets $\class{sym-relam}{\mathrm{Re}_{\text{lower}}} = \class{sym-retaylor}{\mathrm{Re}_{\text{Taylor}}}$ and, when `re_turbulent=None`, $\class{sym-relam}{\mathrm{Re}_{\text{upper}}} = 2\,\class{sym-retaylor}{\mathrm{Re}_{\text{Taylor}}}$. Two implementation choices are not part of Taylor's original criterion: the factor of $2$ for the fully turbulent bound, and comparing both limits against the local $\class{sym-remax}{\mathrm{Re}_{\max}}$ rather than a mean-clearance Reynolds number. Because a preloaded pad reaches local film thicknesses near $2\class{sym-cb}{C_b}$, $\class{sym-remax}{\mathrm{Re}_{\max}}$ exceeds $\class{sym-recb}{\mathrm{Re}_{C_b}}$ and triggers transition earlier on preloaded pads. An explicit numeric `re_turbulent` is always used as given.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 3 · Interactive Turbulence Onset (<code>Re_max</code> vs. <code>Re_Taylor</code>) &amp; Reichardt Cross-Film Profile</h3>
    <div class="seg-group" role="tablist" aria-label="Select turbulence onset rule">
      <button class="seg-btn active" data-turb-rule="num" type="button">re_laminar=500</button>
      <button class="seg-btn" data-turb-rule="taylor" type="button">re_laminar="taylor"</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Turbulence operating presets">
      <button class="preset-btn" type="button" data-tpreset="tpb3000">5-Pad TPB (3000 RPM, Laminar)</button>
      <button class="preset-btn" type="button" data-tpreset="turb300">Large 300 mm Journal (12 000 RPM)</button>
      <button class="preset-btn" type="button" data-tpreset="preload">Preloaded Pad (mₚ = 0.60, Early Onset)</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Rotor Speed Ω</span><strong id="ff-tb-rpm-val">12000 RPM</strong></div><input id="ff-tb-rpm" type="range" min="1500" max="16000" step="250" value="12000" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance C_b</span><strong id="ff-tb-cb-val">250 µm</strong></div><input id="ff-tb-cb" type="range" min="60" max="360" step="5" value="250" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Preload mₚ</span><strong id="ff-tb-mp-val">0.00</strong></div><input id="ff-tb-mp" type="range" min="0.00" max="0.65" step="0.05" value="0.00" /></div>
    </div>
    <svg id="ff-turb-svg" viewBox="0 0 760 256" width="100%" role="img" aria-label="Local film Reynolds number along the pad versus laminar and turbulent limits, and cross-film Reichardt effective viscosity profile"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Re_Cb / Re_max</div><div class="stat-val" id="ff-tb-re">—</div></div>
      <div class="stat-box"><div class="stat-label">Re_Taylor</div><div class="stat-val" id="ff-tb-tay">—</div></div>
      <div class="stat-box"><div class="stat-label">Regime · s_turb</div><div class="stat-val" id="ff-tb-sturb">—</div></div>
      <div class="stat-box"><div class="stat-label">Cross-Film <span style="text-transform:none">−μ·Γ / (1/12)</span></div><div class="stat-val" id="ff-tb-gam">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact browser port of <code>flow_regime_jit()</code>, <code>effective_viscosity_jit()</code>, and trapezoidal <code>gamma_g_node_jit()</code>. Raise <strong>Preload mₚ</strong> at fixed clearance C<sub>b</sub> to watch local Re<sub>max</sub> climb toward 2·Re<sub>Cb</sub> and trigger transition earlier; turbulent eddy viscosity thickens the core and shrinks the Poiseuille factor −Γ below its laminar value 1/(12μ), boosting load capacity and power loss.
  </figcaption>
</figure>
```

---

## 3. Thin-Film Control Volume, Generalized Reynolds, Cavitation & Solver Loops

Every equilibrium solve balances four physical laws on each pad's differential thin-film slice $(\class{sym-xcoord}{dx} \times \class{sym-zcoord}{dz} \times \class{sym-h}{h})$ and pad body {cite}`safar1974,allaire1977`:

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 4 · Differential Thin-Film Control Volume (<code>dx × dz × h</code>) &amp; Coupled Physical Balances</h3>
    <div class="seg-group" role="tablist" aria-label="Select thin-film physical balance">
      <button class="seg-btn active" data-cv-law="reynolds" type="button">1. Generalized Reynolds</button>
      <button class="seg-btn" data-cv-law="energy" type="button">2. Film &amp; Pad Energy</button>
      <button class="seg-btn" data-cv-law="tilt" type="button">3. Pad Tilt &amp; Pivot</button>
      <button class="seg-btn" data-cv-law="equil" type="button">4. Journal Equilibrium</button>
    </div>
  </div>
  <div class="figure-body">
    <svg id="ff-cv-svg" viewBox="0 0 760 286" width="100%" role="img" aria-label="3D isometric thin-film control volume between spinning journal and curved bearing pad with cross-film viscosity profile"></svg>
    <div class="cv-breakdown" id="ff-cv-breakdown"></div>
  </div>
  <figcaption class="figure-caption">
    Switch tabs to trace each physical balance from the parent thin-film element to its zeroth-order equilibrium routines (<code>pressure.py</code>, <code>thermal.py</code>, <code>hydrodynamics.py</code>) and first-order dynamic perturbations (<code>coefficients.py</code>, <code>padmatrices.py</code>).
  </figcaption>
</figure>
```

### 3.1 Generalized Reynolds Equation & Cross-Film Integrals (`pressure.py:160–600`)

Integrating cross-film momentum with a temperature- and turbulence-varying viscosity $\class{sym-mueff}{\mu_{\text{eff}}}(\class{sym-ycoord}{y})$ and imposing mass conservation across the film thickness $\class{sym-h}{h}(\class{sym-xcoord}{x}, \class{sym-zcoord}{z})$ yields the Safar–Szeri generalized Reynolds equation {cite}`safar1974`:

$$
\class{term-rey-poiseuille}{\frac{\partial}{\partial \class{sym-xcoord}{x}}\!\left(-\class{sym-h}{h}^3 \class{sym-gamma}{\Gamma}\frac{\partial \class{sym-p}{p}}{\partial \class{sym-xcoord}{x}}\right)
+ \frac{\partial}{\partial \class{sym-zcoord}{z}}\!\left(-\class{sym-h}{h}^3 \class{sym-gamma}{\Gamma}\frac{\partial \class{sym-p}{p}}{\partial \class{sym-zcoord}{z}}\right)}
= \class{term-rey-couette}{-\frac{\partial}{\partial \class{sym-xcoord}{x}}\!\left(\class{sym-u}{U}\,\class{sym-gfunc}{G}\,\class{sym-h}{h}\right)}
\class{term-rey-squeeze}{- \frac{\partial \class{sym-h}{h}}{\partial \class{sym-time}{t}}},
$$

where the cross-film viscosity integrals $\class{sym-gamma}{\Gamma}$ and $\class{sym-gfunc}{G}$ are evaluated at every Reynolds node by trapezoidal integration over the normalized cross-film coordinate $\class{sym-eta}{\eta} = \class{sym-ycoord}{y}/\class{sym-h}{h} \in [0, 1]$ (`gamma_g_node_jit`, <button type="button" class="inline-code-ref" data-code-id="gamma-g" data-code-line="252">_numba_kernels.py:226–286</button>):

$$
\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta}) = \int_0^{\class{sym-eta}{\eta}} \frac{d\eta'}{\class{sym-mueff}{\mu_{\text{eff}}}(\eta')}, \qquad
\class{sym-xi}{\xi_2}(\class{sym-eta}{\eta}) = \int_0^{\class{sym-eta}{\eta}} \frac{\eta'\,d\eta'}{\class{sym-mueff}{\mu_{\text{eff}}}(\eta')},
$$

$$
\class{sym-gfunc}{G} = \class{term-gg-couette}{\int_0^1 \frac{\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta})}{\class{sym-xi}{\xi_1}(1)}\,d\class{sym-eta}{\eta}}, \qquad
\class{sym-gamma}{\Gamma} = \class{term-gg-poiseuille}{\int_0^1 \left(\class{sym-xi}{\xi_2}(\class{sym-eta}{\eta}) - \frac{\class{sym-xi}{\xi_2}(1)}{\class{sym-xi}{\xi_1}(1)}\,\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta})\right) d\class{sym-eta}{\eta}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-reynolds">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="gamma-g" data-code-line="272">_numba_kernels.py:226–286 · gamma_g_node_jit</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="reynolds-press" data-code-line="671">pressure.py:269–292, 657–721 · element_press &amp; press</button>
</div>
```

Note the sign convention: because $\class{sym-xi}{\xi_2}(\class{sym-eta}{\eta}) \le \frac{\class{sym-xi}{\xi_2}(1)}{\class{sym-xi}{\xi_1}(1)}\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta})$ everywhere on $(0, 1)$, $\class{sym-gamma}{\Gamma} < 0$ and the Poiseuille diffusion coefficient $-\class{sym-h}{h}^3\class{sym-gamma}{\Gamma} > 0$. For a laminar isoviscous film ($\class{sym-mueff}{\mu_{\text{eff}}} = \class{sym-mu}{\mu}$), $\class{sym-gfunc}{G} = \tfrac{1}{2}$ and $\class{sym-gamma}{\Gamma} = -\frac{1}{12\class{sym-mu}{\mu}}$, recovering the classical Reynolds equation $\nabla\cdot(\frac{\class{sym-h}{h}^3}{12\class{sym-mu}{\mu}}\nabla\class{sym-p}{p}) = \frac{\class{sym-u}{U}}{2}\frac{\partial \class{sym-h}{h}}{\partial \class{sym-xcoord}{x}} + \frac{\partial \class{sym-h}{h}}{\partial \class{sym-time}{t}}$.

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: from cross-film shear balance to (Γ, G), Q4 element stiffness &amp; 360° short-bearing switch</span><button type="button" class="pill-badge code-ref-btn" data-code-id="gamma-g" data-code-line="252">_numba_kernels.py:226–286</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Integrate cross-film momentum twice under variable $\class{sym-mueff}{\mu_{\text{eff}}}(\class{sym-eta}{\eta})$</div>
  <p>Under the thin-film approximation, $\frac{\partial}{\partial \class{sym-ycoord}{y}}(\class{sym-mueff}{\mu_{\text{eff}}}\frac{\partial u_f}{\partial \class{sym-ycoord}{y}}) = \frac{\partial \class{sym-p}{p}}{\partial \class{sym-xcoord}{x}}$ with $u_f(0) = 0$ on the pad and $u_f(\class{sym-h}{h}) = \class{sym-u}{U}$ on the journal. Integrating twice over $\class{sym-eta}{\eta} = \class{sym-ycoord}{y}/\class{sym-h}{h}$ and imposing $u_f(1) = \class{sym-u}{U}$ expresses the circumferential velocity profile in terms of $\class{sym-xi}{\xi_1}$ and $\class{sym-xi}{\xi_2}$:</p>

$$
u_f(\class{sym-eta}{\eta}) = \class{term-d3-vel}{\class{sym-u}{U}\,\frac{\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta})}{\class{sym-xi}{\xi_1}(1)} + \class{sym-h}{h}^2\frac{\partial \class{sym-p}{p}}{\partial \class{sym-xcoord}{x}}\left(\class{sym-xi}{\xi_2}(\class{sym-eta}{\eta}) - \frac{\class{sym-xi}{\xi_2}(1)}{\class{sym-xi}{\xi_1}(1)}\,\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta})\right)}.
$$

  <p>The axial velocity $w_f(\class{sym-eta}{\eta})$ obeys the same Poiseuille term with $\partial \class{sym-p}{p}/\partial \class{sym-zcoord}{z}$ and zero Couette motion.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Integrate $u_f$ and $w_f$ across $\class{sym-eta}{\eta} \in [0, 1]$ and verify the laminar limit</div>
  <p>Volume flux per unit width is $q_x = \class{sym-h}{h}\int_0^1 u_f\,d\class{sym-eta}{\eta} = \class{sym-u}{U}\class{sym-gfunc}{G}\class{sym-h}{h} + \class{sym-h}{h}^3\class{sym-gamma}{\Gamma}\frac{\partial \class{sym-p}{p}}{\partial \class{sym-xcoord}{x}}$ and $q_z = \class{sym-h}{h}^3\class{sym-gamma}{\Gamma}\frac{\partial \class{sym-p}{p}}{\partial \class{sym-zcoord}{z}}$. When $\class{sym-mueff}{\mu_{\text{eff}}} = \class{sym-mu}{\mu}$ is constant across the film, $\class{sym-xi}{\xi_1}(\class{sym-eta}{\eta}) = \class{sym-eta}{\eta}/\class{sym-mu}{\mu}$ and $\class{sym-xi}{\xi_2}(\class{sym-eta}{\eta}) = \class{sym-eta}{\eta}^2/(2\class{sym-mu}{\mu})$, giving:</p>

$$
\class{term-d3-lam}{\class{sym-gfunc}{G} = \int_0^1 \class{sym-eta}{\eta}\,d\class{sym-eta}{\eta} = \frac{1}{2}, \qquad \class{sym-gamma}{\Gamma} = \frac{1}{\class{sym-mu}{\mu}}\int_0^1 \left(\frac{\class{sym-eta}{\eta}^2}{2} - \frac{\class{sym-eta}{\eta}}{2}\right)d\class{sym-eta}{\eta} = -\frac{1}{12\class{sym-mu}{\mu}}}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Assemble 4-node Q4 finite elements and the 360° short-bearing switch</div>
  <p><code>element_press()</code> (<button type="button" class="inline-code-ref" data-code-id="reynolds-press" data-code-line="269">pressure.py:269–292</button>) builds Allaire's closed-form 4×4 bilinear Q4 stiffness matrix on each $(\ell_e \times w_e)$ rectangle with $k_x = k_z = \class{sym-h}{h}_e^3\class{sym-gamma}{\Gamma}_e$ and source $q_e = \class{sym-u}{U}\class{sym-gfunc}{G}_e(\partial \class{sym-h}{h}/\partial \class{sym-xcoord}{x})_e$. When the first pad covers exactly $360^\circ$ ($|\class{sym-beta}{\beta_0} - 2\pi| < 10^{-6}$), the engine forces $k_x = 0$, switching to the short-bearing oil-seal model (which overpredicts finite-length $L/D = 1$ load capacity by roughly $2\times$—use $359.9^\circ$ for a finite-length full journal).</p>
</div>

</div>
</details>

### 3.2 Cavitation Models: Reynolds vs. Mass-Conserving Elrod–Adams (`pressure.py:553–1338`, `cavitation.py`)

The divergent clearance downstream of $\class{sym-hmin}{h_{\min}}$ cannot sustain pressures much below ambient: the oil ruptures into liquid streamers separated by gas and vapor. `cavitation_model` selects how the film solver handles rupture and reformation:

- **Reynolds model (`"reynolds"`, default).** During back substitution of the banded Q4 linear system (`banded.lu_solve_cavitating`), any nodal pressure falling below `cavitation_pressure` ($\class{sym-pcav}{p_{\text{cav}}}$) is clamped to $\class{sym-pcav}{p_{\text{cav}}}$—enforcing the Reynolds (Swift–Stieber) zero-gradient rupture condition {cite}`swift1932`—and the divergent clearance downstream of $\class{sym-hmin}{h_{\min}}$ is held at $\class{sym-pcav}{p_{\text{cav}}}$. Mass is not conserved across the cavitated zone, so a ruptured film never reforms inside the same pad.
- **Mass-conserving model (`"mass_conserving"`).** Each pad's film solves the Elrod–Adams equation {cite}`elrod1981` written as a linear complementarity problem (LCP) {cite}`giacopini2010` in gauge pressure $\class{sym-p}{p}$ and liquid film fraction $\class{sym-thetaff}{\theta} \in [0, 1]$:

$$
\class{sym-qflux}{\mathbf{q}} = \class{term-ea-flux}{-\class{sym-adiff}{A}\nabla \class{sym-p}{p} + \class{sym-ccou}{c}\,\class{sym-h}{h}\,\class{sym-thetaff}{\theta}\,\mathbf{e}_x},
\qquad
\class{term-ea-div}{\nabla\cdot\class{sym-qflux}{\mathbf{q}} = 0},
$$

$$
\class{term-ea-comp}{\class{sym-p}{p} \ge \class{sym-pcav}{p_{\text{cav}}}, \qquad \class{sym-thetaff}{\theta} \le 1, \qquad \left(\class{sym-p}{p} - \class{sym-pcav}{p_{\text{cav}}}\right)\left(1 - \class{sym-thetaff}{\theta}\right) = 0},
$$

```{raw} html
<div class="eq-code-bar" id="eq-elrod-adams">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="elrod-adams" data-code-line="415">film/cavitation.py:256–357, 415–450, 562–646 · Elrod–Adams LCP</button>
</div>
```

with $\class{sym-adiff}{A} = -\class{sym-h}{h}^3\class{sym-gamma}{\Gamma}$ and $\class{sym-ccou}{c} = \class{sym-u}{U}\class{sym-gfunc}{G}$ ($\class{sym-h}{h}^3/(12\class{sym-mu}{\mu})$ and $\class{sym-u}{U}/2$ for a laminar isoviscous film). Where $\class{sym-p}{p} > \class{sym-pcav}{p_{\text{cav}}}$, the film is full ($\class{sym-thetaff}{\theta} = 1$); inside a cavitated zone, $\class{sym-p}{p} = \class{sym-pcav}{p_{\text{cav}}}$ and striated oil crosses the pad at Couette flux $\class{sym-ccou}{c}\class{sym-h}{h}\class{sym-thetaff}{\theta}$. Both rupture and reformation—the Jakobsson–Floberg–Olsson (JFO) conditions {cite}`jakobsson1957,olsson1965`—emerge automatically from the discrete flux balance without tracking free boundaries.

**Discretization & Fischer–Burmeister Newton–Schur solver (<button type="button" class="inline-code-ref" data-code-id="elrod-adams" data-code-line="256">film/cavitation.py:256–656</button>).** `CavitationGrid` builds node-centered finite volumes on the Reynolds grid: central diffusion with face-averaged $\class{sym-adiff}{A}$ and first-order upwind Couette flux $(\class{sym-ccou}{c}\class{sym-h}{h})_f\class{sym-thetaff}{\theta_{\text{up}}}$ {cite}`ausas2007`—second-order accurate in the full film and first-order accurate in $\class{sym-thetaff}{\theta}$ inside cavitated zones. Following Woloszynski et al. {cite}`woloszynski2015`, `solve_elrod_adams()` writes the complementarity with the Fischer–Burmeister function $\class{sym-fbphi}{\phi}(\class{sym-avar}{a}, \class{sym-avar}{b}) = \class{sym-avar}{a} + \class{sym-avar}{b} - \sqrt{\class{sym-avar}{a}^2 + \class{sym-avar}{b}^2} = 0$ on $\class{sym-avar}{a} = (\class{sym-p}{p} - \class{sym-pcav}{p_{\text{cav}}})/\class{sym-pref}{p_{\text{ref}}}$ and $\class{sym-avar}{b} = 1 - \class{sym-thetaff}{\theta}$, eliminates the diagonal complementarity block node-by-node via a Schur reduction (one sparse `splu` factorization of size `n_free` per Newton step), and if the merit fails to decrease for `_WATCHDOG = 8` steps {cite}`chamberlain1982`, restores the best iterate and switches to primal-dual active-set (PDAS) semismooth Newton steps on $\min(\class{sym-avar}{a}, \class{sym-avar}{b}) = 0$ {cite}`hintermuller2002` (other algorithms in this family include {cite}`elrod1981,vijayaraghavan1989`).

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: finite-volume flux balance, Fischer–Burmeister complementarity &amp; Schur reduction</span><button type="button" class="pill-badge code-ref-btn" data-code-id="elrod-adams" data-code-line="426">cavitation.py:256–357, 415–450</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Assemble linear discrete flux operators $\mathbf{K}_p\class{sym-p}{p} + \mathbf{K}_\theta\class{sym-thetaff}{\theta} = 0$</div>
  <p>Across every internal face $f$ separating left node $L$ and right node $R$, `CavitationGrid.face_flux()` sums central pressure conductance $k_f = w_f\frac{\class{sym-adiff}{A}_L + \class{sym-adiff}{A}_R}{2\Delta_f}$ and upwind Couette transport $b_f = w_f\frac{(\class{sym-ccou}{c}\class{sym-h}{h})_L + (\class{sym-ccou}{c}\class{sym-h}{h})_R}{2}$:</p>

$$
\class{term-d3-fvflux}{q_f = k_f(\class{sym-p}{p}_L - \class{sym-p}{p}_R) + b_f\,\class{sym-thetaff}{\theta}_{\text{up}}}.
$$

  <p>Because each face flux enters one control volume and leaves its neighbor identically, interior fluxes telescope so total discrete boundary inflow equals outflow to machine precision ($\sim 10^{-15}$).</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Express complementarity smoothly via Fischer–Burmeister $\class{sym-fbphi}{\phi}(\class{sym-avar}{a}, \class{sym-avar}{b}) = 0$</div>
  <p>With dimensionless $\class{sym-avar}{a} = (\class{sym-p}{p} - \class{sym-pcav}{p_{\text{cav}}})/\class{sym-pref}{p_{\text{ref}}}$ and $\class{sym-avar}{b} = 1 - \class{sym-thetaff}{\theta}$, the function $\class{sym-fbphi}{\phi}(\class{sym-avar}{a}, \class{sym-avar}{b}) = \class{sym-avar}{a} + \class{sym-avar}{b} - \sqrt{\class{sym-avar}{a}^2 + \class{sym-avar}{b}^2}$ vanishes if and only if $\class{sym-avar}{a} \ge 0$, $\class{sym-avar}{b} \ge 0$, and $\class{sym-avar}{a}\class{sym-avar}{b} = 0$. Its generalized derivatives are $d_a = 1 - \class{sym-avar}{a}/\sqrt{\class{sym-avar}{a}^2 + \class{sym-avar}{b}^2}$ and $d_b = 1 - \class{sym-avar}{b}/\sqrt{\class{sym-avar}{a}^2 + \class{sym-avar}{b}^2}$ (taking $1 - 1/\sqrt{2}$ at the origin $a = b = 0$).</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Eliminate the $2 n_{\text{free}}$ system to one $n_{\text{free}}\times n_{\text{free}}$ Schur solve</div>
  <p>At each free node, every solution of the linearized complementarity equation $\class{sym-fbphi}{\phi} + d_a\,\delta\class{sym-avar}{a} + d_b\,\delta\class{sym-avar}{b} = 0$ is parameterized by a single scalar $\class{sym-tvar}{t_{\text{schur}}}$ (<code>_newton_step</code>, lines 426–449):</p>

$$
\class{term-d3-schur}{\begin{pmatrix}\delta\class{sym-avar}{a} \\ \delta\class{sym-avar}{b}\end{pmatrix}
= -\frac{\class{sym-fbphi}{\phi}}{d_a^2 + d_b^2}\begin{pmatrix}d_a \\ d_b\end{pmatrix}
+ \class{sym-tvar}{t_{\text{schur}}}\begin{pmatrix}d_b \\ -d_a\end{pmatrix}},
\qquad
\left(\tilde{\mathbf{K}}_p\operatorname{diag}(d_b) + \tilde{\mathbf{K}}_\theta\operatorname{diag}(d_a)\right)\class{sym-tvar}{\mathbf{t}_{\text{schur}}} = -\mathbf{r}_{\text{mass}} - \tilde{\mathbf{K}}_p\delta\class{sym-avar}{\mathbf{a}_0} + \tilde{\mathbf{K}}_\theta\delta\class{sym-avar}{\mathbf{b}_0}.
$$

  <p>Inside the full film ($d_a \approx 0, d_b \approx 1$), $\class{sym-tvar}{t_{\text{schur}}}$ acts as a pressure update; inside the cavitated zone ($d_a \approx 1, d_b \approx 0$), it acts as a film-fraction update—reducing each Newton step to a single sparse LU solve of size $n_{\text{free}}$.</p>
</div>

</div>
</details>

**Journal-engine behavior with `cavitation_model="mass_conserving"`:**

- **Flooded vs. starved inlets:** In `"regular_flooded"` operation, oil enters full ($\class{sym-thetaff}{\theta_{\text{in}}} = 1$). Under `"starved_condition_even"`, the film onset stays at the leading edge and the solver iterates each pad's inlet film fraction $\class{sym-thetaff}{\theta_{\text{in}}}$ until its net leading-edge draw (Couette inflow minus pressure backflow) matches the available oil (`oil_flow_v / n_pads` plus hot-oil carry-over); a pad that draws less floods ($\class{sym-thetaff}{\theta_{\text{in}}} = 1$) and spills the rest.
- **Exact boundary flows:** Pad inlet, trailing-edge, and side-leakage flows come directly from the finite-volume boundary fluxes (including half-width edge strips), so a starved bearing drains exactly its supply and hot-oil carry-over equals trailing-edge outflow.
- **Stiffness and approximate damping:** Stiffness blocks are central differences of the mass-conserving film force ($\pm 10^{-4}\class{sym-cb}{C_b}$ for journal coordinates with tilts held; $\pm 10^{-4}\class{sym-cb}{C_b}/\class{sym-r}{R}$ for tilt blocks with journal held; `_mass_conserving_stiffness`, <button type="button" class="inline-code-ref" data-code-id="cavitation-scope" data-code-line="2179">driver.py:2179–2233</button>). Damping blocks use the Reynolds velocity perturbation with the cavitated nodes held fixed, which omits the change of film content with squeeze velocity—making damping approximate.
- **Supported model scope (`check_cavitation_model`, <button type="button" class="inline-code-ref" data-code-id="cavitation-scope" data-code-line="927">pressure.py:927–966</button>):** Supports `thermal_type` `None` or `"adiabatic"` (viscous dissipation scaled by $\class{sym-thetaff}{\theta}$), rigid pads (`deform_type=None`), flooded operation, and evenly starved operation on fixed-geometry bearings only. Any other combination (`thermal_type="full"`, pad deformation, starved tilting pads, pressure dam, 360° pad) raises `NotImplementedError` before solving.
- **First-order reformation convergence:** A film that reforms inside a pad converges at first order in the circumferential mesh spacing, so starved or partial-land films need a fine circumferential mesh (`total_ex_film` of 160+).

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 5 · Interactive Cavitation Sandbox: Live 1-D Elrod–Adams Newton Solver &amp; 2-D Plain-Journal Profiles</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select cavitation sandbox view">
        <button class="seg-btn active" data-cav-mode="1d" type="button">Live 1-D Elrod–Adams Solver</button>
        <button class="seg-btn" data-cav-mode="2d_flood" type="button">2-D Journal (Flooded)</button>
        <button class="seg-btn" data-cav-mode="2d_starv" type="button">2-D Journal (Starved 12 L/min)</button>
      </div>
      <button type="button" class="pill-badge code-ref-btn" data-code-id="elrod-adams" data-code-line="562">cavitation.py:256–656</button>
    </div>
  </div>
  <div class="figure-body">
    <div id="ff-cav-1d-controls">
      <div class="preset-row" aria-label="1-D cavitation presets">
        <button class="preset-btn" type="button" data-cpreset="flooded">Flooded Pad (θ_in = 1.00)</button>
        <button class="preset-btn" type="button" data-cpreset="starved">Starved Reformation (θ_in = 0.24)</button>
        <button class="preset-btn" type="button" data-cpreset="severe">Severe Starvation (θ_in = 0.22)</button>
        <button class="preset-btn" type="button" data-cpreset="subamb">Sub-Ambient p_cav = −0.10</button>
      </div>
      <div class="slider-grid">
        <div class="slider-card"><div class="slider-card-head"><span>Eccentricity ε</span><strong id="ff-cav-eps-val">0.65</strong></div><input id="ff-cav-eps" type="range" min="0.20" max="0.85" step="0.01" value="0.65" /></div>
        <div class="slider-card"><div class="slider-card-head"><span>Inlet Fraction θ_in</span><strong id="ff-cav-thin-val">0.24</strong></div><input id="ff-cav-thin" type="range" min="0.18" max="1.00" step="0.01" value="0.24" /></div>
        <div class="slider-card"><div class="slider-card-head"><span>Cavitation p_cav</span><strong id="ff-cav-pcav-val">0.00</strong></div><input id="ff-cav-pcav" type="range" min="-0.20" max="0.00" step="0.02" value="0.00" /></div>
      </div>
    </div>
    <svg id="ff-cav-svg" viewBox="0 0 760 270" width="100%" role="img" aria-label="Comparison of hydrodynamic pressure and film fraction between mass-conserving Elrod-Adams and Reynolds Swift-Stieber cavitation models"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Peak Pressure</div><div class="stat-val" id="ff-cav-pmax">—</div></div>
      <div class="stat-box"><div class="stat-label">Film Fraction Range</div><div class="stat-val" id="ff-cav-th">—</div></div>
      <div class="stat-box"><div class="stat-label">Newton Iters · Mass Bal.</div><div class="stat-val" id="ff-cav-mb">—</div></div>
      <div class="stat-box"><div class="stat-label">Rupture / Reformation</div><div class="stat-val" id="ff-cav-zone">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    In <strong>Live 1-D</strong> mode, the browser runs the exact Fischer–Burmeister Newton–Schur solver of <code>cavitation.py</code> on 61 nodes (<code>h(x) = 1 + ε cos(2πx)</code>): lower <code>θ_in</code> to move the reformation front downstream while discrete inflow matches outflow to ~10⁻¹⁵. Switch to <strong>2-D Journal</strong> tabs to inspect the exact ROSS two-axial-groove center-plane solutions: on the unloaded upper pad, <code>h·θ</code> stays nearly constant; under 12 L/min starvation, the lower pad reforms smoothly from <code>θ_in = 0.507</code> instead of shifting film onset.
  </figcaption>
</figure>
```

**Flooded vs. starved two-axial-groove benchmark (`fluid_film_bearing_example()`).** Solving the flooded two-axial-groove journal on four meshes shows eccentricity converging rapidly between models, while coefficient gaps are comparable in size to each model's own mesh-to-mesh sensitivity (the cause of the residual sub-percent coefficient difference is not known):

| Mesh (`ex × ez`) | $\Delta\varepsilon$ (%) | $\Delta k_{xx}$ (%) | $\Delta k_{xy}$ (%) | $\Delta k_{yx}$ (%) | $\Delta k_{yy}$ (%) | $\Delta c_{xx}$ (%) | $\Delta c_{xy}$ (%) | $\Delta c_{yy}$ (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 × 10 | +0.087 | +2.11 | −3.21 | −1.12 | +1.64 | +0.35 | −0.39 | +0.53 |
| 40 × 20 | −0.025 | +0.31 | −1.39 | −0.09 | +0.41 | −0.03 | +0.07 | +0.03 |
| 80 × 40 | +0.004 | +0.80 | +2.29 | −0.33 | −0.38 | +1.73 | −1.74 | +0.45 |
| 160 × 80 | −0.000 | +0.25 | +0.76 | −0.10 | −0.13 | +0.58 | −0.58 | +0.15 |

*(Table reports `(mass_conserving − reynolds) / |reynolds|` in %; on the 40 × 20 default mesh the mass-conserving solver converges in 6 iterations with per-pad mass balances of $1.87\times 10^{-16}$ and $1.01\times 10^{-15}$.)*

Under starved supply (`operating_type="starved_condition_even"`, `hot_oil_lambda=0.8`, 40 × 20 mesh), the two starvation mechanisms diverge strongly. Eccentricity shifts by only $-2.4\%$ (12 L/min) and $-0.8\%$ (8 L/min), yet the stiffness matrix changes sharply:

| Supply | $\Delta\varepsilon$ | $\Delta k_{xx}$ | $\Delta k_{xy}$ | $\Delta k_{yx}$ | $\Delta k_{yy}$ | $\Delta c_{xx}$ | $\Delta c_{xy}$ | $\Delta c_{yy}$ | Side Leakage (Rey / MC) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 12 L/min | −2.4 % | −14.2 % | +237.7 % | −9.2 % | +33.0 % | +12.0 % | −7.8 % | −4.7 % | 6.23 / 6.30 L/min |
| 8 L/min | −0.8 % | −31.9 % | +520.6 % | −31.9 % | +76.3 % | +14.3 % | −22.0 % | +0.3 % | 3.82 / 3.30 L/min |

The large relative jump in $k_{xy}$ should be read against its small baseline magnitude in the default model ($k_{xy}/k_{xx} = +0.302$ and $+0.265$, $k_{xy}/k_{yy} = +0.071$ and $+0.040$ at 12 and 8 L/min); in absolute terms, $\Delta k_{xy} / k_{xx}$ equals $+0.72$ and $+1.38$.

### 3.3 One Case per Speed, Nested Loops, Convergence Diagnostics & Operating Results (`sweep.py`, `driver.py`, `diagnostics.py`)

```{raw} html
<div class="station-strip" aria-label="Execution pipeline from FluidFilmBearing constructor to BearingElement coefficient table">
  <div class="station-node" data-sym-tip="sym-mu"><strong>FluidFilmBearing.__init__</strong> · validate &amp; resolve Lubricant</div>
  <span class="station-arrow">→</span>
  <div class="station-node" data-sym-tip="sym-cb"><strong>BearingSetup.from_inputs</strong> · read-only meshes once</div>
  <span class="station-arrow">→</span>
  <div class="station-node" data-sym-tip="sym-bigomega"><strong>solve_sweep</strong> · warm-start chains &amp; n_jobs</div>
  <span class="station-arrow">→</span>
  <div class="station-node" data-sym-tip="sym-fnet"><strong>Nested Loops</strong> · equilibrium, THD, TEHD, tilt</div>
  <span class="station-arrow">→</span>
  <div class="station-node" data-sym-tip="sym-zmat"><strong>PadMatrices</strong> · K_k, C_k, M_k → condense at ω</div>
  <span class="station-arrow">→</span>
  <div class="station-node" data-sym-tip="sym-kmat"><strong>BearingElement</strong> · 1-D / 2-D PCHIP table</div>
</div>
```

**Speed sweeps, warm-start chains & multiprocessing (<button type="button" class="inline-code-ref" data-code-id="sweep-chains" data-code-line="424">sweep.py:424–611</button>).** `BearingSetup.from_inputs()` builds the read-only Reynolds, 3-D, energy, and pad meshes once. `solve_sweep()` sorts the requested speeds ascending and splits them into chains of at most `chunk_size` consecutive speeds (default `5`). The first speed of each chain starts cold from `initial_position`; each subsequent speed starts from the previous speed's converged `WarmStart` (journal position, pad tilts and tilt slopes, film onset or inlet film fraction, temperature/viscosity fields, deformations) and uses full Newton steps (`newton_relax = 1.0`). A warm-started case that fails to converge is retried cold (`"cold_retry"`). Because a warm-started speed approaches the same tolerances from a different initial point, its coefficients can vary slightly (within the loop tolerances) depending on which other speeds share its chain; pass `warm_start=False` for speed-independent cold solves. `n_jobs` distributes chains across `spawn` worker processes, each running single-threaded BLAS (`blas_single_thread()`), so numerical results are independent of `n_jobs`. Scripts using `n_jobs > 1` must guard their entry point with `if __name__ == "__main__":` (notebooks need no guard); if a worker pool breaks, `solve_sweep` raises `RuntimeError` without falling back to serial execution. When `frequency=` is supplied, each speed is still solved **once**, and its `PadMatrices` are condensed at every whirl frequency (Section 4).

**Convergence diagnostics & work budget (<button type="button" class="inline-code-ref" data-code-id="diagnostics-budget" data-code-line="226">diagnostics.py:182–278</button>).** Every loop records its last pass in `results.convergence[i]["loops"]` (iterations, final residual, tolerance, reason, `total_iterations`, `passes`). A case is converged when every active loop ends below its tolerance, stays within its budget, and produces finite outputs with $\class{sym-hmin}{h_{\min}} > 0$:

| Loop | Residual Quantity | Tolerance |
|---|---|---|
| `newton` | Force balance $\lvert \class{sym-fnet}{F_{\text{net}}}\rvert / \lvert \class{sym-fext}{F_{\text{ext}}}\rvert$ | $2\times 10^{-3}$ (`NEWTON_ERROR`) |
| `tilt` | Worst pad: $\min\!\left(\lvert \class{sym-mpiv}{M_k}\rvert/(10^{-9}\class{sym-mscale}{M_{\text{scale}}}),\; \text{width}/10^{-10}\text{ rad}\right)$ | $1$ (`TILT_MOMENT_ERROR`, `TILT_ERROR`) |
| `turbulence` | RMS wall shear-stress change, Pa | $70\text{ Pa}$ (`SHEAR_ERROR`) |
| `viscosity` | RMS film/pad temperature change, K | $5\times 10^{-3}\text{ K}$ (`TEMP_ERROR`) |
| `journal_temperature` | Journal surface temperature change, K | $5\times 10^{-2}\text{ K}$ (`JTEMP_ERROR`) |
| `mixing` | RMS pad inlet temperature change, K | $0.25\text{ K}$ (`TEMP_INLET_ERROR`) |
| `sump` | Sump/drain temperature change, K | $0.5\text{ K}$ (`SUMP_TEMP_ERROR`) |
| `elasto` | Max film deformation change over $\class{sym-cb}{C_b}$ | $10^{-3}$ (`DEFORM_ERROR`) |
| `pivot` | RMS pivot deflection change over $\class{sym-cb}{C_b}$ | $10^{-2}$ (`PIVOT_ERROR`) |
| `film_onset` | Pads with moved onset (Reynolds); max $\Delta\class{sym-thetaff}{\theta_{\text{in}}}$ (mass-conserving) | $0$ / $10^{-6}$ (`FILM_FRACTION_ERROR`) |
| `cavitation` | Worst pad scaled Elrod–Adams residual | $10^{-13}$ (`FILM_TOLERANCE`) |

An unused loop records one pass with zero residual (or `"not_applicable"`). Each case also runs under `CaseBudget`: `max_reynolds_solves` (default `400,000` per pad, counting at least `BUDGET_MIN_PADS = 5` pads), a per-equilibrium cap of `4,000` solves per pad, and an optional wall-clock `time_limit`. Hitting either stops the case with reason `"budget"` or `"time_limit"` and evaluates outputs at the last journal position. Other failure reasons are `"max_iterations"`, `"diverged"`, `"singular_jacobian"`, `"pivot_unloaded"`, `"non_finite"`, `"contact"` (film closes, $\class{sym-hmin}{h_{\min}} \le 0$; thermal cases abort before solving the energy equation and leave outlet temperatures `NaN`), plus `"stalled"`, `"singular"`, and `"nan"` from `solve_elrod_adams()`. Any non-converged case emits `ConvergenceWarning`, and `on_failure` selects the table policy: `"warn"` (default, omits failed speed rows so `BearingElement` interpolates converged speeds), `"raise"` (`FluidFilmConvergenceError`), or `"keep"` (keeps all rows with a warning).

**Operating results (`bearing.operating_results`, <button type="button" class="inline-code-ref" data-code-id="operating-results" data-code-line="833">bearing_results.py:827–897</button>).** Returns a `pandas.DataFrame` with one row per case (converged or not) holding position (`eccentricity`, `attitude` from $-y$ toward $+x$, `attitude_from_load`, `xj`, `yj`), film extrema (`h_min`, `h_min_pad`, `p_max`, `T_max_pad`, `T_max_film`), flows and loss (`power_loss`, `q_supply`, `q_side`, `q_carryover`), per-pad `pad_load` and `tilt_angle`, and dimensionless groups including the Sommerfeld number ($\class{sym-nrev}{N}$ in rev/s, $\class{sym-mu}{\mu}$ at supply temperature) and specific load $\class{sym-wload}{W}/(\class{sym-l}{L}\class{sym-d}{D})$:

$$
\class{sym-somm}{S} = \class{term-sommerfeld}{\frac{\class{sym-mu}{\mu}\,\class{sym-nrev}{N}\,\class{sym-l}{L}\,\class{sym-d}{D}}{\class{sym-wload}{W}}\left(\frac{\class{sym-r}{R}}{\class{sym-cb}{C_b}}\right)^2}.
$$

For the five-pad load-between-pads isoviscous tilting-pad benchmark (`D = 101.6 mm`, `C_b = 74.9 µm`, `L = 50.8 mm`, `preload = 0.5`, `offset = 0.5`, `ISOVG32` at 40 °C, `F_x = 884.05 N`, `F_y = −2670.4 N`):

| Speed (RPM / rad·s⁻¹) | Start | Reynolds Solves | Newton Iters | $\class{sym-ecc}{\varepsilon}$ | $\class{sym-phiatt}{\phi}$ (rad) | $\class{sym-hmin}{h_{\min}}$ (µm) | $p_{\max}$ (MPa) | Power Loss (W) | $\class{sym-somm}{S}$ | $\class{sym-remax}{\mathrm{Re}_{\max}}$ | $\class{sym-recb}{\mathrm{Re}_{C_b}}$ | $\class{sym-retaylor}{\mathrm{Re}_{\text{Taylor}}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3000 (314.2) | `cold` | 245 | 9 | 0.3388 | 0.3045 | 43.0 | 2.40 | 1372 | 1.180 | 62.0 | 37.4 | 1073.0 |
| 4000 (418.9) | `warm` | 67 | 3 | 0.2739 | 0.3122 | 47.0 | 2.56 | 2385 | 1.574 | 80.3 | 49.8 | 1073.0 |
| 5000 (523.6) | `warm` | 66 | 3 | 0.2284 | 0.3153 | 50.0 | 2.75 | 3681 | 1.967 | 98.2 | 62.3 | 1073.0 |

Notice how warm starting cuts the second and third speeds from 245 Reynolds solves (9 Newton iterations) down to 67 and 66 solves (3 Newton iterations). Setting `max_reynolds_solves=40` on the 3000 RPM cold solve stops early with `reason="budget"` at exactly 40 solves.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 6 · Interactive Nested Solver Loop Stack &amp; Warm-Start Chain Explorer</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select physics stack">
        <button class="seg-btn active" data-stack="iso" type="button">Isoviscous</button>
        <button class="seg-btn" data-stack="adiab" type="button">Adiabatic THD</button>
        <button class="seg-btn" data-stack="full" type="button">Full THD</button>
        <button class="seg-btn" data-stack="tehd" type="button">Full TEHD + Pivot</button>
      </div>
      <button type="button" class="pill-badge code-ref-btn" data-code-id="sweep-chains" data-code-line="585">sweep.py:424–611</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Speeds in Sweep</span><strong id="ff-sw-n-val">10 speeds</strong></div><input id="ff-sw-n" type="range" min="3" max="15" step="1" value="10" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>chunk_size</span><strong id="ff-sw-chk-val">5</strong></div><input id="ff-sw-chk" type="range" min="1" max="10" step="1" value="5" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>n_jobs</span><strong id="ff-sw-jobs-val">2 workers</strong></div><input id="ff-sw-jobs" type="range" min="1" max="4" step="1" value="2" /></div>
    </div>
    <div class="controls-bar">
      <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="ff-sw-warm" type="checkbox" checked /> <code>warm_start=True</code></label>
      <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="ff-sw-mc" type="checkbox" /> <code>cavitation_model="mass_conserving"</code></label>
    </div>
    <svg id="ff-loops-svg" viewBox="0 0 760 278" width="100%" role="img" aria-label="Nested fixed-point loop diagram and warm-start chain partition across worker processes"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Active Loops</div><div class="stat-val" id="ff-sw-active">—</div></div>
      <div class="stat-box"><div class="stat-label">Warm-Start Chains</div><div class="stat-val" id="ff-sw-chains">—</div></div>
      <div class="stat-box"><div class="stat-label">5-Pad Budget Cap</div><div class="stat-val" id="ff-sw-budget">—</div></div>
      <div class="stat-box"><div class="stat-label">MC Compatibility</div><div class="stat-val" id="ff-sw-compat">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Left: exact loop nesting of <code>driver.py:_solve_state()</code>, <code>thd.py:thermohydrodynamics()</code>, and <code>hydrodynamics.py</code> (inactive loops record 1 pass with residual 0). Right: exact <code>sweep_chains()</code> partitioning into ascending warm-start chains distributed across <code>n_jobs</code> single-threaded BLAS workers. Toggle <code>mass_conserving</code> against <strong>Full THD</strong> or <strong>Full TEHD</strong> to see the pre-solve <code>NotImplementedError</code> guard.
  </figcaption>
</figure>
```

---

## 4. First-Order Perturbation, Pad Matrices & Exact Frequency Condensation

### 4.1 Linearized Reynolds Perturbation (`coefficients.py:259–1092`)

At the converged equilibrium state of each speed, the engine perturbs the Reynolds equation about $(\class{sym-xj}{x_j}, \class{sym-yj}{y_j}, \class{sym-delta}{\delta_k})$ to obtain each pad's unreduced stiffness and damping blocks on journal coordinates $\class{sym-uvec}{u} = (x, y)^T$ and pad tilt $\class{sym-delta}{\delta_k}$:

- **Shared matrix, single LU factorization (`_solve_pert_pressures`, <button type="button" class="inline-code-ref" data-code-id="perturbation-lu" data-code-line="402">coefficients.py:354–422</button>):** For a given pad, every position perturbation ($\partial/\partial x$, $\partial/\partial y$, $\partial/\partial \class{sym-delta}{\delta_k}$) and velocity perturbation ($\partial/\partial\dot{x}$, $\partial/\partial\dot{y}$, $\partial/\partial\dot{\class{sym-delta}{\delta_k}}$) shares the exact same banded Reynolds operator (same $\class{sym-h}{h}$, same $\class{sym-gamma}{\Gamma}$, and zero perturbed pressure $p_1 = 0$ on all pad edges, upstream of `film_onset`, and on every node held cavitated by the zeroth-order solve via `press_bc_pert`). The solver assembles and LU-factors the matrix **once per pad** and solves all two (fixed-geometry) or three (tilting-pad) right-hand sides against that single factorization.
- **Velocity-perturbation squeeze sources (`_damping_sources`, lines 473–503):** Differentiating $\partial \class{sym-h}{h}/\partial \class{sym-time}{t}$ from Section 1 yields the three damping right-hand-side sources per element:

$$
Q_{\dot{x}} = \class{term-pert-damp}{-\cos\class{sym-thetag}{\theta_g}}, \qquad
Q_{\dot{y}} = \class{term-pert-damp}{-\sin\class{sym-thetag}{\theta_g}}, \qquad
Q_{\dot{\delta}} = \class{term-pert-damp}{-(\class{sym-r}{R} + \class{sym-tpad}{t})\sin(\class{sym-thetaang}{\theta} - \class{sym-thetap}{\theta_{p,k}})}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-perturbation">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-lu" data-code-line="1779">coefficients.py:354–422 · _numba_kernels.py:1768–1797</button>
</div>
```

- **Displacement-perturbation sources (`stiffness_source_terms_jit`, <button type="button" class="inline-code-ref" data-code-id="perturbation-lu" data-code-line="1779">_numba_kernels.py:1768–1797</button>):** Differentiating $-\class{sym-h}{h}^3\class{sym-gamma}{\Gamma}\nabla\class{sym-p}{p}$ and $\class{sym-u}{U}\class{sym-gfunc}{G}\partial\class{sym-h}{h}/\partial\class{sym-xcoord}{x}$ yields three element source terms ($3\class{sym-h}{h}^2\class{sym-gamma}{\Gamma}(\partial\class{sym-p}{p}/\partial x)\,\delta h$ in $x$, the matching $z$ term, and $\class{sym-u}{U}\class{sym-gfunc}{G}\,\partial(\delta h)/\partial x$), integrated against $-\cos\class{sym-thetag}{\theta_g}$, $-\sin\class{sym-thetag}{\theta_g}$, and the pivot lever arm $(\class{sym-r}{R} + \class{sym-tpad}{t})\sin(\class{sym-thetaang}{\theta} - \class{sym-thetap}{\theta_{p,k}})$ to populate `CoefficientBlock` (`xxi..yyi`, `xdelta`, `ydelta`, `deltax`, `deltay`, `deltadelta`). During the equilibrium Newton search (`effective_stiffness`, <button type="button" class="inline-code-ref" data-code-id="perturbation-lu" data-code-line="888">hydrodynamics.py:878–896</button>), tilting-pad tilt DOFs are statically condensed into the $2\times 2$ Jacobian.

### 4.2 Pad Inertia, Flexible-Pivot Map & Exact Condensation (`padmatrices.py`, `condense.py`)

A tilting pad adds its own coordinates $\class{sym-etavec}{\eta_k}$ to the journal coordinates $\class{sym-uvec}{u} = (x, y)^T$: the tilt $\class{sym-delta}{\delta_k}$ about the pivot and, with a flexible pivot (`deform_type` in `PIVOT_FLEX_DEFORM_TYPES`), the outward pivot displacement $\class{sym-vk}{v_k}$ along unit pivot direction $\class{sym-npiv}{\mathbf{n}_k} = (\cos\theta_{P,k}, \sin\theta_{P,k})^T$. For every solved speed, `results.pad_matrices(i)` returns a `PadMatrices` object holding the unreduced per-pad matrices $\class{sym-kblock}{K_k, C_k, M_k}$ on $[\class{sym-uvec}{u};\,\class{sym-etavec}{\eta_k}]$.

**Annular-sector pad inertia (`pad_inertia_about_pivot`, <button type="button" class="inline-code-ref" data-code-id="pad-inertia" data-code-line="137">padmatrices.py:130–147</button>).** Each pad is modeled as an annular sector of bore radius $\class{sym-ri}{R_i} = \class{sym-r}{R} + \class{sym-cp}{C_p}$, back radius $\class{sym-ro}{R_o} = \class{sym-ri}{R_i} + \class{sym-tpad}{t}$, arc $\class{sym-beta}{\beta}$, and axial length $\class{sym-l}{L}$, with its pivot at radius $\class{sym-rp}{r_P} = \class{sym-r}{R} + \class{sym-tpad}{t}$ and offset angle $\class{sym-phioff}{\phi_{\text{off}}} = (\class{sym-offset}{\mathrm{offset}} - \tfrac{1}{2})\class{sym-beta}{\beta}$ from the pad centerline:

$$
\class{sym-mpad}{m} = \class{term-pad-mass}{\rho_{\text{pad}} \class{sym-l}{L}\class{sym-beta}{\beta}\frac{\class{sym-ro}{R_o}^2 - \class{sym-ri}{R_i}^2}{2}}, \qquad
\class{sym-io}{I_O} = \class{term-pad-io}{\class{sym-mpad}{m}\frac{\class{sym-ro}{R_o}^2 + \class{sym-ri}{R_i}^2}{2}}, \qquad
\class{sym-rg}{r_g} = \class{term-pad-rg}{\frac{4\sin(\class{sym-beta}{\beta}/2)(\class{sym-ro}{R_o}^3 - \class{sym-ri}{R_i}^3)}{3\class{sym-beta}{\beta}(\class{sym-ro}{R_o}^2 - \class{sym-ri}{R_i}^2)}},
$$

$$
\class{sym-ip}{I_P} = \class{term-pad-ip}{\class{sym-io}{I_O} + \class{sym-mpad}{m}\class{sym-rp}{r_P}^2 - 2\class{sym-mpad}{m}\class{sym-rp}{r_P}\class{sym-rg}{r_g}\cos\class{sym-phioff}{\phi_{\text{off}}}}, \qquad
\class{sym-cpad}{c} = \class{term-pad-couple}{\class{sym-mpad}{m}\class{sym-rg}{r_g}\sin\class{sym-phioff}{\phi_{\text{off}}}}.
$$

The pad kinetic energy for tilt velocity $\dot{\class{sym-delta}{\delta}}$ and radial pivot velocity $\dot{\class{sym-vk}{v}}$ is $\tfrac{1}{2}[\dot{\class{sym-delta}{\delta}}, \dot{\class{sym-vk}{v}}]\begin{bmatrix}\class{sym-ip}{I_P} & \class{sym-cpad}{c} \\ \class{sym-cpad}{c} & \class{sym-mpad}{m}\end{bmatrix}[\dot{\class{sym-delta}{\delta}}, \dot{\class{sym-vk}{v}}]^T$; a centered pivot ($\class{sym-offset}{\mathrm{offset}} = 0.5$) has zero inertia coupling ($\class{sym-cpad}{c} = 0$). With a flexible pivot, the film sees the relative journal displacement $\class{sym-uvec}{u} - \class{sym-vk}{v_k}\class{sym-npiv}{\mathbf{n}_k}$, so `PadMatrices.from_blocks()` transforms the $3\times 3$ film matrix via $\class{sym-tmat}{T}$ and adds pivot stiffness:

$$
\class{sym-kblock}{K_k} = \class{term-flex-map}{\class{sym-tmat}{T}^T K_{\text{film},k}\class{sym-tmat}{T} + \operatorname{diag}(0, 0, \class{sym-krot}{k_{\text{rot}}}, \class{sym-kpiv}{k_{\text{pivot}}})},
\qquad
\class{sym-tmat}{T} = \begin{bmatrix} I_2 & 0 & -\class{sym-npiv}{\mathbf{n}_k} \\ 0 & 1 & 0 \end{bmatrix}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-pad-inertia">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="pad-inertia" data-code-line="141">padmatrices.py:130–147, 316–343 · pad_inertia &amp; from_blocks</button>
</div>
```

**Exact complex Schur condensation (<button type="button" class="inline-code-ref" data-code-id="schur-condense" data-code-line="89">film/condense.py:61–246</button>).** Because pad coordinates are not rotor coordinates, ROSS eliminates $\class{sym-etavec}{\eta_k}$ exactly at any complex Laplace variable $\class{sym-svar}{s}$ or whirl frequency $\class{sym-omega}{\omega}$ {cite}`lund1964,dimond2011,wilkes2012`:

$$
\class{sym-zmat}{Z_k(\class{sym-svar}{s})} = \class{term-cond-zk}{\class{sym-kblock}{K_k} + \class{sym-svar}{s}\,\class{sym-kblock}{C_k} + \class{sym-svar}{s}^2\class{sym-kblock}{M_k}},
\qquad
\class{sym-dmat}{D(\class{sym-svar}{s})} = \class{term-cond-schur}{\sum_k \left[\class{sym-zmat}{Z_{uu}} - \class{sym-zmat}{Z_{u\eta}}\class{sym-zmat}{Z_{\eta\eta}}^{-1}\class{sym-zmat}{Z_{\eta u}}\right]_k},
$$

$$
\class{sym-kmat}{K(\class{sym-omega}{\omega})} = \class{term-cond-kc}{\operatorname{Re}\,\class{sym-dmat}{D}(i\class{sym-omega}{\omega})},
\qquad
\class{sym-cmat}{C(\class{sym-omega}{\omega})} = \class{term-cond-kc}{\frac{\operatorname{Im}\,\class{sym-dmat}{D}(i\class{sym-omega}{\omega})}{\class{sym-omega}{\omega}}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-schur-condense">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="schur-condense" data-code-line="93">film/condense.py:61–246 · dynamic_matrix &amp; condense</button>
</div>
```

A fixed-geometry bearing with rigid pads has no internal coordinates $\class{sym-etavec}{\eta_k}$, so its condensed $\class{sym-kmat}{K}$ and $\class{sym-cmat}{C}$ are independent of $\class{sym-omega}{\omega}$. For a tilting-pad bearing, `results.coefficients(i, frequency)` condenses at any $\class{sym-omega}{\omega} \ge 0$ without re-solving the film (whereas `bearing.coefficients()` interpolates the stored table, as `Rotor` does).

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: static (ω → 0) limit, high-frequency (ω → ∞) asymptote &amp; damped eigenvalue D(λ)</span><button type="button" class="pill-badge code-ref-btn" data-code-id="schur-condense" data-code-line="133">condense.py:111–200, padmatrices.py:389–477</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Static condensation ($\class{sym-omega}{\omega} = 0$, `condense_static()`)</div>
  <p>Expanding $\class{sym-zmat}{Z_{\eta\eta}}(i\class{sym-omega}{\omega})^{-1} = (K_{\eta\eta} + i\class{sym-omega}{\omega} C_{\eta\eta} - \class{sym-omega}{\omega}^2 M_{\eta\eta})^{-1} = K_{\eta\eta}^{-1} - i\class{sym-omega}{\omega} K_{\eta\eta}^{-1} C_{\eta\eta} K_{\eta\eta}^{-1} + O(\class{sym-omega}{\omega}^2)$ avoids $0/0$ in $\operatorname{Im}\class{sym-dmat}{D}/\class{sym-omega}{\omega}$ and yields the finite closed-form static limit:</p>

$$
\class{term-d4-static}{\class{sym-kmat}{K(0)} = \sum_k \left(K_{uu} - K_{u\eta}K_{\eta\eta}^{-1}K_{\eta u}\right)_k,
\qquad
\class{sym-cmat}{C(0)} = \sum_k \left(C_{uu} - C_{u\eta}K_{\eta\eta}^{-1}K_{\eta u} - K_{u\eta}K_{\eta\eta}^{-1}C_{\eta u} + K_{u\eta}K_{\eta\eta}^{-1}C_{\eta\eta}K_{\eta\eta}^{-1}K_{\eta u}\right)_k}.
$$

  <p>If a coupled pad has a singular $K_{\eta\eta}$ (for instance on an unloaded Hertzian pivot), `condense_static()` raises `SingularPadStiffness`.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>High-frequency asymptote ($\class{sym-omega}{\omega} \to \infty$, `condense_limit()`) vs. frozen pads</div>
  <p>When pad inertia is nonzero ($M_{\eta\eta} \succ 0$), $\class{sym-zmat}{Z_{\eta\eta}}(i\class{sym-omega}{\omega})^{-1} = -\class{sym-omega}{\omega}^{-2} M_{\eta\eta}^{-1} + O(\class{sym-omega}{\omega}^{-3})$, so the $O(\class{sym-omega}{\omega}^2)$ cross term $(i\class{sym-omega}{\omega} C_{u\eta})(-\class{sym-omega}{\omega}^{-2}M_{\eta\eta}^{-1})(i\class{sym-omega}{\omega} C_{\eta u}) = +C_{u\eta} M_{\eta\eta}^{-1} C_{\eta u}$ survives in $\operatorname{Re}\class{sym-dmat}{D}$:</p>

$$
\class{term-d4-kinf}{\class{sym-kmat}{K_\infty} = \sum_k \left(K_{uu} - C_{u\eta}M_{\eta\eta}^{-1}C_{\eta u}\right)_k, \qquad \class{sym-cmat}{C_\infty} = \sum_k C_{uu,k}}.
$$

  <p>The frozen values $\sum_k K_{uu}$, $\sum_k C_{uu}$ (pads locked rigid) are <strong>not</strong> a limit of $\class{sym-dmat}{D}$. On the 5-pad benchmark at 3000 RPM, static $K_{xx}(0) = +119.1\text{ MN/m}$ whereas the asymptote is $K_{\infty,xx} = -65.9\text{ GN/m}$ (ratio $-553$, and $-347$ for $K_{yy}$)—showing why `condense_limit()` is a mathematical asymptote approached far above rotor whirl frequencies, never a stiffness for a rotor model.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Complex damped eigenvalue $\class{sym-svar}{s} = \lambda$ vs. `run_modal(matched_whirl=True)`</div>
  <p>For a damped rotor eigenvalue $\class{sym-svar}{s} = \class{sym-omega}{\omega}_n(-\class{sym-zeta}{\zeta} + i\sqrt{1 - \class{sym-zeta}{\zeta}^2})$, the exact bearing reaction force is $\class{sym-dmat}{D}(\class{sym-svar}{s})$ (`pads.impedance(s)`). `Rotor.run_modal(matched_whirl=True)` evaluates $\class{sym-kmat}{K(\omega_d)} + i\omega_d\class{sym-cmat}{C(\omega_d)}$ on the imaginary axis $\omega_d = \operatorname{Im}\class{sym-svar}{s}$, which agrees with $\class{sym-dmat}{D}(\class{sym-svar}{s})$ only for an undamped mode ($\class{sym-zeta}{\zeta} = 0$): on the 5-pad benchmark at 3000 RPM, the relative gap $\lvert K + i\omega_d C - D(s)\rvert / \lvert D(s)\rvert$ grows from $0.00$ ($\class{sym-zeta}{\zeta}=0$) to $10.4\%$ ($\class{sym-zeta}{\zeta}=0.1$) and $39.7\%$ ($\class{sym-zeta}{\zeta}=0.3$).</p>
</div>

</div>
</details>

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 7 · Interactive Unreduced Pad Matrix Inspector (<code>K_k, C_k, M_k</code> on Rigid 3×3 &amp; Flexible 4×4 Pivots)</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select pivot model">
        <button class="seg-btn active" data-pm-pivot="rigid" type="button">Rigid Pivot (3×3)</button>
        <button class="seg-btn" data-pm-pivot="flex" type="button">Flexible Pivot (4×4)</button>
      </div>
      <div class="seg-group" role="tablist" aria-label="Select matrix kind">
        <button class="seg-btn active" data-pm-kind="K" type="button">K_k</button>
        <button class="seg-btn" data-pm-kind="C" type="button">C_k</button>
        <button class="seg-btn" data-pm-kind="M" type="button">M_k</button>
      </div>
      <button type="button" class="pill-badge code-ref-btn" data-code-id="pad-inertia" data-code-line="316">padmatrices.py:130–352</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Select pad index">
      <button class="preset-btn" type="button" data-pm-pad="0">Pad 0 (18°)</button>
      <button class="preset-btn" type="button" data-pm-pad="1">Pad 1 (90°, top)</button>
      <button class="preset-btn" type="button" data-pm-pad="2">Pad 2 (162°)</button>
      <button class="preset-btn" type="button" data-pm-pad="3">Pad 3 (234°, loaded)</button>
      <button class="preset-btn" type="button" data-pm-pad="4">Pad 4 (306°, loaded)</button>
    </div>
    <div class="matrix-layout">
      <div>
        <div id="ff-pad-grid" class="matrix-grid" aria-label="Unreduced per-pad stiffness, damping, or mass matrix"></div>
        <div class="legend-row">
          <span class="legend-item"><span class="legend-swatch" style="background: var(--surface-tint); border-color: var(--plot-blue)"></span> Journal block uu</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--info-100); border-color: var(--plot-cyan)"></span> Journal–Pad uη / ηu</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--warning-100); border-color: var(--plot-orange)"></span> Tilt block (δ_k)</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--success-100); border-color: var(--plot-green)"></span> Pivot flex (v_k, k_pivot)</span>
        </div>
      </div>
      <div class="matrix-inspector" id="ff-pad-inspector">
        <h4>Click any cell to inspect</h4>
        <p>Inspect the exact <code>PadMatrices</code> entries of the 5-pad tilting-pad benchmark at 3000 RPM (<code>pad_mass = 0.3031 kg</code>, <code>pad_inertia = 1.147e-4 kg·m²</code>, <code>k_pivot = 500 MN/m</code> for flexible pivot). Loaded bottom pads (Pads 3 and 4) carry an order of magnitude more stiffness and damping than the upper pad (Pad 1).</p>
      </div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact numerical matrices extracted from <code>results.pad_matrices(0)</code> on the 5-pad tilting-pad benchmark at 3000 RPM. Switch to <strong>Flexible Pivot (4×4)</strong> to inspect how <code>Tᵀ K_film T + diag(0, 0, k_rot, k_pivot)</code> couples <code>pivot_k</code> into every block while <code>M_k</code> gains pad mass <code>m</code> on entry <code>(3, 3)</code>.
  </figcaption>
</figure>
```

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 8 · Live Whirl-Frequency Condensation (<code>K(ω), C(ω)</code> vs. Frozen) &amp; Complex <code>D(s)</code> Explorer</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <button type="button" class="pill-badge code-ref-btn" data-code-id="schur-condense" data-code-line="93">condense.py:61–246</button>
      <button class="copy-btn" id="ff-fq-play" type="button">Pause Orbit</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Condensation presets">
      <button class="preset-btn" type="button" data-fqpreset="rigid">5-Pad Rigid Pivot (3000 RPM)</button>
      <button class="preset-btn" type="button" data-fqpreset="flex">5-Pad Flexible Pivot (k_p = 500 MN/m)</button>
      <button class="preset-btn" type="button" data-fqpreset="massless">Zero Pad Inertia (M_k = 0)</button>
      <button class="preset-btn" type="button" data-fqpreset="damped">Damped Eigenvalue (ζ = 0.30)</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Whirl Ratio ω / Ω</span><strong id="ff-fq-rat-val">1.00×</strong></div><input id="ff-fq-rat" type="range" min="0.00" max="3.00" step="0.05" value="1.00" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Modal Damping ζ</span><strong id="ff-fq-zeta-val">0.00</strong></div><input id="ff-fq-zeta" type="range" min="0.00" max="0.40" step="0.02" value="0.00" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Pad Inertia Scale</span><strong id="ff-fq-mscale-val">1.0×</strong></div><input id="ff-fq-mscale" type="range" min="0.0" max="3.0" step="0.1" value="1.0" /></div>
    </div>
    <svg id="ff-orbit-svg" viewBox="0 0 760 194" width="100%" role="img" aria-label="Animated journal orbit and pad tilting phase lag showing how synchronous pad motion reduces stiffness and boosts damping"></svg>
    <svg id="ff-freq-svg" viewBox="0 0 760 236" width="100%" role="img" aria-label="Condensed direct stiffness kxx and kyy versus frozen stiffness and condensed direct damping cxx and cyy over whirl frequency ratio 0 to 3X"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Condensed K_xx / K_yy</div><div class="stat-val" id="ff-fq-kk">—</div></div>
      <div class="stat-box"><div class="stat-label">Condensed C_xx / C_yy</div><div class="stat-val" id="ff-fq-cc">—</div></div>
      <div class="stat-box"><div class="stat-label">Static K(0) vs. Frozen</div><div class="stat-val" id="ff-fq-frz">—</div></div>
      <div class="stat-box"><div class="stat-label">Damped Gap <span style="text-transform:none">|K+iωC − D(s)|/|D(s)|</span></div><div class="stat-val" id="ff-fq-gap">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact complex Schur condensation <code>D(s) = Σ[Z_uu − Z_uη Z_ηη⁻¹ Z_ηu]</code> running live in the browser on the 5-pad 3000 RPM matrices (matching <code>results.coefficients()</code> and <code>pads.impedance()</code> to machine precision). Over 0–3X whirl ratio, direct stiffness <code>k_xx, k_yy</code> falls monotonically while direct damping <code>c_xx, c_yy</code> rises monotonically. Raise <strong>Modal Damping ζ</strong> to <code>0.10</code> or <code>0.30</code> to reproduce the <code>10.4%</code> and <code>39.7%</code> imaginary-axis gap against <code>D(s)</code>.
  </figcaption>
</figure>
```

---

## 5. Architecture & Source-Code Map

ROSS separates the user-facing rotor elements and configuration presets from the speed-independent setup, the compiled Numba hydrodynamic/thermal/elastic engine, and the geometry-independent film core (`ross/bearings/film/`):

```text
Element                           (ross/element.py)
 └─ BearingElement                (ross/bearing_seal_element.py — 1-D/2-D PCHIP K/C tables)
     └─ FluidFilmBearing          (ross/bearings/fluid_film_bearing.py — validation, sweep, results)
         ├─ FixedGeometryBearing  (ross/bearings/fixed_geometry.py)
         │   ├─ PlainJournal      (ross/bearings/plain_journal.py)
         │   ├─ PartialArcBearing, EllipticalBearing, OffsetHalvesBearing
         │   └─ MultiLobeBearing, PressureDamBearing
         └─ TiltingPad            (ross/bearings/tilting_pad.py — pad/pivot presets & defaults)

Shared engine & film core:
 ├─ ross/bearings/fluid_film/     BearingSetup, solve_sweep, driver, hydrodynamics, pressure, thd,
 │                                thermal, deform, coefficients, padmatrices, diagnostics, _numba_kernels
 └─ ross/bearings/film/           Lubricant, CavitationGrid / solve_elrod_adams, condense, ConvergenceRecord
```

| Pipeline Stage | Module & Key Symbols | Responsibility | Source Lines |
|---|---|---|---|
| **0. Element & validation** | `FluidFilmBearing.__init__`, `_resolve_lubricant`, `_turbulence_limits`, `_validate_inputs`, `_table_rows` | Input & pad-layout guards, viscosity law precedence, `on_failure` table filtering | <button type="button" class="inline-code-ref" data-code-id="resolve-lubricant" data-code-line="170">fluid_film_bearing.py:170–215</button>, <button type="button" class="inline-code-ref" data-code-id="turbulence-limits" data-code-line="218">218–273</button> |
| **1. Lubricant closures** | `Lubricant`, `exponential_viscosity`, `walther_viscosity`, `api_density`, `cragoe_*` | Two-point exponential / ASTM D341 Walther laws, datasheet API & Cragoe properties | <button type="button" class="inline-code-ref" data-code-id="lubricant-laws" data-code-line="147">film/lubricant.py:147–324, 607–640</button> |
| **2. Setup & speed sweep** | `BearingSetup.from_inputs`, `WarmStart`, `sweep_chains`, `solve_sweep`, `film_force_at` | Read-only mesh construction once, ascending warm-start chains, `spawn` worker pool, held-position force evaluation | <button type="button" class="inline-code-ref" data-code-id="sweep-chains" data-code-line="424">fluid_film/sweep.py:424–611</button> |
| **3. Case orchestration** | `run_case`, `_setup_state`, `_solve_state`, `_pad_matrices`, `_mass_conserving_stiffness` | Outer `sump`/`pivot`/`elasto` loops, budget recovery, finite-difference MC stiffness, output assembly | <button type="button" class="inline-code-ref" data-code-id="cavitation-scope" data-code-line="2179">fluid_film/driver.py:2179–2233</button> |
| **4. Hydrodynamics & tilt** | `hydrodynamics`, `effective_stiffness`, `PadTiltSearch`, `film_thickness`, `flow_regime`, `effective_viscosity` | Equilibrium Newton, Brent pad-tilt root search, Reichardt eddy viscosity, starved film onset / inlet fraction | <button type="button" class="inline-code-ref" data-code-id="film-thickness" data-code-line="2082">_numba_kernels.py:2082–2118</button>, <button type="button" class="inline-code-ref" data-code-id="turbulence-reichardt" data-code-line="2936">2936–3089</button>, <button type="button" class="inline-code-ref" data-code-id="perturbation-lu" data-code-line="878">hydrodynamics.py:878–896</button> |
| **5. Pressure & cavitation** | `gamma_g`, `element_press`, `press`, `check_cavitation_model`, `MassConservingFilm`, `press_mass_conserving`, `solve_elrod_adams` | Cross-film $(\class{sym-gamma}{\Gamma}, \class{sym-gfunc}{G})$, Q4 Reynolds banded solve, Elrod–Adams Fischer–Burmeister Newton–Schur + watchdog PDAS | <button type="button" class="inline-code-ref" data-code-id="gamma-g" data-code-line="226">_numba_kernels.py:226–286</button>, <button type="button" class="inline-code-ref" data-code-id="reynolds-press" data-code-line="657">pressure.py:269–721</button>, <button type="button" class="inline-code-ref" data-code-id="elrod-adams" data-code-line="562">film/cavitation.py:256–656</button> |
| **6. Thermal & elastic** | `thermohydrodynamics`, `thermal_adiabatic`, `thermal_full`, `elasto`, `deform_pivots` | Nested `mixing`/`journal_temperature`/`viscosity` loops, 2-D `(x,z)` / `(x,y)` energy FE, plane-strain pad & Hertz pivot deflection | `fluid_film/thd.py:112–605`, `thermal.py`, `deform.py:950–1204` |
| **7. Perturbation & condense** | `jacobian`, `damping`, `_solve_pert_pressures`, `PadMatrices`, `pad_inertia_about_pivot`, `dynamic_matrix`, `condense*` | Single-LU per-pad perturbation solves, annular-sector inertia, flexible-pivot $T$ map, exact complex Schur condensation | <button type="button" class="inline-code-ref" data-code-id="perturbation-lu" data-code-line="354">coefficients.py:354–422</button>, <button type="button" class="inline-code-ref" data-code-id="pad-inertia" data-code-line="130">padmatrices.py:130–352</button>, <button type="button" class="inline-code-ref" data-code-id="schur-condense" data-code-line="61">film/condense.py:61–246</button> |
| **8. Diagnostics & results** | `CaseBudget`, `LoopMonitor`, `FluidFilmBearingResults.operating_results`, `pad_matrices()`, `coefficients()` | 11-loop residual tracking, Reynolds-solve caps, Sommerfeld / Reynolds / attitude summary table, plotting | <button type="button" class="inline-code-ref" data-code-id="diagnostics-budget" data-code-line="182">diagnostics.py:182–278</button>, <button type="button" class="inline-code-ref" data-code-id="operating-results" data-code-line="827">bearing_results.py:827–897</button> |

---

## 6. Live Python Walkthrough (In Browser via Pyodide)

Edit the script below and click **▶ Run** (or press `Ctrl+Enter`) to solve the five-pad tilting-pad bearing in WebAssembly, inspect `results.convergence` and `operating_results`, evaluate exact condensation (`condense_static`, `condense_limit`, and damped `pads.impedance(s)`), compare exponential vs. Walther lubricant laws, and run a 1-D starved Elrod–Adams cavitation solve.

*(The in-browser script uses a `12 × 6 × 6` film mesh so pure-Python WebAssembly finishes in a few seconds without Numba JIT; locally with Numba, omit the `total_e*` overrides to use the default `30 × 30` tilting-pad mesh.)*

```{raw} html
<div class="py-runner" data-title="walkthrough_fluid_film.py">
  <textarea>import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import ross as rs
from ross.bearings.film.cavitation import CavitationGrid, solve_elrod_adams
from ross.bearings.film.lubricant import Lubricant
from ross.units import Q_

# 1. Five-pad load-between-pads tilting-pad bearing (isoviscous, compact mesh for WASM)
bearing = rs.TiltingPad(
    n=1,
    speed=Q_([3000, 5000], "RPM"),
    equilibrium_type="match_load",
    fxs_load=884.05,
    fys_load=-2670.4,
    journal_diameter=101.6e-3,
    radial_clearance=74.9e-6,
    pad_thickness=12.7e-3,
    pivot_angle=Q_([18, 90, 162, 234, 306], "deg"),
    pad_arc=Q_([60] * 5, "deg"),
    pad_axial_length=[50.8e-3] * 5,
    preload=[0.5] * 5,
    offset=[0.5] * 5,
    lubricant="ISOVG32",
    oil_supply_temperature=Q_(40, "degC"),
    oil_flow_v=Q_(10, "l/min"),
    thermal_type=None,
    total_ex_film=12,
    total_ey_film=6,
    total_ez_film=6,
)
res = bearing.results
op = bearing.operating_results

# 2. Convergence diagnostics & operating results
rec1 = res.convergence[1]
print(
    f"Speed 1 (5000 RPM): converged={rec1['converged']}, "
    f"start={rec1['warm_start']['start']}, reynolds_solves={rec1['reynolds_solves']}"
)
summary = op[["speed", "eccentricity", "sommerfeld", "re_max", "re_taylor"]].copy()
summary["h_min_um"] = op["h_min"] * 1e6
summary["p_max_MPa"] = op["p_max"] / 1e6
print(summary.round(3).to_string())

# 3. Exact condensation vs frozen, static, high-frequency asymptote, and damped D(s)
pads = res.pad_matrices(0)
speed = res.frequency[0]
ratios = np.linspace(0.0, 3.0, 49)
Kw, Cw = res.coefficients(0, frequency=ratios * speed)
K_frozen = sum(k[:2, :2] for k in pads.K)
K0, _ = pads.condense_static()
Kinf, _ = pads.condense_limit()
print(f"\nPad 0: mass={pads.pad_mass[0]:.4f} kg, I_P={pads.pad_inertia[0]:.4e} kg*m^2")
print(
    f"kxx static={K0[0, 0] / 1e6:.2f} MN/m, "
    f"asymptote={Kinf[0, 0] / 1e9:.2f} GN/m (ratio {Kinf[0, 0] / K0[0, 0]:.0f})"
)
for zeta in (0.0, 0.1, 0.3):
    s = speed * (-zeta + 1j * np.sqrt(1 - zeta**2))
    exact = pads.impedance(s)
    Ks, Cs = res.coefficients(0, frequency=s.imag)
    gap = np.abs(Ks + 1j * s.imag * Cs - exact).max() / np.abs(exact).max()
    print(f"damping ratio {zeta:.1f}: |K + i*w*C - D(s)| / |D(s)| = {gap:.2e}")

# 4. Lubricant viscosity laws & 1-D starved Elrod-Adams cavitation
exp_oil = Lubricant.from_name("ISOVG32", viscosity_model="exponential")
wal_oil = Lubricant.from_name("ISOVG32", viscosity_model="walther")
temps_c = np.linspace(20.0, 120.0, 51)
mu_exp = exp_oil.viscosity(temps_c + 273.15) * 1e3
mu_wal = wal_oil.viscosity(temps_c + 273.15) * 1e3

x = np.linspace(0.0, 1.0, 61)
h = 1.0 + 0.65 * np.cos(2 * np.pi * x)
ends = np.isin(np.arange(61), [0, 60])
grid = CavitationGrid(
    x,
    [0.0],
    h,
    h**3 / 12.0,
    0.5,
    ends,
    np.zeros(61),
    film_fraction_in=np.where(np.arange(61) == 0, 0.24, 1.0),
)
sol = solve_elrod_adams(grid, 0.0)
print(
    f"\n1-D starved Elrod-Adams: {sol.record.iterations} Newton iters, "
    f"mass_balance={sol.mass_balance:.2e}"
)

# 5. Three-panel interactive Plotly summary
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=(
        "Condensed kyy & cyy (3000 RPM)",
        "ISOVG32 Viscosity Laws (mPa·s)",
        "1-D Starved Elrod–Adams Film",
    ),
    specs=[[{"secondary_y": True}, {}, {"secondary_y": True}]],
)
fig.add_trace(
    go.Scatter(x=ratios, y=Kw[:, 1, 1] / 1e6, name="kyy condensed (MN/m)"),
    row=1,
    col=1,
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(
        x=ratios,
        y=np.full_like(ratios, K_frozen[1, 1] / 1e6),
        name="kyy frozen",
        line=dict(dash="dash"),
    ),
    row=1,
    col=1,
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(x=ratios, y=Cw[:, 1, 1] / 1e3, name="cyy condensed (kN·s/m)"),
    row=1,
    col=1,
    secondary_y=True,
)
fig.add_trace(go.Scatter(x=temps_c, y=mu_exp, name="Exponential"), row=1, col=2)
fig.add_trace(go.Scatter(x=temps_c, y=mu_wal, name="Walther (ASTM D341)"), row=1, col=2)
fig.add_trace(
    go.Scatter(x=x, y=sol.p[:, 0], name="Pressure p (norm.)"),
    row=1,
    col=3,
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(x=x, y=sol.theta[:, 0], name="Film fraction θ", line=dict(dash="dot")),
    row=1,
    col=3,
    secondary_y=True,
)
fig.update_yaxes(type="log", row=1, col=2)
fig.update_xaxes(title_text="ω / Ω", row=1, col=1)
fig.update_xaxes(title_text="Temperature (°C)", row=1, col=2)
fig.update_xaxes(title_text="Pad coordinate x / L", row=1, col=3)
fig.update_layout(height=360, title="FluidFilmBearing Solver Internals")
fig.show()</textarea>
</div>
```

---

## 7. Changes from Earlier Versions & Limitations

### Improvements in Current Implementation

| Area | Change in Current ROSS |
|---|---|
| **Unified solver & sweeps** | `BearingSetup.from_inputs()` builds read-only meshes once per bearing; `solve_sweep()` splits speeds into ascending `WarmStart` chains (`chunk_size=5`) with `cold_retry`, single-threaded BLAS, and `n_jobs` `spawn` worker processes (`sweep.py`). |
| **Convergence diagnostics & budgets** | Added 11-loop `LoopMonitor`, `CaseBudget` (`max_reynolds_solves`, `time_limit`), `ConvergenceWarning`, `FluidFilmConvergenceError`, `on_failure="warn"|"raise"|"keep"`, and `operating_results` (`diagnostics.py`, `bearing_results.py`). |
| **Exact pad condensation** | Replaced fixed synchronous reduction with `PadMatrices` (`pad_inertia_about_pivot`, flexible-pivot transform $T$, `condense`, `condense_static`, `condense_limit`, `impedance(s)`) supporting 2-D `(speed, frequency)` tables from a single solve per speed. |
| **Lubricant & turbulence** | Added `ross.bearings.film.lubricant.Lubricant` with ASTM D341 Walther viscosity, `from_datasheet()` (API MPMS 11.1 density + Cragoe $c_p, k$), and `re_laminar="taylor"` onset. |
| **Mass-conserving cavitation** | Added `cavitation_model="mass_conserving"` via node-centered finite-volume Elrod–Adams LCP solved by Fischer–Burmeister Newton–Schur with watchdog PDAS fallback (`film/cavitation.py`, `pressure.py`) plus `film_fraction_fields` and `plot_film_fraction_2d()`. |
| **Held-position force map** | Added `film_force_at(setup, speed, xj, yj, tilts="solve"|"frozen"|array)` for direct force maps and finite-difference verification without re-meshing. |

### Physical Assumptions & Limitations

- **Mass-conserving scope & damping approximation:** `cavitation_model="mass_conserving"` supports `thermal_type` `None` or `"adiabatic"`, rigid pads (`deform_type=None`), `"regular_flooded"`, and `"starved_condition_even"` on fixed-geometry bearings only (other combinations raise `NotImplementedError`). Its damping blocks come from the Reynolds perturbation with cavitated nodes held fixed, omitting film-content squeeze dynamics. Films that reform inside a pad converge at first order in the circumferential mesh size (use `total_ex_film >= 160` for starved/reforming films).
- **High-frequency asymptote & damped eigenvalues:** `pads.condense_limit()` is a mathematical asymptote approached far above rotor whirl speeds and can flip sign with $100\text{–}1000\times$ magnitude—never pass it into a rotor model. `Rotor.run_modal(matched_whirl=True)` evaluates $\class{sym-kmat}{K(\omega_d)} + i\omega_d\class{sym-cmat}{C(\omega_d)}$ on the imaginary axis rather than the exact complex $\class{sym-dmat}{D}(\lambda)$ at damped eigenvalues.
- **Turbulence & datasheet caveats:** `re_laminar="taylor"` uses $2\,\class{sym-retaylor}{\mathrm{Re}_{\text{Taylor}}}$ as the default upper limit and tests against local $\class{sym-remax}{\mathrm{Re}_{\max}}$ rather than mean-clearance Reynolds number (bringing onset earlier on preloaded pads). In `Lubricant.from_datasheet()`, the API MPMS 11.1 constant $K_1 = 0.6278$ has not been checked against a copy of the standard, and Cragoe's $c_p, k$ correlations carry $5\%$ and $10\%$ estimated accuracy; the journal energy equation evaluates $\class{sym-rho}{\rho}, \class{sym-cph}{c_p}, \class{sym-kcond}{k}$ as constants at supply temperature.
- **360° short-bearing switch & serialization:** A first pad of exactly $360^\circ$ switches to the short-bearing oil-seal model (use $359.9^\circ$ for finite-length full journals). `bearing.save()` stores only the solved `BearingElement` coefficient table so reloading avoids re-running the solver. Scripts using `n_jobs > 1` must guard execution under `if __name__ == "__main__":`.

---

## 8. References

```{bibliography}
:filter: docname in docnames
```

```{raw} html
<script src="../_static/fluid-film-bearings.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
