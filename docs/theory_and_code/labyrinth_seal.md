# How the `LabyrinthSeal` Code Works

This walkthrough pairs the **compressible-flow and rotordynamic bulk-flow theory** of labyrinth gas seals {cite}`vermes1961fluid,iwatsubo1980evaluation,childs1986iwatsubo,childs1993turbomachinery` with its **exact implementation** in `ross/seals/labyrinth_seal.py` and `ross/seals/gas_model.py`. [tutorial_seals](../user_guide/tutorial_seals.ipynb) shows how to build and attach the seal to a rotor; this page traces the geometry closures, ideal- and real-gas models, single-control-volume balances, base-flow solvers, linearized perturbation matrix, and dynamic coefficients line by line.

**Notation.** $\class{sym-nt}{N_t}$ teeth (`n_teeth`), $\class{sym-ncav}{N_{\text{cav}}} = \class{sym-nt}{N_t} - 1$ interior cavities, $\class{sym-nstat}{N_{\text{stat}}} = \class{sym-nt}{N_t} + 1$ axial stations, $\class{sym-r}{R}$ rotor shaft radius, $\class{sym-cr}{C_r}$ nominal radial clearance, $\class{sym-li}{L_i}$ tooth pitch, $\class{sym-b}{B}$ tooth height, $\class{sym-tw}{t}$ tooth tip width, $\class{sym-hcav}{H_c} = \class{sym-cr}{C_r} + \class{sym-b}{B}$ cavity depth, $\class{sym-acav}{A} = \class{sym-hcav}{H_c}\class{sym-li}{L_i}$ cavity cross-section area, $\class{sym-dh}{D_h}$ cavity hydraulic diameter, $\class{sym-bigomega}{\Omega}$ rotor speed (`speed`), $\class{sym-omega}{\omega}$ whirl frequency (`whirl_frequency`), $\class{sym-mdot}{\dot{m}}$ mass flux per unit circumference, $\class{sym-pi}{p_i}, \class{sym-rhoi}{\rho_i}, \class{sym-ti}{T_i}$ cavity state, $\class{sym-wi}{w_i}$ axial throat velocity, $\class{sym-vi}{V_i}$ cavity circumferential swirl velocity, $\class{sym-cd}{C_d}$ discharge coefficient, $\class{sym-carry}{\gamma_{\text{co}}}$ Vermes carry-over factor (distinct from specific-heat ratio $\class{sym-gammagas}{\gamma} = c_p / c_v$), and $\class{sym-mf}{m_f}$ Jenny–Kanki mixing factor.

```{raw} html
<div class="eq-hover-hint"><span>Hover any underlined symbol or equation term to inspect its meaning and units; click any <code>&lt;/&gt;</code> code citation to inspect the matching ROSS Python lines side by side (or open <strong>? Symbols &amp; Subscripts</strong> in the bottom-right corner).</span></div>
```

---

## 1. Physical Anatomy, Carry-Over & Wall-Shear Closures

A **labyrinth seal** limits high-pressure process gas from leaking along a spinning shaft without rubbing contact by forcing the gas through $\class{sym-nt}{N_t}$ narrow annular restrictions (**teeth** or **throttles**) separated by $\class{sym-ncav}{N_{\text{cav}}} = \class{sym-nt}{N_t} - 1$ expansion chambers (**cavities**):

1. **Throttling jet:** Squeezing through radial clearance $\class{sym-cr}{C_r}$ under a tooth tip of thickness $\class{sym-tw}{t}$ drops static pressure from $\class{sym-pi}{p_{i-1}}$ to $\class{sym-pi}{p_i}$ and accelerates the gas to axial throat speed $\class{sym-wi}{w_i}$.
2. **Cavity expansion & vortex dissipation:** Entering a cavity of pitch $\class{sym-li}{L_i}$ and radial height $\class{sym-hcav}{H_c} = \class{sym-cr}{C_r} + \class{sym-b}{B}$, the jet expands into a recirculating vortex that dissipates part of its kinetic energy into heat before the next tooth.
3. **Kinetic-energy carry-over ($\class{sym-carry}{\gamma_{\text{co}}}$):** In straight-through seals (`"stator"` or `"rotor"`), a fraction $\class{sym-carry}{\gamma_{\text{co}}}$ of the upstream throat kinetic energy $\frac{1}{2}\class{sym-wi}{w_{i-1}}^2$ skims directly into the next tooth, increasing leakage. An **interlocking** seal (`"inter"`) alternates teeth on stator and rotor to force a zig-zag path that blocks direct carry-over ($\class{sym-carry}{\gamma_{\text{co}}} = 0$).

In `LabyrinthSolver` (<button type="button" class="inline-code-ref" data-code-id="solver-entry" data-code-line="119">labyrinth_seal.py:119–121</button>), a seal with $\class{sym-nt}{N_t}$ teeth defines:
- **`n_stations = n_teeth + 1`** ($\class{sym-nstat}{N_{\text{stat}}}$): station `0` is the inlet reservoir, stations `1 .. n_teeth - 1` are interior cavities, and station `n_teeth` is the outlet.
- **`n_cavities = n_teeth - 1`** ($\class{sym-ncav}{N_{\text{cav}}}$): only interior cavities hold dynamic pressure and swirl unknowns (`ndof = 8 * n_cavities`).

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · Interactive 3D &amp; 2D Labyrinth Seal Anatomy &amp; <code>seal_type</code> Explorer</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select 3D or 2D anatomy view">
        <button class="seg-btn active" data-lab-view="3d" type="button">3D Cutaway</button>
        <button class="seg-btn" data-lab-view="2d" type="button">2D Section</button>
        <button class="seg-btn" data-lab-view="both" type="button">Split (3D + 2D)</button>
      </div>
      <div class="seg-group" role="tablist" aria-label="Select flow regime animation">
        <button class="seg-btn active" data-lab-mode="steady" type="button">Steady Base Flow</button>
        <button class="seg-btn" data-lab-mode="whirl" type="button">Whirling Perturbation</button>
      </div>
      <button class="copy-btn" id="lab-anat-play" type="button">⏸ Pause</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Teeth Nₜ</span><strong id="lab-anat-nt-val">6</strong></div><input id="lab-anat-nt" type="range" min="4" max="10" step="1" value="6" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance Cᵣ</span><strong id="lab-anat-cr-val">0.30 mm</strong></div><input id="lab-anat-cr" type="range" min="0.15" max="0.60" step="0.01" value="0.30" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Tooth height B</span><strong id="lab-anat-bh-val">3.18 mm</strong></div><input id="lab-anat-bh" type="range" min="1.50" max="5.00" step="0.05" value="3.18" /></div>
    </div>

    <div class="seal3d-split">
      <div class="seal3d-toolbar">
        <div class="seal3d-toolbar-group">
          <span class="seal3d-label">Seal type:</span>
          <div class="seg-group" role="tablist" aria-label="Select labyrinth seal type">
            <button class="seg-btn active" data-sealtype="stator" type="button">stator</button>
            <button class="seg-btn" data-sealtype="rotor" type="button">rotor</button>
            <button class="seg-btn" data-sealtype="inter" type="button">inter</button>
          </div>
          <span class="seal3d-label" style="margin-left:4px;">Rotor:</span>
          <div class="seg-group" role="tablist" aria-label="Select rotor visibility">
            <button class="seg-btn active" data-lab3d-rotor="full" type="button">Full Shaft</button>
            <button class="seg-btn" data-lab3d-rotor="cut" type="button">Cutaway Shaft</button>
            <button class="seg-btn" data-lab3d-rotor="ghost" type="button">Ghost</button>
            <button class="seg-btn" data-lab3d-rotor="none" type="button">Bore Only</button>
          </div>
        </div>
        <div class="seal3d-toolbar-group">
          <span class="seal3d-label">Camera:</span>
          <button class="preset-btn" data-lab3d-cam="iso" type="button">3/4 Cutaway</button>
          <button class="preset-btn" data-lab3d-cam="cavity" type="button">Cavity Close-Up</button>
          <button class="preset-btn" data-lab3d-cam="axial" type="button">Axial End</button>
        </div>
      </div>

      <div id="lab-3d-panel">
        <div class="seal3d-stage" id="lab-3d-stage" role="img" aria-label="Interactive Three.js 3D cutaway model of a stator, rotor, or interlocking labyrinth gas seal">
          <div class="seal3d-status" id="lab-3d-status">Loading 3D labyrinth geometry…</div>
          <div class="seal3d-hud">
            <div style="display:flex;gap:6px;flex-wrap:wrap;" id="lab-3d-legend">
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:#77ACA2;"></span>Stator (#77ACA2)</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>High p₀ (inlet)</span>
              <span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-blue);"></span>Low p_out (exit)</span>
            </div>
            <span class="seal3d-chip">Drag: orbit · Scroll: zoom · Right-drag: pan</span>
          </div>
        </div>
      </div>

      <div id="lab-2d-panel" style="display:none;">
        <svg id="lab-anatomy-svg" viewBox="0 0 760 282" width="100%" role="img" aria-label="Animated 2D cross-section of a labyrinth seal showing stator teeth, rotor teeth, cavities, vortices, and carry-over jet"></svg>
      </div>
    </div>

    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Carry-Over Factor</div><div class="stat-val" id="anat-carry">—</div></div>
      <div class="stat-box"><div class="stat-label">Discharge Coeff C_d</div><div class="stat-val" id="anat-cd">—</div></div>
      <div class="stat-box"><div class="stat-label">Area Ratios aᵣ / aₛ</div><div class="stat-val" id="anat-areas">—</div></div>
      <div class="stat-box"><div class="stat-label">Jenny–Kanki Factor</div><div class="stat-val" id="anat-jk">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    3D cutaway consistent with ROSS's rotor viewer (<code>rotor3d_shapes.js</code>, <code>rotor3d_parts.js</code>) with radial clearance exaggerated for visibility while true physical values appear in the readout strip. Switch <code>stator</code>, <code>rotor</code>, and <code>inter</code> to see straight carry-over jets collapse into a zig-zag path (γ<sub>co</sub> = 0), or toggle <strong>Whirling Perturbation</strong> to inspect the swirl-shifted cavity pressure wave.
  </figcaption>
</figure>
```

### Empirical Geometry & Wall-Shear Closures

Four algebraic closures turn tooth dimensions into throttle discharge, kinetic-energy carry-over, wetted wall area, and turbulent cavity friction:

- **Vermes discharge coefficient & carry-over factor (`_vermes_leakage`, <button type="button" class="inline-code-ref" data-code-id="vermes-closures" data-code-line="251">labyrinth_seal.py:251–268</button>):**

$$
\class{sym-cd}{C_d} = \class{term-cd-poly}{0.67675 - 0.08519\left(\frac{\class{sym-tw}{t}}{\class{sym-cr}{C_r}}\right) + 0.0878\left(\frac{\class{sym-tw}{t}}{\class{sym-cr}{C_r}}\right)^2 - 0.01819\left(\frac{\class{sym-tw}{t}}{\class{sym-cr}{C_r}}\right)^3 + 0.00111\left(\frac{\class{sym-tw}{t}}{\class{sym-cr}{C_r}}\right)^4},
$$

$$
\class{sym-carry}{\gamma_{\text{co}}} = \class{term-carry-piece}{\begin{cases}
\dfrac{8.52}{(\class{sym-li}{L_i} - \class{sym-tw}{t})/\class{sym-cr}{C_r} + 7.23}, & \text{stator or rotor} \\[8pt]
0, & \text{interlocking}
\end{cases}}
$$

```{raw} html
<div class="eq-code-bar" id="eq-vermes-closures">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="vermes-closures" data-code-line="251">labyrinth_seal.py:251–268 · _vermes_leakage</button>
</div>
```

  A geometry yielding $\class{sym-carry}{\gamma_{\text{co}}} \ge 1$ raises `ValueError` (<button type="button" class="inline-code-ref" data-code-id="vermes-closures" data-code-line="263">lines 263–268</button>) because total carry-over is unphysical.
- **Wetted area ratios & cavity hydraulic diameter (`_solve_swirl_velocities`, <button type="button" class="inline-code-ref" data-code-id="swirl-wall-shear" data-code-line="491">labyrinth_seal.py:491–505</button>):** Teeth add wetted side-wall area to the rotor (`"rotor"`), stator (`"stator"`), or both (`"inter"`), modifying the ratio of wall shear area to pitch $\class{sym-li}{L_i}$:

| `seal_type` | Rotor Area Ratio $\class{sym-ar}{a_r}$ | Stator Area Ratio $\class{sym-as}{a_s}$ | Carry-Over $\class{sym-carry}{\gamma_{\text{co}}}$ | Jenny–Kanki $\class{sym-mf}{m_f}$ |
|---|---|---|---|---|
| `"stator"` | $1$ | $(2\class{sym-b}{B} + \class{sym-li}{L_i})/\class{sym-li}{L_i}$ | $8.52 / ((\class{sym-li}{L_i}-\class{sym-tw}{t})/\class{sym-cr}{C_r} + 7.23)$ | `0.15` |
| `"rotor"` | $(2\class{sym-b}{B} + \class{sym-li}{L_i})/\class{sym-li}{L_i}$ | $1$ | $8.52 / ((\class{sym-li}{L_i}-\class{sym-tw}{t})/\class{sym-cr}{C_r} + 7.23)$ | `0.35` |
| `"inter"` | $(\class{sym-b}{B} + \class{sym-li}{L_i})/\class{sym-li}{L_i}$ | $(\class{sym-b}{B} + \class{sym-li}{L_i})/\class{sym-li}{L_i}$ | $0$ | `0.90` |

- **Blasius turbulent wall shear & two-point Sutherland viscosity (<button type="button" class="inline-code-ref" data-code-id="swirl-wall-shear" data-code-line="516">labyrinth_seal.py:516–538</button>):** Using cavity hydraulic diameter $\class{sym-dh}{D_h} = \frac{2\class{sym-hcav}{H_c}\class{sym-li}{L_i}}{\class{sym-hcav}{H_c} + \class{sym-li}{L_i}}$ with $\class{sym-hcav}{H_c} = \class{sym-cr}{C_r} + \class{sym-b}{B}$, kinematic viscosity $\class{sym-nu}{\nu_i} = \class{sym-mu}{\mu}(\class{sym-ti}{T_i}) / \class{sym-rhoi}{\rho_i}$, and Blasius constants $\class{sym-blasc}{n_B} = 0.079$, $\class{sym-blasm}{m_B} = -0.25$:

$$
\class{sym-tau}{\tau}(u) = \class{term-blasius-tau}{\frac{1}{2}\class{sym-rhoi}{\rho_i}\,u\,|u|\cdot \class{sym-blasc}{n_B}\left(\frac{|u|\,\class{sym-dh}{D_h}}{\class{sym-nu}{\nu_i}}\right)^{\class{sym-blasm}{m_B}}},
\qquad
\class{sym-mu}{\mu}(\class{sym-ti}{T_i}) = \class{term-suth-mu}{\frac{\class{sym-suthb}{b}\,\class{sym-ti}{T_i}^{1/2}}{1 + \class{sym-suths}{S}/\class{sym-ti}{T_i}}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-wall-shear">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="swirl-wall-shear" data-code-line="525">labyrinth_seal.py:516–538 · Sutherland &amp; Blasius wall_shear</button>
</div>
```

  Rotor shear $\class{sym-taur}{\tau_{r,i}} = \class{sym-tau}{\tau}(\class{sym-ur}{\class{sym-bigomega}{\Omega}\class{sym-r}{R} - \class{sym-vi}{V_i}})$ drags the gas forward when $\class{sym-vi}{V_i} < \class{sym-bigomega}{\Omega}\class{sym-r}{R}$, while stator shear $\class{sym-taus}{\tau_{s,i}} = \class{sym-tau}{\tau}(\class{sym-us}{\class{sym-vi}{V_i}})$ brakes it.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Vermes Closures Explorer (<code>C_d</code>, <code>γ_co</code>, Wetted Area &amp; <code>D_h</code>)</h3>
    <div class="seg-group" role="tablist" aria-label="Select seal type for closures explorer">
      <button class="seg-btn active" data-cltype="stator" type="button">stator</button>
      <button class="seg-btn" data-cltype="rotor" type="button">rotor</button>
      <button class="seg-btn" data-cltype="inter" type="button">inter</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Geometry presets">
      <button class="preset-btn" type="button" data-clpreset="cs16">Childs &amp; Scharrer 0.30 mm</button>
      <button class="preset-btn" type="button" data-clpreset="tight">Tight Clearance 0.15 mm</button>
      <button class="preset-btn" type="button" data-clpreset="wide">Wide Clearance 0.50 mm</button>
      <button class="preset-btn" type="button" data-clpreset="inter">Interlocking (γ_co = 0)</button>
      <button class="preset-btn" type="button" data-clpreset="thick">Thick Tip 0.45 mm</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Tip width t</span><strong id="lc-tw-val">0.15 mm</strong></div><input id="lc-tw" type="range" min="0.08" max="0.60" step="0.01" value="0.15" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance Cᵣ</span><strong id="lc-cr-val">0.30 mm</strong></div><input id="lc-cr" type="range" min="0.10" max="0.60" step="0.01" value="0.30" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Pitch Lᵢ</span><strong id="lc-li-val">3.18 mm</strong></div><input id="lc-li" type="range" min="1.50" max="8.00" step="0.05" value="3.18" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Height B</span><strong id="lc-bh-val">3.18 mm</strong></div><input id="lc-bh" type="range" min="1.50" max="6.00" step="0.05" value="3.18" /></div>
    </div>
    <svg id="lab-closures-svg" viewBox="0 0 760 264" width="100%" role="img" aria-label="Vermes discharge coefficient and carry-over factor curves versus dimensionless tooth geometry"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Width Ratio → C_d</div><div class="stat-val" id="lc-stat-wcr">—</div></div>
      <div class="stat-box"><div class="stat-label">Carry-Over &amp; Mult.</div><div class="stat-val" id="lc-stat-carry">—</div></div>
      <div class="stat-box"><div class="stat-label">Wetted Area Ratios</div><div class="stat-val" id="lc-stat-area">—</div></div>
      <div class="stat-box"><div class="stat-label">Hydraulic Dia. D_h</div><div class="stat-val" id="lc-stat-dh">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact browser port of <code>_vermes_leakage()</code> (<code>labyrinth_seal.py:251–268</code>) and wetted area ratios (<code>lines 491–505</code>). Increasing clearance C<sub>r</sub> at fixed pitch L<sub>i</sub> shrinks (L<sub>i</sub> − t)/C<sub>r</sub> and drives straight-through carry-over γ<sub>co</sub> upward—raising leakage faster than linearly with C<sub>r</sub>.
  </figcaption>
</figure>
```

---

## 2. Gas Closures (`ross/seals/gas_model.py`)

`LabyrinthSolver` delegates every thermodynamic query to a gas backend with **9 touch points** (<button type="button" class="inline-code-ref" data-code-id="ideal-gas" data-code-line="1480">IdealGas</button>, <button type="button" class="inline-code-ref" data-code-id="real-gas" data-code-line="1596">RealGas</button>), keeping the flow marching and perturbation equations identical for `"ideal"` and `"real"` gases:

| Touch Point | `IdealGas` (<button type="button" class="inline-code-ref" data-code-id="ideal-gas" data-code-line="1490">gas_model.py:1480–1561</button>) | `RealGas` (<button type="button" class="inline-code-ref" data-code-id="real-gas" data-code-line="1677">gas_model.py:1596–1730</button>) |
|---|---|---|
| `inlet_density(p, T)` | $\class{sym-pi}{p} / (\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T})$ | $\class{sym-rhoi}{\rho}(\class{sym-pi}{p})$ on 1-D inlet isentrope |
| `density_isentropic` | $\class{sym-rhoi}{\rho_{i-1}}\,\class{sym-ri}{r_i}^{1/\class{sym-gammagas}{\gamma}}$ | $\class{sym-rhoi}{\rho}(\class{sym-ri}{r_i}\class{sym-pi}{p_{i-1}})$ |
| `temperature_isentropic` | $\class{sym-ti}{T_{i-1}}\,\class{sym-ri}{r_i}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}}$ | $\class{sym-ti}{T}(\class{sym-ri}{r_i}\class{sym-pi}{p_{i-1}})$ |
| `throttle_mass_flux` | $\class{sym-cd}{C_d}\class{sym-cr}{C_r}\class{sym-rhoi}{\rho_{i-1}}\class{sym-ri}{r_i}^{1/\class{sym-gammagas}{\gamma}}\sqrt{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2 + \frac{2\class{sym-gammagas}{\gamma}}{\class{sym-gammagas}{\gamma}-1}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}(1 - \class{sym-ri}{r_i}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}})}$ | $\class{sym-cd}{C_d}\class{sym-cr}{C_r}\class{sym-rhoi}{\rho}(\class{sym-pi}{p_t})\sqrt{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2 + 2(\class{sym-henth}{h}(\class{sym-pi}{p_{i-1}}) - \class{sym-henth}{h}(\class{sym-pi}{p_t}))}$ |
| `throat_velocity` | $\class{sym-mdot}{\dot{m}}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}} / (\class{sym-cd}{C_d}\class{sym-pi}{p_{i-1}}\class{sym-ri}{r_i}^{1/\class{sym-gammagas}{\gamma}}\class{sym-cr}{C_r})$ | $\class{sym-mdot}{\dot{m}} / (\class{sym-cd}{C_d}\class{sym-cr}{C_r}\class{sym-rhoi}{\rho}(\class{sym-ri}{r_i}\class{sym-pi}{p_{i-1}}))$ |
| `critical_pr` | $\left(\frac{2}{\class{sym-gammagas}{\gamma}+1} + \frac{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2}{\frac{2\class{sym-gammagas}{\gamma}}{\class{sym-gammagas}{\gamma}-1}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}}\right)^{\class{sym-gammagas}{\gamma}/(\class{sym-gammagas}{\gamma}-1)}$ | 60-step bisection for $\sqrt{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2 + 2\Delta \class{sym-henth}{h}} = \class{sym-a}{a}(\class{sym-pi}{p_t})$ |
| `sound_speed(p, T)` | $\sqrt{\class{sym-gammagas}{\gamma}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T}}$ | $\class{sym-a}{a}(\class{sym-pi}{p})$ on isentrope |
| `cg0(area, p, T)` | $\class{sym-acav}{A} / (\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T})$ | $\class{sym-acav}{A}\,(\partial\rho/\partial p)_T = \class{sym-acav}{A}\class{sym-rhoi}{\rho}\class{sym-kappat}{\kappa_T}$ |
| `cg2(area, R, p, T, rho)` | $(\class{sym-pi}{p}/\class{sym-r}{R})\cdot \class{sym-acav}{A}/(\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T})$ | $\class{sym-rhoi}{\rho}\class{sym-acav}{A} / \class{sym-r}{R}$ |

### 2.1 `gas_model="ideal"`: `IdealGas`

Implements perfect-gas relations ($\class{sym-zcomp}{Z} = 1$, constant $\class{sym-gammagas}{\gamma}$, $\class{sym-rgas}{R_{\text{gas}}} = 8314 / \class{sym-molarmass}{M}$) using precomputed exponents `gam1..gam7` (<button type="button" class="inline-code-ref" data-code-id="ideal-gas" data-code-line="1483">gas_model.py:1480–1488</button>). When `gas_composition` is supplied, `extract_gas_properties()` (`gas_model.py:58–97`) queries `ccp.State` at the inlet for $\class{sym-molarmass}{M}$ and $\class{sym-gammagas}{\gamma = c_p / c_v}$, and at the isenthalpic outlet for the second Sutherland viscosity point.

### 2.2 `gas_model="real"`: `RealGas`

Because flow across each labyrinth throttle is modelled as isentropic, `RealGas.__init__` (<button type="button" class="inline-code-ref" data-code-id="real-gas" data-code-line="1596">gas_model.py:1596–1657</button>) walks the **1-D inlet isentrope** $\class{sym-sent}{s} = \class{sym-sent}{s_{\text{in}}}$ once at construction using a single `ccp.State` (CoolProp HEOS {cite}`bell2014pure` or REFPROP {cite}`lemmon2018refprop`) over `n_points=120` log-spaced pressures from `p_lo = 0.5 * outlet_pressure` to `inlet_pressure`. The 0.5 lower margin covers sub-outlet choked-throat evaluations; every array is plain `numpy` data so `LabyrinthSolver` pickles cleanly across worker processes. If any isentrope node fails or leaves the single-phase gas region, construction raises `RuntimeError` immediately.

**Two distinct thermodynamic derivatives inside one solver:** Through-flow across the teeth follows the **isentrope** ($\class{sym-rhoi}{\rho_i}, \class{sym-ti}{T_i}, \class{sym-henth}{h}(\class{sym-pi}{p})$), whereas cavity pressure-storage perturbation $\class{sym-cg0}{\text{cg}_0}$ uses the **isothermal** derivative $\class{sym-acav}{A}\class{sym-rhop}{(\partial\rho/\partial p)_T} = \class{sym-acav}{A}\class{sym-rhoi}{\rho}\class{sym-kappat}{\kappa_T}$ (not isentropic $1/\class{sym-a}{a}^2$, <button type="button" class="inline-code-ref" data-code-id="real-gas" data-code-line="1721">gas_model.py:1720–1721</button>), matching Childs & Scharrer {cite}`childs1986iwatsubo`. Meanwhile, the circumferential swirl continuity derivative is $\class{sym-cg2}{\text{cg}_2} = \class{sym-rhoi}{\rho}\class{sym-acav}{A}/\class{sym-r}{R}$ (<button type="button" class="inline-code-ref" data-code-id="real-gas" data-code-line="1730">gas_model.py:1723–1730</button>). Writing it as $(\class{sym-pi}{p}/\class{sym-r}{R})\,\class{sym-cg0}{\text{cg}_0}$ works only for an ideal gas ($\class{sym-pkappat}{p\kappa_T} = 1$); for dense methane at 35–40 MPa, $\class{sym-pkappat}{p\kappa_T}$ drops to $0.62$, which would bias the swirl coupling by over 35% (`test_labyrinth_real_gas_low_speed_limit`).

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 3 · Real-Gas 1-D Inlet Isentrope Table &amp; Non-Ideal Factor <code>p·κ_T</code> (<code>RealGas</code>)</h3>
    <div class="seg-group" role="tablist" aria-label="Select methane pressure case">
      <button class="seg-btn active" data-gascase="ch4_20_10" type="button">20 → 10 MPa (300 K)</button>
      <button class="seg-btn" data-gascase="ch4_8_3" type="button">8 → 3 MPa (300 K)</button>
      <button class="seg-btn" data-gascase="ch4_35_15" type="button">35 → 15 MPa (350 K)</button>
    </div>
  </div>
  <div class="figure-body">
    <svg id="lab-gas-svg" viewBox="0 0 760 262" width="100%" role="img" aria-label="Precomputed HEOS methane inlet isentrope density, compressibility Z, and isothermal factor p kappa_T versus pressure"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Table Pressure Grid</div><div class="stat-val" id="lab-gas-range">—</div></div>
      <div class="stat-box"><div class="stat-label">Compressibility Z</div><div class="stat-val" id="lab-gas-z">—</div></div>
      <div class="stat-box"><div class="stat-label">Inlet Density (Real/Ideal)</div><div class="stat-val" id="lab-gas-rho">—</div></div>
      <div class="stat-box"><div class="stat-label">Non-Ideal Factor p·κ_T</div><div class="stat-val" id="lab-gas-pkt">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact HEOS methane curves sampled from <code>RealGas</code> (<code>gas_model.py:1596–1657</code>). Left: denser real gas (Z &lt; 1) directly raises leakage and stiffness magnitude; the shaded band [0.5·p<sub>out</sub>, p<sub>out</sub>] gives headroom for choked-throat evaluations. Right: p·κ<sub>T</sub> departs sharply from 1.0, showing why <code>RealGas.cg2()</code> evaluates ρA/R directly instead of (p/R)·cg<sub>0</sub>.
  </figcaption>
</figure>
```

---

## 3. From Cavity Control Volume to Steady Base Flow (Stages 1–3)

Both the steady base flow (Section 3) and the linearized dynamic system (Section 4) come from the **single-control-volume (1-CV) cavity conservation laws** {cite}`iwatsubo1980evaluation,childs1986iwatsubo` on an interior cavity $i$ of cross-sectional area $\class{sym-acav}{A_i} = (\class{sym-hfilm}{H_i} + \class{sym-b}{B})\class{sym-li}{L_i}$ and circumferential arc $\class{sym-r}{R}\,d\class{sym-theta}{\theta}$, bounded axially by teeth $i$ and $i+1$:

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 4 · Single-Control-Volume Cavity Balance (<code>Aᵢ · R dθ</code>) &amp; Parent Laws</h3>
    <div class="seg-group" role="tablist" aria-label="Select cavity conservation law">
      <button class="seg-btn active" data-cv-law="mass" type="button">1. Mass (Continuity)</button>
      <button class="seg-btn" data-cv-law="momentum" type="button">2. Tangential Mom.</button>
      <button class="seg-btn" data-cv-law="throttle" type="button">3. Throttle &amp; Carry-Over</button>
    </div>
  </div>
  <div class="figure-body">
    <svg id="lab-cv-svg" viewBox="0 0 760 286" width="100%" role="img" aria-label="3D isometric labyrinth cavity control volume bounded by teeth i and i+1, spinning rotor below, and stator above"></svg>
    <div class="cv-breakdown" id="lab-cv-breakdown"></div>
  </div>
  <figcaption class="figure-caption">
    Switch tabs to trace how each physical balance on one cavity slice reduces to the steady base-flow solvers in Section 3 (∂<sub>t</sub> = ∂<sub>θ</sub> = 0) and linearizes into the <code>cg</code>, <code>cx</code> gradient tables and 8×8 cavity blocks in Section 4.
  </figcaption>
</figure>
```

Dividing the balance on cavity slice $(\class{sym-acav}{A_i} \cdot \class{sym-r}{R}\,d\class{sym-theta}{\theta})$ by arc length $\class{sym-r}{R}\,d\class{sym-theta}{\theta}$ yields the two parent 1-CV cavity equations:

$$
\begin{aligned}
\text{Continuity:}\quad &\class{term-cv-mass-stor}{\partial_{\class{sym-time}{t}}(\class{sym-rhoi}{\rho_i}\class{sym-acav}{A_i})} + \class{term-cv-mass-circ}{\frac{1}{\class{sym-r}{R}}\partial_{\class{sym-theta}{\theta}}(\class{sym-rhoi}{\rho_i}\class{sym-vi}{V_i}\class{sym-acav}{A_i})} + \class{term-cv-mass-ax}{\class{sym-mdot}{\dot{m}_{i+1}} - \class{sym-mdot}{\dot{m}_i}} = 0, \\[4pt]
\text{Tangential mom.:}\quad &\class{term-cv-mom-stor}{\partial_{\class{sym-time}{t}}(\class{sym-rhoi}{\rho_i}\class{sym-vi}{V_i}\class{sym-acav}{A_i}) + \frac{1}{\class{sym-r}{R}}\partial_{\class{sym-theta}{\theta}}(\class{sym-rhoi}{\rho_i}\class{sym-vi}{V_i}^2\class{sym-acav}{A_i})} + \class{term-cv-mom-ax}{\class{sym-mdot}{\dot{m}_{i+1}}\class{sym-vout}{V_{\text{out},i}} - \class{sym-mdot}{\dot{m}_i}\class{sym-vin}{V_{\text{in},i}}} \\
&\qquad = \class{term-cv-mom-pres}{-\frac{\class{sym-acav}{A_i}}{\class{sym-r}{R}}\partial_{\class{sym-theta}{\theta}}\class{sym-pi}{p_i}} + \class{term-cv-mom-shear}{\class{sym-li}{L_i}\left(\class{sym-taur}{\tau_{r,i}}\class{sym-ar}{a_r} - \class{sym-taus}{\tau_{s,i}}\class{sym-as}{a_s}\right)}.
\end{aligned}
$$

### 3.1 Axial Leakage, Pressure March & Choking (`labyrinth_seal.py:213–469`)

```{raw} html
<div class="station-strip" aria-label="Axial station indexing from inlet reservoir across teeth and cavities to outlet">
  <div class="station-node" data-sym-tip="sym-pin"><strong>Station 0</strong> · p_in, T_in, w₀ = 0</div>
  <span class="station-arrow">→ Tooth 1 (r₁) →</span>
  <div class="station-node" data-sym-tip="sym-pi"><strong>Cavity 1</strong> · p₁, ρ₁, T₁, V₁</div>
  <span class="station-arrow">→ … Tooth i (rᵢ) … →</span>
  <div class="station-node" data-sym-tip="sym-ncav"><strong>Cavity Nₜ−1</strong> · last interior DOF</div>
  <span class="station-arrow">→ Tooth Nₜ (choke) →</span>
  <div class="station-node" data-sym-tip="sym-pout"><strong>Station Nₜ</strong> · p[Nₜ] vs. p_out</div>
</div>
```

In steady centered flow ($\partial_{\class{sym-time}{t}} = \partial_{\class{sym-theta}{\theta}} = 0$), continuity requires $\class{sym-mdot}{\dot{m}_{i+1}} = \class{sym-mdot}{\dot{m}_i} = \class{sym-mdot}{\dot{m}}$ across every tooth, with total leakage $\class{sym-mdottot}{\dot{m}_{\text{tot}}} = 2\pi(\class{sym-r}{R} + \frac{1}{2}\class{sym-cr}{C_r})\class{sym-mdot}{\dot{m}}$ (`_circumferential_leakage`, lines 209–211). ROSS finds $\class{sym-mdot}{\dot{m}}$ and all cavity states in two stages:

- **Stage 1 · Initial Estimate (`_vermes_leakage`, <button type="button" class="inline-code-ref" data-code-id="vermes-closures" data-code-line="270">labyrinth_seal.py:245–290</button>):** Seeds the leakage search using the closed-form Vermes {cite}`vermes1961fluid` relation (omitting the $1.014$ factor for `"inter"`):

$$
\class{sym-mdotv}{\dot{m}_{\text{Vermes}}} = \class{term-vermes-mdot}{1.014\,\class{sym-cd}{C_d}\,\frac{1}{\sqrt{1 - \class{sym-carry}{\gamma_{\text{co}}}}}\,\class{sym-eta}{\eta}(\class{sym-rall}{r})\,\frac{\class{sym-pin}{p_{\text{in}}}\class{sym-cr}{C_r}}{\sqrt{\class{sym-rgas}{R_{\text{gas}}}\class{sym-pin}{T_{\text{in}}}}}},
\qquad
\class{sym-eta}{\eta}(\class{sym-rall}{r}) = \sqrt{\frac{1 - \class{sym-rall}{r}^2}{\class{sym-nt}{N_t} - \ln \class{sym-rall}{r}}},
$$

  evaluated at $\max(\class{sym-rall}{r}, \class{sym-rchokev}{r_{\text{choke,V}}})$, where $\class{sym-rchokev}{r_{\text{choke,V}}}$ maximizes $\class{sym-eta}{\eta}(\class{sym-rall}{r})$ (`_solve_choked_flow_function`, <button type="button" class="inline-code-ref" data-code-id="vermes-closures" data-code-line="228">lines 213–243</button>).

- **Stage 2 · Tooth-by-Tooth Compressible March & Bisection (`_march` + `_solve_pressure_distribution`, <button type="button" class="inline-code-ref" data-code-id="pressure-march" data-code-line="355">labyrinth_seal.py:292–469</button>):** Starting from `w[0] = 0`, `p[0] = inlet_pressure`, `_march()` walks tooth $i = 1 \dots \class{sym-nt}{N_t}$ and solves $\class{sym-ri}{r_i} = \class{sym-pi}{p_i}/\class{sym-pi}{p_{i-1}} \in [\class{sym-rcriti}{r_{\text{crit},i}}, 1)$ by `brentq` (`xtol=1e-14`) so the carry-over-augmented isentropic throttle flux matches $\class{sym-mdot}{\dot{m}}$:

$$
\class{sym-mdot}{\dot{m}} = \class{sym-cd}{C_d}\,\class{sym-cr}{C_r}\,\class{sym-rhoi}{\rho_{i-1}}\,\class{sym-ri}{r_i}^{1/\class{sym-gammagas}{\gamma}}
\sqrt{\class{term-throttle-carry}{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2} + \class{term-throttle-isen}{\frac{2\class{sym-gammagas}{\gamma}}{\class{sym-gammagas}{\gamma}-1}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}\left(1 - \class{sym-ri}{r_i}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}}\right)}},
$$

  bracketed from below by each tooth's own momentum-augmented critical pressure ratio (`_critical_pr`, <button type="button" class="inline-code-ref" data-code-id="pressure-march" data-code-line="326">lines 326–335</button>):

$$
\class{sym-rcriti}{r_{\text{crit},i}} = \class{term-rcrit-mom}{\left(\frac{2}{\class{sym-gammagas}{\gamma}+1} + \frac{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2}{\frac{2\class{sym-gammagas}{\gamma}}{\class{sym-gammagas}{\gamma}-1}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}}\right)^{\class{sym-gammagas}{\gamma}/(\class{sym-gammagas}{\gamma}-1)}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-pressure-march">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="pressure-march" data-code-line="321">labyrinth_seal.py:292–469 · _march &amp; bisection</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="ideal-gas" data-code-line="1504">gas_model.py:1502–1519 · throttle &amp; critical_pr</button>
</div>
```

  An outer bisection on $\class{sym-mdot}{\dot{m}} \in [0, 5\class{sym-mdotv}{\dot{m}_{\text{Vermes}}}]$ (`MAX_LEAKAGE_ITERATIONS = 200`, restarting if the bracket closes above its upper bound) terminates when either:
  1. **Unchoked:** $|p[\class{sym-nt}{N_t}] - \class{sym-pout}{p_{\text{out}}}| / \class{sym-pout}{p_{\text{out}}} < 10^{-5}$, or
  2. **Choked:** the last throttle sits within $0.5\%$ of $\class{sym-rcriti}{r_{\text{crit},N_t}}$ while $p[\class{sym-nt}{N_t}] > \class{sym-pout}{p_{\text{out}}}$, or the bracket closes on the choke onset of the last throttle (which handles tabulated `RealGas` curves whose sonic point lies slightly below the flux maximum).

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: Vermes choked ratio, carry-over throttle velocity &amp; momentum-augmented critical PR</span><button type="button" class="pill-badge code-ref-btn" data-code-id="vermes-closures" data-code-line="225">labyrinth_seal.py:213–375, gas_model.py:1502–1519</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Locate the Vermes flow-function maximum $\class{sym-rchokev}{r_{\text{choke,V}}}$</div>
  <p>Differentiating $\class{sym-eta}{\eta}(\class{sym-rall}{r}) = \sqrt{(1 - \class{sym-rall}{r}^2)/(\class{sym-nt}{N_t} - \ln \class{sym-rall}{r})}$ with $n = \class{sym-nt}{N_t} - 1$ sets the numerator of $d\class{sym-eta}{\eta}/d\class{sym-rall}{r}$ to zero (<code>flow_function_derivative</code>, line 223):</p>

$$
\class{term-d3-vermes-deriv}{-2(n + 1) + 2\class{sym-rall}{r}\ln\class{sym-rall}{r} + \frac{1}{\class{sym-rall}{r}} - \class{sym-rall}{r} = 0}.
$$

  <p><code>brentq</code> finds $\class{sym-rchokev}{r_{\text{choke,V}}} \in [10^{-3}, 0.99]$ to $10^{-12}$, giving a fast upper-bound seed for the exact tooth-by-tooth march.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Combine carry-over kinetic energy with isentropic throttle expansion</div>
  <p>Before tooth $i$, a fraction $\class{sym-carry}{\gamma_{\text{co}}}$ of the previous throat kinetic energy $\frac{1}{2}\class{sym-wi}{w_{i-1}}^2$ survives across the cavity. Energy conservation along the isentropic contraction to throat pressure $\class{sym-pi}{p_i} = \class{sym-ri}{r_i}\class{sym-pi}{p_{i-1}}$ gives $\frac{1}{2}\class{sym-wi}{w_i}^2 = \frac{1}{2}\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2 + (\class{sym-henth}{h_{i-1}} - \class{sym-henth}{h_i})$. For a perfect gas, $2(\class{sym-henth}{h_{i-1}} - \class{sym-henth}{h_i}) = \frac{2\class{sym-gammagas}{\gamma}}{\class{sym-gammagas}{\gamma}-1}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}(1 - \class{sym-ri}{r_i}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}})$, and multiplying by $\class{sym-cd}{C_d}\class{sym-cr}{C_r}\class{sym-rhoi}{\rho_i} = \class{sym-cd}{C_d}\class{sym-cr}{C_r}\class{sym-rhoi}{\rho_{i-1}}\class{sym-ri}{r_i}^{1/\class{sym-gammagas}{\gamma}}$ produces <code>IdealGas.throttle_mass_flux()</code>.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Set throat speed equal to local sound speed ($\class{sym-wi}{w_i} = \class{sym-a}{a_i}$) for $\class{sym-rcriti}{r_{\text{crit},i}}$</div>
  <p>At choking, throat velocity reaches local sonic speed $\class{sym-a}{a_i}^2 = \class{sym-gammagas}{\gamma}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_i} = \class{sym-gammagas}{\gamma}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}\class{sym-rcriti}{r_{\text{crit},i}}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}}$:</p>

$$
\class{term-d3-sonic-bal}{\class{sym-carry}{\gamma_{\text{co}}}\class{sym-wi}{w_{i-1}}^2 + \frac{2\class{sym-gammagas}{\gamma}}{\class{sym-gammagas}{\gamma}-1}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}\left(1 - \class{sym-rcriti}{r_{\text{crit},i}}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}}\right) = \class{sym-gammagas}{\gamma}\class{sym-rgas}{R_{\text{gas}}}\class{sym-ti}{T_{i-1}}\class{sym-rcriti}{r_{\text{crit},i}}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}}}.
$$

  <p>Collecting $\class{sym-rcriti}{r_{\text{crit},i}}^{(\class{sym-gammagas}{\gamma}-1)/\class{sym-gammagas}{\gamma}}$ yields <code>IdealGas.critical_pr()</code> directly. Because tooth 1 starts from $\class{sym-wi}{w_0} = 0$, it has the standard static ratio $(2/(\class{sym-gammagas}{\gamma}+1))^{\class{sym-gammagas}{\gamma}/(\class{sym-gammagas}{\gamma}-1)}$, while downstream straight-through teeth choke at higher $\class{sym-rcriti}{r_{\text{crit},i}}$.</p>
</div>

</div>
</details>

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 5 · Interactive Cavity Pressure Distribution, Carry-Over &amp; Choking Explorer</h3>
    <div class="seg-group" role="tablist" aria-label="Select seal type for pressure plot">
      <button class="seg-btn" data-ptype="stator" type="button">stator</button>
      <button class="seg-btn" data-ptype="rotor" type="button">rotor</button>
      <button class="seg-btn active" data-ptype="inter" type="button">inter</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Teeth Nₜ</span><strong id="lp-nt-val">16</strong></div><input id="lp-nt" type="range" min="3" max="20" step="1" value="16" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>p_out / p_in</span><strong id="lp-pr-val">0.31</strong></div><input id="lp-pr" type="range" min="0.10" max="0.90" step="0.01" value="0.31" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance Cᵣ</span><strong id="lp-cr-val">0.30 mm</strong></div><input id="lp-cr" type="range" min="0.15" max="0.60" step="0.01" value="0.30" /></div>
    </div>
    <svg id="lab-press-svg" viewBox="0 0 760 245" width="100%" role="img" aria-label="Normalized cavity pressure staircase and per-tooth pressure ratio versus momentum-augmented critical pressure ratio"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Total Leakage</div><div class="stat-val" id="lp-leak">—</div></div>
      <div class="stat-box"><div class="stat-label">Flow Regime</div><div class="stat-val" id="lp-choke">—</div></div>
      <div class="stat-box"><div class="stat-label">Last-Tooth PR</div><div class="stat-val" id="lp-lastpr">—</div></div>
      <div class="stat-box"><div class="stat-label">Carry-Over Factor</div><div class="stat-val" id="lp-carry">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Exact browser port of <code>_march()</code> and <code>_solve_pressure_distribution()</code>. On the right panel, switch from <code>inter</code> to <code>stator</code> to watch the dashed critical pressure ratio r<sub>crit,i</sub> rise across downstream teeth as carry-over kinetic energy γ<sub>co</sub>w²<sub>i−1</sub> builds up; lower <code>p_out / p_in</code> toward <code>0.10</code> to choke the last tooth (red dot).
  </figcaption>
</figure>
```

### 3.2 Circumferential Swirl & Wall-Shear Balance (`_solve_swirl_velocities`)

Leakage alone does not destabilize a rotor—**circumferential gas swirl** $\class{sym-vi}{V_i}$ does. Gas enters tooth 1 with inlet preswirl $\class{sym-v0}{V_0} = \class{sym-preswirl}{\text{preswirl}}\cdot(\class{sym-bigomega}{\Omega}\class{sym-r}{R})$ (`_solve_base_flow`, <button type="button" class="inline-code-ref" data-code-id="solver-entry" data-code-line="165">line 165</button>). Setting $\partial_{\class{sym-time}{t}} = \partial_{\class{sym-theta}{\theta}} = 0$ in the parent tangential momentum balance gives the steady equation solved by `brentq` on $[-\class{sym-a}{a_i}, +\class{sym-a}{a_i}]$ in each interior cavity $i = 1 \dots \class{sym-nt}{N_t}-1$ (<button type="button" class="inline-code-ref" data-code-id="swirl-wall-shear" data-code-line="540">labyrinth_seal.py:540–566</button>):

$$
\class{term-swirl-conv}{\class{sym-mdot}{\dot{m}}\left(\class{sym-vi}{V_i} - \class{sym-vin}{V_{\text{in},i}}\right)}
= \class{term-swirl-torque}{\class{sym-li}{L_i}\left(\class{sym-taur}{\tau_{r,i}}\,\class{sym-ar}{a_r} - \class{sym-taus}{\tau_{s,i}}\,\class{sym-as}{a_s}\right)},
\qquad
\class{sym-vout}{V_{\text{out},i}} = \class{term-jk-mix}{(1 - \class{sym-mf}{m_f})\class{sym-vin}{V_{\text{in},i}} + \class{sym-mf}{m_f}\class{sym-vi}{V_i}},
$$

```{raw} html
<div class="eq-code-bar" id="eq-swirl-balance">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="swirl-wall-shear" data-code-line="540">labyrinth_seal.py:486–569 · _solve_swirl_velocities</button>
</div>
```

with $\class{sym-vin}{V_{\text{in},i}} = \class{sym-vout}{V_{\text{out},i-1}}$. In the classic model (`use_jenny_kanki=False`), $\class{sym-mf}{m_f} = 1$ and $\class{sym-kout}{k_{\text{out},i}} = 1$, so the jet leaves cavity $i$ fully mixed at $\class{sym-vout}{V_{\text{out},i}} = \class{sym-vi}{V_i}$. With `use_jenny_kanki=True`, only fraction $\class{sym-mf}{m_f}$ mixes with the cavity vortex (`kout[0] = 0.0`, `kout[i] = vout[i] / v[i]`).

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: steady swirl equilibrium, two-point Sutherland viscosity &amp; Jenny–Kanki mixing</span><button type="button" class="pill-badge code-ref-btn" data-code-id="swirl-wall-shear" data-code-line="518">labyrinth_seal.py:486–569</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Fit Sutherland constants $(\class{sym-suthb}{b}, \class{sym-suths}{S})$ from two reference states</div>
  <p>Writing $\class{sym-mu}{\mu} = \class{sym-suthb}{b}\class{sym-ti}{T}^{3/2}/(\class{sym-suths}{S} + \class{sym-ti}{T})$ in reciprocal form $\phi(\class{sym-ti}{T}) = \class{sym-ti}{T}^{3/2}/\class{sym-mu}{\mu} = (\class{sym-suths}{S} + \class{sym-ti}{T})/\class{sym-suthb}{b}$ turns the two reference points $(T_1, \mu_1)$ and $(T_2, \mu_2)$ into an exact linear solve (lines 516–521):</p>

$$
\class{term-d3-suth-fit}{\class{sym-suthb}{b} = \frac{T_2 - T_1}{\phi_2 - \phi_1}, \qquad \class{sym-suths}{S} = \class{sym-suthb}{b}\,\phi_1 - T_1}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Balance wall shear torques against through-flow momentum</div>
  <p>When $\class{sym-vi}{V_i} > \class{sym-ar}{a_r}/(\class{sym-ar}{a_r}+\class{sym-as}{a_s}) \cdot \class{sym-bigomega}{\Omega}\class{sym-r}{R}$ (high inlet preswirl), stator drag $\class{sym-taus}{\tau_{s,i}}\class{sym-as}{a_s}$ exceeds rotor drag $\class{sym-taur}{\tau_{r,i}}\class{sym-ar}{a_r}$ so swirl decays axially toward the asymptotic equilibrium where $\class{sym-taur}{\tau_{r,i}}\class{sym-ar}{a_r} = \class{sym-taus}{\tau_{s,i}}\class{sym-as}{a_s}$. When inlet preswirl is zero (swirl-braked), rotor drag builds swirl gradually along the cavities—leaving average swirl much lower and cutting $\class{sym-kxy}{k_{xy}}$.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Why Jenny–Kanki mixing reduces $\class{sym-kxy}{k_{xy}}$ most strongly on straight-through stator seals</div>
  <p>In a straight-through stator seal, the through-flow jet skims the smooth shaft and exchanges only $\class{sym-mf}{m_f} = 0.15$ of its tangential momentum with each cavity vortex (versus $0.90$ in an interlocking seal). Scaling the momentum-perturbation coupling by $\class{sym-mf}{m_f}$ and $\class{sym-kout}{k_{\text{out},i}}$ weakens circumferential momentum exchange in <code>cg[8]</code>, <code>cx[3]</code>, <code>cx[4]</code>, <code>cx[6]</code>, and <code>cx[7]</code>, lowering $\class{sym-kxy}{k_{xy}}$ from $47.4$ to $32.3\text{ kN/m}$ on the 16-tooth stator benchmark.</p>
</div>

</div>
</details>

When the rotor whirls off-center by eccentricity $\class{sym-ecc}{e}$, cavity swirl $\class{sym-vi}{V_i}$ drags the high-pressure lobe **ahead** of the minimum-clearance point in the direction of rotation, creating a **tangential follower force** $\class{sym-ft}{F_t} = \class{sym-kxy}{k_{xy}}\class{sym-ecc}{e}$ that pushes the rotor forward along its orbit against stabilizing direct damping $\class{sym-fd}{F_d} = -\class{sym-cxx}{c_{xx}}\class{sym-omega}{\omega}\class{sym-ecc}{e}$. Swirl brakes drive $\class{sym-preswirl}{\text{preswirl}} \to 0$ (or negative) to suppress this mechanism.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 6 · Interactive Swirl Profile, Jenny–Kanki Mixing &amp; Destabilizing Follower Force</h3>
    <div class="seg-group" role="tablist" aria-label="Select seal type for swirl plot">
      <button class="seg-btn active" data-swtype="stator" type="button">stator</button>
      <button class="seg-btn" data-swtype="rotor" type="button">rotor</button>
      <button class="seg-btn" data-swtype="inter" type="button">inter</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Inlet preswirl</span><strong id="sw-pre-val">0.98</strong></div><input id="sw-pre" type="range" min="-0.20" max="1.00" step="0.02" value="0.98" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Rotor Speed Ω</span><strong id="sw-rpm-val">8000 RPM</strong></div><input id="sw-rpm" type="range" min="3000" max="15000" step="500" value="8000" /></div>
    </div>
    <div class="controls-bar">
      <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="sw-jk" type="checkbox" /> <code>use_jenny_kanki=True</code></label>
    </div>
    <svg id="lab-swirl-svg" viewBox="0 0 760 245" width="100%" role="img" aria-label="Eccentric rotor follower force and cavity swirl velocity ratio along labyrinth cavities"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Inlet Swirl V₀</div><div class="stat-val" id="sw-vin">—</div></div>
      <div class="stat-box"><div class="stat-label">Exit Swirl V_end</div><div class="stat-val" id="sw-vout">—</div></div>
      <div class="stat-box"><div class="stat-label">Solved k_xy (sync)</div><div class="stat-val" id="sw-kxy">—</div></div>
      <div class="stat-box"><div class="stat-label">Solved c_xx (sync)</div><div class="stat-val" id="sw-cxx">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Left vectors scale directly with live <code>LabyrinthSolver</code> synchronous coefficients k<sub>xy</sub> and c<sub>xx</sub>·Ω. Drag <strong>Inlet preswirl</strong> from <code>0.98</code> to <code>0.00</code> (swirl brake) or toggle <code>use_jenny_kanki=True</code> on <code>stator</code> to see the dashed jet exit swirl V<sub>out,i</sub> lag behind cavity swirl V<sub>i</sub> and cut k<sub>xy</sub>.
  </figcaption>
</figure>
```

---

## 4. First Order: Linearized Perturbation, Block-Tridiagonal System & Dynamic Coefficients

**Separation of rotor speed $\class{sym-bigomega}{\Omega}$ and whirl frequency $\class{sym-omega}{\omega}$:** The steady base flow and its two Jacobian tables $\class{sym-cg}{\text{cg}[0..8, i]}$ (continuity, <button type="button" class="inline-code-ref" data-code-id="gradient-tables" data-code-line="570">labyrinth_seal.py:570–591</button>) and $\class{sym-cx}{\text{cx}[0..7, i]}$ (tangential momentum, <button type="button" class="inline-code-ref" data-code-id="gradient-tables" data-code-line="593">lines 593–625</button>) depend **only** on rotor speed $\class{sym-bigomega}{\Omega}$. The whirl frequency $\class{sym-omega}{\omega}$ enters **only** in `_assemble_perturbation_system()` (<button type="button" class="inline-code-ref" data-code-id="perturbation-system" data-code-line="663">lines 642–730</button>) and `_solve_perturbation_system()` (<button type="button" class="inline-code-ref" data-code-id="perturbation-system" data-code-line="741">lines 732–789</button>).

Perturbing the clearance around $\class{sym-cr}{C_r}$ as $\class{sym-hfilm}{H_i} = \class{sym-cr}{C_r} + \class{sym-h1}{h_1}(\class{sym-theta}{\theta}, \class{sym-time}{t})$, cavity pressure as $\class{sym-pi}{p_i} + \class{sym-p1}{p'_i}(\class{sym-theta}{\theta}, \class{sym-time}{t})$, and swirl as $\class{sym-vi}{V_i} + \class{sym-v1}{v'_i}(\class{sym-theta}{\theta}, \class{sym-time}{t})$ linearizes the two cavity control-volume equations into:

$$
\begin{aligned}
&\class{term-s4-cont-stor}{\class{sym-cg0}{\text{cg}_{0,i}}\,\partial_{\class{sym-time}{t}}\class{sym-p1}{p'_i} + \class{sym-cg}{\text{cg}_{1,i}}\,\partial_{\class{sym-theta}{\theta}}\class{sym-p1}{p'_i}}
 + \class{term-s4-cont-swirl}{\class{sym-cg2}{\text{cg}_{2,i}}\,\partial_{\class{sym-theta}{\theta}}\class{sym-v1}{v'_i}}
 + \class{term-s4-cont-leak}{\class{sym-cg}{\text{cg}_{3,i}}\,\class{sym-p1}{p'_i} + \class{sym-cg}{\text{cg}_{4,i}}\,\class{sym-p1}{p'_{i+1}} + \class{sym-cg}{\text{cg}_{7,i}}\,\class{sym-p1}{p'_{i-1}}}
 = \class{term-s4-cont-rhs}{-\class{sym-cg}{\text{cg}_{5,i}}\,\partial_{\class{sym-time}{t}}\class{sym-h1}{h_1} - \class{sym-cg}{\text{cg}_{6,i}}\,\partial_{\class{sym-theta}{\theta}}\class{sym-h1}{h_1}}, \\[5pt]
&\class{term-s4-mom-inert}{\class{sym-cx}{\text{cx}_{1,i}}\,\partial_{\class{sym-time}{t}}\class{sym-v1}{v'_i} + \class{sym-cx}{\text{cx}_{2,i}}\,\partial_{\class{sym-theta}{\theta}}\class{sym-v1}{v'_i}}
 + \class{term-s4-mom-pres}{\class{sym-cx}{\text{cx}_{0,i}}\,\partial_{\class{sym-theta}{\theta}}\class{sym-p1}{p'_i}}
 + \class{term-s4-mom-damp}{\class{sym-cx}{\text{cx}_{3,i}}\,\class{sym-v1}{v'_i} + \class{sym-cx}{\text{cx}_{4,i}}\,\class{sym-v1}{v'_{i-1}}}
 + \class{term-s4-mom-pflux}{\class{sym-cx}{\text{cx}_{6,i}}\,\class{sym-p1}{p'_i} + \class{sym-cg}{\text{cg}_{8,i}}\,\class{sym-p1}{p'_{i-1}}}
 = \class{term-s4-mom-rhs}{-\class{sym-cx}{\text{cx}_{7,i}}\,\class{sym-h1}{h_1}}.
\end{aligned}
$$

```{raw} html
<div class="eq-code-bar" id="eq-perturbation">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="gradient-tables" data-code-line="570">labyrinth_seal.py:570–625 · cg &amp; cx Jacobians</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-system" data-code-line="663">labyrinth_seal.py:642–789 · 8×8 assembly &amp; LU</button>
</div>
```

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: Neumann linearization (<code>cg</code>, <code>cx</code>), 4-harmonic reduction (<code>cf₁..cf₉</code>) &amp; LU force extraction</span><button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-system" data-code-line="663">labyrinth_seal.py:570–789</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Linearize throttle flow and cavity shear into <code>cg[0..8, i]</code> and <code>cx[0..7, i]</code></div>
  <p>Following Childs &amp; Scharrer (1986), local axial mass-flux perturbations across tooth $i$ follow the Neumann pressure-squared form $\class{sym-mdot}{\dot{m}_i} \propto \class{sym-hfilm}{H_i}\sqrt{\class{sym-pi}{p_{i-1}}^2 - \class{sym-pi}{p_i}^2}$:</p>

$$
\class{sym-m1}{\dot{m}'_i} = \class{term-d4-neumann}{\frac{\class{sym-mdot}{\dot{m}}}{\class{sym-cr}{C_r}}\class{sym-h1}{h_1} + \frac{\class{sym-mdot}{\dot{m}}\,\class{sym-pi}{p_{i-1}}}{\class{sym-pi}{p_{i-1}}^2 - \class{sym-pi}{p_i}^2}\class{sym-p1}{p'_{i-1}} - \frac{\class{sym-mdot}{\dot{m}}\,\class{sym-pi}{p_i}}{\class{sym-pi}{p_{i-1}}^2 - \class{sym-pi}{p_i}^2}\class{sym-p1}{p'_i}}.
$$

  <p>Subtracting $\class{sym-m1}{\dot{m}'_i}$ from $\class{sym-m1}{\dot{m}'_{i+1}}$ cancels the uniform clearance term $(\class{sym-mdot}{\dot{m}}/\class{sym-cr}{C_r})\class{sym-h1}{h_1}$ in continuity and yields <code>cg[3]</code>, <code>cg[4]</code>, and <code>cg[7]</code> directly (lines 576–590). In momentum, differentiating Blasius shear $\class{sym-tau}{\tau} \propto \class{sym-rhoi}{\rho}^{1+\class{sym-blasm}{m_B}} |u|^{2+\class{sym-blasm}{m_B}} \class{sym-dh}{D_h}^{\class{sym-blasm}{m_B}}$ gives velocity slope $(2 + \class{sym-blasm}{m_B})\class{sym-tau}{\tau}/u$ in <code>cx[3]</code> (lines 596–610) and clearance slope $-\class{sym-blasm}{m_B}\class{sym-tau}{\tau}\class{sym-dh}{D_h}/(2\class{sym-hcav}{H_c}^2)$ in <code>cx[7]</code> (lines 619–625).</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Expand in 4 forward/backward whirl harmonics to form 8×8 cavity blocks</div>
  <p>For elliptical or planar rotor whirl at frequency $\class{sym-omega}{\omega}$, every cavity pressure and swirl perturbation is expanded in four real travelling-wave harmonics:</p>

$$
\begin{aligned}
\class{sym-p1}{p'_i}(\class{sym-theta}{\theta}, \class{sym-time}{t})
&= \class{term-d4-harm}{p_{0,i}\cos(\class{sym-theta}{\theta} + \class{sym-omega}{\omega}\class{sym-time}{t}) + p_{1,i}\sin(\class{sym-theta}{\theta} + \class{sym-omega}{\omega}\class{sym-time}{t})} \\
&\quad + \class{term-d4-harm}{p_{2,i}\cos(\class{sym-theta}{\theta} - \class{sym-omega}{\omega}\class{sym-time}{t}) + p_{3,i}\sin(\class{sym-theta}{\theta} - \class{sym-omega}{\omega}\class{sym-time}{t})},
\end{aligned}
$$

  <p>and analogously $(v_{0,i}..v_{3,i})$ for $\class{sym-v1}{v'_i}$. Differentiating in $\class{sym-time}{t}$ and $\class{sym-theta}{\theta}$ turns $\partial_{\class{sym-time}{t}}$ and $\partial_{\class{sym-theta}{\theta}}$ into algebraic swaps that assemble the 9 cavity scalars $\class{sym-cf}{\text{cf}_1} = \class{sym-omega}{\omega}\class{sym-cg0}{\text{cg}_0} + \class{sym-cg}{\text{cg}_1}$, $\class{sym-cf}{\text{cf}_4} = -\class{sym-omega}{\omega}\class{sym-cg0}{\text{cg}_0} + \class{sym-cg}{\text{cg}_1}$, $\class{sym-cf}{\text{cf}_7} = \class{sym-omega}{\omega}\class{sym-cx}{\text{cx}_1} + \class{sym-cx}{\text{cx}_2}$, $\class{sym-cf}{\text{cf}_9} = -\class{sym-omega}{\omega}\class{sym-cx}{\text{cx}_1} + \class{sym-cx}{\text{cx}_2}$, and $\class{sym-omega}{\omega}$-independent $\class{sym-cf}{\text{cf}_2}, \class{sym-cf}{\text{cf}_3}, \class{sym-cf}{\text{cf}_5}, \class{sym-cf}{\text{cf}_6}, \class{sym-cf}{\text{cf}_8}$ (lines 663–701).</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Solve the 2-RHS linear system and integrate pressures around $2\pi \class{sym-r}{R} \class{sym-li}{L_i}$</div>
  <p><code>_solve_perturbation_system()</code> checks $\class{sym-cond}{\kappa(\mathbf{A})}$, factors $\class{sym-amat}{\mathbf{A}}$ once with <code>scipy.linalg.lu_factor</code>, and solves $\class{sym-amat}{\mathbf{A}}\mathbf{x} = \class{sym-rhs}{\mathbf{b}}$ simultaneously for direct (col 0) and cross (col 1) whirl excitations. Integrating $-\class{sym-p1}{p'_i}\cos\class{sym-theta}{\theta}$ and $-\class{sym-p1}{p'_i}\sin\class{sym-theta}{\theta}$ around $\class{sym-theta}{\theta} \in [0, 2\pi]$ over all $\class{sym-ncav}{N_{\text{cav}}}$ cavities gives (lines 762–788):</p>

$$
\begin{aligned}
\class{term-d4-extract}{\class{sym-kxx}{k_{xx}} = \pi \class{sym-r}{R}\class{sym-li}{L_i}\sum_{i=1}^{\class{sym-ncav}{N_{\text{cav}}}}(p_{1,i}^D + p_{3,i}^D)}, &\qquad
\class{term-d4-extract}{\class{sym-kxy}{k_{xy}} = \pi \class{sym-r}{R}\class{sym-li}{L_i}\sum_{i=1}^{\class{sym-ncav}{N_{\text{cav}}}}(p_{0,i}^C - p_{2,i}^C)}, \\[4pt]
\class{term-d4-extract}{\class{sym-cxx}{c_{xx}} = -\frac{\pi \class{sym-r}{R}\class{sym-li}{L_i}}{\class{sym-omega}{\omega}}\sum_{i=1}^{\class{sym-ncav}{N_{\text{cav}}}}(p_{0,i}^D - p_{2,i}^D)}, &\qquad
\class{term-d4-extract}{\class{sym-cxy}{c_{xy}} = \frac{\pi \class{sym-r}{R}\class{sym-li}{L_i}}{\class{sym-omega}{\omega}}\sum_{i=1}^{\class{sym-ncav}{N_{\text{cav}}}}(p_{1,i}^C + p_{3,i}^C)}.
\end{aligned}
$$
</div>

</div>
</details>

Because interior cavity $i$ exchanges flow only with neighbors $i-1$ and $i+1$, the global $8\class{sym-ncav}{N_{\text{cav}}} \times 8\class{sym-ncav}{N_{\text{cav}}}$ matrix $\class{sym-amat}{\mathbf{A}}$ is **block-tridiagonal** (`CONTINUITY_ROWS = (0,1,2,3)`, `MOMENTUM_ROWS = (4,5,6,7)`):

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 7 · Interactive 8×8 Cavity Block of Perturbation Matrix <code>A</code></h3>
    <div class="seg-group" role="tablist" aria-label="Select perturbation matrix block">
      <button class="seg-btn active" data-pblock="diag" type="button">Diagonal Aᵢ,ᵢ</button>
      <button class="seg-btn" data-pblock="up" type="button">Upstream Aᵢ,ᵢ₋₁</button>
      <button class="seg-btn" data-pblock="dn" type="button">Downstream Aᵢ,ᵢ₊₁</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="matrix-layout">
      <div>
        <div id="pert-grid" class="matrix-grid" aria-label="8 by 8 cavity perturbation matrix block"></div>
        <div class="legend-row">
          <span class="legend-item"><span class="legend-swatch" style="background: var(--surface-tint); border-color: var(--plot-blue)"></span> Continuity–Pressure</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--info-100); border-color: var(--plot-cyan)"></span> Continuity–Swirl</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--warning-100); border-color: var(--plot-orange)"></span> Momentum–Pressure</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--danger-100); border-color: var(--plot-red)"></span> Momentum–Swirl</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--success-100); border-color: var(--plot-green)"></span> Downstream Outflow</span>
        </div>
      </div>
      <div class="matrix-inspector" id="pert-inspector">
        <h4>Click any cell to inspect</h4>
        <p>Switch between <strong>Diagonal Aᵢ,ᵢ</strong>, <strong>Upstream Aᵢ,ᵢ₋₁</strong>, and <strong>Downstream Aᵢ,ᵢ₊₁</strong> to inspect the exact symbolic formula, line number, and live numeric value at Cavity 8 of the 16-tooth Childs &amp; Scharrer air seal (8000 RPM).</p>
      </div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Each interior cavity contributes one 8×8 diagonal block plus upstream/downstream neighbor blocks (<code>cx[5] = 0</code>, so downstream momentum coupling vanishes). Only <code>cf₁, cf₄, cf₇, cf₉</code> and the RHS depend on whirl frequency ω—allowing <code>solve_row()</code> and <code>solve_grid()</code> to reuse one base flow across many whirl frequencies.
  </figcaption>
</figure>
```

### Force Model, Whirl-Frequency Dependence & 2-D Coefficient Tables

Integrating the cavity pressure perturbations yields the centered isotropic rotordynamic force model with zero added-mass terms ($\class{sym-mxx}{m_{xx}} = 0$):

$$
\class{term-force-mat}{-\begin{bmatrix} \class{sym-fx}{F_x} \\ \class{sym-fx}{F_y} \end{bmatrix}
= \begin{bmatrix} \class{sym-kxx}{k_{xx}}(\class{sym-omega}{\omega}) & \class{sym-kxy}{k_{xy}}(\class{sym-omega}{\omega}) \\ -\class{sym-kxy}{k_{xy}}(\class{sym-omega}{\omega}) & \class{sym-kxx}{k_{xx}}(\class{sym-omega}{\omega}) \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}
+ \begin{bmatrix} \class{sym-cxx}{c_{xx}}(\class{sym-omega}{\omega}) & \class{sym-cxy}{c_{xy}}(\class{sym-omega}{\omega}) \\ -\class{sym-cxy}{c_{xy}}(\class{sym-omega}{\omega}) & \class{sym-cxx}{c_{xx}}(\class{sym-omega}{\omega}) \end{bmatrix} \begin{bmatrix} \dot{x} \\ \dot{y} \end{bmatrix}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-force-model">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="perturbation-system" data-code-line="761">labyrinth_seal.py:756–789 · LU force extraction</button>
</div>
```

- **Signs & physics:** Negative direct stiffness ($\class{sym-kxx}{k_{xx}} < 0$) is typical of labyrinth gas seals—they are slightly decentering and carry no static rotor load. Positive $\class{sym-kxy}{k_{xy}} > 0$ drives forward whirl, while positive $\class{sym-cxx}{c_{xx}} > 0$ damps it; net stability at forward whirl frequency $\class{sym-omega}{\omega}$ is governed by effective damping $\class{sym-ceff}{C_{\text{eff}}(\omega)} = \class{sym-cxx}{c_{xx}} - \class{sym-kxy}{k_{xy}}/\class{sym-omega}{\omega}$.
- **Why $\class{sym-mxx}{m_{xx}} = 0$ and 2-D tables:** As $\class{sym-omega}{\omega}$ grows, gas compressibility inside the cavities makes $\class{sym-kxx}{k_{xx}}(\class{sym-omega}{\omega})$ drop more negative while $\class{sym-cxx}{c_{xx}}(\class{sym-omega}{\omega})$ rises. Rather than fitting an approximate added mass, `LabyrinthSeal(..., frequency=...)` stores a 2-D `(speed, frequency)` table directly via `solve_grid()` (<button type="button" class="inline-code-ref" data-code-id="solver-entry" data-code-line="149">labyrinth_seal.py:149–160</button>, <button type="button" class="inline-code-ref" data-code-id="element-assembly" data-code-line="1074">1065–1115</button>) for `Rotor.run_modal(..., matched_whirl=True)` and `run_freq_response()`. Omitting `frequency=` evaluates the synchronous diagonal $\class{sym-omega}{\omega} = \class{sym-bigomega}{\Omega}$.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 8 · Live Whirl-Frequency Sweep (<code>k_xx, k_xy, c_xx, C_eff</code>) &amp; Animated Orbit Forces</h3>
    <button class="copy-btn" id="lab-fq-play" type="button">⏸ Pause Orbit</button>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Golden benchmark presets">
      <button class="preset-btn" type="button" data-freq-preset="cs_inter">Childs &amp; Scharrer Inter (0.98)</button>
      <button class="preset-btn" type="button" data-freq-preset="braked">Swirl-Braked Inter (0.00)</button>
      <button class="preset-btn" type="button" data-freq-preset="stator_jk">Stator + Jenny–Kanki (0.98)</button>
      <button class="preset-btn" type="button" data-freq-preset="rotor_025">Rotor Teeth (0.25 mm, 0.30)</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Inlet preswirl</span><strong id="lab-fq-pre-val">0.98</strong></div><input id="lab-fq-pre" type="range" min="-0.20" max="1.00" step="0.02" value="0.98" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Rotor Speed Ω</span><strong id="lab-fq-rpm-val">8000 RPM</strong></div><input id="lab-fq-rpm" type="range" min="4000" max="14000" step="500" value="8000" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Whirl freq. ω/(2π)</span><strong id="lab-fq-hz-val">133 Hz</strong></div><input id="lab-fq-hz" type="range" min="20" max="260" step="5" value="133" /></div>
    </div>
    <svg id="lab-orbit-svg" viewBox="0 0 760 194" width="100%" role="img" aria-label="Animated forward whirl orbit showing radial force, cross-coupled follower force, and direct damping force"></svg>
    <svg id="lab-freq-svg" viewBox="0 0 760 232" width="100%" role="img" aria-label="Whirl-frequency dependence of direct stiffness k_xx, cross-coupled stiffness k_xy, direct damping c_xx, and effective damping C_eff"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Total Leakage</div><div class="stat-val" id="lab-fq-leak">—</div></div>
      <div class="stat-box"><div class="stat-label">Stiffness k_xx / k_xy</div><div class="stat-val" id="lab-fq-kk">—</div></div>
      <div class="stat-box"><div class="stat-label">Damping c_xx / c_xy</div><div class="stat-val" id="lab-fq-cc">—</div></div>
      <div class="stat-box"><div class="stat-label">Effective Damping &amp; cond(A)</div><div class="stat-val" id="lab-fq-ceff">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Full 8N<sub>cav</sub>×8N<sub>cav</sub> perturbation LU solver running live in the browser (matching Python <code>LabyrinthSeal</code> to machine precision on the golden benchmarks in <code>test_labyrinth.py</code>). Click <strong>Swirl-Braked Inter</strong> to watch C<sub>eff</sub>(ω) cross above zero (turning the net tangential force green), or drag <strong>Whirl freq. ω/(2π)</strong> below synchronous 1X (purple dashed line) to see why subsynchronous modes suffer much worse C<sub>eff</sub> than synchronous 1X tables suggest.
  </figcaption>
</figure>
```

---

## 5. Architecture & Source-Code Map

ROSS separates the user-facing rotor element from the picklable flow solver and thermodynamic backend:

```text
Element                  (ross/element.py)
  └─ BearingElement      (ross/bearing_seal_element.py — 1-D/2-D K/C/M tables & plotting)
       └─ SealElement    (ross/bearing_seal_element.py — adds seal_leakage & pressure plot)
            └─ LabyrinthSeal  (ross/seals/labyrinth_seal.py — @check_units API & parallel pool)
                  ├─ .gas    : IdealGas | RealGas       (ross/seals/gas_model.py)
                  └─ .solver : LabyrinthSolver          (stateless-between-runs flow & LU solver)
```

| Pipeline Stage | Class & Method | Key Responsibility | Source Lines |
|---|---|---|---|
| **0. Gas setup** | `extract_gas_properties()`, `IdealGas`, `RealGas` | Inlet `ccp.State` properties, perfect-gas relations, or 120-pt inlet isentrope table | <button type="button" class="inline-code-ref" data-code-id="ideal-gas" data-code-line="1480">gas_model.py:1480–1561</button>, <button type="button" class="inline-code-ref" data-code-id="real-gas" data-code-line="1596">1596–1730</button> |
| **1. Solver entry & reset** | `LabyrinthSolver.solve`, `solve_row`, `solve_grid`, `_reset_state` | Base-flow reuse across whirl frequencies, `multiprocessing` grid, fresh state arrays | <button type="button" class="inline-code-ref" data-code-id="solver-entry" data-code-line="119">labyrinth_seal.py:119–189</button> |
| **2. Vermes seed** | `_solve_choked_flow_function()`, `_vermes_leakage()` | $\class{sym-cd}{C_d}(\class{sym-tw}{t}/\class{sym-cr}{C_r})$, carry-over $\class{sym-carry}{\gamma_{\text{co}}}$ guard, Vermes choked ratio & $\class{sym-mdotv}{\dot{m}_{\text{Vermes}}}$ | <button type="button" class="inline-code-ref" data-code-id="vermes-closures" data-code-line="213">labyrinth_seal.py:213–290</button> |
| **3. Pressure march** | `_throttle_pressure_ratio()`, `_critical_pr()`, `_march()`, `_solve_pressure_distribution()` | Per-tooth `brentq` throttle balance, momentum-augmented $\class{sym-rcriti}{r_{\text{crit},i}}$, bounded leakage bisection | <button type="button" class="inline-code-ref" data-code-id="pressure-march" data-code-line="292">labyrinth_seal.py:292–469</button> |
| **4. Swirl & gradients** | `_solve_swirl_velocities()` | Sutherland viscosity, Blasius shear `brentq`, Jenny–Kanki mixing, `cg[0..8]` & `cx[0..7]` | <button type="button" class="inline-code-ref" data-code-id="swirl-wall-shear" data-code-line="486">labyrinth_seal.py:486–569</button>, <button type="button" class="inline-code-ref" data-code-id="gradient-tables" data-code-line="570">570–625</button> |
| **5. Perturbation & LU** | `_assemble_perturbation_system()`, `_solve_perturbation_system()` | Block-tridiagonal $8\class{sym-ncav}{N_{\text{cav}}} \times 8\class{sym-ncav}{N_{\text{cav}}}$ assembly, `cond(A)` guard, 2-RHS `lu_solve` | <button type="button" class="inline-code-ref" data-code-id="perturbation-system" data-code-line="642">labyrinth_seal.py:642–789</button> |
| **6. Element assembly** | `LabyrinthSeal.__init__()` | `@check_units`, gas backend selection, parallel `solve_frequencies`, 1-D/2-D `SealElement` table | <button type="button" class="inline-code-ref" data-code-id="element-assembly" data-code-line="1065">labyrinth_seal.py:1065–1115</button> |

### Ideal vs. Real Dense-Gas Comparison

At high pressure, real-gas compressibility ($\class{sym-zcomp}{Z} < 1$) lifts gas density, leakage, and stiffness magnitude above ideal-gas predictions. On a 10-tooth interlocking methane seal (`shaft_diameter=145 mm`, `radial_clearance=0.3 mm`, `pitch=tooth_height=3.175 mm`, `preswirl=0.5`, 8000 RPM, $\class{sym-pin}{T_{\text{in}}} = 300\text{ K}$, HEOS):

| Pressure Drop | `gas_model` | Leakage (kg/s) | $\class{sym-kxx}{k_{xx}}$ (kN/m) | $\class{sym-kxy}{k_{xy}}$ (kN/m) | $\class{sym-cxx}{c_{xx}}$ (N·s/m) | $\class{sym-cxy}{c_{xy}}$ (N·s/m) |
|---|---|---:|---:|---:|---:|---:|
| 8 → 3 MPa ($\class{sym-zcomp}{Z_{\text{in}}} = 0.878$) | `"ideal"` (`IdealGas`) | 0.5501 | −333.34 | 98.32 | 196.43 | 321.41 |
| 8 → 3 MPa ($\class{sym-zcomp}{Z_{\text{in}}} = 0.878$) | `"real"` (`RealGas`, HEOS) | 0.5749 | −377.80 | 111.34 | 217.18 | 365.24 |
| 20 → 10 MPa ($\class{sym-zcomp}{Z_{\text{in}}} = 0.828$) | `"ideal"` (`IdealGas`) | 1.3046 | −879.37 | 244.02 | 476.78 | 847.61 |
| 20 → 10 MPa ($\class{sym-zcomp}{Z_{\text{in}}} = 0.828$) | `"real"` (`RealGas`, HEOS) | 1.4369 | −1081.37 | 301.73 | 571.10 | 1044.96 |

---

## 6. Live Python Walkthrough (In Browser via Pyodide)

Edit the script below and click **▶ Run** (or press `Ctrl+Enter`) to inspect `LabyrinthSolver` internal state, compare high preswirl vs. a swirl-braked inlet vs. `use_jenny_kanki=True`, and build a 2-D `(speed, frequency)` whirl sweep directly in your browser.

```{raw} html
<div class="py-runner" data-title="walkthrough_labyrinth_seal.py">
  <textarea>import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ross.seals.labyrinth_seal import LabyrinthSeal
from ross.units import Q_


def make_seal(preswirl=0.98, seal_type="inter", use_jenny_kanki=False, frequency=None):
    return LabyrinthSeal(
        n=0,
        shaft_diameter=Q_(145, "mm"),
        radial_clearance=Q_(0.3, "mm"),
        n_teeth=16,
        pitch=Q_(3.175, "mm"),
        tooth_height=Q_(3.175, "mm"),
        tooth_width=Q_(0.1524, "mm"),
        seal_type=seal_type,
        inlet_pressure=308000,
        outlet_pressure=94300,
        inlet_temperature=283.15,
        speed=Q_([8000], "RPM"),
        preswirl=preswirl,
        frequency=frequency,
        use_jenny_kanki=use_jenny_kanki,
        molar_mass=28.96807,
        gamma=1.41,
        reference_temperatures=[283.15, 282.60903080958565],
        reference_viscosities=[1.7746561138374613e-05, 1.7687886306966975e-05],
    )


# 1. Compare high preswirl, swirl-braked inlet, and stator Jenny-Kanki mixing
freqs_hz = np.arange(30.0, 251.0, 20.0)
omega_whirl = 2 * np.pi * freqs_hz

seal_swirl = make_seal(preswirl=0.98, frequency=omega_whirl)
seal_brake = make_seal(preswirl=0.00, frequency=omega_whirl)
seal_stator_jk = make_seal(preswirl=0.98, seal_type="stator", use_jenny_kanki=True)

# 2. Drive LabyrinthSolver directly at 8000 RPM synchronous to inspect internal arrays
omega = Q_(8000, "RPM").to("rad/s").m
solver = seal_swirl.solver
solver._solve_base_flow(omega)
res_swirl = solver._solve_whirl(omega)

solver_brake = seal_brake.solver
solver_brake._solve_base_flow(omega)
res_brake = solver_brake._solve_whirl(omega)

print(
    f"n_stations = {solver.n_stations}, n_cavities = {solver.n_cavities}, "
    f"ndof = {solver.ndof}"
)
print(
    f"Leakage (inter)     = {res_swirl['seal_leakage']:.5f} kg/s  "
    f"(cond(A) = {res_swirl['pert_condition_number']:.2e})"
)
print(
    f"Inter preswirl 0.98 : kxx = {res_swirl['kxx']:9.1f} N/m, "
    f"kxy = {res_swirl['kxy']:8.1f} N/m, cxx = {res_swirl['cxx']:6.2f} N·s/m"
)
print(
    f"Inter swirl brake 0 : kxx = {res_brake['kxx']:9.1f} N/m, "
    f"kxy = {res_brake['kxy']:8.1f} N/m, cxx = {res_brake['cxx']:6.2f} N·s/m"
)
print(
    f"Stator Jenny-Kanki  : kxx = {seal_stator_jk.kxx[0]:9.1f} N/m, "
    f"kxy = {seal_stator_jk.kxy[0]:8.1f} N/m, cxx = {seal_stator_jk.cxx[0]:6.2f} N·s/m"
)
print(
    f"Cross-coupled kxy reduction with swirl brake: "
    f"{(1 - res_brake['kxy'] / res_swirl['kxy']) * 100:.1f}%"
)

# 3. Plot cavity pressure, swirl profile, and 2-D whirl-frequency effective damping
u_surf = omega * solver.shaft_radius
stations = np.arange(solver.n_stations)
cavities = np.arange(solver.n_teeth)

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=(
        "Cavity Pressure (kPa)",
        "Swirl Ratio V / (Ω·R)",
        "Effective Damping Ceff(ω) (N·s/m)",
    ),
)
fig.add_trace(
    go.Scatter(x=stations, y=solver.p / 1e3, mode="lines+markers", name="p (kPa)"),
    row=1,
    col=1,
)
for label, s_obj, sol_obj in [
    ("preswirl = 0.98", seal_swirl, solver),
    ("preswirl = 0.00", seal_brake, solver_brake),
]:
    ceff = np.asarray(s_obj.cxx)[0] - np.asarray(s_obj.kxy)[0] / omega_whirl
    fig.add_trace(
        go.Scatter(
            x=cavities,
            y=sol_obj.v[: sol_obj.n_teeth] / u_surf,
            mode="lines+markers",
            name=label,
            legendgroup=label,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_hz,
            y=ceff,
            mode="lines+markers",
            name=label,
            legendgroup=label,
            showlegend=False,
        ),
        row=1,
        col=3,
    )
fig.add_hline(y=0, line_dash="dot", row=1, col=3)
fig.update_xaxes(title_text="Station", row=1, col=1)
fig.update_xaxes(title_text="Cavity", row=1, col=2)
fig.update_xaxes(title_text="Whirl frequency (Hz)", row=1, col=3)
fig.update_layout(
    height=360, title="LabyrinthSeal Internal Flow & 2-D Whirl Sweep (8000 RPM)"
)
fig.show()</textarea>
</div>
```

---

## 7. Changes from Earlier Versions & Limitations

### Improvements in Current Implementation

| Area | Change in Current ROSS |
|---|---|
| **Solver separation** | Flow physics moved into picklable `LabyrinthSolver` (owned as `seal.solver`); `LabyrinthSeal` wraps it as a `SealElement` and parallelizes runs with more than 4 speeds. |
| **Root-finding & choking** | Replaced legacy manual loops with bracketed `scipy.optimize.brentq`, per-tooth momentum-augmented `_critical_pr(i)`, bounded bisection (`MAX_LEAKAGE_ITERATIONS = 200`), rejection of near-choked overshoots below `outlet_pressure`, and real-gas choke-onset termination. |
| **Real-gas backend** | Added 1-D inlet-isentrope `RealGas` (`gas_model="real"`) and fixed `RealGas.cg2()` to use cavity density $\class{sym-rhoi}{\rho}\class{sym-acav}{A}/\class{sym-r}{R}$ directly rather than $(\class{sym-pi}{p}/\class{sym-r}{R})\,\class{sym-cg0}{\text{cg}_0}$. |
| **2-D `(speed, frequency)` tables** | Separated rotor speed $\class{sym-bigomega}{\Omega}$ (`_solve_base_flow`) from whirl frequency $\class{sym-omega}{\omega}$ (`_solve_whirl`), enabling `solve_row()`, `solve_grid()`, and `Rotor.run_modal(..., matched_whirl=True)`. |
| **API cleanup** | Removed broken `analz="LEAKAGE"` mode (dynamic coefficients and leakage are always computed together) and renamed `iopt1` to `use_jenny_kanki`. |

### Physical Assumptions & Limitations

- **Single-control-volume (1-CV) cavity model:** Treats each cavity as one bulk swirl velocity $\class{sym-vi}{V_i}$ {cite}`childs1986iwatsubo` rather than splitting jet and vortex zones as in Scharrer's two-control-volume model {cite}`scharrer1988theory`; `use_jenny_kanki=True` partially recovers jet-vs-cavity momentum lag.
- **Isentropic throttle vs. isothermal storage:** Steady cavity pressures and temperatures follow an isentrope across teeth, while unsteady cavity density storage $\class{sym-cg0}{\text{cg}_0} = \class{sym-acav}{A}(\partial\rho/\partial p)_T$ is linearized isothermally without an explicit cavity energy perturbation equation.
- **Single-phase 1-D real-gas table:** `RealGas` tabulates only the inlet isentrope down to $0.5\,\class{sym-pout}{p_{\text{out}}}$; if that isentrope crosses a phase boundary (condensation dome), construction raises `RuntimeError`.
- **Uniform geometry & conditioning guard:** All teeth share one clearance $\class{sym-cr}{C_r}$, pitch $\class{sym-li}{L_i}$, height $\class{sym-b}{B}$, and tip width $\class{sym-tw}{t}$ (`n_teeth >= 2`, $\class{sym-carry}{\gamma_{\text{co}}} < 1$). High-pressure or large-$\class{sym-nt}{N_t}$ perturbation matrices trigger a warning when $\class{sym-cond}{\kappa(\mathbf{A})} \ge 10^6$ and raise `ValueError` when $\class{sym-cond}{\kappa(\mathbf{A})} \ge 3\times 10^8$ (<button type="button" class="inline-code-ref" data-code-id="perturbation-system" data-code-line="746">labyrinth_seal.py:746–754</button>).
- **Zero added mass:** Added-mass matrices are identically zero ($\class{sym-mxx}{m_{xx}} = 0$); use `frequency=` when accurate subsynchronous whirl-frequency dependence is needed.

---

## 8. References

```{bibliography}
:filter: docname in docnames
```

```{raw} html
<script src="../_static/ross-code-inspector.js"></script>
<script src="../_static/labyrinth-seal.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
