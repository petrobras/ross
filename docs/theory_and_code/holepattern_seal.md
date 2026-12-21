# How the `HolePatternSeal` Code Works

This walkthrough pairs the **bulk-flow compressible gas theory** of hole-pattern and honeycomb annular seals {cite}`nelson1984analysis,nelson1985rotordynamic,kleynhans1996acoustic,kleynhans1996,childs2004rotordynamic` with its **exact implementation** in `ross/seals/holepattern_seal.py` and `ross/seals/gas_model.py`. [tutorial_seals](../user_guide/tutorial_seals.ipynb) shows how to build and use the seal; this page explains the governing equations, friction laws, gas closures, base-flow and perturbation solvers, and coefficient conventions line by line.

**Notation.** $z$ axial coordinate, $\theta$ circumferential angle, $H$ radial clearance, $R$ rotor radius, $\omega$ rotor speed, $\Omega$ whirl frequency, $u$ and $w$ axial and circumferential bulk velocities, $G = \rho u$ mass flux, $d$ hole diameter, $h_d$ physical hole depth, $\gamma$ hole area ratio, $H_d = \gamma h_d$ volume-equivalent cell depth, $\xi_i$ and $\xi_e$ entrance and exit loss coefficients. Subscript $0$ is the base flow, subscript $1$ the first-order perturbation.

---

## 1. Physical Anatomy, Cell Storage & Wall Friction Laws

A **hole-pattern (or honeycomb) annular gas seal** pairs a smooth spinning rotor with a stator wall machined with an array of blind circular holes (or hexagonal cells). Unlike a labyrinth seal—which throttles flow across discrete teeth—a hole-pattern seal acts as a single continuous annular control volume of constant radial clearance $H$ and flow area $2\pi R H$ (leakage $\dot{m} = G \cdot 2\pi R H$), modified in two coupled ways by the stator holes:

1. **Steady flow (high stator roughness $f_s$):** The blind holes carry no net axial through-flow. Instead, recirculating vortices at the hole mouths strongly retard the wall flow, increasing the stator Fanning friction factor $f_s$ far above a smooth wall—cutting leakage and reducing circumferential swirl development.
2. **Whirling perturbation (acoustic gas storage $H_d$):** When the rotor whirls off-center at frequency $\Omega$, local pressure fluctuations $p_1$ compress and expand gas into and out of the blind holes. Each unit area of stator stores $H_d \rho_1 = H_d \rho_0 \kappa_s p_1$, where $\kappa_s = 1 / (\rho a^2)$ is the isentropic compressibility and $H_d = \gamma h_d$ is the volume-equivalent depth (`cell_depth = hole_depth * hole_area_ratio`; `cell_length` and `cell_width` are stored for backwards compatibility and not used by the solver). That phase-lagged acoustic breathing makes both stiffness $K(\Omega)$ and damping $C(\Omega)$ strongly frequency dependent.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · Interactive Hole-Pattern Seal Anatomy &amp; Cell-Breathing Animation</h3>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-group" role="tablist" aria-label="Select flow regime animation">
        <button class="seg-btn" data-hp-mode="steady" type="button">Steady Base Flow</button>
        <button class="seg-btn active" data-hp-mode="whirl" type="button">Whirling Perturbation</button>
      </div>
      <button class="copy-btn" id="hp-anat-play" type="button">⏸ Pause</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Hole depth h_d</span><strong id="hp-anat-hd-val">3.30 mm</strong></div><input id="hp-anat-hd" type="range" min="0.0" max="4.5" step="0.1" value="3.30" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Area ratio γ</span><strong id="hp-anat-gamma-val">0.68</strong></div><input id="hp-anat-gamma" type="range" min="0.0" max="0.85" step="0.02" value="0.68" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance H</span><strong id="hp-anat-cr-val">0.20 mm</strong></div><input id="hp-anat-cr" type="range" min="0.10" max="0.40" step="0.02" value="0.20" /></div>
    </div>
    <svg id="hp-anatomy-svg" viewBox="0 0 760 264" width="100%" role="img" aria-label="Animated cross-section of a hole-pattern annular gas seal showing rotor, clearance, stator holes, and cell breathing"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Equiv. Cell Depth H_d</div><div class="stat-val" id="hp-anat-cd">—</div></div>
      <div class="stat-box"><div class="stat-label">Annular Area 2πRH</div><div class="stat-val" id="hp-anat-area">—</div></div>
      <div class="stat-box"><div class="stat-label">Est. Stator (nₛ, mₛ)</div><div class="stat-val" id="hp-anat-nsms">—</div></div>
      <div class="stat-box"><div class="stat-label">Active Cell Physics</div><div class="stat-val" id="hp-anat-role">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Switch between <strong>Steady Base Flow</strong> (recirculating vortices raising wall roughness f<sub>s</sub> with zero net cell flux) and <strong>Whirling Perturbation</strong> (rotor motion h<sub>1</sub>(t) driving phase-lagged gas storage H<sub>d</sub>κ<sub>s</sub>∂<sub>t</sub>p<sub>1</sub> into the blind holes). Adjust h<sub>d</sub>, γ, or H to update H<sub>d</sub> = γ·h<sub>d</sub> and the estimated Blasius parameters in real time.
  </figcaption>
</figure>
```

### Wall Shear & Friction Models (`HolePatternSolver.shear`, lines 694–764)

Both friction models use the **Fanning shear stress** $\tau = \frac{1}{2}\rho f U \mathbf{U}$ with hydraulic diameter $2H$, wall-relative bulk speeds $U_s = \sqrt{u^2 + w^2}$ and $U_r = \sqrt{u^2 + (w - R\omega)^2}$, and local Reynolds numbers $\mathrm{Re}_s = 2\rho U_s H/\mu$ and $\mathrm{Re}_r = 2\rho U_r H/\mu$:

$$
\begin{aligned}
\tau_x &= \tfrac{1}{2}\rho u \left(\alpha_s U_s f_s + U_r f_r\right), \qquad
\tau_\theta = \tfrac{1}{2}\rho \left(\alpha_s w U_s f_s + (w - R\omega) U_r f_r\right), \\
\tau_{r\theta} &= \tfrac{1}{2}\rho (w - R\omega) U_r f_r,
\end{aligned}
$$

where $\alpha_s$ is `stator_friction_scale` (default `1.0`). When `friction_model=None` (`holepattern_seal.py:2169–2184`), ROSS selects `"blasius"` automatically if any Blasius pair or hole geometry (`hole_diameter`, `hole_depth`, `hole_area_ratio`) is provided, and `"moody"` otherwise.

- **Blasius (`friction_model="blasius"`, lines 726–739):** Per-surface power laws $f_s = n_s \mathrm{Re}_s^{m_s}$ and $f_r = n_r \mathrm{Re}_r^{m_r}$, matching Hirs / ISOTSEAL {cite}`childs2004rotordynamic`. The smooth rotor defaults to Yamada's correlation $(n_r, m_r) = (0.0586, -0.217)$ {cite}`yamada1962resistance`. When `stator_blasius` is omitted and hole geometry is given, `estimate_hole_pattern_blasius()` (`holepattern_seal.py:145–320`) estimates $(n_s, m_s)$ from five primary-source ASME textured-stator datasets (`BLASIUS_LITERATURE_DATA`, lines 32–92) {cite}`childs1985analysis,ha1992friction,dsouza2002comparison,childs2004rotordynamic,vannarsdall2014static`:
  1. Each dataset is evaluated in $\log f_s$ at reference Reynolds numbers $\mathrm{Re}_1 = 10^4$ and $\mathrm{Re}_2 = 10^5$.
  2. $\log f_s$ is interpolated with inverse-distance-squared weights over normalized dimensionless coordinates $(\gamma,\; \log(h_d/d),\; \log(H/d))$, avoiding the parameter-correlation overshoot of interpolating $(n_s, m_s)$ directly.
  3. Effective $(n_s, m_s)$ are recovered from the two interpolated $\log f_s$ values. Out-of-range ratios are clamped to the tabulated bounds with a `UserWarning`.
  4. When measured or vendor leakage is known, `HolePatternSeal.from_leakage()` (lines 2408–2593) uses Brent's method on steady base-state solves (reusing one gas object) to scale $n_s$ at fixed $m_s$ until leakage matches.
- **Moody (`friction_model="moody"`, lines 740–763):** Fanning Moody formula on both walls,

$$
\begin{aligned}
f_r &= 0.001375\left[1 + \left(10^4 \frac{e_r}{H} + \frac{5\cdot 10^5 \mu}{\rho H U_r}\right)^{1/3}\right], \\
f_s &= 0.001375\left[1 + \left(10^4 \frac{e_s}{H} + \frac{5\cdot 10^5 \mu}{\rho H U_s}\right)^{1/3}\right],
\end{aligned}
$$

with `relative_roughness` $= e_r / H$ on the rotor and `stator_relative_roughness` $= e_s / H$ on the stator.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Wall Friction (<code>Blasius</code> vs. <code>Moody</code>) &amp; Literature Lookup Explorer</h3>
    <span class="pill-badge">holepattern_seal.py:32–320, 694–764</span>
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
| `point(p, T)` | `GasPoint` holding $\rho, (\partial\rho/\partial p)_T, (\partial\rho/\partial T)_p, h, c_p, (\partial h/\partial p)_T, \mu, (\partial\mu/\partial p)_T, (\partial\mu/\partial T)_p$ |
| `entropy(p, T)` | Specific entropy $s$ (only differences enter the equations) |
| `temperature_ph(p, h, guess)` | Temperature inversion at constant $(p, h)$ |
| `temperature_ps(p, s, guess)` | Temperature inversion at constant $(p, s)$ |
| `widened(error)` | A gas object covering a wider $(p, T)$ domain, or re-raises `GasRangeError` |

`GasPoint` derives all thermodynamic slopes used by the bulk-flow and perturbation equations:

| Quantity | General Expression | Perfect-Gas Limit |
|---|---|---|
| `rho_p_s` | $(\partial\rho/\partial p)_s = a^{-2} = \rho_p - T \rho_T^2 / (\rho^2 c_p)$ | $1 / (\gamma R T)$ |
| `sound_speed` | $a = (\rho_p - T \rho_T^2 / (\rho^2 c_p))^{-1/2}$ | $\sqrt{\gamma R T}$ |
| `kappa_s` | $1 / (\rho a^2)$ | $1 / (\gamma p)$ |
| `p_rho`, `p_t` | $1 / \rho_p$, $-\rho_T / \rho_p$ | $R T$, $\rho R$ |
| `h_rho`, `h_t` | $h_p / \rho_p$, $c_p - h_p \rho_T / \rho_p$ | $0$, $c_p$ |
| `mu_rho`, `mu_t` | $\mu_p / \rho_p$, $\mu_T - \mu_p \rho_T / \rho_p$ | $0$, $d\mu/dT$ |

### 2.1 `gas_model="ideal"`: `SutherlandGas`

Models a perfect gas ($p = \rho R T$, $R = 8314 / M$, constant $\gamma$) with Sutherland viscosity $\mu = b T^{3/2} / (S + T)$ in closed form. When `gas_composition` is supplied, $M$ comes from the mixture, $\gamma = c_p/c_v$ is evaluated at the real inlet state, and $(b, S)$ are fitted to the equation-of-state viscosity at inlet pressure over 260–380 K (`holepattern_seal.py:2275–2305`). For dense gases the fit can yield $S < 0$, placing a pole at $T = -S$; states at or below it raise `GasRangeError` and fail that speed with a warning.

### 2.2 `gas_model="real"`: `TabulatedGas`

Queries the `ccp` equation of state (`ccp.config.EOS`: CoolProp HEOS {cite}`bell2014pure` or REFPROP {cite}`lemmon2018refprop`) on a **41 × 41 bicubic spline grid** without extrapolation:

- **Sheared along the inlet isentrope:** Node $(i, j)$ sits at $(p_i,\; T_{\text{lo}}(p_i) + \Delta T_j)$, where the cold edge $T_{\text{lo}}(p)$ tracks the inlet isentrope **5 K colder** and the uniform band $\Delta T$ clears the warmer of inlet and isenthalpic temperature by 25 K at the lowest pressure. A constant-$T$ rectangular grid would drop far below the isentrope at high pressure and clip the saturation dome between nodes.
- **Imposed phase vs. free flash:** Mixture tables fill via `ccp.State` with imposed `"supercritical_gas"` phase (much faster and free of spurious two-phase splits); pure-fluid tables fill by free flash. All single-phase guards use free flashes.
- **Floor raising & widening:** An inlet that is not single-phase gas raises `ValueError` immediately. If the cold edge hits two-phase states before $0.9\,p_{\text{out}}$, 12 bisections raise the table floor (`floor_raised=True`). During a solve, leaving the table on the hot/high-$p$ side triggers `widened()` up to 5 times (`_solve_base`, lines 766–776); leaving a raised floor fails that speed with NaN and a warning.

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

## 3. Zeroth Order: Steady Base Flow, RK4 March & Choking

In the centered steady flow (`_HolePatternFlow.base_rhs`, lines 815–841), the axial unknowns are $(p, T, w)$ with $u = G / \rho(p, T)$ conserving mass identically. Eliminating $u' = -(u/\rho)(\rho_p p' + \rho_T T')$ gives the coupled ODE system integrated over `nz` equal intervals by classical fourth-order Runge–Kutta (`_integrate`, lines 843–887):

$$
\begin{aligned}
w' &= -\frac{\tau_\theta}{H G}, \\
\left(1 - u^2 \rho_p\right) p' - u^2 \rho_T\, T' &= -\frac{\tau_x}{H}, \\
\left(h_p - \frac{u^2 \rho_p}{\rho}\right) p' + \left(c_p - \frac{u^2 \rho_T}{\rho}\right) T' &= -\frac{R \omega \tau_{r\theta}}{H G} - w w'.
\end{aligned}
$$

The walls are adiabatic; the rotor does windage work $-R\omega\tau_{r\theta}/(HG)$ on the gas, which is positive whenever the gas swirls slower than the shaft ($w < R\omega$). The $2\times 2$ determinant for $(p', T')$ vanishes at the sonic condition $u = a$.

### Entrance, Exit & Outlet-Pressure Search (`holepattern_seal.py:889–1350`)

- **Entrance (`entrance`, lines 1011–1045):** Gas accelerates isentropically from $(p_{\text{in}}, T_{\text{in}})$ to trial entrance pressure $p_2$, fixing mass flux $G = \rho_2 u_2$, then loses $\xi_i \rho_2 u_2^2 / 2$ of total pressure. `_isentropic_flux_pressure()` (lines 889–1009) solves $\rho\sqrt{2(h_0 - h)} = G$ on the reduced-total-pressure isentrope for station 0 $(p_3, T_3, u_3)$, keeping flow angle via $w_3 = \text{preswirl}\cdot R\omega\,u_3/u_2$.
- **Exit (`exit_pressure`, lines 1047–1097):** Station `nz` $(p_4, T_4, u_4)$ stagnates isentropically using axial kinetic energy only ($h_{40} = h_4 + u_4^2/2$), loses $\xi_e \rho_4 u_4^2 / 2$ of total pressure, and yields the exit static pressure $p_5$ that carries $\rho_4 u_4$ at that total pressure.
- **Search & choking (`base_state`, lines 1199–1350):** Starting from $p_2 = (1 - \Delta_0)\,p_{\text{in}}$ (where $\Delta_0$ is `first_step_size`), the search brackets $p_5 = p_{\text{out}}$ and converges with `brentq`. A trial is flagged choked if $u^2/a^2 > 0.98$ (`CHOKED_MZ2_LIMIT`) at any RK4 stage (`"land"`) or if no subsonic entrance/exit state exists (`"entrance"`, `"exit"`). When trials choke before $p_5$ reaches $p_{\text{out}}$, bisection locates the smallest unchoked $p_2$ to $4\times 10^{-16} p_{\text{in}}$—making the choked solution independent of iteration history. With $\xi_e > 0$, choking occurs in the exit relation while $u_4 / a_4 < 1$.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 4 · Interactive Base-Flow RK4 March &amp; Choking Explorer</h3>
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

For a small rotor whirl displacement $(e_x, e_y)$ at whirl frequency $\Omega$, the clearance perturbs as $h_1 = -e_x\cos\theta - e_y\sin\theta$. Expanding into four real harmonic components ($\cos/\sin$ in $\theta$ and $t$, indexed by `i_t`, `i_th`, `sgn_t`, `sgn_th`, lines 554–558) yields four coupled first-order PDEs for $X = (\rho_1, T_1, u_1, w_1)$ with $p_1 = p_\rho \rho_1 + p_T T_1$, $E_1 = h_\rho \rho_1 + h_T T_1 + u_0 u_1 + w_0 w_1$, $\mu_1 = \mu_\rho \rho_1 + \mu_T T_1$, and $D_t = \partial_t + (w_0/R)\partial_\theta$:

$$
\begin{aligned}
&\partial_t\left[\rho_0\left(h_1 + H_d \kappa_s p_1\right) + H\rho_1\right]
 + \frac{1}{R}\partial_\theta\left(w_0 H\rho_1 + \rho_0 H w_1 + \rho_0 w_0 h_1\right) \\
&\qquad + \partial_z\left(H u_0 \rho_1 + H\rho_0 u_1 + G h_1\right) = 0, \\
&\rho_0 H D_t E_1 + \rho_0 u_0 H\,\partial_z E_1
 + E_0'\left(H u_0 \rho_1 + \rho_0 H u_1 + \rho_0 u_0 h_1\right)
 - H\partial_t p_1 + R\omega \tau_{r\theta,1} = 0, \\
&\rho_0 H\left(D_t u_1 + u_0 u_1'\right) + H u_0 u_0' \rho_1 + H\rho_0 u_0' u_1
 + \rho_0 u_0 u_0' h_1 + H p_1' + p_0' h_1 + \tau_{x,1} = 0, \\
&\rho_0 H\left(D_t w_1 + u_0 w_1'\right) + H u_0 w_0' \rho_1 + H\rho_0 w_0' u_1
 + \rho_0 u_0 w_0' h_1 + \frac{H}{R}\partial_\theta p_1 + \tau_{\theta,1} = 0.
\end{aligned}
$$

At each station `i`, `_march()` (`holepattern_seal.py:1438–1616`) rearranges the axial derivatives into a compact **$4\times 4$ linear system** $\mathbf{C}_{\text{of}}(i)\,\frac{dX}{dz} = \mathbf{r}(i, \Omega)$ and integrates from $z=0$ to $z=L$ with **Heun's method** across all whirl frequencies in one vectorized batch. The shear sensitivities $(\partial\tau/\partial H, \partial\tau/\partial\rho, \partial\tau/\partial\mu, \partial\tau/\partial u, \partial\tau/\partial w)$ are computed once per station by central differences (`_shear_derivatives`, lines 1413–1436).

### Two-Point Boundary Relations (`_boundary_relations` & `forces`, lines 1618–1735)

Because the perturbed entrance state varies along the mass-flux family $X(0) \propto (d\rho_3/du_3,\; dT_3/du_3,\; 1,\; dw_3/du_3)$, ROSS does not impose $X(0) = 0$:

1. **1 forced march:** $h_1 \ne 0$, $X(0) = 0$ → gives forced exit residual $\mathbf{m}_0$ and force $\mathbf{f}_0$.
2. **4 free marches:** $h_1 = 0$, unit amplitude on each of the 4 harmonic entrance modes → gives $4\times 4$ exit response $\mathbf{M}_{\text{free}}$ and forces $\mathbf{f}_{1..4}$.
3. **Exit superposition:** Solving $\mathbf{M}_{\text{free}}^T \mathbf{a} = -\mathbf{m}_0$ enforces the linearized quasi-steady exit condition ($\delta p_5 = 0$ unchoked, $\delta(u_4/a_4) = 0$ land-choked, or constant sonic exit flux ratio $\delta(\rho_4 u_4 / G^*) = 0$ exit-choked), and the final force is $\mathbf{f} = \mathbf{f}_0 + \mathbf{a}\cdot\mathbf{f}_{1..4}$.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 5 · Interactive 4×4 Station Matrix <code>cof</code> &amp; Two-Point Superposition</h3>
    <span class="pill-badge">holepattern_seal.py:1513–1590, 1685–1735</span>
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

### Frequency-Dependent Coefficients & Why `mxx = 0` (`coefficients`, lines 1737–1770)

At each tabulated `(speed ω, whirl frequency Ω)` point, ROSS stores the stiffness and damping directly at $\Omega$:

$$
\begin{aligned}
k_{xx} &= k_{yy} = -f_{x,\cos}(\Omega), &
k_{xy} &= -k_{yx} = f_{y,\cos}(\Omega), \\[4pt]
c_{xx} &= c_{yy} = \frac{f_{x,\sin}(\Omega)}{\Omega}, &
c_{xy} &= -c_{yx} = -\frac{f_{y,\sin}(\Omega)}{\Omega},
\end{aligned}
$$

and sets all added-mass terms to zero (`mxx = myy = mxy = myx = 0.0`):

- **Why no mass terms:** Cell gas storage makes $K(\Omega)$ rise steeply with whirl frequency (from $0.41\text{ MN/m}$ at $\Omega = 0$ to $35.9\text{ MN/m}$ at synchronous speed on the Childs & Wade 0.20 mm seal). Writing $K(\Omega) = K(0) - M\Omega^2$ produces a large negative virtual mass ($M \approx -7.92\text{ kg}$). In modal analysis the rotor multiplies $M$ by $\lambda^2$ instead of $-\Omega^2$, which introduces spurious eigenvalues and can make the mass matrix indefinite. Storing $K(\Omega)$ and $C(\Omega)$ is exact at every grid point and matches `LabyrinthSeal`, so `HybridSeal` sums both stages cleanly.
- **Effective damping & crossover frequency:** Stability of a forward-whirling mode depends on the net tangential damping $C_{\text{eff}}(\Omega) = C(\Omega) - k(\Omega)/\Omega$. Below the **crossover frequency** $f_x$ where $C_{\text{eff}}(2\pi f_x) = 0$, swirl-driven cross-coupling destabilizes the rotor; above $f_x$, direct damping dominates.
- **1-D vs. 2-D tables:** Without `frequency=`, the element builds a 1-D table over `speed` evaluated at $\Omega = r_e\,\omega$ (`excitation_ratio`). Frequency-dependent analyses (`run_freq_response`, `run_modal(..., matched_whirl=True)`) require passing `frequency=`. For $|\Omega| < 10^{-9}\max(|\omega|, 1)$, ROSS evaluates at that floor to obtain the smooth zero-frequency limit.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 6 · Interactive <code>K(Ω), k(Ω), C(Ω), C_eff(Ω)</code>, Childs &amp; Wade (2004) Validation &amp; Animated Whirl Forces</h3>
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
| **Friction lookup** | `BLASIUS_LITERATURE_DATA`, `estimate_hole_pattern_blasius()` — $\log f_s$ IDW² lookup & clamping | `holepattern_seal.py:32–320` |
| **Base-state data** | `HolePatternBaseState` — `p, T, rho, u, w, mach2, leakage, choked, choke_location, p2, p5` | `holepattern_seal.py:343–431` |
| **Solver entry** | `HolePatternSolver` — `solve`, `solve_row`, `solve_grid`, `base_state`, `shear`, `_solve_base` | `holepattern_seal.py:433–794` |
| **Steady RK4 & choke** | `_HolePatternFlow` — `base_rhs`, `_integrate`, `_isentropic_flux_pressure`, `entrance`, `exit_pressure`, `exit_flux_ratio`, `base_state` | `holepattern_seal.py:796–1392` |
| **Perturbation & forces** | `_station_tables`, `_shear_derivatives`, `_march` (Heun), `_boundary_relations`, `forces`, `coefficients` | `holepattern_seal.py:1394–1770` |
| **Element & calibration** | `HolePatternSeal.__init__` (friction resolution, parallel speed pool) and `HolePatternSeal.from_leakage()` | `holepattern_seal.py:1773–2593` |

`seal.p[k]` stores `nz + 4` pressures $[p_{\text{in}}, p_2, p_0 \ldots p_{nz}, p_5]$ for `plot_pressure_distribution()`.

### Ideal vs. Real Dense-Gas Comparison

At high pressure, real-gas compressibility ($Z < 1$) and viscosity alter both leakage and stiffness. On the 0.20 mm Childs & Wade geometry running pure methane from 20 to 10 MPa at 300 K (`preswirl=0.2`, 15 200 rpm, HEOS):

| `gas_model` | Leakage (kg/s) | $k_{xx}$ (MN/m) | $k_{xy}$ (MN/m) | $c_{xx}$ (kN·s/m) |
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
| **D1–D5** | Circumferential pressure gradient carries $H/R$; exact Sutherland viscosity temperature derivative; station-local friction derivatives; complete rotor shear force perturbation; exact stator viscosity derivative. |
| **D6–D10** | Base flow conserves total enthalpy including swirl; entrance/exit relations converged with sonic limit located; choking is a deterministic limit; exit uses local total enthalpy; force integral includes station 0. |
| **M1–M3** | Two-point boundary superposition replaces initial-value march; cells act as gas storage ($H_d \kappa_s p_1$) rather than effective clearance; full linearized energy equation replaces frozen total enthalpy. |
| **M4** | Per-surface Fanning Blasius friction law, literature lookup (`estimate_hole_pattern_blasius`), leakage calibration (`from_leakage`), and corrected Moody stator factor (PR #1537). |
| **Convention** | Stored `kxx`, `kxy` are the stiffness at whirl frequency $\Omega$ with zero mass terms (`mxx = 0`). |

### Limitations & Open Questions

- **Stator friction database:** `estimate_hole_pattern_blasius` interpolates five published textured-stator datasets in $\log f_s$ space and clamps with a warning outside their dimensionless bounds. For untested hole patterns or clearances, pass explicit `stator_blasius=(ns, ms)` or calibrate against measured/vendor leakage with `HolePatternSeal.from_leakage()`.
- **Ideal-gas viscosity (M5):** The Sutherland fit at inlet pressure over 260–380 K can have a pole ($S < 0$) for dense gases, and $\gamma = c_p/c_v$ at the real inlet state governs the gap between `"ideal"` and `"real"` predictions.
- **Cell thermodynamics:** Cells are compressed isentropically ($\kappa_s$) and exchange gas at local total enthalpy; isothermal cell compression {cite}`kleynhans1996acoustic` gives lower stiffness and damping.
- **Exit recovery & near-choke band:** Only axial kinetic energy is recovered before the exit loss. Within roughly $10^{-3}$ of the choked $p_5$, an unchoked seal switches to the sonic-exit perturbation row, causing a small step at the band edge.
- **Single-phase scope & real-gas guards:** Constant clearance and single-phase gas only. The raised floor (isentrope 5 K colder) is conservative, mixture guards sample the cold edge at pressure nodes, near-critical splines can lose thermodynamic stability, and HEOS viscosity fails at some cold, dense natural-gas states (REFPROP builds them).

---

## 8. References

```{bibliography}
:filter: docname in docnames
```

```{raw} html
<script src="../_static/holepattern-seal.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
