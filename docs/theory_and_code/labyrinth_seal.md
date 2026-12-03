# How the `LabyrinthSeal` Code Works

This walkthrough pairs the **compressible-flow and rotordynamic theory** of labyrinth gas seals (Childs & Scharrer, 1986; Vermes, 1961) with its **exact implementation** in `ross/seals/labyrinth_seal.py`. By the end, you will see how the physical seal geometry, gas jets, carry-over, and circumferential swirl turn into governing equations—and how those equations become `LabyrinthSolver` and `LabyrinthSeal`.

---

## 1. Physical Anatomy of a Labyrinth Seal

A **labyrinth seal** restricts high-pressure process gas from leaking along a spinning shaft without mechanical contact. Instead of a tight rubbing face, it forces the gas through a series of $N_t$ narrow annular restrictions (**teeth** or **throttles**) separated by larger expansion chambers (**cavities**):

1. **Throttling jet:** As gas squeezes through the tight radial clearance $C_r$ under a tooth tip (width $t$), static pressure drops and kinetic energy rises sharply.
2. **Cavity expansion & vortex dissipation:** Entering the cavity (pitch $L_i$, tooth height $B$), the high-speed jet expands into a recirculating vortex, converting most of that kinetic energy into heat so the gas enters the next tooth at a lower static pressure.
3. **Kinetic energy carry-over ($\gamma_{\text{co}}$):** In straight-through seals (`"stator"` or `"rotor"`), part of the jet skips directly across the cavity to the next tooth without fully dissipating—increasing leakage. An **interlocking** seal (`"inter"`) alternates teeth on rotor and stator to force a zig-zag path, blocking direct carry-over ($\gamma_{\text{co}} = 0$).

In ROSS, a seal with $N_t$ teeth (`n_teeth`) is indexed by:
- **`n_stations = n_teeth + 1`**: station `0` is the inlet reservoir, stations `1 .. n_teeth - 1` are the interior cavities, and station `n_teeth` is the outlet.
- **`n_cavities = n_teeth - 1`**: only interior cavities hold dynamic pressure and swirl unknowns (`ndof = 8 * n_cavities`).

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · Interactive Labyrinth Seal Anatomy &amp; <code>seal_type</code> Explorer</h3>
    <div class="seg-group" role="tablist" aria-label="Select seal type">
      <button class="seg-btn active" data-sealtype="stator" type="button">seal_type="stator"</button>
      <button class="seg-btn" data-sealtype="rotor" type="button">seal_type="rotor"</button>
      <button class="seg-btn" data-sealtype="inter" type="button">seal_type="inter"</button>
    </div>
  </div>
  <div class="figure-body">
    <svg id="lab-anatomy-svg" viewBox="0 0 760 278" width="100%" role="img" aria-label="Labyrinth seal cross-section showing teeth, cavities, clearance, and gas flow"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Carry-Over Factor γ</div><div class="stat-val" id="anat-carry">—</div></div>
      <div class="stat-box"><div class="stat-label">Rotor Area Ratio aᵣ</div><div class="stat-val" id="anat-ar">—</div></div>
      <div class="stat-box"><div class="stat-label">Stator Area Ratio aₛ</div><div class="stat-val" id="anat-as">—</div></div>
      <div class="stat-box"><div class="stat-label">Jenny–Kanki Factor</div><div class="stat-val" id="anat-jk">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Switch between <code>"stator"</code>, <code>"rotor"</code>, and <code>"inter"</code> to see how tooth placement changes the gas flow path, carry-over factor γ (<code>labyrinth_seal.py:258–262</code>), and wetted rotor/stator wall area ratios a<sub>r</sub>, a<sub>s</sub> (<code>labyrinth_seal.py:491–499</code>).
  </figcaption>
</figure>
```

---

## 2. Axial Gas Flow: Leakage, Pressure Drop & Choking

The base flow begins by finding the steady mass flux per unit circumference $\dot{m}$ (in $\text{kg}/(\text{m}\cdot\text{s})$, multiplied by $2\pi(R + C_r/2)$ for total leakage) and the static pressure $p_i$ in every cavity. ROSS splits this into two stages:

### Stage 1 · Initial Estimate (`_vermes_leakage`, lines 245–290)

Vermes (1961) gives a fast closed-form starting guess for $\dot{m}$ using the tip-width-to-clearance discharge coefficient $C_d(t/C_r)$ and carry-over factor $\gamma_{\text{co}}$:

$$
\gamma_{\text{co}} = \begin{cases}
\dfrac{8.52}{(L_i - t)/C_r + 7.23}, & \text{stator or rotor} \\[8pt]
0, & \text{interlocking}
\end{cases}
\qquad
\dot{m}_{\text{Vermes}} = 1.014\,C_d\,\frac{1}{\sqrt{1 - \gamma_{\text{co}}}}\,\eta(r)\,\frac{p_{\text{in}} C_r}{\sqrt{R T_{\text{in}}}}
$$

where the Vermes flow function $\eta(r) = \sqrt{(1 - r^2)/(N_t - \ln r)}$ is evaluated at the overall pressure ratio $r = p_{\text{out}}/p_{\text{in}}$ (or at the choked ratio maximizing $\eta(r)$ if $r$ is lower, found via `brentq` in `_solve_choked_flow_function`, lines 213–243).

### Stage 2 · Tooth-by-Tooth Compressible March (`_solve_pressure_distribution`, lines 377–469)

Because $\dot{m}$ must be identical across every tooth in steady state, `_march()` (lines 341–375) marches from station $0$ to $N_t$. Across each tooth $i$, the pressure ratio $r_i = p_i / p_{i-1}$ is solved by `brentq` so the compressible throttle mass flux matches $\dot{m}$:

$$
\dot{m} = C_d\,\frac{C_r}{\sqrt{1 - \gamma_{\text{co}}}}\,\sqrt{p_{i-1}\rho_{i-1}\,\frac{2\gamma}{\gamma - 1}\left(r_i^{2/\gamma} - r_i^{(\gamma+1)/\gamma}\right)}
$$

(for `gas_model="ideal"`; `gas_model="real"` queries an isentropic CoolProp/EOS table in `ross/seals/gas_model.py`). An outer bisection loop adjusts $\dot{m}$ until either:
1. **Unchoked:** $p[N_t]$ matches $p_{\text{out}}$ within $10^{-5}$, or
2. **Choked:** the last tooth reaches its critical pressure ratio $r_{\text{crit}} = \left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)} \approx 0.528$ (for air) while $p[N_t] > p_{\text{out}}$, capping the leakage at the sonic limit.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Cavity Pressure Distribution &amp; Choking Explorer</h3>
    <div class="seg-group" role="tablist" aria-label="Select seal type for pressure plot">
      <button class="seg-btn" data-ptype="stator" type="button">stator</button>
      <button class="seg-btn" data-ptype="rotor" type="button">rotor</button>
      <button class="seg-btn active" data-ptype="inter" type="button">inter</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Teeth Nₜ</span><strong id="lp-nt-val">16</strong></div><input id="lp-nt" type="range" min="4" max="20" step="1" value="16" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>p_out / p_in</span><strong id="lp-pr-val">0.31</strong></div><input id="lp-pr" type="range" min="0.15" max="0.90" step="0.02" value="0.31" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Clearance Cᵣ</span><strong id="lp-cr-val">0.30 mm</strong></div><input id="lp-cr" type="range" min="0.15" max="0.60" step="0.05" value="0.30" /></div>
    </div>
    <svg id="lab-press-svg" viewBox="0 0 760 245" width="100%" role="img" aria-label="Cavity pressure drop staircase across labyrinth seal teeth"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Total Leakage</div><div class="stat-val" id="lp-leak">—</div></div>
      <div class="stat-box"><div class="stat-label">Flow Regime</div><div class="stat-val" id="lp-choke">—</div></div>
      <div class="stat-box"><div class="stat-label">Last-Tooth PR</div><div class="stat-val" id="lp-lastpr">—</div></div>
      <div class="stat-box"><div class="stat-label">Carry-Over γ</div><div class="stat-val" id="lp-carry">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Notice how pressure drops gently across the upstream teeth and steepest across the final teeth (where gas density is lowest and velocity is highest). Lower <code>p_out / p_in</code> toward <code>0.15</code> to watch the last tooth choke (red dot) while upstream pressures freeze.
  </figcaption>
</figure>
```

---

## 3. Circumferential Swirl & Why Seals Destabilize Rotors

Leakage alone would not cause rotordynamic instability. What makes labyrinth seals critical in high-pressure compressors is **circumferential swirl velocity** $V_i$:

- Gas enters the seal with an **inlet preswirl** $V_0 = \text{preswirl} \cdot (\Omega R)$, typically imparted by an upstream impeller.
- Inside each cavity $i$, the spinning rotor wall drags the gas forward ($\tau_{r,i}$ acting on wetted area ratio $a_r$), while the stationary stator wall slows it down ($\tau_{s,i}$ acting on wetted area ratio $a_s$).

### Stage 3 · Tangential Momentum Balance (`_solve_swirl_velocities`, lines 471–625)

In steady state, the change in tangential momentum of the through-flow gas across cavity $i$ balances the net torque from rotor and stator wall shear (`labyrinth_seal.py:540–544`):

$$
\dot{m}\left(V_i - V_{\text{in},i}\right) = L_i\left(\tau_{r,i}\,a_r - \tau_{s,i}\,a_s\right)
$$

Both wall shear stresses use a **Blasius turbulent friction law** (`labyrinth_seal.py:528–538`) with viscosity $\mu(T_i)$ from a two-point Sutherland fit:

$$
\tau(u) = \frac{1}{2}\rho_i\,u\,|u|\cdot 0.079\,\left(\frac{|u|\,D_h}{\nu_i}\right)^{-0.25}
$$

evaluated at relative rotor velocity $u_r = \Omega R - V_i$ for $\tau_{r,i}$ and absolute swirl $u_s = V_i$ for $\tau_{s,i}$. When `use_jenny_kanki=True`, only a fraction $m_f$ (`0.15` stator, `0.35` rotor, `0.90` inter) of the cavity swirl mixes into the through-flow leaving the cavity (`self.vout[i]`, line 563).

### Physical Mechanism of Cross-Coupled Stiffness ($k_{xy}$)

When the rotor whirls off-center by a small eccentricity $e$, the clearance narrows on one side and widens on the opposite side. Because the cavity gas is swirling around the shaft at velocity $V_i$, the high-pressure pocket is dragged **ahead** of the minimum-clearance point in the direction of rotation. Integrating that shifted pressure around the shaft produces a **tangential follower force** $F_t = k_{xy}\,e$ pushing the rotor *forward* along its whirl orbit—feeding energy into forward whirl and competing against stabilizing direct damping $F_d = -c_{xx}\omega e$.

Installing **swirl brakes** (vanes at the seal inlet that drive `preswirl → 0` or slightly negative) drops the cavity swirl velocity and dramatically lowers $k_{xy}$.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 3 · Interactive Swirl Profile &amp; Destabilizing Follower-Force Explorer</h3>
    <span class="pill-badge">labyrinth_seal.py:471–569</span>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Inlet preswirl</span><strong id="sw-pre-val">0.98</strong></div><input id="sw-pre" type="range" min="-0.20" max="1.00" step="0.02" value="0.98" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>Rotor Speed</span><strong id="sw-rpm-val">8000 RPM</strong></div><input id="sw-rpm" type="range" min="3000" max="15000" step="500" value="8000" /></div>
    </div>
    <div class="controls-bar">
      <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="sw-jk" type="checkbox" /> <code>use_jenny_kanki=True</code></label>
    </div>
    <svg id="lab-swirl-svg" viewBox="0 0 760 245" width="100%" role="img" aria-label="Eccentric rotor follower force and cavity swirl velocity ratio"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Inlet Swirl v₀</div><div class="stat-val" id="sw-vin">—</div></div>
      <div class="stat-box"><div class="stat-label">Exit Swirl v_end</div><div class="stat-val" id="sw-vout">—</div></div>
      <div class="stat-box"><div class="stat-label">Mean Swirl Ratio</div><div class="stat-val" id="sw-mean">—</div></div>
      <div class="stat-box"><div class="stat-label">Stability Effect</div><div class="stat-val" id="sw-risk">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Drag <strong>Inlet preswirl</strong> from <code>0.98</code> down to <code>0.00</code> (simulating a swirl brake): watch the swirl profile drop below the 0.5 ΩR asymptote and the red destabilizing follower-force arrow F<sub>t</sub> (k<sub>xy</sub>·e) shrink on the left.
  </figcaption>
</figure>
```

---

## 4. Linearized Perturbation System → Dynamic Coefficients ($K, C$)

Once the steady axisymmetric base flow $(p_i, \rho_i, T_i, V_i, \tau_{r,i}, \tau_{s,i})$ is known, `_solve_swirl_velocities()` also precomputes two base-flow Jacobian tables:
- **`cg[0..8, i]`** (lines 570–591): partial derivatives of the **continuity equation** in cavity $i$ with respect to $p_{i-1}, p_i, p_{i+1}, V_i$, and clearance $H$.
- **`cx[0..7, i]`** (lines 593–625): partial derivatives of the **tangential momentum equation** in cavity $i$ with respect to $p_{i-1}, p_i, V_{i-1}, V_i$, and clearance $H$.

### Stage 4 · Harmonic Perturbation & LU Solve (`_assemble_perturbation_system`, `_solve_perturbation_system`, lines 627–790)

Perturbing the rotor on a small elliptical orbit at whirl frequency $\omega$ perturbs the clearance $H(\theta, t) = C_r + h$, cavity pressure $P_i = p_i + p_i'$, and swirl velocity $V_i = v_i + v_i'$. Expanding the first-order continuity and tangential momentum equations into cosine/sine harmonics for forward and backward whirl yields **8 real unknowns per interior cavity** ($n_{\text{dof}} = 8(N_t - 1)$):

- **Columns `0..3` (`p₀..p₃`):** harmonic pressure perturbations in cavity $i$.
- **Columns `4..7` (`v₀..v₃`):** harmonic swirl-velocity perturbations in cavity $i$.
- **Rows `0..3` (`CONTINUITY_ROWS`):** linearized mass conservation.
- **Rows `4..7` (`MOMENTUM_ROWS`):** linearized tangential momentum conservation.

Because cavity $i$ only exchanges gas with cavities $i-1$ and $i+1$, the global $8 N_{\text{cav}} \times 8 N_{\text{cav}}$ matrix $\mathbf{A}$ is **block-tridiagonal**.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 4 · Interactive 8×8 Cavity Block of Perturbation Matrix <code>A</code></h3>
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
        <p>Switch between <strong>Diagonal Aᵢ,ᵢ</strong>, <strong>Upstream Aᵢ,ᵢ₋₁</strong>, and <strong>Downstream Aᵢ,ᵢ₊₁</strong> to see how <code>cg</code> and <code>cx</code> couple neighboring cavities inside <code>_assemble_perturbation_system()</code>.</p>
      </div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Every interior cavity adds one 8×8 diagonal block plus upstream/downstream neighbor blocks. Notice that whirl frequency ω enters only through the unsteady diagonal terms <code>cf₁, cf₄, cf₇, cf₉</code> and the RHS—the base flow <code>cg, cx</code> is independent of ω.
  </figcaption>
</figure>
```

`_solve_perturbation_system()` checks `cond(A)`, factors $\mathbf{A}$ once with `scipy.linalg.lu_factor`, and solves simultaneously for the **direct** and **cross** whirl right-hand sides (`rhs.shape == (ndof, 2)`). Integrating the cavity perturbation pressures around the circumference ($2\pi R L_i$) produces the isotropic rotordynamic force model:

$$
-\begin{bmatrix} F_x \\ F_y \end{bmatrix}
= \begin{bmatrix} k_{xx} & k_{xy} \\ -k_{xy} & k_{xx} \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}
+ \begin{bmatrix} c_{xx} & c_{xy} \\ -c_{xy} & c_{xx} \end{bmatrix} \begin{bmatrix} \dot{x} \\ \dot{y} \end{bmatrix}
$$

- **`kxx < 0`** (negative direct stiffness) is typical for labyrinth gas seals—they are not load-carrying like oil bearings.
- **`kxy > 0`** (cross-coupled stiffness) is driven by swirl and produces the destabilizing follower force (`kyx = -kxy`).
- **Rotor speed $\Omega$ vs. whirl frequency $\omega$:** Because $\Omega$ only affects the base flow (`_solve_base_flow`) while $\omega$ only enters `_solve_whirl`, `solve_row(speed, frequencies)` and `solve_grid(speeds, frequencies)` reuse a single base-flow solution across many whirl frequencies—supporting `Rotor.run_modal(speed, matched_whirl=True)`.

---

## 5. Architecture & Code Pipeline in ROSS

ROSS cleanly separates the **flow physics** from the **rotor element interface**:

```text
Element                  (ross/element.py)
  └─ BearingElement      (ross/bearing_seal_element.py — K/C/M interpolation & plotting)
       └─ SealElement    (ross/bearing_seal_element.py — adds seal_leakage & pressure plot)
            └─ LabyrinthSeal  (ross/seals/labyrinth_seal.py — user API & unit handling)
                  └─ owns .solver: LabyrinthSolver (stateless-between-runs flow & perturbation solver)
```

| Pipeline Stage | Method in `LabyrinthSolver` | Key Physics / Math | Source Lines |
|---|---|---|---|
| **0. Reset state** | `_reset_state()` | Allocates `p, pr, w, v, rho, t, cg, cx` arrays | `labyrinth_seal.py:191–208` |
| **1. Initial leakage** | `_vermes_leakage()` | Discharge coeff $C_d$, carry-over $\gamma_{\text{co}}$, Vermes choke & $\dot{m}_{\text{Vermes}}$ | `labyrinth_seal.py:245–290` |
| **2. Pressure march** | `_solve_pressure_distribution()` + `_march()` | Tooth-by-tooth `brentq` throttle balance + outer bisection on $\dot{m}$ | `labyrinth_seal.py:292–469` |
| **3. Cavity swirl** | `_solve_swirl_velocities()` | Blasius wall-shear momentum balance + `cg`, `cx` gradient tables | `labyrinth_seal.py:471–625` |
| **4. Perturbation** | `_assemble_perturbation_system()` + `_solve_perturbation_system()` | $8 N_{\text{cav}} \times 8 N_{\text{cav}}$ LU solve → `kxx, kxy, cxx, cxy` | `labyrinth_seal.py:627–790` |

---

## 6. Live Python Walkthrough (In Browser via Pyodide)

Edit the snippet below and click **▶ Run** (or press `Ctrl+Enter`) to run `LabyrinthSeal` and `LabyrinthSolver` directly in your browser—comparing high preswirl (`0.98`) against a swirl-braked inlet (`0.00`) and plotting the converged cavity pressure and swirl velocity inline with Plotly.

```{raw} html
<div class="py-runner" data-title="walkthrough_labyrinth_seal.py">
  <textarea>import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ross.seals.labyrinth_seal import LabyrinthSeal
from ross.units import Q_


def make_seal(preswirl):
    return LabyrinthSeal(
        n=0,
        shaft_diameter=Q_(145, "mm"),
        radial_clearance=Q_(0.3, "mm"),
        n_teeth=16,
        pitch=Q_(3.175, "mm"),
        tooth_height=Q_(3.175, "mm"),
        tooth_width=Q_(0.1524, "mm"),
        seal_type="inter",
        inlet_pressure=308000,
        outlet_pressure=94300,
        inlet_temperature=283.15,
        speed=Q_([5000, 8000, 11000], "RPM"),
        preswirl=preswirl,
        molar_mass=28.97,
        gamma=1.4,
        reference_temperatures=[280.0, 350.0],
        reference_viscosities=[1.75e-5, 2.08e-5],
    )


# 1. Build two seals: high inlet preswirl vs. swirl-braked inlet
seal_swirl = make_seal(preswirl=0.98)
seal_brake = make_seal(preswirl=0.00)

# 2. Re-drive solver step-by-step at 8000 RPM to inspect internal state
omega = Q_(8000, "RPM").to("rad/s").m
solver = seal_swirl.solver
solver._solve_base_flow(omega)
res_swirl = solver._solve_whirl(omega)

solver_brake = seal_brake.solver
solver_brake._solve_base_flow(omega)
res_brake = solver_brake._solve_whirl(omega)

print(f"n_stations = {solver.n_stations}, n_cavities = {solver.n_cavities}, ndof = {solver.ndof}")
print(f"Leakage    = {res_swirl['seal_leakage']:.5f} kg/s  (cond(A) = {res_swirl['pert_condition_number']:.2e})")
print()
print(f"High preswirl (0.98):  kxx = {res_swirl['kxx']:10.1f} N/m,  kxy = {res_swirl['kxy']:10.1f} N/m,  cxx = {res_swirl['cxx']:7.2f} N·s/m")
print(f"Swirl brake   (0.00):  kxx = {res_brake['kxx']:10.1f} N/m,  kxy = {res_brake['kxy']:10.1f} N/m,  cxx = {res_brake['cxx']:7.2f} N·s/m")
print(f"Cross-coupled kxy reduction with swirl brake: {(1 - res_brake['kxy'] / res_swirl['kxy']) * 100:.1f}%")

# 3. Plot cavity pressure and swirl velocity ratio inline
u_surf = omega * solver.shaft_radius
stations = np.arange(solver.n_stations)
cavities = np.arange(solver.n_teeth)

fig = make_subplots(rows=1, cols=2, subplot_titles=("Cavity Pressure (kPa)", "Swirl Velocity Ratio V / (Ω·R)"))
fig.add_trace(go.Scatter(x=stations, y=solver.p / 1e3, mode="lines+markers", name="p (kPa)"), row=1, col=1)
fig.add_trace(go.Scatter(x=cavities, y=solver.v[: solver.n_teeth] / u_surf, mode="lines+markers", name="preswirl = 0.98"), row=1, col=2)
fig.add_trace(go.Scatter(x=cavities, y=solver_brake.v[: solver_brake.n_teeth] / u_surf, mode="lines+markers", name="preswirl = 0.00"), row=1, col=2)
fig.update_xaxes(title_text="Station", row=1, col=1)
fig.update_xaxes(title_text="Cavity", row=1, col=2)
fig.update_layout(height=360, title="LabyrinthSeal Internal Flow State at 8000 RPM")
fig.show()</textarea>
</div>
```

---

## 7. References

- **Childs, D. W., & Scharrer, J. K. (1986).** An Iwatsubo-based solution for labyrinth seals: comparison to experimental results. *Journal of Engineering for Gas Turbines and Power*, 108(2), 325–331.
- **Vermes, G. (1961).** A fluid mechanics approach to the labyrinth seal leakage problem. *Journal of Engineering for Power*, 83(2), 161–169.
- **Childs, D. W. (1993).** *Turbomachinery Rotordynamics: Phenomena, Modeling, and Analysis*. John Wiley & Sons.

```{raw} html
<script src="../_static/labyrinth-seal.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
