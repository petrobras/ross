# Finite Element Modeling of the Shaft (`ShaftElement`)

How ROSS discretizes a continuous spinning rotor shaft into 2-node, 12-DOF conical Timoshenko beam elements—from beam kinematics, step-by-step shape function derivation, and consistent mass distribution through Lagrange’s equations to the exact `M()`, `K()`, `G()`, and `C()` matrices in `ross/shaft_element.py` and global assembly in `ross/rotor_assembly.py`.

---

## 1. From Continuous Shaft to Finite Elements

A real turbomachinery shaft has stepped diameters, hollow bores, tapers, shrink-fitted impellers, and discrete bearing supports. Closed-form analytical solutions of the partial differential equations of motion exist only for uniform shafts with idealized boundary conditions. The **Finite Element Method (FEM)** overcomes this by slicing the shaft axially along the spin axis $z$ into $N$ connected segments—each represented in ROSS by a `ShaftElement`.

Inside each element of length $L$, the continuous displacement fields $(u_x, u_y, u_z, \alpha, \beta, \theta)$ are approximated by smooth polynomial *shape functions* interpolated solely from the displacements and rotations at the element’s two end nodes (node $0$ at $z = 0$ and node $1$ at $z = L$). Each node carries **6 degrees of freedom (DOFs)**, giving a **12-DOF element** whose local coordinate vector is:

$$
\mathbf{q}_e = \begin{bmatrix} x_0 & y_0 & z_0 & \alpha_0 & \beta_0 & \theta_0 & x_1 & y_1 & z_1 & \alpha_1 & \beta_1 & \theta_1 \end{bmatrix}^T
$$

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · 2-Node, 12-DOF Conical Hollow <code>ShaftElement</code></h3>
    <span class="pill-badge">shaft_element.py:21–38</span>
  </div>
  <div class="figure-body">
    <svg viewBox="0 0 760 285" width="100%" role="img" aria-label="2-node 12-DOF conical hollow shaft element diagram">
      <defs>
        <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" />
        </marker>
        <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-orange)" />
        </marker>
        <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-green)" />
        </marker>
        <marker id="arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-muted)" />
        </marker>
      </defs>

      <line x1="70" y1="145" x2="715" y2="145" stroke="var(--text-subtle)" stroke-width="1.2" stroke-dasharray="6 4" marker-end="url(#arr-muted)" />
      <text x="722" y="149" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="13" font-weight="600">z</text>

      <polygon points="180,95 570,70 570,115 180,122" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />
      <polygon points="180,168 570,175 570,220 180,195" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />
      <polygon points="180,122 570,115 570,175 180,168" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1" stroke-dasharray="4 3" />

      <ellipse cx="180" cy="145" rx="14" ry="50" fill="none" stroke="var(--plot-blue)" stroke-width="1.5" />
      <ellipse cx="180" cy="145" rx="7" ry="23" fill="none" stroke="var(--border-strong)" stroke-width="1.2" />
      <ellipse cx="570" cy="145" rx="18" ry="75" fill="none" stroke="var(--plot-blue)" stroke-width="1.5" />
      <ellipse cx="570" cy="145" rx="9" ry="30" fill="none" stroke="var(--border-strong)" stroke-width="1.2" />

      <circle cx="180" cy="145" r="5" fill="var(--plot-blue)" />
      <circle cx="570" cy="145" r="5" fill="var(--plot-blue)" />
      <text x="155" y="218" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="12" font-weight="600">Node 0 (ξ = 0)</text>
      <text x="535" y="242" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="12" font-weight="600">Node 1 (ξ = 1)</text>

      <line x1="180" y1="145" x2="180" y2="48" stroke="var(--plot-blue)" stroke-width="1.8" marker-end="url(#arr-blue)" />
      <text x="163" y="42" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="12" font-weight="600">y₀</text>
      <line x1="180" y1="145" x2="122" y2="182" stroke="var(--plot-blue)" stroke-width="1.8" marker-end="url(#arr-blue)" />
      <text x="102" y="191" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="12" font-weight="600">x₀</text>
      <line x1="180" y1="145" x2="232" y2="145" stroke="var(--plot-green)" stroke-width="1.8" marker-end="url(#arr-green)" />
      <text x="236" y="140" fill="var(--plot-green)" font-family="var(--font-mono)" font-size="12" font-weight="600">z₀</text>

      <path d="M 192 64 A 14 7 0 1 1 168 64" fill="none" stroke="var(--plot-orange)" stroke-width="1.5" marker-end="url(#arr-orange)" />
      <text x="196" y="64" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">β₀</text>
      <path d="M 136 164 A 11 14 0 1 0 144 185" fill="none" stroke="var(--plot-orange)" stroke-width="1.5" marker-end="url(#arr-orange)" />
      <text x="116" y="160" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">α₀</text>

      <line x1="570" y1="145" x2="570" y2="30" stroke="var(--plot-blue)" stroke-width="1.8" marker-end="url(#arr-blue)" />
      <text x="554" y="24" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="12" font-weight="600">y₁</text>
      <line x1="570" y1="145" x2="512" y2="182" stroke="var(--plot-blue)" stroke-width="1.8" marker-end="url(#arr-blue)" />
      <text x="492" y="192" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="12" font-weight="600">x₁</text>
      <line x1="570" y1="145" x2="625" y2="145" stroke="var(--plot-green)" stroke-width="1.8" marker-end="url(#arr-green)" />
      <text x="628" y="139" fill="var(--plot-green)" font-family="var(--font-mono)" font-size="12" font-weight="600">z₁</text>

      <path d="M 656 122 A 14 25 0 1 1 656 168" fill="none" stroke="var(--plot-orange)" stroke-width="1.8" marker-end="url(#arr-orange)" />
      <text x="674" y="128" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="12" font-weight="600">Ω, θ</text>

      <line x1="180" y1="262" x2="570" y2="262" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#arr-muted)" marker-end="url(#arr-muted)" />
      <line x1="180" y1="248" x2="180" y2="270" stroke="var(--border-strong)" stroke-width="1" />
      <line x1="570" y1="248" x2="570" y2="270" stroke="var(--border-strong)" stroke-width="1" />
      <text x="375" y="256" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="12" font-weight="600">L</text>

      <text x="275" y="96" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11">odl → odr</text>
      <text x="355" y="150" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11">bore: idl → idr</text>
    </svg>
  </div>
  <figcaption class="figure-caption">
    Right-handed coordinate convention in ROSS: <code>z</code> is the spin axis (Ω), <code>x</code> is horizontal, <code>y</code> is vertical. By the right-hand rule, positive rotation β (about <code>y</code>) produces a positive slope ∂x/∂z &gt; 0, whereas positive rotation α (about <code>x</code>) produces a <em>negative</em> slope ∂y/∂z &lt; 0.
  </figcaption>
</figure>
```

| Local Index | Key in `dof_mapping()` | Physical Meaning | Subspace / Coupling |
|---|---|---|---|
| `0, 6` | `x_0, x_1` | Horizontal translation ($x$) | Bending in $xz$-plane (coupled with $\beta$) |
| `1, 7` | `y_0, y_1` | Vertical translation ($y$) | Bending in $yz$-plane (coupled with $\alpha$) |
| `2, 8` | `z_0, z_1` | Axial translation ($z$) | Axial bar (uncoupled in linear shaft) |
| `3, 9` | `alpha_0, alpha_1` | Rotation about $x$-axis ($\alpha$) | Bending in $yz$-plane ($\alpha \approx -\partial y/\partial z$) |
| `4, 10` | `beta_0, beta_1` | Rotation about $y$-axis ($\beta$) | Bending in $xz$-plane ($\beta \approx +\partial x/\partial z$) |
| `5, 11` | `theta_0, theta_1` | Torsional twist about $z$-axis ($\theta$) | Torsion bar (uncoupled in linear shaft) |

---

## 2. Timoshenko Beam Kinematics, Shear $\Phi$, and Taper

In classical **Euler–Bernoulli** beam theory, cross-sections remain plane and *perpendicular* to the deformed centerline, so transverse shear deformation is neglected ($\gamma = 0$). For stubby industrial rotor segments (where $L/d_o$ is small or hollow walls are thick), shear deformation softens the shaft noticeably and rotary inertia lowers higher natural frequencies.

ROSS defaults to **Timoshenko beam theory** (`shear_effects=True`, `rotary_inertia=True`), where cross-sections remain plane but rotate by an independent angle $(\beta, \alpha)$ that differs from the centerline slope by the transverse shear angle $(\gamma_{xz}, \gamma_{yz})$:

$$
\frac{\partial u_x}{\partial z} = \beta + \gamma_{xz}, \qquad \frac{\partial u_y}{\partial z} = -\alpha + \gamma_{yz}
$$

### The Dimensionless Shear Parameter $\Phi$

Following Friswell et al. (2010), the relative importance of shear flexibility to bending flexibility is captured by a single dimensionless number $\Phi$ (`self.phi` in `shaft_element.py:303`):

$$
\Phi = \frac{12 E I_e}{\kappa G_s A L^2}
$$

where $E$ is Young’s modulus, $G_s$ is the shear modulus, $A$ and $I_e$ are the mid-element cross-sectional area and second moment of area, $L$ is the element length, and $\kappa$ is the Timoshenko shear correction factor. When `shear_effects=False`, ROSS sets $\Phi = 0$, recovering Euler–Bernoulli theory cleanly without branching the matrix formulas.

For a hollow circular cross-section with diameter ratio $r = d_i / d_o$ and Poisson’s ratio $\nu$, ROSS uses **Cowper’s (1966)** shear factor by default (`shear_method_calc="cowper"`, `shaft_element.py:292–295`):

$$
\kappa_{\text{Cowper}} = \frac{6 (1 + \nu)(1 + r^2)^2}{(7 + 6\nu)(1 + r^2)^2 + (20 + 12\nu)r^2}
$$

:::{note}
`ShaftElement` defaults to `shear_method_calc="cowper"` ($\kappa \approx 0.886$ for solid steel with $\nu = 0.30$), which is recommended for general rotordynamic models. An alternative `"hutchinson"` option is also implemented in `shaft_element.py:281–288`.
:::

### Conical Taper Geometry (Genta & Gugliotta, 1988)

Unlike many codes that approximate tapers as staircases of cylinders, ROSS’s `ShaftElement` natively models **conical hollow shafts** by allowing left and right diameters $(d_{ol}, d_{il}) \to (d_{or}, d_{ir})$ to vary linearly along the normalized axial coordinate $\xi = z/L \in [0, 1]$. Because $A \propto r^2$ and $I \propto r^4$, the exact cross-sectional properties are polynomials in $\xi$ (`shaft_element.py:226–250`):

$$
A(\xi) = A_l \left(1 + a_1 \xi + b_1 \xi^2\right), \qquad I(\xi) = I_l \left(1 + a_2 \xi + b_2 \xi^2 + \gamma \xi^3 + \delta \xi^4\right)
$$

For a uniform cylindrical shaft ($d_{or} = d_{ol}$, $d_{ir} = d_{il}$), all six taper coefficients vanish ($a_1 = b_1 = a_2 = b_2 = \gamma = \delta = 0$), and every element matrix reduces identically to the standard cylindrical Timoshenko element.

---

## 3. Shape Functions $\mathbf{N}(\xi)$ — Where They Come From

A **shape function** answers a concrete physical question: *if we only know the displacements and rotations at the two ends of an element ($\xi = 0$ and $\xi = 1$), what is the deflected shape $u_x(\xi)$ and cross-section rotation $\beta(\xi)$ everywhere in between?*

In the $xz$-plane, an element has **4 nodal DOFs**: $\mathbf{q}_{xz} = [x_0,\; \beta_0,\; x_1,\; \beta_1]^T$. Because linear beam equations obey superposition, any deformed shape is simply a weighted sum of **4 unit basis shapes**:

$$
u_x(\xi) = x_0\,\psi_1(\xi) + \beta_0\,\psi_2(\xi) + x_1\,\psi_3(\xi) + \beta_1\,\psi_4(\xi) = \boldsymbol{\psi}(\xi)\,\mathbf{q}_{xz}
$$

$$
\beta(\xi) = x_0\,\varphi_1(\xi) + \beta_0\,\varphi_2(\xi) + x_1\,\varphi_3(\xi) + \beta_1\,\varphi_4(\xi) = \boldsymbol{\varphi}(\xi)\,\mathbf{q}_{xz}
$$

Each shape function $\psi_k(\xi)$ is the deflected curve of the shaft when DOF $k$ is set to $1$ and the other three DOFs are clamped at $0$. Here is the 4-step derivation from first principles:

1. **Static Timoshenko beam equilibrium (no interior load):** Inside an element loaded only at its nodes ($p(z) = 0$), shear force $V$ and bending moment $M$ satisfy $\frac{dV}{dz} = 0$ and $\frac{dM}{dz} = V$. Substituting $M = E I \frac{d\beta}{dz}$ and $V = \kappa G_s A \left(\frac{du_x}{dz} - \beta\right)$ gives two coupled ODEs:

$$
E I \frac{d^3 \beta}{dz^3} = 0, \qquad \kappa G_s A \left(\frac{du_x}{dz} - \beta\right) = E I \frac{d^2 \beta}{dz^2}
$$

2. **Integrate to polynomials and link coefficients through $\Phi$:** Integrating $\frac{d^3\beta}{dz^3} = 0$ three times in $\xi = z/L$ shows that $\beta(\xi)$ is **quadratic**:

$$
\beta(\xi) = c_0 + c_1 \xi + c_2 \xi^2 \quad\Longrightarrow\quad \frac{d^2\beta}{dz^2} = \frac{2 c_2}{L^2}
$$

   Plugging this into the shear equation and recognizing $\frac{E I}{\kappa G_s A L^2} = \frac{\Phi}{12}$ gives:

$$
\frac{1}{L}\frac{du_x}{d\xi} = c_0 + c_1 \xi + c_2 \xi^2 + \frac{\Phi}{6} c_2 \quad\Longrightarrow\quad u_x(\xi) = c_3 + L\!\left(c_0 + \frac{\Phi}{6}c_2\right)\!\xi + \frac{L}{2}c_1 \xi^2 + \frac{L}{3}c_2 \xi^3
$$

3. **Apply the 4 nodal boundary conditions at $\xi = 0$ and $\xi = 1$:**

$$
u_x(0) = c_3 = x_0, \qquad \beta(0) = c_0 = \beta_0,
$$

$$
u_x(1) = c_3 + L\!\left(c_0 + \frac{\Phi}{6}c_2\right) + \frac{L}{2}c_1 + \frac{L}{3}c_2 = x_1, \qquad \beta(1) = c_0 + c_1 + c_2 = \beta_1
$$

4. **Solve the $2 \times 2$ system for $(c_1, c_2)$ and group by nodal DOF:**
   We obtain $c_2 = \frac{6}{1+\Phi}\left(\frac{x_0 - x_1}{L} + \frac{\beta_0 + \beta_1}{2}\right)$ and $c_1 = \beta_1 - \beta_0 - c_2$. Setting each nodal DOF to $1$ in turn yields the **Timoshenko deflection shape functions** $\psi_1 \dots \psi_4$ and **rotation shape functions** $\varphi_1 \dots \varphi_4$:

$$
\begin{aligned}
\psi_1(\xi) &= \frac{1}{1+\Phi}\Big[(1 - 3\xi^2 + 2\xi^3) + \Phi(1 - \xi)\Big], &
\psi_2(\xi) &= \frac{L}{1+\Phi}\Big[(\xi - 2\xi^2 + \xi^3) + \frac{\Phi}{2}(\xi - \xi^2)\Big] \\[6pt]
\psi_3(\xi) &= \frac{1}{1+\Phi}\Big[(3\xi^2 - 2\xi^3) + \Phi\xi\Big], &
\psi_4(\xi) &= \frac{L}{1+\Phi}\Big[(-\xi^2 + \xi^3) - \frac{\Phi}{2}(\xi - \xi^2)\Big]
\end{aligned}
$$

$$
\begin{aligned}
\varphi_1(\xi) &= \frac{6(\xi^2 - \xi)}{L(1+\Phi)}, &
\varphi_2(\xi) &= \frac{1 - 4\xi + 3\xi^2 + \Phi(1 - \xi)}{1+\Phi} \\[6pt]
\varphi_3(\xi) &= \frac{6(\xi - \xi^2)}{L(1+\Phi)}, &
\varphi_4(\xi) &= \frac{-2\xi + 3\xi^2 + \Phi\xi}{1+\Phi}
\end{aligned}
$$

For **axial** ($u_z$) and **torsional** ($\theta$) motion, equilibrium $EA u_z'' = 0$ and $G_s J \theta'' = 0$ integrates directly to linear Lagrange shape functions:

$$
u_z(\xi) = (1-\xi)z_0 + \xi z_1, \qquad \theta(\xi) = (1-\xi)\theta_0 + \xi\theta_1
$$

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 2 · Interactive Shape Function Sandbox &amp; Cross-Section Shear</h3>
    <span class="pill-badge">Superposition: u(ξ) = Σ qᵢ ψᵢ(ξ)</span>
  </div>
  <div class="figure-body">
    <div class="preset-row" aria-label="Shape presets">
      <button class="preset-btn" type="button" data-preset="psi1">Unit x₀ = 1 (ψ₁)</button>
      <button class="preset-btn" type="button" data-preset="psi2">Unit β₀ = 1 (ψ₂)</button>
      <button class="preset-btn" type="button" data-preset="psi3">Unit x₁ = 1 (ψ₃)</button>
      <button class="preset-btn" type="button" data-preset="psi4">Unit β₁ = 1 (ψ₄)</button>
      <button class="preset-btn" type="button" data-preset="rigid">Rigid Translation</button>
      <button class="preset-btn" type="button" data-preset="bend">Pure Bending</button>
      <button class="preset-btn" type="button" data-preset="sbend">S-Bend</button>
    </div>
    <div class="slider-grid">
      <div class="slider-card">
        <div class="slider-card-head"><span>x₀ (left disp.)</span><strong id="sb-x0-val">1.00</strong></div>
        <input id="sb-x0" type="range" min="-1" max="1" step="0.05" value="1" />
      </div>
      <div class="slider-card">
        <div class="slider-card-head"><span>β₀·L (left rot.)</span><strong id="sb-b0-val">0.00</strong></div>
        <input id="sb-b0" type="range" min="-2" max="2" step="0.1" value="0" />
      </div>
      <div class="slider-card">
        <div class="slider-card-head"><span>x₁ (right disp.)</span><strong id="sb-x1-val">0.00</strong></div>
        <input id="sb-x1" type="range" min="-1" max="1" step="0.05" value="0" />
      </div>
      <div class="slider-card">
        <div class="slider-card-head"><span>β₁·L (right rot.)</span><strong id="sb-b1-val">0.00</strong></div>
        <input id="sb-b1" type="range" min="-2" max="2" step="0.1" value="0" />
      </div>
      <div class="slider-card">
        <div class="slider-card-head"><span>Shear Φ</span><strong id="sb-phi-val">0.00</strong></div>
        <input id="sb-phi" type="range" min="0" max="4" step="0.1" value="0" />
      </div>
    </div>
    <svg id="sandbox-svg" viewBox="0 0 760 250" width="100%" role="img" aria-label="Interactive deformed Timoshenko beam with rotating cross-sections"></svg>
    <div class="legend-row">
      <span class="legend-item"><span class="legend-swatch" style="background: var(--plot-blue)"></span> Deformed centerline u<sub>x</sub>(ξ)</span>
      <span class="legend-item"><span class="legend-swatch" style="background: var(--plot-orange)"></span> Cross-section slice (rotated by β)</span>
      <span class="legend-item"><span style="border-top: 2px dashed var(--text-subtle); width: 18px; display: inline-block;"></span> Normal to centerline (Euler–Bernoulli)</span>
    </div>
  </div>
  <figcaption class="figure-caption">
    Click <strong>Unit x₀ = 1 (ψ₁)</strong> and drag <strong>Shear Φ</strong> from <code>0.0</code> to <code>3.0</code>: watch the orange cross-section slices tilt <em>less</em> than the centerline slope—the gap between the solid orange slice and the dashed normal is the transverse shear angle γ<sub>xz</sub> = u<sub>x</sub>' − β.
  </figcaption>
</figure>

<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 3 · How Geometry (<code>L / d<sub>o</sub></code> and <code>d<sub>i</sub> / d<sub>o</sub></code>) Changes Φ and ψ₁ … ψ₄</h3>
    <span class="pill-badge">Cowper κ · Steel (ν = 0.30)</span>
  </div>
  <div class="figure-body">
    <div class="controls-bar">
      <label class="slider-control">
        <span>L / d<sub>o</sub> = <strong id="ld-val">1.0</strong></span>
        <input id="ld-slider" type="range" min="0.4" max="5.0" step="0.1" value="1.0" />
      </label>
      <label class="slider-control">
        <span>r = d<sub>i</sub> / d<sub>o</sub> = <strong id="r-val">0.50</strong></span>
        <input id="r-slider" type="range" min="0.0" max="0.85" step="0.05" value="0.50" />
      </label>
    </div>
    <svg id="sf-svg" viewBox="0 0 760 240" width="100%" role="img" aria-label="Plot of Timoshenko and Euler-Bernoulli shape functions"></svg>
    <div class="legend-row">
      <span class="legend-item"><span class="legend-swatch" style="background: var(--plot-blue)"></span> ψ₁(ξ) (x₀)</span>
      <span class="legend-item"><span class="legend-swatch" style="background: var(--plot-orange)"></span> ψ₂(ξ)/L (β₀)</span>
      <span class="legend-item"><span class="legend-swatch" style="background: var(--plot-green)"></span> ψ₃(ξ) (x₁)</span>
      <span class="legend-item"><span class="legend-swatch" style="background: var(--plot-purple)"></span> ψ₄(ξ)/L (β₁)</span>
      <span class="legend-item"><span style="border-top: 2px dashed var(--text-muted); width: 18px; display: inline-block;"></span> Euler–Bernoulli (Φ = 0)</span>
    </div>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Cowper κ</div><div class="stat-val" id="stat-kappa">—</div></div>
      <div class="stat-box"><div class="stat-label">Shear Param Φ</div><div class="stat-val" id="stat-phi">—</div></div>
      <div class="stat-box"><div class="stat-label">Slenderness (GAL²/EI)</div><div class="stat-val" id="stat-sld">—</div></div>
      <div class="stat-box"><div class="stat-label">Regime</div><div class="stat-val" id="stat-regime">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Drag <code>L / d<sub>o</sub></code> toward <code>0.4</code> (short, stubby element) to see Φ grow and the Timoshenko shape functions straighten toward linear shear interpolation. Above <code>L / d<sub>o</sub> &gt; 3</code>, solid and dashed curves nearly coincide.
  </figcaption>
</figure>
```

---

## 4. How Continuous Properties Distribute to Nodes (Consistent vs. Lumped Mass)

A common question when learning FEM is: *“If a shaft element has total mass $m = \rho A L = 10\text{ kg}$, why isn’t its mass matrix simply $5\text{ kg}$ on Node 0 and $5\text{ kg}$ on Node 1?”*

Splitting $50\% / 50\%$ into two point masses is **lumped mass**—it gives a diagonal matrix, which is simple, but it ignores how the continuous shaft between the nodes moves and rotates. Instead, ROSS uses the **consistent mass matrix**: it computes the *exact kinetic energy* of the continuous shaft moving according to the shape functions $\mathbf{N}(\xi)$.

### Warm-Up: The 1D Axial Bar

Consider axial motion $u_z(\xi, t) = (1-\xi)z_0(t) + \xi z_1(t)$ along a uniform shaft of mass $m = \rho A L$. Every slice $dm = \rho A L\,d\xi$ moves at velocity $\dot{u}_z(\xi) = (1-\xi)\dot{z}_0 + \xi\dot{z}_1$, so the total axial kinetic energy is:

$$
T_{\text{axial}} = \frac{1}{2} m \int_0^1 \Big[(1-\xi)\dot{z}_0 + \xi\dot{z}_1\Big]^2 d\xi = \frac{1}{2}\begin{bmatrix}\dot{z}_0 & \dot{z}_1\end{bmatrix} \underbrace{\frac{m}{6}\begin{bmatrix}2 & 1 \\ 1 & 2\end{bmatrix}}_{\mathbf{M}_{am}} \begin{bmatrix}\dot{z}_0 \\ \dot{z}_1\end{bmatrix}
$$

- **Diagonal entry ($\frac{2}{6}m = 33.3\%$):** Effective mass felt at Node 0 when Node 1 is held fixed ($\dot{z}_1 = 0$), because velocity tapers linearly to zero along the bar.
- **Row sum ($\frac{2+1}{6}m = 50.0\%$):** When both nodes accelerate together as a rigid body ($\ddot{z}_0 = \ddot{z}_1 = a$), the off-diagonal coupling adds in: $\frac{m}{6}(2+1+1+2) = m$ ($100\%$ mass conservation).

### Bending Mass: Where `156/420` and `54/420` Come From

For bending, entry $(i,j)$ of the translational mass matrix is the overlap integral of shape functions $\psi_i$ and $\psi_j$ weighted by local mass per unit length $\rho A(\xi)$:

$$
M_{t,ij} = L \int_0^1 \rho A(\xi)\,\psi_i(\xi)\,\psi_j(\xi)\,d\xi
$$

For a uniform Euler–Bernoulli shaft ($\Phi = 0$, $A(\xi) = A$):

- $M_{x_0, x_0} = m \int_0^1 (1 - 3\xi^2 + 2\xi^3)^2 d\xi = \frac{156}{420}\,m \approx \mathbf{37.14\%\,m}$
- $M_{x_0, x_1} = m \int_0^1 (1 - 3\xi^2 + 2\xi^3)(3\xi^2 - 2\xi^3)\,d\xi = \frac{54}{420}\,m \approx \mathbf{12.86\%\,m}$
- **Node row sum:** $M_{x_0,x_0} + M_{x_0,x_1} = \frac{156 + 54}{420}\,m = \mathbf{50.0\%\,m}$ at each node, so rigid-body translation recovers $100\%$ of the shaft mass.
- **Conical taper:** When $d_{or} > d_{ol}$, $A(\xi)$ weights the integral toward $\xi = 1$, shifting both $M_{x_1,x_1}$ and Node 1’s row sum upward automatically.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 4 · Interactive Mass Distribution &amp; Integrand Explorer</h3>
    <div class="seg-group" role="tablist" aria-label="Select mass integral entry">
      <button class="seg-btn active" data-mint="x0x0" type="button">M[x₀,x₀]</button>
      <button class="seg-btn" data-mint="x0x1" type="button">M[x₀,x₁]</button>
      <button class="seg-btn" data-mint="x0b0" type="button">M[x₀,β₀]</button>
      <button class="seg-btn" data-mint="x1x1" type="button">M[x₁,x₁]</button>
      <button class="seg-btn" data-mint="z0z0" type="button">M[z₀,z₀]</button>
      <button class="seg-btn" data-mint="z0z1" type="button">M[z₀,z₁]</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="controls-bar">
      <label class="slider-control">
        <span>Taper d<sub>or</sub> / d<sub>ol</sub> = <strong id="taper-val">1.00</strong></span>
        <input id="taper-slider" type="range" min="0.5" max="2.0" step="0.05" value="1.0" />
      </label>
      <label class="slider-control">
        <span>Shear Φ = <strong id="mphi-val">0.00</strong></span>
        <input id="mphi-slider" type="range" min="0.0" max="2.0" step="0.05" value="0.0" />
      </label>
    </div>
    <svg id="mass-svg" viewBox="0 0 760 275" width="100%" role="img" aria-label="Tapered shaft profile and mass matrix integrand visualization"></svg>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label" id="mstat-sel-lbl">M[x₀,x₀] / m</div><div class="stat-val" id="mstat-sel">—</div></div>
      <div class="stat-box"><div class="stat-label" id="mstat-n0-lbl">Node 0 Row Sum</div><div class="stat-val" id="mstat-n0">—</div></div>
      <div class="stat-box"><div class="stat-label" id="mstat-n1-lbl">Node 1 Row Sum</div><div class="stat-val" id="mstat-n1">—</div></div>
      <div class="stat-box"><div class="stat-label" id="mstat-coup-lbl">Coupling M[x₀,x₁] / m</div><div class="stat-val" id="mstat-coup">—</div></div>
      <div class="stat-box"><div class="stat-label">Rigid Sum (N0 + N1)</div><div class="stat-val" id="mstat-sum">100.0%</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    The shaded area is the integral ∫ (A(ξ)/A<sub>avg</sub>) · N<sub>i</sub>(ξ) · N<sub>j</sub>(ξ) dξ that produces the selected mass matrix entry. Drag <strong>Taper d<sub>or</sub> / d<sub>ol</sub></strong> to <code>1.80</code> and watch Node 1’s row sum increase while the rigid-body sum stays locked at <code>100.0%</code>.
  </figcaption>
</figure>
```

---

## 5. Full Energy Derivation & Lagrange’s Equations

Writing the total **kinetic energy** $T$ and **potential energy** $U$ of the spinning element (with spin speed $\Omega$ about $z$ and polar second moment $J = 2I$):

$$
T = \underbrace{\frac{1}{2}\int_0^L \rho A (\dot{u}_x^2 + \dot{u}_y^2 + \dot{u}_z^2)\,dz}_{T_{\text{trans}} + T_{\text{axial}}}
+ \underbrace{\frac{1}{2}\int_0^L \rho I (\dot{\alpha}^2 + \dot{\beta}^2)\,dz}_{T_{\text{rot}}}
+ \underbrace{\frac{1}{2}\int_0^L \rho J \dot{\theta}^2\,dz}_{T_{\text{torsion}}}
- \underbrace{\Omega \int_0^L \rho J \dot{\beta}\alpha\,dz}_{T_{\text{gyro}}} + \text{const.}
$$

$$
U = \underbrace{\frac{1}{2}\int_0^L E I \left[(\beta')^2 + (\alpha')^2\right]dz}_{U_{\text{bend}}}
+ \underbrace{\frac{1}{2}\int_0^L \kappa G_s A \left[(u_x' - \beta)^2 + (u_y' + \alpha)^2\right]dz}_{U_{\text{shear}}}
+ \underbrace{\frac{1}{2}\int_0^L \left[E A (u_z')^2 + G_s J (\theta')^2\right]dz}_{U_{\text{axial}} + U_{\text{torsion}}}
+ \underbrace{\frac{F_a}{2}\int_0^L \left[(u_x')^2 + (u_y')^2\right]dz}_{U_{\text{preload}}}
$$

Substituting the shape functions into $T$ and $U$ and applying Lagrange’s equations gives the element equation of motion:

$$
\frac{d}{dt}\left(\frac{\partial T}{\partial \dot{\mathbf{q}}_e}\right) - \frac{\partial T}{\partial \mathbf{q}_e} + \frac{\partial U}{\partial \mathbf{q}_e} = \mathbf{Q}_e \quad\Longrightarrow\quad \mathbf{M}_e \ddot{\mathbf{q}}_e + (\Omega \mathbf{G}_e + \mathbf{C}_e)\dot{\mathbf{q}}_e + \mathbf{K}_e \mathbf{q}_e = \mathbf{F}_e
$$

| Matrix Term | Integral Definition (per plane) | Symmetry | ROSS Code Location |
|---|---|---|---|
| $\mathbf{M}_t$ (translational) | $L \int_0^1 \rho A(\xi)\,\boldsymbol{\psi}^T \boldsymbol{\psi}\,d\xi$ | Symmetric | `shaft_element.py:548–613` |
| $\mathbf{M}_r$ (rotary inertia) | $L \int_0^1 \rho I(\xi)\,\boldsymbol{\varphi}^T \boldsymbol{\varphi}\,d\xi$ | Symmetric | `shaft_element.py:616–670` |
| $\mathbf{M}_{am}, \mathbf{M}_{ts}$ (axial, torsion) | $L \int_0^1 \rho A_e\,\mathbf{N}_a^T \mathbf{N}_a\,d\xi,\;\; L \int_0^1 \rho J_e\,\mathbf{N}_a^T \mathbf{N}_a\,d\xi$ | Symmetric | `shaft_element.py:672–710` |
| $\mathbf{K}_1$ (bending) | $\frac{1}{L}\int_0^1 E I(\xi)\,(\boldsymbol{\varphi}')^T \boldsymbol{\varphi}'\,d\xi$ | Symmetric | `shaft_element.py:778–833` |
| $\mathbf{K}_2$ (transverse shear) | $L \int_0^1 \kappa G_s A(\xi)\,(\frac{1}{L}\boldsymbol{\psi}' - \boldsymbol{\varphi})^T (\frac{1}{L}\boldsymbol{\psi}' - \boldsymbol{\varphi})\,d\xi$ | Symmetric | `shaft_element.py:835–851` |
| $\mathbf{K}_{af}$ (axial preload) | $\frac{F_a}{L} \int_0^1 (\boldsymbol{\psi}')^T \boldsymbol{\psi}'\,d\xi$ | Symmetric | `shaft_element.py:853–874` |
| $\mathbf{K}_{tq}$ (static torque) | $T \cdot \mathbf{K}_{tq}$ (lateral coupling under torque) | Symmetric | `shaft_element.py:714–742, 877` |
| $\mathbf{K}_{am}, \mathbf{K}_{ts}$ (axial, torsion) | $\frac{E A_e}{L}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix},\;\; \frac{G_s J_e}{L}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$ | Symmetric | `shaft_element.py:879–917` |
| $\mathbf{G}$ (gyroscopic) | $2 L \int_0^1 \rho I(\xi)\,\boldsymbol{\varphi}_x^T \boldsymbol{\varphi}_y\,d\xi$ | Skew-symmetric ($\mathbf{G}^T = -\mathbf{G}$) | `shaft_element.py:991–1089` |
| $\mathbf{C}$ (Rayleigh damping) | $\alpha \mathbf{M}_e + \beta \mathbf{K}_e$ | Symmetric | `shaft_element.py:962–989` |

---

## 6. How the Equations Become Matrices in ROSS

Evaluating those polynomial integrals analytically in closed form avoids numerical quadrature at runtime. For a cylindrical shaft ($a_1 = b_1 = a_2 = b_2 = \gamma = \delta = 0$), the $4 \times 4$ bending blocks for the $xz$-plane $[x_0, \beta_0, x_1, \beta_1]^T$ are:

$$
\mathbf{K}_{xz}^{\text{cyl}} = \frac{E I}{L^3 (1 + \Phi)} \begin{bmatrix}
  12 & 6L & -12 & 6L \\
  6L & (4+\Phi)L^2 & -6L & (2-\Phi)L^2 \\
  -12 & -6L & 12 & -6L \\
  6L & (2-\Phi)L^2 & -6L & (4+\Phi)L^2
\end{bmatrix}
$$

$$
\mathbf{M}_{t,xz}^{\text{cyl}} = \frac{\rho A L}{420(1+\Phi)^2}\begin{bmatrix}
  156 + 294\Phi + 140\Phi^2 & (22 + 38.5\Phi + 17.5\Phi^2)L & 54 + 126\Phi + 70\Phi^2 & -(13 + 31.5\Phi + 17.5\Phi^2)L \\
  & (4 + 7\Phi + 3.5\Phi^2)L^2 & (13 + 31.5\Phi + 17.5\Phi^2)L & -(3 + 7\Phi + 3.5\Phi^2)L^2 \\
  & & 156 + 294\Phi + 140\Phi^2 & -(22 + 38.5\Phi + 17.5\Phi^2)L \\
  \text{sym.} & & & (4 + 7\Phi + 3.5\Phi^2)L^2
\end{bmatrix}
$$

$$
\mathbf{M}_{r,xz}^{\text{cyl}} = \frac{\rho I}{30 L (1+\Phi)^2}\begin{bmatrix}
  36 & (3 - 15\Phi)L & -36 & (3 - 15\Phi)L \\
  & (4 + 5\Phi + 10\Phi^2)L^2 & -(3 - 15\Phi)L & (-1 - 5\Phi + 5\Phi^2)L^2 \\
  & & 36 & -(3 - 15\Phi)L \\
  \text{sym.} & & & (4 + 5\Phi + 10\Phi^2)L^2
\end{bmatrix}
$$

`ShaftElement.G()` (`shaft_element.py:1025–1084`) reuses the **exact same six scalars** as $\mathbf{M}_r$, multiplied by $2$ (since $J = 2I$), placed in the cross-plane entries $(x \leftrightarrow y, \alpha \leftrightarrow \beta)$ with opposite signs so $\mathbf{G}^T = -\mathbf{G}$. That skew-symmetry splits each critical speed into rising *forward whirl* and falling *backward whirl* branches on the Campbell diagram.

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 5 · Interactive 12×12 <code>ShaftElement</code> Matrix Structure Explorer</h3>
    <div class="seg-group" role="tablist" aria-label="Select element matrix">
      <button class="seg-btn active" data-mat="M" type="button">M()</button>
      <button class="seg-btn" data-mat="K" type="button">K()</button>
      <button class="seg-btn" data-mat="G" type="button">G()</button>
      <button class="seg-btn" data-mat="C" type="button">C()</button>
    </div>
  </div>
  <div class="figure-body">
    <div class="matrix-layout">
      <div>
        <div id="matrix-grid" class="matrix-grid" aria-label="12 by 12 matrix sparsity grid"></div>
        <div class="legend-row">
          <span class="legend-item"><span class="legend-swatch" style="background: var(--surface-tint); border-color: var(--plot-blue)"></span> xz-bending (x, β)</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--info-100); border-color: var(--plot-cyan)"></span> yz-bending (y, α)</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--success-100); border-color: var(--plot-green)"></span> Axial (z)</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--warning-100); border-color: var(--plot-orange)"></span> Torsion (θ)</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--danger-100); border-color: var(--plot-red)"></span> Gyroscopic (x↔y)</span>
        </div>
      </div>
      <div class="matrix-inspector" id="matrix-inspector">
        <h4>Click any cell to inspect</h4>
        <p>Explore how the 12 DOFs decouple into four independent blocks in <code>M()</code> and <code>K()</code>, and how <code>G()</code> couples the xz and yz bending planes.</p>
      </div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Notice the sign flip between the xz-plane (+m₂, +k₂ at (x₀, β₀)) and the yz-plane (−m₂, −k₂ at (y₀, α₀)), reflecting β ≈ +∂x/∂z vs. α ≈ −∂y/∂z.
  </figcaption>
</figure>

<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 6 · Live <code>ShaftElement</code> Numerical Calculator (Exact ROSS Formulas)</h3>
    <span class="pill-badge">Steel: ρ=7810 · E=211 GPa · G=81.2 GPa</span>
  </div>
  <div class="figure-body">
    <div class="slider-grid">
      <div class="slider-card"><div class="slider-card-head"><span>Length L (m)</span><strong id="calc-L-val">0.50</strong></div><input id="calc-L" type="range" min="0.10" max="1.00" step="0.05" value="0.50" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>odl (m)</span><strong id="calc-odl-val">0.10</strong></div><input id="calc-odl" type="range" min="0.04" max="0.20" step="0.01" value="0.10" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>odr (m)</span><strong id="calc-odr-val">0.15</strong></div><input id="calc-odr" type="range" min="0.04" max="0.20" step="0.01" value="0.15" /></div>
      <div class="slider-card"><div class="slider-card-head"><span>idl = idr (m)</span><strong id="calc-id-val">0.05</strong></div><input id="calc-id" type="range" min="0.00" max="0.08" step="0.01" value="0.05" /></div>
    </div>
    <div class="controls-bar">
      <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="calc-shear" type="checkbox" checked /> <code>shear_effects=True</code></label>
      <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="calc-rot" type="checkbox" checked /> <code>rotary_inertia=True</code></label>
    </div>
    <div class="stat-strip">
      <div class="stat-box"><div class="stat-label">Total Mass m</div><div class="stat-val" id="c-mass">—</div></div>
      <div class="stat-box"><div class="stat-label">M[0,0] (x₀)</div><div class="stat-val" id="c-m00">—</div></div>
      <div class="stat-box"><div class="stat-label">M[6,6] (x₁)</div><div class="stat-val" id="c-m66">—</div></div>
      <div class="stat-box"><div class="stat-label">K[0,0] (x₀)</div><div class="stat-val" id="c-k00">—</div></div>
      <div class="stat-box"><div class="stat-label">G[0,1] (x₀,y₀)</div><div class="stat-val" id="c-g01">—</div></div>
      <div class="stat-box"><div class="stat-label">Shear Softening</div><div class="stat-val" id="c-soft">—</div></div>
    </div>
  </div>
  <figcaption class="figure-caption">
    Default values (<code>L=0.5, idl=idr=0.05, odl=0.10, odr=0.15</code>) match the docstring examples in <code>shaft_element.py:526–537</code> &amp; <code>755–766</code> (<code>M[0,0] = 11.37 kg</code>, <code>K[0,0] = 219.96 MN/m</code>, <code>G[0,1] = 0.3094 kg·m</code>).
  </figcaption>
</figure>
```

---

## 7. Global Assembly in `Rotor` & Live Python

When you pass $N$ shaft elements to `ross.Rotor(shaft_elements, ...)`, the rotor has $N+1$ nodes and $6(N+1)$ global DOFs. In `Rotor._build_base_matrices()` (`ross/rotor_assembly.py:991–1015`), ROSS stamps every element’s local $12 \times 12$ matrices into the global arrays via `np.ix_`:

```python
M0 = np.zeros((self.ndof, self.ndof))
K0 = np.zeros((self.ndof, self.ndof))
C0 = np.zeros((self.ndof, self.ndof))
G0 = np.zeros((self.ndof, self.ndof))

for elm in elements:
    dofs = list(elm.dof_global_index.values())

    M0[np.ix_(dofs, dofs)] += elm.M()
    K0[np.ix_(dofs, dofs)] += elm.K()
    C0[np.ix_(dofs, dofs)] += elm.C()
    G0[np.ix_(dofs, dofs)] += elm.G()
```

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 7 · Global Matrix Assembly of Two Adjacent Shaft Elements (18×18)</h3>
    <span class="pill-badge">M0[np.ix_(dofs, dofs)] += elm.M()</span>
  </div>
  <div class="figure-body">
    <svg viewBox="0 0 760 220" width="100%" role="img" aria-label="Global matrix assembly showing overlapping 6x6 node block">
      <text x="24" y="26" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="11" font-weight="600">FINITE ELEMENT MESH</text>
      <rect x="30" y="75" width="130" height="44" rx="4" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />
      <rect x="160" y="75" width="130" height="44" rx="4" fill="var(--info-100)" stroke="var(--plot-cyan)" stroke-width="1.6" />
      <text x="95" y="101" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="12" font-weight="600">Element 0</text>
      <text x="225" y="101" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="12" font-weight="600">Element 1</text>

      <circle cx="30" cy="97" r="6" fill="var(--plot-blue)" />
      <circle cx="160" cy="97" r="7" fill="var(--plot-orange)" />
      <circle cx="290" cy="97" r="6" fill="var(--plot-cyan)" />

      <text x="30" y="140" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11">Node 0</text>
      <text x="30" y="154" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">DOFs 0..5</text>

      <text x="160" y="140" text-anchor="middle" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="11" font-weight="600">Node 1 (shared)</text>
      <text x="160" y="154" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">DOFs 6..11</text>

      <text x="290" y="140" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11">Node 2</text>
      <text x="290" y="154" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">DOFs 12..17</text>

      <line x1="335" y1="97" x2="395" y2="97" stroke="var(--text-muted)" stroke-width="1.6" marker-end="url(#arr-muted)" />
      <text x="365" y="88" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">stamp</text>

      <text x="430" y="26" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="11" font-weight="600">GLOBAL MATRIX M₀, K₀, G₀ (18×18)</text>
      <rect x="430" y="42" width="162" height="162" rx="4" fill="var(--surface-sunken)" stroke="var(--border-default)" stroke-width="1.2" />

      <rect x="432" y="44" width="106" height="106" rx="3" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.5" />
      <rect x="486" y="98" width="104" height="104" rx="3" fill="var(--info-100)" stroke="var(--plot-cyan)" stroke-width="1.5" />
      <rect x="486" y="98" width="52" height="52" rx="3" fill="var(--warning-100)" stroke="var(--plot-orange)" stroke-width="2" />

      <text x="459" y="74" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11">E₀</text>
      <text x="512" y="74" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">E₀</text>
      <text x="459" y="128" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">E₀</text>
      <text x="512" y="128" text-anchor="middle" fill="var(--warning-700)" font-family="var(--font-mono)" font-size="11" font-weight="700">E₀+E₁</text>
      <text x="564" y="128" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">E₁</text>
      <text x="512" y="180" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">E₁</text>
      <text x="564" y="180" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11">E₁</text>

      <text x="564" y="74" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="11">0</text>
      <text x="459" y="180" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="11">0</text>

      <text x="608" y="74" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10.5">DOFs 0..5</text>
      <text x="608" y="128" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">DOFs 6..11 (sum)</text>
      <text x="608" y="180" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10.5">DOFs 12..17</text>
    </svg>
  </div>
  <figcaption class="figure-caption">
    Because elements only couple adjacent nodes, global rotor matrices are naturally <strong>block-tridiagonal</strong> (banded with bandwidth 12), reflecting local nodal connectivity along the shaft.
  </figcaption>
</figure>
```

### Hands-On Verification in Python (Live in Browser)

Edit the snippet below and click **▶ Run** (or press `Ctrl+Enter`) to execute real `ross` code directly in your browser via **Pyodide (WebAssembly)**—including an interactive Plotly rotor plot.

```{raw} html
<div class="py-runner" data-title="inspect_shaft_element.py">
  <textarea>import numpy as np
import ross as rs
from ross.materials import steel

# 1. Compare Euler-Bernoulli vs. Timoshenko on a hollow conical steel shaft
el_eb = rs.ShaftElement(
    L=0.5,
    idl=0.05,
    odl=0.10,
    idr=0.05,
    odr=0.15,
    material=steel,
    shear_effects=False,
    rotary_inertia=False,
)
el_ti = rs.ShaftElement(
    L=0.5,
    idl=0.05,
    odl=0.10,
    idr=0.05,
    odr=0.15,
    material=steel,
    shear_effects=True,
    rotary_inertia=True,
)

print(
    f"Euler-Bernoulli phi = {el_eb.phi:.4f},  K[0,0] = {el_eb.K()[0, 0] / 1e6:.2f} MN/m"
)
print(
    f"Timoshenko      phi = {el_ti.phi:.4f},  K[0,0] = {el_ti.K()[0, 0] / 1e6:.2f} MN/m"
)

# 2. Verify rigid-body mass conservation: v^T M v == el_ti.m
M, K, G = el_ti.M(), el_ti.K(), el_ti.G()
v_rigid_x = np.zeros(12)
v_rigid_x[[0, 6]] = 1.0  # unit rigid translation in x (x0 = x1 = 1)
assert np.isclose(v_rigid_x @ M @ v_rigid_x, el_ti.m)
assert np.allclose(M, M.T) and np.allclose(K, K.T) and np.allclose(G, -G.T)
print(
    f"Mass conservation OK: v^T M v = {v_rigid_x @ M @ v_rigid_x:.4f} kg == el_ti.m ({el_ti.m:.4f} kg)"
)

# 3. Assemble a 2-element rotor (3 nodes -> 18 DOFs) and plot it
el0 = rs.ShaftElement(L=0.25, idl=0.05, odl=0.10, idr=0.05, odr=0.15, material=steel)
el1 = rs.ShaftElement(L=0.25, idl=0.05, odl=0.15, idr=0.05, odr=0.10, material=steel)
brg0 = rs.BearingElement(n=0, kxx=1e6, cxx=1e3)
brg2 = rs.BearingElement(n=2, kxx=1e6, cxx=1e3)

rotor = rs.Rotor([el0, el1], bearing_elements=[brg0, brg2])
assert np.allclose(rotor.M0[6:12, 6:12], el0.M()[6:12, 6:12] + el1.M()[0:6, 0:6])
print("Global assembly OK: M0 shape =", rotor.M0.shape)

# Render interactive Plotly rotor geometry inline
rotor.plot_rotor().show()</textarea>
</div>
```

:::{tip}
`ShaftElement` computes `self.slenderness_ratio = (G_s * A * L**2) / (E * Ie)` (`shaft_element.py:261`). When you call `rotor.plot_rotor(check_sld=True)`, ROSS highlights any element with slenderness ratio `< 1.6` in yellow—warning that the slice is very short relative to its diameter (disk-like rather than beam-like).
:::

---

## 8. References

- **Genta, G., & Gugliotta, A. (1988).** A conical element for finite element rotor dynamics. *Journal of Sound and Vibration*, 120(1), 175–182.
- **Friswell, M. I., Penny, J. E. T., Garvey, S. D., & Lees, A. W. (2010).** *Dynamics of Rotating Machines*. Cambridge University Press.
- **Cowper, G. R. (1966).** The shear coefficient in Timoshenko’s beam theory. *Journal of Applied Mechanics*, 33(2), 335–340.
- **Nelson, H. D. (1980).** A finite rotating shaft element using Timoshenko beam theory. *Journal of Mechanical Design*, 102(4), 793–803.

```{raw} html
<script src="../_static/shaft-element-fem.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
