# Finite Element Modeling of the Shaft (`ShaftElement`)

This walkthrough pairs the **conical hollow Timoshenko rotating-beam finite element theory** {cite}`genta1988conical,nelson1980finite,friswell2010dynamics,cowper1966shear,Hutchingson2001` with its **exact implementation** in `ross/shaft_element.py` and global rotor assembly in `ross/rotor_assembly.py`. [tutorial_modeling_part_1](../user_guide/tutorial_modeling_part_1.ipynb) covers building rotor models with `ShaftElement`; this page traces the beam kinematics, shape-function derivation, consistent mass distribution, Lagrange energy formulation, closed-form `M()`, `K()`, `G()`, and `C()` matrices, `DualDiameterShaftElement`, and global matrix stamping line by line.

**Notation.** $\class{sym-l}{L}$ element length, $\class{sym-z}{z}$ axial spin-axis coordinate, $\class{sym-xi}{\xi} = \class{sym-z}{z}/\class{sym-l}{L} \in [0, 1]$ normalized coordinate, $(\class{sym-odl}{d_{ol}}, \class{sym-idl}{d_{il}})$ and $(\class{sym-odr}{d_{or}}, \class{sym-idr}{d_{ir}})$ left/right outer and inner diameters, $\class{sym-rdiam}{r} = d_i/d_o$ mean diameter ratio, $\class{sym-area}{A(\xi)}$ and $\class{sym-ie}{I(\xi)}$ cross-sectional area and transverse second moment of area (left values $\class{sym-al}{A_l}, \class{sym-iel}{I_l}$; right values $\class{sym-ar}{A_r}, \class{sym-ier}{I_r}$; mid-element values $\class{sym-area}{A}, \class{sym-ie}{I_e}$; end-averaged $\class{sym-ae}{A_e}, \class{sym-je}{J_e}$), conical taper coefficients $\class{sym-taper}{a_1, b_1, a_2, b_2, \gamma, \delta}$, material properties $(\class{sym-rho}{\rho}, \class{sym-emod}{E}, \class{sym-gs}{G_s}, \class{sym-nu}{\nu})$, shear factor $\class{sym-kappa}{\kappa}$, dimensionless shear parameter $\class{sym-phi}{\Phi}$, slenderness ratio $\class{sym-sld}{\text{sld}}$, nodal displacements $(\class{sym-ux}{u_x}, \class{sym-uy}{u_y}, \class{sym-uz}{u_z})$ and rotations $(\class{sym-alpha}{\alpha}, \class{sym-beta}{\beta}, \class{sym-theta}{\theta})$ (distinct from Rayleigh damping factors $\class{sym-alphad}{\alpha_d}, \class{sym-betad}{\beta_d}$), spin speed $\class{sym-omega}{\Omega}$, shape functions $\class{sym-psi}{\boldsymbol{\psi}(\xi)}, \class{sym-varphi}{\boldsymbol{\varphi}(\xi)}, \class{sym-na}{\mathbf{N}_a(\xi)}$, axial preload $\class{sym-fa}{F_a}$, static torque $\class{sym-torq}{\mathcal{T}}$, and element matrices $\class{sym-mmat}{\mathbf{M}_e}, \class{sym-kmat}{\mathbf{K}_e}, \class{sym-gmat}{\mathbf{G}_e}, \class{sym-cmat}{\mathbf{C}_e}, \class{sym-kst}{\mathbf{K}_{st}}$.

```{raw} html
<div class="eq-hover-hint"><span>Hover any underlined symbol or equation term to inspect its meaning and units; click any <code>&lt;/&gt;</code> code citation to inspect the matching ROSS Python lines side by side (or open <strong>? Symbols &amp; Subscripts</strong> in the bottom-right corner).</span></div>
```

---

## 1. From Continuous Shaft to Finite Elements

A real turbomachinery shaft has stepped diameters, hollow bores, tapers, shrink-fitted impellers, and discrete bearing supports. Closed-form analytical solutions of the partial differential equations of motion exist only for uniform shafts with idealized boundary conditions. The **Finite Element Method (FEM)** overcomes this by slicing the shaft axially along the spin axis $\class{sym-z}{z}$ into $N$ connected segments—each represented in ROSS by a `ShaftElement`.

Inside each element of length $\class{sym-l}{L}$, the continuous displacement fields $(\class{sym-ux}{u_x}, \class{sym-uy}{u_y}, \class{sym-uz}{u_z}, \class{sym-alpha}{\alpha}, \class{sym-beta}{\beta}, \class{sym-theta}{\theta})$ are approximated by smooth polynomial *shape functions* interpolated solely from the displacements and rotations at the element’s two end nodes (node $0$ at $\class{sym-z}{z} = 0$ and node $1$ at $\class{sym-z}{z} = \class{sym-l}{L}$). Each node carries **6 degrees of freedom (DOFs)**, giving a **12-DOF element** whose local coordinate vector (`dof_mapping()`, <button type="button" class="inline-code-ref" data-code-id="dof-mapping" data-code-line="500">shaft_element.py:474–513</button>) is:

$$
\class{sym-qe}{\mathbf{q}_e} = \class{term-dof-vec}{\begin{bmatrix} \class{sym-ux}{x_0} & \class{sym-uy}{y_0} & \class{sym-uz}{z_0} & \class{sym-alpha}{\alpha_0} & \class{sym-beta}{\beta_0} & \class{sym-theta}{\theta_0} & \class{sym-ux}{x_1} & \class{sym-uy}{y_1} & \class{sym-uz}{z_1} & \class{sym-alpha}{\alpha_1} & \class{sym-beta}{\beta_1} & \class{sym-theta}{\theta_1} \end{bmatrix}^T}
$$

```{raw} html
<div class="eq-code-bar" id="eq-dof-vector">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="dof-mapping" data-code-line="32">shaft_element.py:21–38, 474–513 · 12-DOF ordering</button>
</div>
```

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 1 · 2-Node, 12-DOF Conical Hollow <code>ShaftElement</code></h3>
    <button type="button" class="pill-badge code-ref-btn" data-code-id="dof-mapping" data-code-line="500">shaft_element.py:21–38, 474–513</button>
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
| `0, 6` | `x_0, x_1` | Horizontal translation ($\class{sym-ux}{x}$) | Bending in $xz$-plane (coupled with $\class{sym-beta}{\beta}$) |
| `1, 7` | `y_0, y_1` | Vertical translation ($\class{sym-uy}{y}$) | Bending in $yz$-plane (coupled with $\class{sym-alpha}{\alpha}$) |
| `2, 8` | `z_0, z_1` | Axial translation ($\class{sym-uz}{z}$) | Axial bar (uncoupled in linear shaft) |
| `3, 9` | `alpha_0, alpha_1` | Rotation about $x$-axis ($\class{sym-alpha}{\alpha}$) | Bending in $yz$-plane ($\class{sym-alpha}{\alpha} \approx -\partial\class{sym-uy}{y}/\partial\class{sym-z}{z}$) |
| `4, 10` | `beta_0, beta_1` | Rotation about $y$-axis ($\class{sym-beta}{\beta}$) | Bending in $xz$-plane ($\class{sym-beta}{\beta} \approx +\partial\class{sym-ux}{x}/\partial\class{sym-z}{z}$) |
| `5, 11` | `theta_0, theta_1` | Torsional twist about $z$-axis ($\class{sym-theta}{\theta}$) | Torsion bar (uncoupled in linear shaft) |

---

## 2. Timoshenko Beam Kinematics, Shear Φ, and Taper

In classical **Euler–Bernoulli** beam theory, cross-sections remain plane and *perpendicular* to the deformed centerline, so transverse shear deformation is neglected ($\class{sym-gamxz}{\gamma_{xz}} = \class{sym-gamyz}{\gamma_{yz}} = 0$). For stubby industrial rotor segments (where $\class{sym-l}{L}/\class{sym-odl}{d_o}$ is small or hollow walls are thick), shear deformation softens the shaft noticeably and rotary inertia lowers higher natural frequencies.

ROSS defaults to **Timoshenko beam theory** (`shear_effects=True`, `rotary_inertia=True`), where cross-sections remain plane but rotate by an independent angle $(\class{sym-beta}{\beta}, \class{sym-alpha}{\alpha})$ that differs from the centerline slope by the transverse shear angle $(\class{sym-gamxz}{\gamma_{xz}}, \class{sym-gamyz}{\gamma_{yz}})$:

$$
\class{term-kin-xz}{\frac{\partial \class{sym-ux}{u_x}}{\partial \class{sym-z}{z}} = \class{sym-beta}{\beta} + \class{sym-gamxz}{\gamma_{xz}}},
\qquad
\class{term-kin-yz}{\frac{\partial \class{sym-uy}{u_y}}{\partial \class{sym-z}{z}} = -\class{sym-alpha}{\alpha} + \class{sym-gamyz}{\gamma_{yz}}}.
$$

### The Dimensionless Shear Parameter Φ & Shear Factor κ

Following Friswell et al. {cite}`friswell2010dynamics`, the relative importance of shear flexibility to bending flexibility is captured by a single dimensionless number $\class{sym-phi}{\Phi}$ (`self.phi`, <button type="button" class="inline-code-ref" data-code-id="shear-phi" data-code-line="303">shaft_element.py:303</button>), inversely proportional to the beam slenderness ratio $\class{sym-sld}{\text{sld}}$ (`self.slenderness_ratio`, <button type="button" class="inline-code-ref" data-code-id="taper-geometry" data-code-line="260">line 260</button>):

$$
\class{sym-phi}{\Phi} = \class{term-phi-def}{\frac{12\,\class{sym-emod}{E}\,\class{sym-ie}{I_e}}{\class{sym-kappa}{\kappa}\,\class{sym-gs}{G_s}\,\class{sym-area}{A}\,\class{sym-l}{L}^2}},
\qquad
\class{sym-sld}{\text{sld}} = \class{term-sld}{\frac{\class{sym-gs}{G_s}\,\class{sym-area}{A}\,\class{sym-l}{L}^2}{\class{sym-emod}{E}\,\class{sym-ie}{I_e}}} = \frac{12}{\class{sym-kappa}{\kappa}\,\class{sym-phi}{\Phi}}.
$$

When `shear_effects=False`, ROSS sets $\class{sym-phi}{\Phi} = 0$, recovering Euler–Bernoulli theory cleanly without branching the matrix formulas. For a hollow circular cross-section with mean diameter ratio $\class{sym-rdiam}{r} = d_i / d_o$ and Poisson’s ratio $\class{sym-nu}{\nu}$, ROSS implements **Cowper’s (1966)** {cite}`cowper1966shear` formula by default (`shear_method_calc="cowper"`, <button type="button" class="inline-code-ref" data-code-id="shear-phi" data-code-line="291">lines 291–295</button>) and **Hutchinson’s (2001)** {cite}`Hutchingson2001` formula as an option (`shear_method_calc="hutchinson"`, <button type="button" class="inline-code-ref" data-code-id="shear-phi" data-code-line="283">lines 283–286</button>):

$$
\class{sym-kappa}{\kappa_{\text{Cowper}}} = \class{term-kappa-cowper}{\frac{6(1 + \class{sym-nu}{\nu})(1 + \class{sym-rdiam}{r}^2)^2}{(7 + 6\class{sym-nu}{\nu})(1 + \class{sym-rdiam}{r}^2)^2 + (20 + 12\class{sym-nu}{\nu})\class{sym-rdiam}{r}^2}},
\qquad
\class{sym-kappa}{\kappa_{\text{Hutchinson}}} = \class{term-kappa-hutch}{\frac{6(1 + \class{sym-nu}{\nu})(1 + \class{sym-rdiam}{r}^2)^2}{(7 + 12\class{sym-nu}{\nu} + 4\class{sym-nu}{\nu}^2)(1 + \class{sym-rdiam}{r}^2)^2 + 4(5 + 6\class{sym-nu}{\nu} + 2\class{sym-nu}{\nu}^2)\class{sym-rdiam}{r}^2}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-shear-phi">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="shear-phi" data-code-line="291">shaft_element.py:271–308 · Cowper/Hutchinson κ &amp; Φ</button>
</div>
```

For solid steel ($\class{sym-rdiam}{r} = 0$, $\class{sym-nu}{\nu} = 0.30$), Cowper gives $\class{sym-kappa}{\kappa} \approx 0.886$ while Hutchinson gives $\class{sym-kappa}{\kappa} \approx 0.712$; `"cowper"` is the recommended default for general rotordynamic models.

### Conical Taper Geometry (Genta & Gugliotta, 1988)

Unlike codes that approximate tapers as staircases of cylinders, `ShaftElement` natively models **conical hollow shafts** {cite}`genta1988conical` by letting outer and inner diameters $(\class{sym-odl}{d_{ol}}, \class{sym-idl}{d_{il}}) \to (\class{sym-odr}{d_{or}}, \class{sym-idr}{d_{ir}})$ vary linearly along $\class{sym-xi}{\xi} = \class{sym-z}{z}/\class{sym-l}{L} \in [0, 1]$. Because $\class{sym-area}{A} \propto r^2$ and $\class{sym-ie}{I} \propto r^4$, the exact cross-sectional properties are polynomials in $\class{sym-xi}{\xi}$ (<button type="button" class="inline-code-ref" data-code-id="taper-geometry" data-code-line="226">shaft_element.py:203–247</button>):

$$
\class{sym-area}{A(\class{sym-xi}{\xi})} = \class{term-taper-a}{\class{sym-al}{A_l}\left(1 + \class{sym-taper}{a_1}\,\class{sym-xi}{\xi} + \class{sym-taper}{b_1}\,\class{sym-xi}{\xi}^2\right)},
\qquad
\class{sym-ie}{I(\class{sym-xi}{\xi})} = \class{term-taper-i}{\class{sym-iel}{I_l}\left(1 + \class{sym-taper}{a_2}\,\class{sym-xi}{\xi} + \class{sym-taper}{b_2}\,\class{sym-xi}{\xi}^2 + \class{sym-taper}{\gamma}\,\class{sym-xi}{\xi}^3 + \class{sym-taper}{\delta}\,\class{sym-xi}{\xi}^4\right)}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-taper-poly">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="taper-geometry" data-code-line="226">shaft_element.py:201–269 · conical taper, mass &amp; sld</button>
</div>
```

For a uniform cylindrical shaft ($\class{sym-odr}{d_{or}} = \class{sym-odl}{d_{ol}}$, $\class{sym-idr}{d_{ir}} = \class{sym-idl}{d_{il}}$), all six taper coefficients vanish ($\class{sym-taper}{a_1 = b_1 = a_2 = b_2 = \gamma = \delta = 0}$), and every element matrix reduces identically to the standard cylindrical Timoshenko element {cite}`nelson1980finite`.

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 2-step derivation: conical taper coefficients (a₁..δ), frustum mass m &amp; mid-element (A, I_e)</span><button type="button" class="pill-badge code-ref-btn" data-code-id="taper-geometry" data-code-line="224">shaft_element.py:203–258</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Expand linearly varying radii $r_o(\xi) = r_{oj} + \Delta r_o \xi$ and $r_i(\xi) = r_{ij} + \Delta r_i \xi$</div>
  <p>With $r_{oj} = \class{sym-odl}{d_{ol}}/2$, $\Delta r_o = (\class{sym-odr}{d_{or}} - \class{sym-odl}{d_{ol}})/2$, $r_{ij} = \class{sym-idl}{d_{il}}/2$, and $\Delta r_i = (\class{sym-idr}{d_{ir}} - \class{sym-idl}{d_{il}})/2$, expanding $\class{sym-area}{A(\xi)} = \pi(r_o(\xi)^2 - r_i(\xi)^2)$ and $\class{sym-ie}{I(\xi)} = \frac{\pi}{4}(r_o(\xi)^4 - r_i(\xi)^4)$ by powers of $\class{sym-xi}{\xi}$ yields the exact six scalars stored in <code>ShaftElement.__init__</code> (lines 224–238):</p>

$$
\begin{aligned}
\class{sym-taper}{a_1} &= \frac{2\pi(r_{oj}\Delta r_o - r_{ij}\Delta r_i)}{\class{sym-al}{A_l}}, &
\class{sym-taper}{b_1} &= \frac{\pi(\Delta r_o^2 - \Delta r_i^2)}{\class{sym-al}{A_l}}, \\[4pt]
\class{sym-taper}{a_2} &= \frac{\pi(r_{oj}^3\Delta r_o - r_{ij}^3\Delta r_i)}{\class{sym-iel}{I_l}}, &
\class{sym-taper}{b_2} &= \frac{3\pi(r_{oj}^2\Delta r_o^2 - r_{ij}^2\Delta r_i^2)}{2\class{sym-iel}{I_l}}, &
\class{sym-taper}{\gamma} &= \frac{\pi(r_{oj}\Delta r_o^3 - r_{ij}\Delta r_i^3)}{\class{sym-iel}{I_l}}, &
\class{sym-taper}{\delta} &= \frac{\pi(\Delta r_o^4 - \Delta r_i^4)}{4\class{sym-iel}{I_l}}.
\end{aligned}
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Exact frustum mass $\class{sym-mass}{m}$ vs. mid-element shear section $(\class{sym-area}{A}, \class{sym-ie}{I_e})$</div>
  <p>Integrating $\class{sym-area}{A(\xi)}$ over $\class{sym-xi}{\xi} \in [0, 1]$ gives the exact hollow-frustum mass $\class{sym-mass}{m} = \class{sym-rho}{\rho}\,\frac{\pi \class{sym-l}{L}}{12}\big[(\class{sym-odl}{d_{ol}}^2 + \class{sym-odl}{d_{ol}}\class{sym-odr}{d_{or}} + \class{sym-odr}{d_{or}}^2) - (\class{sym-idl}{d_{il}}^2 + \class{sym-idl}{d_{il}}\class{sym-idr}{d_{ir}} + \class{sym-idr}{d_{ir}}^2)\big]$ (lines 214–217). Meanwhile, the single scalar shear parameter $\class{sym-phi}{\Phi}$ and slenderness ratio $\class{sym-sld}{\text{sld}}$ are evaluated at the midpoint $\class{sym-xi}{\xi} = 1/2$: $\class{sym-area}{A} = \class{sym-area}{A(0.5)}$ and $\class{sym-ie}{I_e} = \class{sym-ie}{I(0.5)}$ (lines 242–247).</p>
</div>

</div>
</details>

---

## 3. Shape Functions N(ξ) — Where They Come From

A **shape function** answers a concrete physical question: *if we only know the displacements and rotations at the two ends of an element ($\class{sym-xi}{\xi} = 0$ and $\class{sym-xi}{\xi} = 1$), what is the deflected shape $\class{sym-ux}{u_x}(\class{sym-xi}{\xi})$ and cross-section rotation $\class{sym-beta}{\beta}(\class{sym-xi}{\xi})$ everywhere in between?*

In the $xz$-plane, an element has **4 nodal DOFs**: $\class{sym-qxz}{\mathbf{q}_{xz}} = [\class{sym-ux}{x_0},\; \class{sym-beta}{\beta_0},\; \class{sym-ux}{x_1},\; \class{sym-beta}{\beta_1}]^T$. Because linear beam equations obey superposition, any deformed shape is a weighted sum of **4 unit basis shapes**:

$$
\class{term-sf-u}{\class{sym-ux}{u_x}(\class{sym-xi}{\xi}) = \class{sym-ux}{x_0}\,\class{sym-psi}{\psi_1(\xi)} + \class{sym-beta}{\beta_0}\,\class{sym-psi}{\psi_2(\xi)} + \class{sym-ux}{x_1}\,\class{sym-psi}{\psi_3(\xi)} + \class{sym-beta}{\beta_1}\,\class{sym-psi}{\psi_4(\xi)} = \class{sym-psi}{\boldsymbol{\psi}(\xi)}\,\class{sym-qxz}{\mathbf{q}_{xz}}},
$$

$$
\class{term-sf-beta}{\class{sym-beta}{\beta}(\class{sym-xi}{\xi}) = \class{sym-ux}{x_0}\,\class{sym-varphi}{\varphi_1(\xi)} + \class{sym-beta}{\beta_0}\,\class{sym-varphi}{\varphi_2(\xi)} + \class{sym-ux}{x_1}\,\class{sym-varphi}{\varphi_3(\xi)} + \class{sym-beta}{\beta_1}\,\class{sym-varphi}{\varphi_4(\xi)} = \class{sym-varphi}{\boldsymbol{\varphi}(\xi)}\,\class{sym-qxz}{\mathbf{q}_{xz}}}.
$$

Solving static interior Timoshenko beam equilibrium with unit nodal boundary conditions yields the closed-form **Timoshenko deflection shape functions** $\class{sym-psi}{\psi_1 \dots \psi_4}$ and **rotation shape functions** $\class{sym-varphi}{\varphi_1 \dots \varphi_4}$:

$$
\class{term-sf-psi}{\begin{aligned}
\class{sym-psi}{\psi_1(\xi)} &= \frac{1}{1+\class{sym-phi}{\Phi}}\Big[(1 - 3\class{sym-xi}{\xi}^2 + 2\class{sym-xi}{\xi}^3) + \class{sym-phi}{\Phi}(1 - \class{sym-xi}{\xi})\Big], &
\class{sym-psi}{\psi_2(\xi)} &= \frac{\class{sym-l}{L}}{1+\class{sym-phi}{\Phi}}\Big[(\class{sym-xi}{\xi} - 2\class{sym-xi}{\xi}^2 + \class{sym-xi}{\xi}^3) + \frac{\class{sym-phi}{\Phi}}{2}(\class{sym-xi}{\xi} - \class{sym-xi}{\xi}^2)\Big], \\[6pt]
\class{sym-psi}{\psi_3(\xi)} &= \frac{1}{1+\class{sym-phi}{\Phi}}\Big[(3\class{sym-xi}{\xi}^2 - 2\class{sym-xi}{\xi}^3) + \class{sym-phi}{\Phi}\class{sym-xi}{\xi}\Big], &
\class{sym-psi}{\psi_4(\xi)} &= \frac{\class{sym-l}{L}}{1+\class{sym-phi}{\Phi}}\Big[(-\class{sym-xi}{\xi}^2 + \class{sym-xi}{\xi}^3) - \frac{\class{sym-phi}{\Phi}}{2}(\class{sym-xi}{\xi} - \class{sym-xi}{\xi}^2)\Big],
\end{aligned}}
$$

$$
\class{term-sf-varphi}{\begin{aligned}
\class{sym-varphi}{\varphi_1(\xi)} &= \frac{6(\class{sym-xi}{\xi}^2 - \class{sym-xi}{\xi})}{\class{sym-l}{L}(1+\class{sym-phi}{\Phi})}, &
\class{sym-varphi}{\varphi_2(\xi)} &= \frac{1 - 4\class{sym-xi}{\xi} + 3\class{sym-xi}{\xi}^2 + \class{sym-phi}{\Phi}(1 - \class{sym-xi}{\xi})}{1+\class{sym-phi}{\Phi}}, \\[6pt]
\class{sym-varphi}{\varphi_3(\xi)} &= \frac{6(\class{sym-xi}{\xi} - \class{sym-xi}{\xi}^2)}{\class{sym-l}{L}(1+\class{sym-phi}{\Phi})}, &
\class{sym-varphi}{\varphi_4(\xi)} &= \frac{-2\class{sym-xi}{\xi} + 3\class{sym-xi}{\xi}^2 + \class{sym-phi}{\Phi}\class{sym-xi}{\xi}}{1+\class{sym-phi}{\Phi}}.
\end{aligned}}
$$

For **axial** ($\class{sym-uz}{u_z}$) and **torsional** ($\class{sym-theta}{\theta}$) motion, static equilibrium $\class{sym-emod}{E}\class{sym-area}{A}\,\class{sym-uz}{u_z}'' = 0$ and $\class{sym-gs}{G_s}\class{sym-je}{J}\,\class{sym-theta}{\theta}'' = 0$ integrates directly to linear Lagrange shape functions $\class{sym-na}{\mathbf{N}_a(\xi)} = [1 - \class{sym-xi}{\xi},\; \class{sym-xi}{\xi}]$:

$$
\class{term-sf-axtor}{\class{sym-uz}{u_z}(\class{sym-xi}{\xi}) = (1-\class{sym-xi}{\xi})\class{sym-uz}{z_0} + \class{sym-xi}{\xi}\,\class{sym-uz}{z_1}, \qquad \class{sym-theta}{\theta}(\class{sym-xi}{\xi}) = (1-\class{sym-xi}{\xi})\class{sym-theta}{\theta_0} + \class{sym-xi}{\xi}\,\class{sym-theta}{\theta_1}}.
$$

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 4-step derivation: static Timoshenko equilibrium ODEs, Φ coupling &amp; nodal boundary conditions</span><button type="button" class="pill-badge code-ref-btn" data-code-id="shear-phi" data-code-line="303">Friswell et al. (2010) · Φ = 12 E I_e / (κ G_s A L²)</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Write static interior Timoshenko beam equilibrium (no distributed load)</div>
  <p>Inside an element loaded only at its end nodes ($p(z) = 0$), transverse shear force $\class{sym-vforce}{V}$ and bending moment $\class{sym-bmom}{M}$ satisfy $d\class{sym-vforce}{V}/d\class{sym-z}{z} = 0$ and $d\class{sym-bmom}{M}/d\class{sym-z}{z} = \class{sym-vforce}{V}$. Substituting $\class{sym-bmom}{M} = \class{sym-emod}{E}\class{sym-ie}{I}\,d\class{sym-beta}{\beta}/d\class{sym-z}{z}$ and $\class{sym-vforce}{V} = \class{sym-kappa}{\kappa}\class{sym-gs}{G_s}\class{sym-area}{A}(d\class{sym-ux}{u_x}/d\class{sym-z}{z} - \class{sym-beta}{\beta})$ gives two coupled ODEs:</p>

$$
\class{term-sf-ode}{\class{sym-emod}{E}\class{sym-ie}{I}\frac{d^3 \class{sym-beta}{\beta}}{d\class{sym-z}{z}^3} = 0, \qquad \class{sym-kappa}{\kappa}\class{sym-gs}{G_s}\class{sym-area}{A}\left(\frac{d\class{sym-ux}{u_x}}{d\class{sym-z}{z}} - \class{sym-beta}{\beta}\right) = \class{sym-emod}{E}\class{sym-ie}{I}\frac{d^2 \class{sym-beta}{\beta}}{d\class{sym-z}{z}^2}}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Integrate to polynomials and couple the constants through $\class{sym-phi}{\Phi}$</div>
  <p>Integrating $d^3\class{sym-beta}{\beta}/d\class{sym-z}{z}^3 = 0$ three times in $\class{sym-xi}{\xi} = \class{sym-z}{z}/\class{sym-l}{L}$ shows $\class{sym-beta}{\beta}(\class{sym-xi}{\xi}) = c_0 + c_1\class{sym-xi}{\xi} + c_2\class{sym-xi}{\xi}^2$ is quadratic, so $d^2\class{sym-beta}{\beta}/d\class{sym-z}{z}^2 = 2 c_2 / \class{sym-l}{L}^2$. Recognizing $\class{sym-emod}{E}\class{sym-ie}{I}/(\class{sym-kappa}{\kappa}\class{sym-gs}{G_s}\class{sym-area}{A}\class{sym-l}{L}^2) = \class{sym-phi}{\Phi}/12$ integrates directly to a cubic deflection coupled to $\class{sym-phi}{\Phi}$:</p>

$$
\class{term-sf-poly}{\frac{1}{\class{sym-l}{L}}\frac{d\class{sym-ux}{u_x}}{d\class{sym-xi}{\xi}} = c_0 + c_1\class{sym-xi}{\xi} + c_2\class{sym-xi}{\xi}^2 + \frac{\class{sym-phi}{\Phi}}{6}c_2 \quad\Longrightarrow\quad \class{sym-ux}{u_x}(\class{sym-xi}{\xi}) = c_3 + \class{sym-l}{L}\!\left(c_0 + \frac{\class{sym-phi}{\Phi}}{6}c_2\right)\!\class{sym-xi}{\xi} + \frac{\class{sym-l}{L}}{2}c_1\class{sym-xi}{\xi}^2 + \frac{\class{sym-l}{L}}{3}c_2\class{sym-xi}{\xi}^3}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Apply the 4 end-node boundary conditions at $\class{sym-xi}{\xi} = 0$ and $\class{sym-xi}{\xi} = 1$</div>
  <p>Evaluating at the two end nodes pins $c_3 = \class{sym-ux}{x_0}$ and $c_0 = \class{sym-beta}{\beta_0}$ immediately, leaving two linear equations for $(c_1, c_2)$:</p>

$$
\class{sym-ux}{x_0} + \class{sym-l}{L}\!\left(\class{sym-beta}{\beta_0} + \frac{\class{sym-phi}{\Phi}}{6}c_2\right) + \frac{\class{sym-l}{L}}{2}c_1 + \frac{\class{sym-l}{L}}{3}c_2 = \class{sym-ux}{x_1}, \qquad \class{sym-beta}{\beta_0} + c_1 + c_2 = \class{sym-beta}{\beta_1}.
$$
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">4</span>Solve for $(c_1, c_2)$ and collect coefficients of each nodal DOF</div>
  <p>Eliminating $c_1 = \class{sym-beta}{\beta_1} - \class{sym-beta}{\beta_0} - c_2$ yields $c_2 = \frac{6}{1 + \class{sym-phi}{\Phi}}\left(\frac{\class{sym-ux}{x_0} - \class{sym-ux}{x_1}}{\class{sym-l}{L}} + \frac{\class{sym-beta}{\beta_0} + \class{sym-beta}{\beta_1}}{2}\right)$. Setting each entry of $\class{sym-qxz}{\mathbf{q}_{xz}}$ to $1$ in turn produces $\class{sym-psi}{\psi_1 \dots \psi_4}$ and $\class{sym-varphi}{\varphi_1 \dots \varphi_4}$ above. Notice that in the Euler–Bernoulli limit $\class{sym-phi}{\Phi} = 0$, $\class{sym-psi}{\psi_k}$ reduce to classical Hermite cubics and $\class{sym-varphi}{\varphi_k} = \frac{1}{\class{sym-l}{L}}d\class{sym-psi}{\psi_k}/d\class{sym-xi}{\xi}$.</p>
</div>

</div>
</details>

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
    <button type="button" class="pill-badge code-ref-btn" data-code-id="shear-phi" data-code-line="291">Cowper κ · shaft_element.py:276–305</button>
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

A common question when learning FEM is: *“If a shaft element has total mass $\class{sym-mass}{m} = \class{sym-rho}{\rho}\class{sym-area}{A}\class{sym-l}{L} = 10\text{ kg}$, why isn’t its mass matrix simply $5\text{ kg}$ on Node 0 and $5\text{ kg}$ on Node 1?”*

Splitting $50\% / 50\%$ into two point masses is **lumped mass**—it gives a diagonal matrix, which is simple, but it ignores how the continuous shaft between the nodes moves and rotates. Instead, ROSS uses the **consistent mass matrix**: it computes the *exact kinetic energy* of the continuous shaft moving according to the shape functions.

### Warm-Up: The 1D Axial Bar

Consider axial motion $\class{sym-uz}{u_z}(\class{sym-xi}{\xi}, t) = (1-\class{sym-xi}{\xi})\class{sym-uz}{z_0}(t) + \class{sym-xi}{\xi}\class{sym-uz}{z_1}(t)$ along a uniform shaft of mass $\class{sym-mass}{m} = \class{sym-rho}{\rho}\class{sym-ae}{A_e}\class{sym-l}{L}$. Every slice $dm = \class{sym-rho}{\rho}\class{sym-ae}{A_e}\class{sym-l}{L}\,d\class{sym-xi}{\xi}$ moves at velocity $\dot{\class{sym-uz}{u_z}}(\class{sym-xi}{\xi}) = (1-\class{sym-xi}{\xi})\dot{\class{sym-uz}{z_0}} + \class{sym-xi}{\xi}\dot{\class{sym-uz}{z_1}}$, so the total axial kinetic energy is (<button type="button" class="inline-code-ref" data-code-id="mass-matrix" data-code-line="673">shaft_element.py:672–690</button>):

$$
\class{sym-tkin}{T_{\text{axial}}} = \class{term-axial-ke}{\frac{1}{2}\class{sym-mass}{m}\int_0^1 \Big[(1-\class{sym-xi}{\xi})\dot{\class{sym-uz}{z_0}} + \class{sym-xi}{\xi}\dot{\class{sym-uz}{z_1}}\Big]^2 d\class{sym-xi}{\xi}}
= \frac{1}{2}\begin{bmatrix}\dot{\class{sym-uz}{z_0}} & \dot{\class{sym-uz}{z_1}}\end{bmatrix}
\class{term-mam-block}{\underbrace{\frac{\class{sym-mass}{m}}{6}\begin{bmatrix}2 & 1 \\ 1 & 2\end{bmatrix}}_{\class{sym-mmat}{\mathbf{M}_{am}}}}
\begin{bmatrix}\dot{\class{sym-uz}{z_0}} \\ \dot{\class{sym-uz}{z_1}}\end{bmatrix}.
$$

- **Diagonal entry ($\frac{2}{6}\class{sym-mass}{m} = 33.3\%$):** Effective mass felt at Node 0 when Node 1 is held fixed ($\dot{\class{sym-uz}{z_1}} = 0$), because velocity tapers linearly to zero along the bar.
- **Row sum ($\frac{2+1}{6}\class{sym-mass}{m} = 50.0\%$):** When both nodes accelerate together as a rigid body ($\ddot{\class{sym-uz}{z_0}} = \ddot{\class{sym-uz}{z_1}} = a$), the off-diagonal coupling adds in: $\frac{\class{sym-mass}{m}}{6}(2+1+1+2) = \class{sym-mass}{m}$ ($100\%$ mass conservation).

### Bending Mass: Where `156/420` and `54/420` Come From

For bending, entry $(i, j)$ of the translational mass matrix is the overlap integral of shape functions $\class{sym-psi}{\psi_i}$ and $\class{sym-psi}{\psi_j}$ weighted by local mass per unit length $\class{sym-rho}{\rho}\class{sym-area}{A(\xi)}$:

$$
\class{sym-mmat}{M_{t,ij}} = \class{term-mt-integral}{\class{sym-l}{L}\int_0^1 \class{sym-rho}{\rho}\class{sym-area}{A(\class{sym-xi}{\xi})}\,\class{sym-psi}{\psi_i(\xi)}\,\class{sym-psi}{\psi_j(\xi)}\,d\class{sym-xi}{\xi}}.
$$

For a uniform Euler–Bernoulli shaft ($\class{sym-phi}{\Phi} = 0$, $\class{sym-area}{A(\xi)} = \class{sym-area}{A}$):

- $\class{sym-mmat}{M_{x_0, x_0}} = \class{sym-mass}{m}\int_0^1 (1 - 3\class{sym-xi}{\xi}^2 + 2\class{sym-xi}{\xi}^3)^2 d\class{sym-xi}{\xi} = \frac{156}{420}\,\class{sym-mass}{m} \approx \mathbf{37.14\%\,\class{sym-mass}{m}}$
- $\class{sym-mmat}{M_{x_0, x_1}} = \class{sym-mass}{m}\int_0^1 (1 - 3\class{sym-xi}{\xi}^2 + 2\class{sym-xi}{\xi}^3)(3\class{sym-xi}{\xi}^2 - 2\class{sym-xi}{\xi}^3)\,d\class{sym-xi}{\xi} = \frac{54}{420}\,\class{sym-mass}{m} \approx \mathbf{12.86\%\,\class{sym-mass}{m}}$
- **Node row sum:** $\class{sym-mmat}{M_{x_0,x_0}} + \class{sym-mmat}{M_{x_0,x_1}} = \frac{156 + 54}{420}\,\class{sym-mass}{m} = \mathbf{50.0\%\,\class{sym-mass}{m}}$ at each node, so rigid-body translation recovers $100\%$ of the shaft mass.
- **Conical taper:** When $\class{sym-odr}{d_{or}} > \class{sym-odl}{d_{ol}}$, $\class{sym-area}{A(\xi)}$ weights the integral toward $\class{sym-xi}{\xi} = 1$, shifting both $\class{sym-mmat}{M_{x_1,x_1}}$ and Node 1’s row sum upward automatically.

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

Writing the total **kinetic energy** $\class{sym-tkin}{T}$ and **potential energy** $\class{sym-upot}{U}$ of the spinning element (with spin speed $\class{sym-omega}{\Omega}$ about $\class{sym-z}{z}$ and polar second moment $\class{sym-je}{J} = 2\class{sym-ie}{I}$):

$$
\class{sym-tkin}{T} = \class{term-ke-trans}{\underbrace{\frac{1}{2}\int_0^{\class{sym-l}{L}} \class{sym-rho}{\rho}\class{sym-area}{A}(\dot{\class{sym-ux}{u_x}}^2 + \dot{\class{sym-uy}{u_y}}^2 + \dot{\class{sym-uz}{u_z}}^2)\,d\class{sym-z}{z}}_{T_{\text{trans}} + T_{\text{axial}}}}
+ \class{term-ke-rot}{\underbrace{\frac{1}{2}\int_0^{\class{sym-l}{L}} \class{sym-rho}{\rho}\class{sym-ie}{I}(\dot{\class{sym-alpha}{\alpha}}^2 + \dot{\class{sym-beta}{\beta}}^2)\,d\class{sym-z}{z}}_{T_{\text{rot}}}}
+ \class{term-ke-torsion}{\underbrace{\frac{1}{2}\int_0^{\class{sym-l}{L}} \class{sym-rho}{\rho}\class{sym-je}{J}\dot{\class{sym-theta}{\theta}}^2\,d\class{sym-z}{z}}_{T_{\text{torsion}}}}
- \class{term-ke-gyro}{\underbrace{\class{sym-omega}{\Omega}\int_0^{\class{sym-l}{L}} \class{sym-rho}{\rho}\class{sym-je}{J}\dot{\class{sym-beta}{\beta}}\class{sym-alpha}{\alpha}\,d\class{sym-z}{z}}_{T_{\text{gyro}}}} + \text{const.},
$$

$$
\class{sym-upot}{U} = \class{term-pe-bend}{\underbrace{\frac{1}{2}\int_0^{\class{sym-l}{L}} \class{sym-emod}{E}\class{sym-ie}{I}\left[(\class{sym-beta}{\beta}')^2 + (\class{sym-alpha}{\alpha}')^2\right]d\class{sym-z}{z}}_{U_{\text{bend}}}}
+ \class{term-pe-shear}{\underbrace{\frac{1}{2}\int_0^{\class{sym-l}{L}} \class{sym-kappa}{\kappa}\class{sym-gs}{G_s}\class{sym-area}{A}\left[(\class{sym-ux}{u_x}' - \class{sym-beta}{\beta})^2 + (\class{sym-uy}{u_y}' + \class{sym-alpha}{\alpha})^2\right]d\class{sym-z}{z}}_{U_{\text{shear}}}}
+ \class{term-pe-axtor}{\underbrace{\frac{1}{2}\int_0^{\class{sym-l}{L}} \left[\class{sym-emod}{E}\class{sym-area}{A}(\class{sym-uz}{u_z}')^2 + \class{sym-gs}{G_s}\class{sym-je}{J}(\class{sym-theta}{\theta}')^2\right]d\class{sym-z}{z}}_{U_{\text{axial}} + U_{\text{torsion}}}}
+ \class{term-pe-preload}{\underbrace{\frac{\class{sym-fa}{F_a}}{2}\int_0^{\class{sym-l}{L}} \left[(\class{sym-ux}{u_x}')^2 + (\class{sym-uy}{u_y}')^2\right]d\class{sym-z}{z}}_{U_{\text{preload}}}}.
$$

Substituting the shape functions into $\class{sym-tkin}{T}$ and $\class{sym-upot}{U}$ and applying Lagrange’s equations gives the element equation of motion:

$$
\class{term-lagrange}{\frac{d}{dt}\left(\frac{\partial \class{sym-tkin}{T}}{\partial \dot{\class{sym-qe}{\mathbf{q}_e}}}\right) - \frac{\partial \class{sym-tkin}{T}}{\partial \class{sym-qe}{\mathbf{q}_e}} + \frac{\partial \class{sym-upot}{U}}{\partial \class{sym-qe}{\mathbf{q}_e}} = \class{sym-fvec}{\mathbf{Q}_e}}
\quad\Longrightarrow\quad
\class{term-eom-inertia}{\class{sym-mmat}{\mathbf{M}_e}\ddot{\class{sym-qe}{\mathbf{q}_e}}}
+ \class{term-eom-vel}{(\class{sym-omega}{\Omega}\class{sym-gmat}{\mathbf{G}_e} + \class{sym-cmat}{\mathbf{C}_e})\dot{\class{sym-qe}{\mathbf{q}_e}}}
+ \class{term-eom-stiff}{\class{sym-kmat}{\mathbf{K}_e}\class{sym-qe}{\mathbf{q}_e}} = \class{sym-fvec}{\mathbf{F}_e}.
$$

| Matrix Term | Integral Definition (per plane) | Symmetry | ROSS Code Location |
|---|---|---|---|
| $\class{sym-mmat}{\mathbf{M}_t}$ (translational) | $\class{sym-l}{L}\int_0^1 \class{sym-rho}{\rho}\class{sym-area}{A(\xi)}\,\class{sym-psi}{\boldsymbol{\psi}}^T\class{sym-psi}{\boldsymbol{\psi}}\,d\class{sym-xi}{\xi}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="mass-matrix" data-code-line="554">shaft_element.py:545–613</button> |
| $\class{sym-mmat}{\mathbf{M}_r}$ (rotary inertia) | $\class{sym-l}{L}\int_0^1 \class{sym-rho}{\rho}\class{sym-ie}{I(\xi)}\,\class{sym-varphi}{\boldsymbol{\varphi}}^T\class{sym-varphi}{\boldsymbol{\varphi}}\,d\class{sym-xi}{\xi}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="mass-matrix" data-code-line="616">shaft_element.py:616–670</button> |
| $\class{sym-mmat}{\mathbf{M}_{am}, \mathbf{M}_{ts}}$ (axial, torsion) | $\class{sym-l}{L}\int_0^1 \class{sym-rho}{\rho}\class{sym-ae}{A_e}\,\class{sym-na}{\mathbf{N}_a}^T\class{sym-na}{\mathbf{N}_a}\,d\class{sym-xi}{\xi},\;\; \class{sym-l}{L}\int_0^1 \class{sym-rho}{\rho}\class{sym-je}{J_e}\,\class{sym-na}{\mathbf{N}_a}^T\class{sym-na}{\mathbf{N}_a}\,d\class{sym-xi}{\xi}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="mass-matrix" data-code-line="673">shaft_element.py:672–712</button> |
| $\class{sym-kmat}{\mathbf{K}_1}$ (bending) | $\frac{1}{\class{sym-l}{L}}\int_0^1 \class{sym-emod}{E}\class{sym-ie}{I(\xi)}\,(\class{sym-varphi}{\boldsymbol{\varphi}}')^T\class{sym-varphi}{\boldsymbol{\varphi}}'\,d\class{sym-xi}{\xi}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="stiffness-matrix" data-code-line="781">shaft_element.py:771–833</button> |
| $\class{sym-kmat}{\mathbf{K}_2}$ (transverse shear) | $\class{sym-l}{L}\int_0^1 \class{sym-kappa}{\kappa}\class{sym-gs}{G_s}\class{sym-area}{A(\xi)}\,(\frac{1}{\class{sym-l}{L}}\class{sym-psi}{\boldsymbol{\psi}}' - \class{sym-varphi}{\boldsymbol{\varphi}})^T(\frac{1}{\class{sym-l}{L}}\class{sym-psi}{\boldsymbol{\psi}}' - \class{sym-varphi}{\boldsymbol{\varphi}})\,d\class{sym-xi}{\xi}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="stiffness-matrix" data-code-line="835">shaft_element.py:835–851</button> |
| $\class{sym-kmat}{\mathbf{K}_{af}}$ (axial preload) | $\frac{\class{sym-fa}{F_a}}{\class{sym-l}{L}}\int_0^1 (\class{sym-psi}{\boldsymbol{\psi}}')^T\class{sym-psi}{\boldsymbol{\psi}}'\,d\class{sym-xi}{\xi}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="stiffness-matrix" data-code-line="854">shaft_element.py:853–874</button> |
| $\class{sym-kmat}{\mathbf{K}_{tq}}$ (static torque) | $\class{sym-torq}{\mathcal{T}}\cdot\class{sym-kmat}{\mathbf{K}_{tq}}$ (lateral coupling under torque) | Symmetric | <button type="button" class="inline-code-ref" data-code-id="torque-transient" data-code-line="726">shaft_element.py:714–742</button>, <button type="button" class="inline-code-ref" data-code-id="stiffness-matrix" data-code-line="877">877</button> |
| $\class{sym-kmat}{\mathbf{K}_{am}, \mathbf{K}_{ts}}$ (axial, torsion) | $\frac{\class{sym-emod}{E}\class{sym-ae}{A_e}}{\class{sym-l}{L}}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix},\;\; \frac{\class{sym-gs}{G_s}\class{sym-je}{J_e}}{\class{sym-l}{L}}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="stiffness-matrix" data-code-line="880">shaft_element.py:879–919</button> |
| $\class{sym-kst}{\mathbf{K}_{st}}$ (transient accel.) | Multiplied by $\dot{\class{sym-omega}{\Omega}}$ during run-up / coast-down | Non-symmetric | <button type="button" class="inline-code-ref" data-code-id="torque-transient" data-code-line="942">shaft_element.py:921–960</button> |
| $\class{sym-gmat}{\mathbf{G}}$ (gyroscopic) | $2\class{sym-l}{L}\int_0^1 \class{sym-rho}{\rho}\class{sym-ie}{I(\xi)}\,\class{sym-varphi}{\boldsymbol{\varphi}_x}^T\class{sym-varphi}{\boldsymbol{\varphi}_y}\,d\class{sym-xi}{\xi}$ | Skew-symmetric ($\class{sym-gmat}{\mathbf{G}}^T = -\class{sym-gmat}{\mathbf{G}}$) | <button type="button" class="inline-code-ref" data-code-id="gyro-damping" data-code-line="1027">shaft_element.py:1018–1089</button> |
| $\class{sym-cmat}{\mathbf{C}}$ (Rayleigh damping) | $\class{sym-alphad}{\alpha_d}\class{sym-mmat}{\mathbf{M}_e} + \class{sym-betad}{\beta_d}\class{sym-kmat}{\mathbf{K}_e}$ | Symmetric | <button type="button" class="inline-code-ref" data-code-id="gyro-damping" data-code-line="987">shaft_element.py:962–989</button> |

---

## 6. How the Equations Become Matrices in ROSS

Evaluating those polynomial integrals analytically in closed form avoids numerical quadrature at runtime. For a cylindrical shaft ($\class{sym-taper}{a_1 = b_1 = a_2 = b_2 = \gamma = \delta = 0}$), the $4 \times 4$ bending stiffness block for the $xz$-plane $[\class{sym-ux}{x_0}, \class{sym-beta}{\beta_0}, \class{sym-ux}{x_1}, \class{sym-beta}{\beta_1}]^T$ is:

$$
\class{sym-kmat}{\mathbf{K}_{xz}^{\text{cyl}}} = \class{term-k-block}{\frac{\class{sym-emod}{E}\class{sym-ie}{I}}{\class{sym-l}{L}^3(1 + \class{sym-phi}{\Phi})}\begin{bmatrix}
  12 & 6\class{sym-l}{L} & -12 & 6\class{sym-l}{L} \\
  6\class{sym-l}{L} & (4+\class{sym-phi}{\Phi})\class{sym-l}{L}^2 & -6\class{sym-l}{L} & (2-\class{sym-phi}{\Phi})\class{sym-l}{L}^2 \\
  -12 & -6\class{sym-l}{L} & 12 & -6\class{sym-l}{L} \\
  6\class{sym-l}{L} & (2-\class{sym-phi}{\Phi})\class{sym-l}{L}^2 & -6\class{sym-l}{L} & (4+\class{sym-phi}{\Phi})\class{sym-l}{L}^2
\end{bmatrix}},
$$

```{raw} html
<div class="eq-code-bar" id="eq-stiffness-block">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="stiffness-matrix" data-code-line="781">shaft_element.py:771–919 · K()</button>
  <button type="button" class="pill-badge code-ref-btn" data-code-id="torque-transient" data-code-line="726">shaft_element.py:714–742, 921–960 · Ktq() &amp; Kst()</button>
</div>
```

and the $4 \times 4$ translational and rotary-inertia mass blocks are:

$$
\class{sym-mmat}{\mathbf{M}_{t,xz}^{\text{cyl}}} = \class{term-mt-block}{\frac{\class{sym-rho}{\rho}\class{sym-area}{A}\class{sym-l}{L}}{420(1+\class{sym-phi}{\Phi})^2}\begin{bmatrix}
  156 + 294\class{sym-phi}{\Phi} + 140\class{sym-phi}{\Phi}^2 & (22 + 38.5\class{sym-phi}{\Phi} + 17.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L} & 54 + 126\class{sym-phi}{\Phi} + 70\class{sym-phi}{\Phi}^2 & -(13 + 31.5\class{sym-phi}{\Phi} + 17.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L} \\
  & (4 + 7\class{sym-phi}{\Phi} + 3.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 & (13 + 31.5\class{sym-phi}{\Phi} + 17.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L} & -(3 + 7\class{sym-phi}{\Phi} + 3.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 \\
  & & 156 + 294\class{sym-phi}{\Phi} + 140\class{sym-phi}{\Phi}^2 & -(22 + 38.5\class{sym-phi}{\Phi} + 17.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L} \\
  \text{sym.} & & & (4 + 7\class{sym-phi}{\Phi} + 3.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2
\end{bmatrix}},
$$

$$
\class{sym-mmat}{\mathbf{M}_{r,xz}^{\text{cyl}}} = \class{term-mr-block}{\frac{\class{sym-rho}{\rho}\class{sym-ie}{I}}{30\class{sym-l}{L}(1+\class{sym-phi}{\Phi})^2}\begin{bmatrix}
  36 & (3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & -36 & (3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} \\
  & (4 + 5\class{sym-phi}{\Phi} + 10\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 & -(3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & (-1 - 5\class{sym-phi}{\Phi} + 5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 \\
  & & 36 & -(3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} \\
  \text{sym.} & & & (4 + 5\class{sym-phi}{\Phi} + 10\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2
\end{bmatrix}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-mass-blocks">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="mass-matrix" data-code-line="554">shaft_element.py:545–712 · M() translational, rotary, axial &amp; torsion</button>
</div>
```

`ShaftElement.G()` (<button type="button" class="inline-code-ref" data-code-id="gyro-damping" data-code-line="1027">shaft_element.py:1018–1089</button>) reuses the **exact same six scalars** as $\class{sym-mmat}{\mathbf{M}_r}$, multiplied by $2$ (since $\class{sym-je}{J} = 2\class{sym-ie}{I}$), placed in the cross-plane entries ($x \leftrightarrow y, \alpha \leftrightarrow \beta$) with opposite signs so $\class{sym-gmat}{\mathbf{G}_e}^T = -\class{sym-gmat}{\mathbf{G}_e}$. For the cylindrical case, the $4\times 4$ coupling block from $yz$-DOFs $[\class{sym-uy}{y_0}, \class{sym-alpha}{\alpha_0}, \class{sym-uy}{y_1}, \class{sym-alpha}{\alpha_1}]^T$ onto $xz$-rows $[\class{sym-ux}{x_0}, \class{sym-beta}{\beta_0}, \class{sym-ux}{x_1}, \class{sym-beta}{\beta_1}]^T$ (with $\class{sym-gmat}{\mathbf{G}_{yz,xz}} = -\class{sym-gmat}{\mathbf{G}_{xz,yz}}^T$) and element Rayleigh damping $\class{sym-cmat}{\mathbf{C}_e}$ are:

$$
\class{sym-gmat}{\mathbf{G}_{xz,yz}^{\text{cyl}}} = \class{term-g-block}{\frac{2\class{sym-rho}{\rho}\class{sym-ie}{I}}{30\class{sym-l}{L}(1+\class{sym-phi}{\Phi})^2}\begin{bmatrix}
  36 & -(3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & -36 & -(3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} \\
  (3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & -(4 + 5\class{sym-phi}{\Phi} + 10\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 & -(3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & (1 + 5\class{sym-phi}{\Phi} - 5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 \\
  -36 & (3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & 36 & (3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} \\
  (3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & (1 + 5\class{sym-phi}{\Phi} - 5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 & -(3 - 15\class{sym-phi}{\Phi})\class{sym-l}{L} & -(4 + 5\class{sym-phi}{\Phi} + 10\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2
\end{bmatrix}},
\qquad
\class{sym-cmat}{\mathbf{C}_e} = \class{term-c-rayleigh}{\class{sym-alphad}{\alpha_d}\class{sym-mmat}{\mathbf{M}_e} + \class{sym-betad}{\beta_d}\class{sym-kmat}{\mathbf{K}_e}}.
$$

```{raw} html
<div class="eq-code-bar" id="eq-gyro-damping">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="gyro-damping" data-code-line="987">shaft_element.py:962–1089 · C() &amp; G()</button>
</div>
```

Skew-symmetry of $\class{sym-gmat}{\mathbf{G}_e}$ splits each bending natural frequency into a rising *forward whirl* branch and a falling *backward whirl* branch as spin speed $\class{sym-omega}{\Omega}$ increases on the Campbell diagram.

<details class="deriv-drawer">
<summary class="deriv-summary"><span><span class="deriv-chev">▸</span>Show 3-step derivation: conical scalars (m₁..m₁₆, k₁..k₉), axial preload K_af &amp; yz sign convention</span><button type="button" class="pill-badge code-ref-btn" data-code-id="stiffness-matrix" data-code-line="854">shaft_element.py:554–919</button></summary>
<div class="deriv-body">

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">1</span>Why conical ROSS uses denominators 1260, 210, and 105 instead of 420 and 30</div>
  <p>Multiplying $\class{sym-psi}{\psi_i}\class{sym-psi}{\psi_j}$ (degree 6) by $\class{sym-area}{A(\xi)}/\class{sym-al}{A_l} = 1 + \class{sym-taper}{a_1}\class{sym-xi}{\xi} + \class{sym-taper}{b_1}\class{sym-xi}{\xi}^2$ raises the integrand to degree 8, whose exact rational fractions share common denominator $1260 = 3 \times 420$ (hence $m_1 = 3 \times 156 = 468$ when $\class{sym-taper}{a_1} = \class{sym-taper}{b_1} = 0$, <code>shaft_element.py:554</code>). Likewise, multiplying degree-4 $\class{sym-varphi}{\varphi_i}\class{sym-varphi}{\varphi_j}$ by degree-4 $\class{sym-ie}{I(\xi)}/\class{sym-iel}{I_l}$ shares denominator $210 = 7 \times 30$ ($m_{11} = g_1 = 7 \times 36 = 252$), and bending stiffness $\class{sym-kmat}{\mathbf{K}_1}$ shares denominator $105$ ($k_1 = 1260 \implies 1260/105 = 12$).</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">2</span>Axial preload geometric stiffness $\class{sym-kmat}{\mathbf{K}_{af}}$</div>
  <p>Integrating $\frac{\class{sym-fa}{F_a}}{2}\int_0^{\class{sym-l}{L}}(\class{sym-ux}{u_x}')^2 d\class{sym-z}{z}$ over the Timoshenko deflection slopes yields (<code>shaft_element.py:854–874</code>):</p>

$$
\class{sym-kmat}{\mathbf{K}_{af,xz}} = \class{term-kaf-block}{\frac{\class{sym-fa}{F_a}}{30\class{sym-l}{L}(1+\class{sym-phi}{\Phi})^2}\begin{bmatrix}
  36 + 60\class{sym-phi}{\Phi} + 30\class{sym-phi}{\Phi}^2 & 3\class{sym-l}{L} & -(36 + 60\class{sym-phi}{\Phi} + 30\class{sym-phi}{\Phi}^2) & 3\class{sym-l}{L} \\
  & (4 + 5\class{sym-phi}{\Phi} + 2.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 & -3\class{sym-l}{L} & -(1 + 5\class{sym-phi}{\Phi} + 2.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2 \\
  & & 36 + 60\class{sym-phi}{\Phi} + 30\class{sym-phi}{\Phi}^2 & -3\class{sym-l}{L} \\
  \text{sym.} & & & (4 + 5\class{sym-phi}{\Phi} + 2.5\class{sym-phi}{\Phi}^2)\class{sym-l}{L}^2
\end{bmatrix}}.
$$

  <p>Positive tension ($\class{sym-fa}{F_a} > 0$) adds positive bending stiffness; negative compression ($\class{sym-fa}{F_a} < 0$) softens the shaft and lowers natural frequencies toward the Euler buckling load.</p>
</div>

<div class="derivation-step">
  <div class="derivation-step-head"><span class="step-num">3</span>Why translation–rotation entries flip sign between $xz$ and $yz$ planes</div>
  <p>Because the coordinate frame $(x, y, z)$ is right-handed, a positive rotation $\class{sym-beta}{\beta}$ about $+y$ tilts the $+z$ axis toward $+x$ ($\partial\class{sym-ux}{u_x}/\partial\class{sym-z}{z} = +\class{sym-beta}{\beta} + \class{sym-gamxz}{\gamma_{xz}}$), whereas a positive rotation $\class{sym-alpha}{\alpha}$ about $+x$ tilts $+z$ toward $-y$ ($\partial\class{sym-uy}{u_y}/\partial\class{sym-z}{z} = -\class{sym-alpha}{\alpha} + \class{sym-gamyz}{\gamma_{yz}}$). Replacing $\class{sym-beta}{\beta} \to -\class{sym-alpha}{\alpha}$ keeps all diagonal terms positive while flipping the sign of every translation–rotation coupling entry $(y_i, \alpha_j)$ relative to $(x_i, \beta_j)$.</p>
</div>

</div>
</details>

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
        <p>Explore how the 12 DOFs decouple into four independent blocks in <code>M()</code> and <code>K()</code>, and how <code>G()</code> couples the xz and yz bending planes. Click the source line badge in the panel to open the implementing Python lines.</p>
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
    <button type="button" class="pill-badge code-ref-btn" data-code-id="mass-matrix" data-code-line="554">Steel: ρ=7810 · E=211 GPa · G=81.2 GPa</button>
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

## 7. Architecture, Global Assembly in `Rotor` & Source-Code Map

```text
Element                           (ross/element.py — ABC & save/load)
  └─ ShaftElement                 (ross/shaft_element.py — 12-DOF conical Timoshenko beam)
       └─ DualDiameterShaftElement  (separate mass diameters *_m for M/G/Kst vs. *_k for K)
```

When an industrial shaft section carries a shrink-fitted impeller hub, sleeve, or thrust collar that adds mass and inertia without stiffening the load-carrying core, `DualDiameterShaftElement` (<button type="button" class="inline-code-ref" data-code-id="dual-diameter-assembly" data-code-line="1542">shaft_element.py:1436–1579</button>) builds an internal `ShaftElement` from the stiffness diameters (`idl_k`, `odl_k`, `idr_k`, `odr_k`) for `K()` (and therefore the stiffness-proportional part of `C()`), while inheriting `M()`, `G()`, `Kst()`, mass, and plotting from the outer mass geometry.

When you pass $N$ shaft elements to `ross.Rotor(shaft_elements, ...)`, the rotor has $N+1$ nodes and $6(N+1)$ global DOFs. In `Rotor._build_base_matrices()` (<button type="button" class="inline-code-ref" data-code-id="dual-diameter-assembly" data-code-line="1074">ross/rotor_assembly.py:1039–1119</button>), ROSS stamps every element’s local $12 \times 12$ matrices into the global arrays via `np.ix_` (and resolves precedence between global proportional damping, elemental `C()`, and modal damping):

```python
for elm in elements:
    dofs = list(elm.dof_global_index.values())

    M0[np.ix_(dofs, dofs)] += elm.M()
    K0[np.ix_(dofs, dofs)] += elm.K()
    C0[np.ix_(dofs, dofs)] += elm.C()
    G0[np.ix_(dofs, dofs)] += elm.G()

    if id(elm) in shaft_ids:
        Ksdt0[np.ix_(dofs, dofs)] += elm.Kst()
```

```{raw} html
<div class="eq-code-bar" id="eq-global-assembly">
  <button type="button" class="pill-badge code-ref-btn" data-code-id="dual-diameter-assembly" data-code-line="1074">rotor_assembly.py:1060–1119 · _build_base_matrices</button>
</div>
```

```{raw} html
<figure class="figure-card">
  <div class="figure-header">
    <h3 class="figure-title">Figure 7 · Global Matrix Assembly of Two Adjacent Shaft Elements (18×18)</h3>
    <button type="button" class="pill-badge code-ref-btn" data-code-id="dual-diameter-assembly" data-code-line="1077">M0[np.ix_(dofs, dofs)] += elm.M()</button>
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

| Pipeline Stage | Class & Method | Key Responsibility | Source Lines |
|---|---|---|---|
| **0. DOF convention** | `ShaftElement`, `dof_mapping()` | 12-DOF local ordering `[x₀, y₀, z₀, α₀, β₀, θ₀, x₁, y₁, z₁, α₁, β₁, θ₁]` | <button type="button" class="inline-code-ref" data-code-id="dof-mapping" data-code-line="474">shaft_element.py:21–38, 474–513</button> |
| **1. Geometry & taper** | `ShaftElement.__init__()` | Frustum mass $\class{sym-mass}{m}$, taper coefficients $\class{sym-taper}{a_1..δ}$, mid-element $(\class{sym-area}{A}, \class{sym-ie}{I_e})$, `beam_cg`, $\class{sym-sld}{\text{sld}}$ | <button type="button" class="inline-code-ref" data-code-id="taper-geometry" data-code-line="201">shaft_element.py:201–269</button> |
| **2. Shear closure** | `ShaftElement.__init__()` | Cowper (1966) or Hutchinson (2001) $\class{sym-kappa}{\kappa}$ and shear parameter $\class{sym-phi}{\Phi}$ | <button type="button" class="inline-code-ref" data-code-id="shear-phi" data-code-line="271">shaft_element.py:271–308</button> |
| **3. Mass matrix** | `ShaftElement.M()` | Consistent translational $\class{sym-mmat}{\mathbf{M}_t}$, rotary $\class{sym-mmat}{\mathbf{M}_r}$, axial $\class{sym-mmat}{\mathbf{M}_{am}}$, torsion $\class{sym-mmat}{\mathbf{M}_{ts}}$ | <button type="button" class="inline-code-ref" data-code-id="mass-matrix" data-code-line="545">shaft_element.py:545–712</button> |
| **4. Stiffness matrices** | `ShaftElement.K()`, `Ktq()`, `Kst()` | Bending $\class{sym-kmat}{\mathbf{K}_1}$, shear $\class{sym-kmat}{\mathbf{K}_2}$, preload $\class{sym-kmat}{\mathbf{K}_{af}}$, torque $\class{sym-kmat}{\mathbf{K}_{tq}}$, axial/torsion, transient $\class{sym-kst}{\mathbf{K}_{st}}$ | <button type="button" class="inline-code-ref" data-code-id="stiffness-matrix" data-code-line="771">shaft_element.py:771–919</button>, <button type="button" class="inline-code-ref" data-code-id="torque-transient" data-code-line="714">714–742, 921–960</button> |
| **5. Damping & gyro** | `ShaftElement.C()`, `G()` | Rayleigh proportional $\class{sym-cmat}{\mathbf{C}_e}$ and skew-symmetric gyroscopic $\class{sym-gmat}{\mathbf{G}_e}$ | <button type="button" class="inline-code-ref" data-code-id="gyro-damping" data-code-line="962">shaft_element.py:962–1089</button> |
| **6. Dual-diameter & assembly** | `DualDiameterShaftElement`, `Rotor._build_base_matrices()` | Separate mass/stiffness diameters; `np.ix_` global stamping & damping precedence | <button type="button" class="inline-code-ref" data-code-id="dual-diameter-assembly" data-code-line="1519">shaft_element.py:1519–1564</button>, <button type="button" class="inline-code-ref" data-code-id="dual-diameter-assembly" data-code-line="1060">rotor_assembly.py:1060–1119</button> |

---

## 8. Hands-On Verification in Python (Live in Browser)

Edit the snippet below and click **Run** (or press `Ctrl+Enter`) to execute `ross` directly in your browser via **Pyodide (WebAssembly)**—including an interactive Plotly rotor plot.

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

### Modeling Assumptions & Limitations

- **Linear small-deflection beam kinematics:** Cross-sections remain plane and circular; axial, torsional, and lateral bending subspaces are uncoupled inside `ShaftElement` unless `torque != 0` (`Ktq()`), gear couplings (`MultiRotor`), or asymmetric bearings couple them.
- **Mid-element shear factor on cones:** While $\class{sym-area}{A(\xi)}$ and $\class{sym-ie}{I(\xi)}$ are integrated analytically as degree-2 and degree-4 polynomials in bending and gyroscopic matrices, the scalar shear parameter $\class{sym-phi}{\Phi}$ uses mid-element properties $(\class{sym-area}{A}, \class{sym-ie}{I_e})$ and axial/torsional blocks use end-averaged $(\class{sym-ae}{A_e}, \class{sym-je}{J_e})$. Split steep cones into several shorter elements when high accuracy is required.
- **Slenderness check:** `ShaftElement` computes `self.slenderness_ratio = (G_s * A * L**2) / (E * Ie)` (<button type="button" class="inline-code-ref" data-code-id="taper-geometry" data-code-line="260">shaft_element.py:260–261</button>). Calling `rotor.plot_rotor(check_sld=True)` highlights any element with $\class{sym-sld}{\text{sld}} < 1.6$ in yellow—warning that the slice is very short relative to its diameter (disk-like rather than beam-like).
- **Damping precedence in `Rotor`:** When both global proportional damping (`alpha`/`beta` on `Rotor`) and elemental `ShaftElement(..., alpha=..., beta=...)` or modal damping are supplied, `Rotor._build_base_matrices()` (<button type="button" class="inline-code-ref" data-code-id="dual-diameter-assembly" data-code-line="1094">rotor_assembly.py:1094–1118</button>) emits a `UserWarning` and applies global proportional damping.

---

## 9. References

```{bibliography}
:filter: docname in docnames
```

```{raw} html
<script src="../_static/ross-code-inspector.js"></script>
<script src="../_static/shaft-element-fem.js"></script>
<script src="../_static/ross-pyodide.js"></script>
```
