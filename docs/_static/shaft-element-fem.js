/* Interactive SVG figures & numerical calculators for
   docs/theory_and_code/shaft_element_fem.md */

(function () {
  function psiVec(xi, phi) {
    const d = 1 + phi;
    return [
      ((1 - 3 * xi * xi + 2 * xi * xi * xi) + phi * (1 - xi)) / d,
      ((xi - 2 * xi * xi + xi * xi * xi) + 0.5 * phi * (xi - xi * xi)) / d,
      ((3 * xi * xi - 2 * xi * xi * xi) + phi * xi) / d,
      ((-xi * xi + xi * xi * xi) - 0.5 * phi * (xi - xi * xi)) / d,
    ];
  }

  function varphiVec(xi, phi) {
    const d = 1 + phi;
    return [
      (6 * (xi * xi - xi)) / d,
      (1 - 4 * xi + 3 * xi * xi + phi * (1 - xi)) / d,
      (6 * (xi - xi * xi)) / d,
      (-2 * xi + 3 * xi * xi + phi * xi) / d,
    ];
  }

  function dpsiVec(xi, phi) {
    const d = 1 + phi;
    return [
      ((-6 * xi + 6 * xi * xi) - phi) / d,
      ((1 - 4 * xi + 3 * xi * xi) + 0.5 * phi * (1 - 2 * xi)) / d,
      ((6 * xi - 6 * xi * xi) + phi) / d,
      ((-2 * xi + 3 * xi * xi) - 0.5 * phi * (1 - 2 * xi)) / d,
    ];
  }

  function initSandbox() {
    const svg = document.getElementById("sandbox-svg");
    if (!svg) return;
    const sX0 = document.getElementById("sb-x0");
    const sB0 = document.getElementById("sb-b0");
    const sX1 = document.getElementById("sb-x1");
    const sB1 = document.getElementById("sb-b1");
    const sPhi = document.getElementById("sb-phi");

    const presets = {
      psi1: { x0: 1, b0: 0, x1: 0, b1: 0 },
      psi2: { x0: 0, b0: 1.5, x1: 0, b1: 0 },
      psi3: { x0: 0, b0: 0, x1: 1, b1: 0 },
      psi4: { x0: 0, b0: 0, x1: 0, b1: 1.5 },
      rigid: { x0: 0.7, b0: 0, x1: 0.7, b1: 0 },
      bend: { x0: 0, b0: 1.4, x1: 0, b1: -1.4 },
      sbend: { x0: 0.8, b0: 0, x1: -0.8, b1: 0 },
    };

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = presets[btn.dataset.preset];
        if (!p) return;
        sX0.value = p.x0;
        sB0.value = p.b0;
        sX1.value = p.x1;
        sB1.value = p.b1;
        render();
      });
    });

    function render() {
      const q = [
        parseFloat(sX0.value),
        parseFloat(sB0.value),
        parseFloat(sX1.value),
        parseFloat(sB1.value),
      ];
      const phi = parseFloat(sPhi.value);
      document.getElementById("sb-x0-val").textContent = q[0].toFixed(2);
      document.getElementById("sb-b0-val").textContent = q[1].toFixed(2);
      document.getElementById("sb-x1-val").textContent = q[2].toFixed(2);
      document.getElementById("sb-b1-val").textContent = q[3].toFixed(2);
      document.getElementById("sb-phi-val").textContent = phi.toFixed(2);

      const W = 760, H = 250;
      const pad = { l: 58, r: 44, t: 24, b: 30 };
      const pw = W - pad.l - pad.r;
      const midY = H / 2;
      const scaleY = 64;
      const sx = (xi) => pad.l + xi * pw;
      const sy = (u) => midY - u * scaleY;

      let html = "";
      html += `<line x1="${pad.l}" y1="${midY}" x2="${W - pad.r}" y2="${midY}" stroke="var(--border-strong)" stroke-width="1.2" stroke-dasharray="6 4" />`;

      const compColors = ["var(--plot-blue)", "var(--plot-orange)", "var(--plot-green)", "var(--plot-purple)"];
      const N = 64;
      for (let k = 0; k < 4; k++) {
        if (Math.abs(q[k]) < 1e-4) continue;
        let d = "";
        for (let i = 0; i <= N; i++) {
          const xi = i / N;
          const val = q[k] * psiVec(xi, phi)[k];
          d += `${i === 0 ? "M" : "L"}${sx(xi).toFixed(1)},${sy(val).toFixed(1)} `;
        }
        html += `<path d="${d}" fill="none" stroke="${compColors[k]}" stroke-opacity="0.28" stroke-width="1.4" />`;
      }

      let dMain = "";
      for (let i = 0; i <= N; i++) {
        const xi = i / N;
        const p = psiVec(xi, phi);
        const u = q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3] * p[3];
        dMain += `${i === 0 ? "M" : "L"}${sx(xi).toFixed(1)},${sy(u).toFixed(1)} `;
      }
      html += `<path d="${dMain}" fill="none" stroke="var(--plot-blue)" stroke-width="3" />`;

      const halfSlice = 28;
      [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1].forEach((xi) => {
        const p = psiVec(xi, phi);
        const vp = varphiVec(xi, phi);
        const dp = dpsiVec(xi, phi);
        const u = q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3] * p[3];
        const beta = q[0] * vp[0] + q[1] * vp[1] + q[2] * vp[2] + q[3] * vp[3];
        const slope = q[0] * dp[0] + q[1] * dp[1] + q[2] * dp[2] + q[3] * dp[3];

        const cx = sx(xi), cy = sy(u);
        const aspect = scaleY / pw;
        const angSlope = Math.atan(slope * aspect);
        const angBeta = Math.atan(beta * aspect);

        const nx1 = cx - Math.sin(angSlope) * (halfSlice + 6);
        const ny1 = cy - Math.cos(angSlope) * (halfSlice + 6);
        const nx2 = cx + Math.sin(angSlope) * (halfSlice + 6);
        const ny2 = cy + Math.cos(angSlope) * (halfSlice + 6);
        html += `<line x1="${nx1.toFixed(1)}" y1="${ny1.toFixed(1)}" x2="${nx2.toFixed(1)}" y2="${ny2.toFixed(1)}" stroke="var(--text-subtle)" stroke-width="1.2" stroke-dasharray="3 3" />`;

        const bx1 = cx - Math.sin(angBeta) * halfSlice;
        const by1 = cy - Math.cos(angBeta) * halfSlice;
        const bx2 = cx + Math.sin(angBeta) * halfSlice;
        const by2 = cy + Math.cos(angBeta) * halfSlice;
        html += `<line x1="${bx1.toFixed(1)}" y1="${by1.toFixed(1)}" x2="${bx2.toFixed(1)}" y2="${by2.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="2.6" stroke-linecap="round" />`;
      });

      html += `<circle cx="${sx(0)}" cy="${sy(q[0])}" r="5.5" fill="var(--plot-blue)" stroke="var(--surface-card)" stroke-width="1.5" />`;
      html += `<circle cx="${sx(1)}" cy="${sy(q[2])}" r="5.5" fill="var(--plot-blue)" stroke="var(--surface-card)" stroke-width="1.5" />`;
      html += `<text x="${sx(0)}" y="${H - 8}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11">Node 0 (ξ=0)</text>`;
      html += `<text x="${sx(1)}" y="${H - 8}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11">Node 1 (ξ=1)</text>`;

      svg.innerHTML = html;
    }

    [sX0, sB0, sX1, sB1, sPhi].forEach((el) => el.addEventListener("input", render));
    render();
  }

  function initShapeExplorer() {
    const svg = document.getElementById("sf-svg");
    if (!svg) return;
    const ldSlider = document.getElementById("ld-slider");
    const rSlider = document.getElementById("r-slider");
    const ldVal = document.getElementById("ld-val");
    const rVal = document.getElementById("r-val");
    const statKappa = document.getElementById("stat-kappa");
    const statPhi = document.getElementById("stat-phi");
    const statSld = document.getElementById("stat-sld");
    const statRegime = document.getElementById("stat-regime");

    const nu = 0.30;
    const EoverG = 2 * (1 + nu);

    function render() {
      const ld = parseFloat(ldSlider.value);
      const r = parseFloat(rSlider.value);
      ldVal.textContent = ld.toFixed(1);
      rVal.textContent = r.toFixed(2);

      const r2 = r * r;
      const r12 = (1 + r2) * (1 + r2);
      const kappa = (6 * r12 * (1 + nu)) / (r12 * (7 + 6 * nu) + r2 * (20 + 12 * nu));
      const IoverAL2 = (1 + r2) / (16 * ld * ld);
      const phi = (12 * EoverG * IoverAL2) / kappa;
      const sld = 1 / (EoverG * IoverAL2);

      statKappa.textContent = kappa.toFixed(4);
      statPhi.textContent = phi.toFixed(4);
      statSld.textContent = sld.toFixed(2);
      statRegime.textContent = sld < 1.6 ? "Stubby (sld < 1.6)" : phi > 0.15 ? "Shear significant" : "Slender (~EB)";

      const W = 760, H = 240;
      const pad = { l: 52, r: 24, t: 18, b: 34 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const yMin = -0.22, yMax = 1.08;
      const sx = (x) => pad.l + x * pw;
      const sy = (y) => pad.t + ((yMax - y) / (yMax - yMin)) * ph;

      const colors = ["var(--plot-blue)", "var(--plot-orange)", "var(--plot-green)", "var(--plot-purple)"];
      const nPts = 64;

      let html = "";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((gv) => {
        const gy = sy(gv);
        html += `<line x1="${pad.l}" y1="${gy}" x2="${W - pad.r}" y2="${gy}" stroke="${gv === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="${gv === 0 ? 1.2 : 1}" />`;
        html += `<text x="${pad.l - 8}" y="${gy + 4}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5">${gv.toFixed(2)}</text>`;
      });
      [0, 0.25, 0.5, 0.75, 1.0].forEach((gx) => {
        const px = sx(gx);
        html += `<line x1="${px}" y1="${pad.t}" x2="${px}" y2="${H - pad.b}" stroke="var(--grid-line)" stroke-width="1" />`;
        html += `<text x="${px}" y="${H - 12}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5">ξ=${gx}</text>`;
      });

      for (let k = 0; k < 4; k++) {
        let dEB = "", dTi = "";
        for (let i = 0; i <= nPts; i++) {
          const xi = i / nPts;
          const yEB = psiVec(xi, 0)[k];
          const yTi = psiVec(xi, phi)[k];
          const cmd = i === 0 ? "M" : "L";
          dEB += `${cmd}${sx(xi).toFixed(1)},${sy(yEB).toFixed(1)} `;
          dTi += `${cmd}${sx(xi).toFixed(1)},${sy(yTi).toFixed(1)} `;
        }
        html += `<path d="${dEB}" fill="none" stroke="${colors[k]}" stroke-opacity="0.42" stroke-width="1.5" stroke-dasharray="4 4" />`;
        html += `<path d="${dTi}" fill="none" stroke="${colors[k]}" stroke-width="2.2" />`;
      }
      svg.innerHTML = html;
    }

    ldSlider.addEventListener("input", render);
    rSlider.addEventListener("input", render);
    render();
  }

  function initMassExplorer() {
    const svg = document.getElementById("mass-svg");
    if (!svg) return;
    const taperSlider = document.getElementById("taper-slider");
    const mphiSlider = document.getElementById("mphi-slider");
    const btns = document.querySelectorAll(".seg-btn[data-mint]");
    let activeEntry = "x0x0";

    const entryMeta = {
      x0x0: { label: "M[x₀,x₀] / m", fn: (xi, phi) => { const p = psiVec(xi, phi); return p[0] * p[0]; }, color: "var(--plot-blue)" },
      x0x1: { label: "M[x₀,x₁] / m", fn: (xi, phi) => { const p = psiVec(xi, phi); return p[0] * p[2]; }, color: "var(--plot-cyan)" },
      x0b0: { label: "M[x₀,β₀] / (mL)", fn: (xi, phi) => { const p = psiVec(xi, phi); return p[0] * p[1]; }, color: "var(--plot-orange)" },
      x1x1: { label: "M[x₁,x₁] / m", fn: (xi, phi) => { const p = psiVec(xi, phi); return p[2] * p[2]; }, color: "var(--plot-purple)" },
      z0z0: { label: "M[z₀,z₀] / m", fn: (xi) => (1 - xi) * (1 - xi), color: "var(--plot-green)" },
      z0z1: { label: "M[z₀,z₁] / m", fn: (xi) => (1 - xi) * xi, color: "var(--plot-green)" },
    };

    function integrate(f, n = 100) {
      let s = f(0) + f(1);
      for (let i = 1; i < n; i++) s += (i % 2 === 0 ? 2 : 4) * f(i / n);
      return s / (3 * n);
    }

    function render() {
      const tr = parseFloat(taperSlider.value);
      const phi = parseFloat(mphiSlider.value);
      document.getElementById("taper-val").textContent = tr.toFixed(2);
      document.getElementById("mphi-val").textContent = phi.toFixed(2);

      const aAvg = (1 + tr + tr * tr) / 3;
      const w = (xi) => {
        const rad = 1 + (tr - 1) * xi;
        return (rad * rad) / aAvg;
      };
      const zCG = integrate((xi) => xi * w(xi));

      const isAxial = activeEntry === "z0z0" || activeEntry === "z0z1";
      const m00 = isAxial
        ? integrate((xi) => w(xi) * (1 - xi) ** 2)
        : integrate((xi) => w(xi) * psiVec(xi, phi)[0] ** 2);
      const m01 = isAxial
        ? integrate((xi) => w(xi) * (1 - xi) * xi)
        : integrate((xi) => w(xi) * psiVec(xi, phi)[0] * psiVec(xi, phi)[2]);
      const m11 = isAxial
        ? integrate((xi) => w(xi) * xi ** 2)
        : integrate((xi) => w(xi) * psiVec(xi, phi)[2] ** 2);
      const meta = entryMeta[activeEntry];
      const selVal = integrate((xi) => w(xi) * meta.fn(xi, phi));

      const dofTag = isAxial ? "z" : "x";
      document.getElementById("mstat-sel-lbl").textContent = meta.label;
      document.getElementById("mstat-sel").textContent = (selVal * 100).toFixed(2) + "%";
      document.getElementById("mstat-n0-lbl").textContent = `Node 0 Row Sum (${dofTag}₀+${dofTag}₀${dofTag}₁)`;
      document.getElementById("mstat-n1-lbl").textContent = `Node 1 Row Sum (${dofTag}₁+${dofTag}₀${dofTag}₁)`;
      document.getElementById("mstat-coup-lbl").textContent = `Coupling M[${dofTag}₀,${dofTag}₁] / m`;
      document.getElementById("mstat-n0").textContent = ((m00 + m01) * 100).toFixed(1) + "%";
      document.getElementById("mstat-n1").textContent = ((m11 + m01) * 100).toFixed(1) + "%";
      document.getElementById("mstat-coup").textContent = (m01 * 100).toFixed(2) + "%";
      document.getElementById("mstat-sum").textContent = ((m00 + 2 * m01 + m11) * 100).toFixed(1) + "%";

      const W = 760, H = 275;
      const pad = { l: 56, r: 28 };
      const pw = W - pad.l - pad.r;
      const sx = (xi) => pad.l + xi * pw;

      let html = "";
      const topCy = 56;
      const rL = 16;
      const rR = Math.min(28, Math.max(8, rL * tr));
      html += `<text x="${pad.l}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">SHAFT MASS DENSITY PROFILE A(ξ) / A_avg   (CG at ξ = ${zCG.toFixed(2)})</text>`;
      html += `<polygon points="${sx(0)},${topCy - rL} ${sx(1)},${topCy - rR} ${sx(1)},${topCy + rR} ${sx(0)},${topCy + rL}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.5" />`;
      html += `<line x1="${sx(0)}" y1="${topCy}" x2="${sx(1)}" y2="${topCy}" stroke="var(--border-strong)" stroke-width="1" stroke-dasharray="4 3" />`;
      const cgX = sx(zCG);
      html += `<line x1="${cgX.toFixed(1)}" y1="${topCy - 24}" x2="${cgX.toFixed(1)}" y2="${topCy + 24}" stroke="var(--plot-orange)" stroke-width="1.8" stroke-dasharray="3 2" />`;
      html += `<circle cx="${cgX.toFixed(1)}" cy="${topCy}" r="4.5" fill="var(--plot-orange)" />`;
      html += `<text x="${cgX.toFixed(1)}" y="${topCy + 36}" text-anchor="middle" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">CG</text>`;

      const bTop = 112, bBot = 242;
      const bH = bBot - bTop;
      const N = 80;
      const vals = [];
      let maxY = 1.05;
      for (let i = 0; i <= N; i++) {
        const xi = i / N;
        const v = w(xi) * meta.fn(xi, phi);
        vals.push([xi, v]);
        if (v > maxY) maxY = v * 1.1;
      }
      const sy = (v) => bBot - (v / maxY) * bH;

      html += `<text x="${pad.l}" y="${bTop - 8}" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">INTEGRAND: (A(ξ)/A_avg) · Nᵢ(ξ) · Nⱼ(ξ)   →   Shaded Area = ${(selVal * 100).toFixed(2)}%</text>`;

      [0, 0.5, 1.0].forEach((f) => {
        const v = f * maxY;
        const gy = sy(v);
        html += `<line x1="${pad.l}" y1="${gy.toFixed(1)}" x2="${W - pad.r}" y2="${gy.toFixed(1)}" stroke="${f === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${pad.l - 8}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">${v.toFixed(1)}</text>`;
      });

      let pathArea = `M${sx(0).toFixed(1)},${sy(0).toFixed(1)} `;
      let pathLine = "";
      vals.forEach(([xi, v], idx) => {
        const x = sx(xi).toFixed(1), y = sy(v).toFixed(1);
        pathArea += `L${x},${y} `;
        pathLine += `${idx === 0 ? "M" : "L"}${x},${y} `;
      });
      pathArea += `L${sx(1).toFixed(1)},${sy(0).toFixed(1)} Z`;

      html += `<path d="${pathArea}" fill="${meta.color}" fill-opacity="0.18" />`;
      html += `<path d="${pathLine}" fill="none" stroke="${meta.color}" stroke-width="2.4" />`;

      [0, 0.25, 0.5, 0.75, 1].forEach((xi) => {
        html += `<text x="${sx(xi).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5">ξ=${xi}</text>`;
      });

      svg.innerHTML = html;
    }

    btns.forEach((b) => {
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        activeEntry = b.dataset.mint;
        render();
      });
    });
    taperSlider.addEventListener("input", render);
    mphiSlider.addEventListener("input", render);
    render();
  }

  function initMatrixExplorer() {
    const grid = document.getElementById("matrix-grid");
    if (!grid) return;
    const dofs = ["x₀", "y₀", "z₀", "α₀", "β₀", "θ₀", "x₁", "y₁", "z₁", "α₁", "β₁", "θ₁"];
    const inspector = document.getElementById("matrix-inspector");
    const buttons = document.querySelectorAll(".seg-btn[data-mat]");

    function getCell(mat, r, c) {
      if (mat === "M") {
        const xzMap = {
          "0,0": ["m₁+m₁₁", "nz-xz", "Translational + rotary inertia for horizontal translation x₀.", "shaft_element.py:601, 656"],
          "0,4": ["m₂+m₁₂", "nz-xz", "Coupling between x₀ and β₀ (positive because β ≈ +∂x/∂z).", "shaft_element.py:601, 656"],
          "0,6": ["m₃−m₁₁", "nz-xz", "Off-diagonal coupling between left and right horizontal translations (x₀, x₁).", "shaft_element.py:601, 656"],
          "0,10": ["−m₄+m₁₃", "nz-xz", "Coupling between x₀ and right-end rotation β₁.", "shaft_element.py:601, 656"],
          "4,4": ["m₅+m₁₄", "nz-xz", "Rotational inertia associated with slope β₀.", "shaft_element.py:605, 660"],
          "4,6": ["m₆−m₁₂", "nz-xz", "Coupling between β₀ and right-end translation x₁.", "shaft_element.py:605, 660"],
          "4,10": ["−m₇−m₁₅", "nz-xz", "Coupling between left and right rotations (β₀, β₁).", "shaft_element.py:605, 660"],
          "6,6": ["m₈+m₁₁", "nz-xz", "Translational + rotary inertia for x₁ (differs from m₁ when tapered).", "shaft_element.py:607, 662"],
          "6,10": ["−m₉−m₁₃", "nz-xz", "Coupling between x₁ and β₁.", "shaft_element.py:607, 662"],
          "10,10": ["m₁₀+m₁₆", "nz-xz", "Rotational inertia for β₁ (differs from m₅ when tapered).", "shaft_element.py:611, 666"],
        };
        const yzMap = {
          "1,1": ["m₁+m₁₁", "nz-yz", "Translational + rotary inertia for vertical translation y₀.", "shaft_element.py:602, 657"],
          "1,3": ["−m₂−m₁₂", "nz-yz", "Coupling between y₀ and α₀ (negative because α ≈ −∂y/∂z).", "shaft_element.py:602, 657"],
          "1,7": ["m₃−m₁₁", "nz-yz", "Coupling between y₀ and y₁.", "shaft_element.py:602, 657"],
          "1,9": ["m₄−m₁₃", "nz-yz", "Coupling between y₀ and right-end rotation α₁.", "shaft_element.py:602, 657"],
          "3,3": ["m₅+m₁₄", "nz-yz", "Rotational inertia associated with α₀.", "shaft_element.py:604, 659"],
          "3,7": ["−m₆+m₁₂", "nz-yz", "Coupling between α₀ and y₁.", "shaft_element.py:604, 659"],
          "3,9": ["−m₇−m₁₅", "nz-yz", "Coupling between α₀ and α₁.", "shaft_element.py:604, 659"],
          "7,7": ["m₈+m₁₁", "nz-yz", "Translational + rotary inertia for y₁.", "shaft_element.py:608, 663"],
          "7,9": ["m₉+m₁₃", "nz-yz", "Coupling between y₁ and α₁.", "shaft_element.py:608, 663"],
          "9,9": ["m₁₀+m₁₆", "nz-yz", "Rotational inertia for α₁.", "shaft_element.py:610, 665"],
        };
        const key = r <= c ? `${r},${c}` : `${c},${r}`;
        if (xzMap[key]) return xzMap[key];
        if (yzMap[key]) return yzMap[key];
        if ((r === 2 && c === 2) || (r === 8 && c === 8)) return ["2a", "nz-ax", "Consistent axial bar mass: (ρ Aₑ L / 6) · 2.", "shaft_element.py:675–688"];
        if ((r === 2 && c === 8) || (r === 8 && c === 2)) return ["1a", "nz-ax", "Consistent axial bar off-diagonal mass: (ρ Aₑ L / 6) · 1.", "shaft_element.py:675–688"];
        if ((r === 5 && c === 5) || (r === 11 && c === 11)) return ["2J", "nz-tor", "Consistent torsional inertia: (ρ Jₑ L / 6) · 2.", "shaft_element.py:695–708"];
        if ((r === 5 && c === 11) || (r === 11 && c === 5)) return ["1J", "nz-tor", "Consistent torsional off-diagonal inertia: (ρ Jₑ L / 6) · 1.", "shaft_element.py:695–708"];
        return null;
      }
      if (mat === "K") {
        const xzMap = {
          "0,0": ["k₁+k₇", "nz-xz", "Lateral bending + shear stiffness at x₀ (12EI / [L³(1+Φ)] when cylindrical).", "shaft_element.py:821, 836"],
          "0,4": ["k₂+k₈", "nz-xz", "Shear-bending moment coupling at (x₀, β₀) (+6EI / [L²(1+Φ)] when cylindrical).", "shaft_element.py:821, 836"],
          "0,6": ["−k₁−k₇", "nz-xz", "Force equilibrium coupling between x₀ and x₁.", "shaft_element.py:821, 836"],
          "0,10": ["k₃+k₈", "nz-xz", "Coupling between x₀ and right-end rotation β₁.", "shaft_element.py:821, 836"],
          "4,4": ["k₄+k₉", "nz-xz", "Bending stiffness at β₀ ((4+Φ)EI / [L(1+Φ)] when cylindrical).", "shaft_element.py:825, 840"],
          "4,6": ["−k₂−k₈", "nz-xz", "Coupling between β₀ and x₁.", "shaft_element.py:825, 840"],
          "4,10": ["k₅+k₉", "nz-xz", "Carry-over bending stiffness between β₀ and β₁ ((2−Φ)EI / [L(1+Φ)]).", "shaft_element.py:825, 840"],
          "6,6": ["k₁+k₇", "nz-xz", "Lateral bending + shear stiffness at x₁.", "shaft_element.py:827, 842"],
          "6,10": ["−k₃−k₈", "nz-xz", "Coupling between x₁ and β₁.", "shaft_element.py:827, 842"],
          "10,10": ["k₆+k₉", "nz-xz", "Bending stiffness at β₁ (differs from k₄ when tapered).", "shaft_element.py:831, 846"],
        };
        const yzMap = {
          "1,1": ["k₁+k₇", "nz-yz", "Lateral bending + shear stiffness at y₀.", "shaft_element.py:822, 837"],
          "1,3": ["−k₂−k₈", "nz-yz", "Coupling between y₀ and α₀ (negative sign from α ≈ −∂y/∂z).", "shaft_element.py:822, 837"],
          "1,7": ["−k₁−k₇", "nz-yz", "Force equilibrium coupling between y₀ and y₁.", "shaft_element.py:822, 837"],
          "1,9": ["−k₃−k₈", "nz-yz", "Coupling between y₀ and α₁.", "shaft_element.py:822, 837"],
          "3,3": ["k₄+k₉", "nz-yz", "Bending stiffness at α₀.", "shaft_element.py:824, 839"],
          "3,7": ["k₂+k₈", "nz-yz", "Coupling between α₀ and y₁.", "shaft_element.py:824, 839"],
          "3,9": ["k₅+k₉", "nz-yz", "Carry-over bending stiffness between α₀ and α₁.", "shaft_element.py:824, 839"],
          "7,7": ["k₁+k₇", "nz-yz", "Lateral bending + shear stiffness at y₁.", "shaft_element.py:828, 843"],
          "7,9": ["k₃+k₈", "nz-yz", "Coupling between y₁ and α₁.", "shaft_element.py:828, 843"],
          "9,9": ["k₆+k₉", "nz-yz", "Bending stiffness at α₁.", "shaft_element.py:830, 845"],
        };
        const key = r <= c ? `${r},${c}` : `${c},${r}`;
        if (xzMap[key]) return xzMap[key];
        if (yzMap[key]) return yzMap[key];
        if ((r === 2 && c === 2) || (r === 8 && c === 8)) return ["+EA", "nz-ax", "Axial bar stiffness: +E Aₑ / L.", "shaft_element.py:882–895"];
        if ((r === 2 && c === 8) || (r === 8 && c === 2)) return ["−EA", "nz-ax", "Axial bar coupling: −E Aₑ / L.", "shaft_element.py:882–895"];
        if ((r === 5 && c === 5) || (r === 11 && c === 11)) return ["+GJ", "nz-tor", "Torsional stiffness: +Gₛ Jₑ / L.", "shaft_element.py:902–915"];
        if ((r === 5 && c === 11) || (r === 11 && c === 5)) return ["−GJ", "nz-tor", "Torsional coupling: −Gₛ Jₑ / L.", "shaft_element.py:902–915"];
        return null;
      }
      if (mat === "G") {
        const gMap = {
          "0,1": "+g₁", "0,3": "−g₂", "0,7": "−g₁", "0,9": "−g₃",
          "1,0": "−g₁", "1,4": "−g₂", "1,6": "+g₁", "1,10": "−g₃",
          "3,0": "+g₂", "3,4": "+g₄", "3,6": "−g₂", "3,10": "−g₅",
          "4,1": "+g₂", "4,3": "−g₄", "4,7": "−g₂", "4,9": "+g₅",
          "6,1": "−g₁", "6,3": "+g₂", "6,7": "+g₁", "6,9": "+g₃",
          "7,0": "+g₁", "7,4": "+g₂", "7,6": "−g₁", "7,10": "+g₃",
          "9,0": "+g₃", "9,4": "−g₅", "9,6": "−g₃", "9,10": "+g₆",
          "10,1": "+g₃", "10,3": "+g₅", "10,7": "−g₃", "10,9": "−g₆",
        };
        const sym = gMap[`${r},${c}`];
        if (sym) {
          return [sym, "nz-gyro", `Skew-symmetric gyroscopic cross-plane coupling (${dofs[r]} ↔ ${dofs[c]}). Multiplied by 2 ρ Iₗ / [210 L (1+Φ)²] and spin speed Ω.`, "shaft_element.py:1070–1083"];
        }
        return null;
      }
      if (mat === "C") {
        const base = getCell("M", r, c);
        if (!base) return null;
        return ["αM+βK", base[1], `Rayleigh proportional damping C[${r},${c}] = α·M[${r},${c}] + β·K[${r},${c}].`, "shaft_element.py:987"];
      }
      return null;
    }

    function renderMatrix(mat) {
      grid.innerHTML = "";
      const corner = document.createElement("div");
      corner.className = "mat-hdr";
      corner.textContent = mat;
      grid.appendChild(corner);
      dofs.forEach((d) => {
        const h = document.createElement("div");
        h.className = "mat-hdr";
        h.textContent = d;
        grid.appendChild(h);
      });
      for (let r = 0; r < 12; r++) {
        const rh = document.createElement("div");
        rh.className = "mat-hdr";
        rh.textContent = dofs[r];
        grid.appendChild(rh);
        for (let c = 0; c < 12; c++) {
          const cell = document.createElement("button");
          cell.type = "button";
          cell.className = "mat-cell";
          const info = getCell(mat, r, c);
          if (info) {
            cell.classList.add(info[1]);
            cell.textContent = info[0].length > 5 ? "•" : info[0];
            cell.title = `${mat}[${r},${c}] (${dofs[r]}, ${dofs[c]}): ${info[0]}`;
          } else {
            cell.textContent = "·";
            cell.title = `${mat}[${r},${c}] = 0`;
          }
          cell.addEventListener("click", () => {
            grid.querySelectorAll(".mat-cell.selected").forEach((el) => el.classList.remove("selected"));
            cell.classList.add("selected");
            if (info) {
              const lnMatch = info[3].match(/:(\d+)/);
              const firstLn = lnMatch ? parseInt(lnMatch[1], 10) : 554;
              const cid = mat === "M" ? "mass-matrix" : mat === "K" ? "stiffness-matrix" : "gyro-damping";
              inspector.innerHTML = `
                <h4>${mat}[${r}, ${c}] · (${dofs[r]}, ${dofs[c]})</h4>
                <p><strong>Term:</strong> <code>${info[0]}</code></p>
                <p>${info[2]}</p>
                <p><strong>Source:</strong> <button type="button" class="inline-code-ref" data-code-id="${cid}" data-code-line="${firstLn}">${info[3]}</button></p>`;
            } else {
              inspector.innerHTML = `
                <h4>${mat}[${r}, ${c}] · (${dofs[r]}, ${dofs[c]}) = 0</h4>
                <p>No linear coupling between <code>${dofs[r]}</code> and <code>${dofs[c]}</code> in <code>ShaftElement.${mat}()</code>.</p>`;
            }
          });
          grid.appendChild(cell);
        }
      }
    }

    buttons.forEach((b) => {
      b.addEventListener("click", () => {
        buttons.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderMatrix(b.dataset.mat);
      });
    });
    renderMatrix("M");
  }

  function initCalculator() {
    const sL = document.getElementById("calc-L");
    if (!sL) return;
    const sOdl = document.getElementById("calc-odl");
    const sOdr = document.getElementById("calc-odr");
    const sId = document.getElementById("calc-id");
    const cShear = document.getElementById("calc-shear");
    const cRot = document.getElementById("calc-rot");

    const rho = 7810.0, E = 2.11e11, G_s = 8.12e10;
    const nu = E / (2 * G_s) - 1;

    function compute(L, odl, odr, idl, idr, shearOn, rotOn) {
      const A_l = Math.PI * (odl * odl - idl * idl) / 4;
      const Ie_l = Math.PI * (odl ** 4 - idl ** 4) / 64;
      const vol = Math.PI * (L / 12) * ((odl * odl + odl * odr + odr * odr) - (idl * idl + idl * idr + idr * idr));
      const m = rho * vol;

      const roj = odl / 2, rij = idl / 2, rok = odr / 2, rik = idr / 2;
      const dro = rok - roj, dri = rik - rij;
      const a1 = 2 * Math.PI * (roj * dro - rij * dri) / A_l;
      const a2 = Math.PI * (roj ** 3 * dro - rij ** 3 * dri) / Ie_l;
      const b1 = Math.PI * (dro ** 2 - dri ** 2) / A_l;
      const b2 = 3 * Math.PI * (roj ** 2 * dro ** 2 - rij ** 2 * dri ** 2) / (2 * Ie_l);
      const gama = Math.PI * (roj * dro ** 3 - rij * dri ** 3) / Ie_l;
      const delta = Math.PI * (dro ** 4 - dri ** 4) / (4 * Ie_l);

      const A = A_l * (1 + 0.5 * a1 + 0.25 * b1);
      const Ie = Ie_l * (1 + 0.5 * a2 + 0.25 * b2 + 0.125 * gama + 0.0625 * delta);

      let phi = 0;
      if (shearOn) {
        const r = ((idl + idr) / 2) / ((odl + odr) / 2);
        const r2 = r * r, r12 = (1 + r2) ** 2;
        const kappa = (6 * r12 * (1 + nu)) / (r12 * (7 + 6 * nu) + r2 * (20 + 12 * nu));
        phi = (12 * E * Ie) / (G_s * kappa * A * L * L);
      }

      const m1 = (468 + 882 * phi + 420 * phi * phi) + a1 * (108 + 210 * phi + 105 * phi * phi) + b1 * (38 + 78 * phi + 42 * phi * phi);
      const m8 = (468 + 882 * phi + 420 * phi * phi) + a1 * (360 + 672 * phi + 315 * phi * phi) + b1 * (290 + 540 * phi + 252 * phi * phi);
      const m11 = 252 + 126 * a2 + 72 * b2 + 45 * gama + 30 * delta;

      const mtFactor = rho * A_l * L / (1260 * (1 + phi) ** 2);
      const mrFactor = rho * Ie_l / (210 * L * (1 + phi) ** 2);

      const M00 = m1 * mtFactor + (rotOn ? m11 * mrFactor : 0);
      const M66 = m8 * mtFactor + (rotOn ? m11 * mrFactor : 0);

      const k1 = 1260 + 630 * a2 + 504 * b2 + 441 * gama + 396 * delta;
      const k7 = 12 + 6 * a1 + 4 * b1;
      const K00 = (E / (L ** 3 * (1 + phi) ** 2)) * (k1 * Ie_l / 105 + k7 * Ie * phi * A_l / A);
      const G01 = m11 * (2 * mrFactor);

      return { m, phi, M00, M66, K00, G01 };
    }

    function render() {
      const L = parseFloat(sL.value);
      const odl = parseFloat(sOdl.value);
      const odr = parseFloat(sOdr.value);
      let id = parseFloat(sId.value);
      const maxId = Math.min(odl, odr) - 0.01;
      if (id > maxId) {
        id = Math.max(0, maxId);
        sId.value = id.toFixed(2);
      }

      document.getElementById("calc-L-val").textContent = L.toFixed(2);
      document.getElementById("calc-odl-val").textContent = odl.toFixed(2);
      document.getElementById("calc-odr-val").textContent = odr.toFixed(2);
      document.getElementById("calc-id-val").textContent = id.toFixed(2);

      const res = compute(L, odl, odr, id, id, cShear.checked, cRot.checked);
      const resEB = compute(L, odl, odr, id, id, false, cRot.checked);
      const softPct = ((resEB.K00 - res.K00) / resEB.K00) * 100;

      document.getElementById("c-mass").textContent = res.m.toFixed(2) + " kg";
      document.getElementById("c-m00").textContent = res.M00.toFixed(3) + " kg";
      document.getElementById("c-m66").textContent = res.M66.toFixed(3) + " kg";
      document.getElementById("c-k00").textContent = (res.K00 / 1e6).toFixed(2) + " MN/m";
      document.getElementById("c-g01").textContent = res.G01.toFixed(4) + " kg·m";
      document.getElementById("c-soft").textContent = cShear.checked ? `−${softPct.toFixed(1)}% vs EB` : "0.0% (EB)";
    }

    [sL, sOdl, sOdr, sId, cShear, cRot].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // =========================================================================
  // Symbol & Equation Term Databases for Hover Tooltips & ? Symbols Drawer
  // =========================================================================
  const SYMBOL_DB = {
    "sym-l": {
        "sym": "L",
        "cat": "Geometry & Taper",
        "unit": "m",
        "desc": "Axial length of the finite element between Node 0 (ξ = 0) and Node 1 (ξ = 1).",
        "ideal": "Cylindrical or conical frustum length",
        "code": "self.L (shaft_element.py:190)"
    },
    "sym-z": {
        "sym": "z",
        "cat": "Geometry & Taper",
        "unit": "m",
        "desc": "Axial coordinate along the rotor spin axis (0 ≤ z ≤ L inside one element).",
        "ideal": "z = ξ · L",
        "code": "axial axis"
    },
    "sym-xi": {
        "sym": "ξ = z / L",
        "cat": "Geometry & Taper",
        "unit": "—",
        "desc": "Dimensionless axial coordinate running from 0 at Node 0 to 1 at Node 1; simplifies polynomial integration of shape functions and taper.",
        "ideal": "0 ≤ ξ ≤ 1, d/dz = (1/L) d/dξ",
        "code": "normalized axial coord"
    },
    "sym-odl": {
        "sym": "d_ol",
        "cat": "Geometry & Taper",
        "unit": "m",
        "desc": "Outer diameter of the shaft element at the left node (Node 0, ξ = 0).",
        "ideal": "Cylinder: d_ol = d_or = d_o",
        "code": "self.odl (shaft_element.py:194)"
    },
    "sym-odr": {
        "sym": "d_or",
        "cat": "Geometry & Taper",
        "unit": "m",
        "desc": "Outer diameter of the shaft element at the right node (Node 1, ξ = 1); defaults to odl for a cylinder.",
        "ideal": "Taper ratio: d_or / d_ol",
        "code": "self.odr (shaft_element.py:196)"
    },
    "sym-idl": {
        "sym": "d_il",
        "cat": "Geometry & Taper",
        "unit": "m",
        "desc": "Inner (bore) diameter of the shaft element at the left node (0 for a solid shaft).",
        "ideal": "Solid shaft: d_il = 0",
        "code": "self.idl (shaft_element.py:193)"
    },
    "sym-idr": {
        "sym": "d_ir",
        "cat": "Geometry & Taper",
        "unit": "m",
        "desc": "Inner (bore) diameter of the shaft element at the right node; defaults to idl.",
        "ideal": "Solid shaft: d_ir = 0",
        "code": "self.idr (shaft_element.py:195)"
    },
    "sym-rdiam": {
        "sym": "r = d_i / d_o",
        "cat": "Geometry & Taper",
        "unit": "—",
        "desc": "Mean bore-to-outer diameter ratio used to compute the Timoshenko shear correction factor κ.",
        "ideal": "Solid shaft: r = 0; thin tube: r → 1",
        "code": "r = ((idl+idr)/2)/((odl+odr)/2) (shaft_element.py:276)"
    },
    "sym-area": {
        "sym": "A(ξ), A",
        "cat": "Geometry & Taper",
        "unit": "m²",
        "desc": "Cross-sectional area along the element A(ξ) = A_l(1 + a₁ξ + b₁ξ²); scalar self.A evaluates A at mid-element ξ = 0.5.",
        "ideal": "Cylinder: A = π(d_o² − d_i²)/4",
        "code": "self.A (shaft_element.py:242)"
    },
    "sym-al": {
        "sym": "A_l",
        "cat": "Geometry & Taper",
        "unit": "m²",
        "desc": "Cross-sectional area at the left end (Node 0, ξ = 0); reference area factoring out of conical mass and shear stiffness integrals.",
        "ideal": "π(d_ol² − d_il²)/4",
        "code": "self.A_l (shaft_element.py:203)"
    },
    "sym-ar": {
        "sym": "A_r",
        "cat": "Geometry & Taper",
        "unit": "m²",
        "desc": "Cross-sectional area at the right end (Node 1, ξ = 1).",
        "ideal": "π(d_or² − d_ir²)/4",
        "code": "self.A_r (shaft_element.py:204)"
    },
    "sym-ae": {
        "sym": "A_e = (A_l + A_r) / 2",
        "cat": "Geometry & Taper",
        "unit": "m²",
        "desc": "End-averaged cross-sectional area used in the consistent axial bar mass M_am and axial stiffness K_am.",
        "ideal": "Cylinder: A_e = A",
        "code": "Ae (shaft_element.py:673, 880)"
    },
    "sym-ie": {
        "sym": "I(ξ), I_e",
        "cat": "Geometry & Taper",
        "unit": "m⁴",
        "desc": "Transverse second moment of area about the neutral plane; self.Ie evaluates I(ξ) at mid-element ξ = 0.5 for Φ and sld.",
        "ideal": "Cylinder: I = π(d_o⁴ − d_i⁴)/64",
        "code": "self.Ie (shaft_element.py:246)"
    },
    "sym-iel": {
        "sym": "I_l",
        "cat": "Geometry & Taper",
        "unit": "m⁴",
        "desc": "Transverse second moment of area at the left end (Node 0); reference inertia factoring out of rotary mass M_r, bending K₁, and gyroscopic G.",
        "ideal": "π(d_ol⁴ − d_il⁴)/64",
        "code": "self.Ie_l (shaft_element.py:210)"
    },
    "sym-ier": {
        "sym": "I_r",
        "cat": "Geometry & Taper",
        "unit": "m⁴",
        "desc": "Transverse second moment of area at the right end (Node 1).",
        "ideal": "π(d_or⁴ − d_ir⁴)/64",
        "code": "self.Ie_r (shaft_element.py:211)"
    },
    "sym-je": {
        "sym": "J, J_e = 2 I",
        "cat": "Geometry & Taper",
        "unit": "m⁴",
        "desc": "Polar second moment of area of a circular cross-section (J = 2I); drives torsional inertia/stiffness and gyroscopic coupling.",
        "ideal": "Circular section: J = π(d_o⁴ − d_i⁴)/32",
        "code": "Je = 2*(Ie_l + Ie_r)/2 (shaft_element.py:693, 900)"
    },
    "sym-taper": {
        "sym": "a₁, b₁, a₂, b₂, γ, δ",
        "cat": "Geometry & Taper",
        "unit": "—",
        "desc": "Genta & Gugliotta (1988) dimensionless conical taper polynomial coefficients for A(ξ)/A_l (a₁, b₁) and I(ξ)/I_l (a₂, b₂, γ, δ).",
        "ideal": "Uniform cylinder: all six = 0",
        "code": "self.a1..self.delta (shaft_element.py:226–238)"
    },
    "sym-sld": {
        "sym": "sld = G_s A L² / (E I_e)",
        "cat": "Geometry & Taper",
        "unit": "—",
        "desc": "Beam slenderness ratio; rotor.plot_rotor(check_sld=True) flags elements with sld < 1.6 in yellow as overly stubby (disk-like).",
        "ideal": "sld = 12 / (κ Φ)",
        "code": "self.slenderness_ratio (shaft_element.py:260–261)"
    },
    "sym-rho": {
        "sym": "ρ",
        "cat": "Material & Shear",
        "unit": "kg/m³",
        "desc": "Shaft material mass density (e.g., 7810 kg/m³ for ROSS default steel).",
        "ideal": "Steel: 7810 kg/m³",
        "code": "self.material.rho"
    },
    "sym-emod": {
        "sym": "E",
        "cat": "Material & Shear",
        "unit": "Pa",
        "desc": "Young's elastic modulus governing bending stiffness E I and axial stiffness E A.",
        "ideal": "Steel: 211 GPa",
        "code": "self.material.E"
    },
    "sym-gs": {
        "sym": "G_s",
        "cat": "Material & Shear",
        "unit": "Pa",
        "desc": "Elastic shear modulus governing transverse shear stiffness κ G_s A and torsional stiffness G_s J.",
        "ideal": "Isotropic: G_s = E / [2(1 + ν)]",
        "code": "self.material.G_s"
    },
    "sym-nu": {
        "sym": "ν",
        "cat": "Material & Shear",
        "unit": "—",
        "desc": "Material Poisson's ratio entering Cowper's and Hutchinson's shear correction factors κ.",
        "ideal": "Steel: ν ≈ 0.30",
        "code": "self.material.Poisson"
    },
    "sym-kappa": {
        "sym": "κ",
        "cat": "Material & Shear",
        "unit": "—",
        "desc": "Timoshenko shear correction factor accounting for non-uniform shear stress across the circular cross-section.",
        "ideal": "Solid steel (Cowper): κ ≈ 0.886",
        "code": "self.kappa (shaft_element.py:283–295)"
    },
    "sym-phi": {
        "sym": "Φ = 12 E I_e / (κ G_s A L²)",
        "cat": "Material & Shear",
        "unit": "—",
        "desc": "Dimensionless ratio of transverse shear flexibility to bending flexibility; set to 0 when shear_effects=False (Euler–Bernoulli limit).",
        "ideal": "Euler–Bernoulli: Φ = 0",
        "code": "self.phi (shaft_element.py:303–307)"
    },
    "sym-qe": {
        "sym": "q_e",
        "cat": "Kinematics & DOFs",
        "unit": "m, rad",
        "desc": "12×1 local element generalized coordinate vector ordered [x₀, y₀, z₀, α₀, β₀, θ₀, x₁, y₁, z₁, α₁, β₁, θ₁]ᵀ.",
        "ideal": "6 DOFs per node × 2 nodes",
        "code": "dof_mapping() (shaft_element.py:474–513)"
    },
    "sym-qxz": {
        "sym": "q_xz = [x₀, β₀, x₁, β₁]ᵀ",
        "cat": "Kinematics & DOFs",
        "unit": "m, rad",
        "desc": "4×1 bending coordinate vector in the horizontal xz-plane, mapping to local indices [0, 4, 6, 10].",
        "ideal": "Uncoupled from yz at Ω = 0, T_q = 0",
        "code": "indices [0, 4, 6, 10]"
    },
    "sym-ux": {
        "sym": "u_x, x₀, x₁",
        "cat": "Kinematics & DOFs",
        "unit": "m",
        "desc": "Horizontal transverse displacement along +x; nodal values x₀, x₁ occupy local DOF indices 0 and 6.",
        "ideal": "u_x(ξ) = ψ(ξ) · q_xz",
        "code": "dof_mapping()['x_0', 'x_1'] (lines 501, 507)"
    },
    "sym-uy": {
        "sym": "u_y, y₀, y₁",
        "cat": "Kinematics & DOFs",
        "unit": "m",
        "desc": "Vertical transverse displacement along +y; nodal values y₀, y₁ occupy local DOF indices 1 and 7.",
        "ideal": "Coupled with α in yz-bending",
        "code": "dof_mapping()['y_0', 'y_1'] (lines 502, 508)"
    },
    "sym-uz": {
        "sym": "u_z, z₀, z₁",
        "cat": "Kinematics & DOFs",
        "unit": "m",
        "desc": "Axial displacement along the spin axis +z; nodal values z₀, z₁ occupy local DOF indices 2 and 8.",
        "ideal": "Linear bar: u_z(ξ) = (1−ξ)z₀ + ξ z₁",
        "code": "dof_mapping()['z_0', 'z_1'] (lines 503, 509)"
    },
    "sym-alpha": {
        "sym": "α, α₀, α₁",
        "cat": "Kinematics & DOFs",
        "unit": "rad",
        "desc": "Cross-section bending rotation about +x (yz-plane; right-hand rule gives α ≈ −∂y/∂z). Distinct from Rayleigh mass damping factor α_d.",
        "ideal": "Euler–Bernoulli: α = −∂u_y/∂z",
        "code": "dof_mapping()['alpha_0', 'alpha_1'] (lines 504, 510)"
    },
    "sym-beta": {
        "sym": "β, β₀, β₁",
        "cat": "Kinematics & DOFs",
        "unit": "rad",
        "desc": "Cross-section bending rotation about +y (xz-plane; right-hand rule gives β ≈ +∂x/∂z). Distinct from Rayleigh stiffness damping factor β_d.",
        "ideal": "Euler–Bernoulli: β = +∂u_x/∂z",
        "code": "dof_mapping()['beta_0', 'beta_1'] (lines 505, 511)"
    },
    "sym-theta": {
        "sym": "θ, θ₀, θ₁",
        "cat": "Kinematics & DOFs",
        "unit": "rad",
        "desc": "Torsional twist angle about the spin axis +z; nodal values θ₀, θ₁ occupy local DOF indices 5 and 11.",
        "ideal": "Linear bar: θ(ξ) = (1−ξ)θ₀ + ξ θ₁",
        "code": "dof_mapping()['theta_0', 'theta_1'] (lines 506, 512)"
    },
    "sym-gamxz": {
        "sym": "γ_xz = ∂u_x/∂z − β",
        "cat": "Kinematics & DOFs",
        "unit": "rad",
        "desc": "Transverse shear angle in the xz-plane between the deformed centerline normal and the rotated cross-section.",
        "ideal": "Euler–Bernoulli: γ_xz = 0",
        "code": "shear strain in U_shear"
    },
    "sym-gamyz": {
        "sym": "γ_yz = ∂u_y/∂z + α",
        "cat": "Kinematics & DOFs",
        "unit": "rad",
        "desc": "Transverse shear angle in the yz-plane (positive sign on α comes from α ≈ −∂u_y/∂z).",
        "ideal": "Euler–Bernoulli: γ_yz = 0",
        "code": "shear strain in U_shear"
    },
    "sym-omega": {
        "sym": "Ω",
        "cat": "Kinematics & DOFs",
        "unit": "rad/s",
        "desc": "Rotor spin speed about the +z axis; scales the skew-symmetric gyroscopic matrix Ω G_e to split forward and backward whirl modes.",
        "ideal": "At Ω = 0: forward = backward whirl",
        "code": "speed (Rotor.run_modal / run_campbell)"
    },
    "sym-vforce": {
        "sym": "V",
        "cat": "Kinematics & DOFs",
        "unit": "N",
        "desc": "Internal transverse shear force V = κ G_s A (du_x/dz − β); constant along an element with no interior distributed load.",
        "ideal": "dV/dz = 0 inside unloaded element",
        "code": "static equilibrium step 1"
    },
    "sym-bmom": {
        "sym": "M",
        "cat": "Kinematics & DOFs",
        "unit": "N·m",
        "desc": "Internal bending moment M = E I (dβ/dz); varies linearly along an unloaded element (dM/dz = V).",
        "ideal": "d²M/dz² = 0 → β(ξ) is quadratic",
        "code": "static equilibrium step 1"
    },
    "sym-psi": {
        "sym": "ψ(ξ) = [ψ₁, ψ₂, ψ₃, ψ₄]",
        "cat": "Shape Functions",
        "unit": "—, m",
        "desc": "Timoshenko transverse deflection shape functions; blend cubic Hermite bending (1/(1+Φ)) with linear shear interpolation (Φ/(1+Φ)).",
        "ideal": "Φ = 0: standard Hermite cubics",
        "code": "integrated analytically in M(), K()"
    },
    "sym-varphi": {
        "sym": "φ(ξ) = [φ₁, φ₂, φ₃, φ₄]",
        "cat": "Shape Functions",
        "unit": "1/m, —",
        "desc": "Timoshenko cross-section rotation shape functions (quadratic in ξ); used to integrate rotary inertia M_r, bending stiffness K₁, and gyroscopic G.",
        "ideal": "Φ = 0: φ_k(ξ) = (1/L) dψ_k/dξ",
        "code": "integrated analytically in Mr, K1, G()"
    },
    "sym-na": {
        "sym": "N_a(ξ) = [1 − ξ, ξ]",
        "cat": "Shape Functions",
        "unit": "—",
        "desc": "Linear 1-D Lagrange shape functions interpolating axial displacement u_z(ξ) and torsional twist θ(ξ).",
        "ideal": "Gives (1/6)[2, 1; 1, 2] mass & [1, −1; −1, 1] stiffness",
        "code": "Mam, Mts, Kam, Kts (lines 675–710, 882–917)"
    },
    "sym-mass": {
        "sym": "m = ρ V",
        "cat": "Energies & Matrices",
        "unit": "kg",
        "desc": "Exact total mass of the hollow conical frustum element; recovered identically by rigid-body translation vᵀ M v = m.",
        "ideal": "Cylinder: m = ρ A L",
        "code": "self.m (shaft_element.py:217)"
    },
    "sym-tkin": {
        "sym": "T",
        "cat": "Energies & Matrices",
        "unit": "J",
        "desc": "Total kinetic energy of the spinning element: translation + axial + rotary inertia + torsion + gyroscopic coupling.",
        "ideal": "T = ½ q̇ᵀ M_e q̇ − Ω (gyro term)",
        "code": "Lagrange input → M(), G()"
    },
    "sym-upot": {
        "sym": "U",
        "cat": "Energies & Matrices",
        "unit": "J",
        "desc": "Total elastic strain and axial-preload potential energy: bending + transverse shear + axial + torsion + geometric preload.",
        "ideal": "U = ½ qᵀ K_e q",
        "code": "Lagrange input → K()"
    },
    "sym-fa": {
        "sym": "F_a",
        "cat": "Energies & Matrices",
        "unit": "N",
        "desc": "Static axial preload force; positive tension stiffens lateral bending via K_af, while compression (F_a < 0) softens toward buckling.",
        "ideal": "Default: F_a = 0",
        "code": "self.axial_force (shaft_element.py:180, 872)"
    },
    "sym-torq": {
        "sym": "T_q",
        "cat": "Energies & Matrices",
        "unit": "N·m",
        "desc": "Applied static shaft torque multiplying Ktq() to couple lateral bending in the xz and yz planes.",
        "ideal": "Default: T_q = 0",
        "code": "self.torque, Ktq() (shaft_element.py:714–742, 877)"
    },
    "sym-mmat": {
        "sym": "M_e (M_t, M_r, M_am, M_ts)",
        "cat": "Energies & Matrices",
        "unit": "kg, kg·m, kg·m²",
        "desc": "12×12 symmetric consistent element mass matrix summing translational M_t, optional rotary inertia M_r, axial M_am, and torsional M_ts.",
        "ideal": "Symmetric positive definite",
        "code": "ShaftElement.M() (shaft_element.py:515–712)"
    },
    "sym-kmat": {
        "sym": "K_e (K₁, K₂, K_af, K_tq, K_am, K_ts)",
        "cat": "Energies & Matrices",
        "unit": "N/m, N, N·m",
        "desc": "12×12 symmetric element stiffness matrix combining bending, shear, axial preload, torque, axial bar, and torsional stiffness.",
        "ideal": "DualDiameterShaftElement delegates K() to *_k geometry",
        "code": "ShaftElement.K() (shaft_element.py:744–919)"
    },
    "sym-kst": {
        "sym": "K_st",
        "cat": "Energies & Matrices",
        "unit": "kg·m²",
        "desc": "Transient angular-acceleration stiffness matrix multiplied by dΩ/dt during run-up and coast-down time-response analyses.",
        "ideal": "Assembled into Rotor.Ksdt0",
        "code": "ShaftElement.Kst() (shaft_element.py:921–960)"
    },
    "sym-gmat": {
        "sym": "G_e",
        "cat": "Energies & Matrices",
        "unit": "kg, kg·m, kg·m²",
        "desc": "12×12 skew-symmetric gyroscopic matrix (Gᵀ = −G) built from the exact six rotary-inertia scalars × 2 (since J = 2I).",
        "ideal": "Zero when gyroscopic=False",
        "code": "ShaftElement.G() (shaft_element.py:991–1089)"
    },
    "sym-cmat": {
        "sym": "C_e",
        "cat": "Energies & Matrices",
        "unit": "N·s/m, N·s, N·m·s",
        "desc": "12×12 element Rayleigh proportional damping matrix α_d M_e + β_d K_e.",
        "ideal": "Zero when alpha = beta = 0",
        "code": "ShaftElement.C() (shaft_element.py:962–989)"
    },
    "sym-alphad": {
        "sym": "α_d",
        "cat": "Energies & Matrices",
        "unit": "1/s",
        "desc": "Mass-proportional Rayleigh damping coefficient in C_e = α_d M_e + β_d K_e (distinct from yz-plane rotation DOF α).",
        "ideal": "Default: alpha = 0",
        "code": "self.alpha (shaft_element.py:199, 987)"
    },
    "sym-betad": {
        "sym": "β_d",
        "cat": "Energies & Matrices",
        "unit": "s",
        "desc": "Stiffness-proportional Rayleigh damping coefficient in C_e = α_d M_e + β_d K_e (distinct from xz-plane rotation DOF β).",
        "ideal": "Default: beta = 0",
        "code": "self.beta (shaft_element.py:200, 987)"
    },
    "sym-fvec": {
        "sym": "F_e, Q_e",
        "cat": "Energies & Matrices",
        "unit": "N, N·m",
        "desc": "12×1 generalized external nodal force and moment vector acting on the two end nodes of the element.",
        "ideal": "Unbalance, gravity, or bearing reaction loads",
        "code": "RHS of element EOM"
    }
};

  const TERM_DB = {
    "term-dof-vec": {
        "sym": "12-DOF element vector q_e",
        "unit": "m, rad",
        "desc": "Node 0 (indices 0..5) followed by Node 1 (indices 6..11); each node carries 3 translations (x, y, z) and 3 rotations (α, β, θ).",
        "code": "ShaftElement.dof_mapping() (lines 474–513)"
    },
    "term-kin-xz": {
        "sym": "xz-plane Timoshenko kinematics",
        "unit": "rad",
        "desc": "Centerline slope ∂u_x/∂z equals cross-section rotation β plus transverse shear angle γ_xz (positive sign by right-hand rule about +y).",
        "code": "Timoshenko xz kinematics"
    },
    "term-kin-yz": {
        "sym": "yz-plane Timoshenko kinematics",
        "unit": "rad",
        "desc": "Centerline slope ∂u_y/∂z equals −α plus shear angle γ_yz; the minus sign on α causes all yz translation–rotation entries to flip sign vs. xz.",
        "code": "Timoshenko yz kinematics"
    },
    "term-phi-def": {
        "sym": "Dimensionless shear parameter Φ",
        "unit": "—",
        "desc": "Scales inversely with L²: large for stubby or thin-walled hollow segments, zero when shear_effects=False (recovering Euler–Bernoulli).",
        "code": "self.phi (shaft_element.py:303)"
    },
    "term-sld": {
        "sym": "Beam slenderness ratio sld",
        "unit": "—",
        "desc": "Measures how beam-like vs. disk-like the shaft slice is; rotor.plot_rotor(check_sld=True) flags elements with sld < 1.6.",
        "code": "self.slenderness_ratio (shaft_element.py:260)"
    },
    "term-kappa-cowper": {
        "sym": "Cowper (1966) hollow-cylinder shear factor",
        "unit": "—",
        "desc": "Default shear correction factor in ROSS (κ ≈ 0.886 for solid steel, dropping toward 0.53 for thin-walled tubes as r → 1).",
        "code": "shear_method_calc='cowper' (lines 291–295)"
    },
    "term-kappa-hutch": {
        "sym": "Hutchinson (2001) hollow-cylinder shear factor",
        "unit": "—",
        "desc": "Alternative exact elasticity shear factor (smaller than Cowper, giving slightly higher Φ and softer bending on very stubby shafts).",
        "code": "shear_method_calc='hutchinson' (lines 283–286)"
    },
    "term-taper-a": {
        "sym": "Conical area polynomial A(ξ)",
        "unit": "m²",
        "desc": "Exact quadratic variation of cross-sectional area along a linearly tapered hollow cone; reduces to A_l when a₁ = b₁ = 0.",
        "code": "a1, b1, self.A (shaft_element.py:226, 228, 242)"
    },
    "term-taper-i": {
        "sym": "Conical inertia polynomial I(ξ)",
        "unit": "m⁴",
        "desc": "Exact quartic variation of transverse second moment of area along a hollow cone; integrated analytically in M_r, K₁, and G.",
        "code": "a2, b2, gama, delta, self.Ie (lines 227–246)"
    },
    "term-sf-u": {
        "sym": "Deflection superposition u_x(ξ) = ψ(ξ) q_xz",
        "unit": "m",
        "desc": "Interpolates continuous centerline deflection anywhere inside the element from the 4 end-node bending DOFs.",
        "code": "Timoshenko bending interpolation"
    },
    "term-sf-beta": {
        "sym": "Rotation superposition β(ξ) = φ(ξ) q_xz",
        "unit": "rad",
        "desc": "Interpolates cross-section tilt β(ξ) independently of centerline slope u_x'(ξ) whenever Φ > 0.",
        "code": "Timoshenko rotation interpolation"
    },
    "term-sf-ode": {
        "sym": "Unloaded static Timoshenko beam ODEs",
        "unit": "N, N/m",
        "desc": "Zero distributed load implies constant shear V and linear bending moment M, forcing β(ξ) to be quadratic and u_x(ξ) cubic.",
        "code": "Friswell et al. (2010) Sec. 5.4"
    },
    "term-sf-poly": {
        "sym": "Shear-coupled cubic deflection polynomial",
        "unit": "m",
        "desc": "Integrating du_x/dξ = L(β + (Φ/6) c₂) links the cubic deflection directly to the quadratic rotation via Φ.",
        "code": "Derivation step 2"
    },
    "term-sf-psi": {
        "sym": "Timoshenko deflection shape functions ψ₁..ψ₄",
        "unit": "—, m",
        "desc": "Convex combination of Euler–Bernoulli Hermite cubics (weight 1/(1+Φ)) and linear shear deformation (weight Φ/(1+Φ)).",
        "code": "psiVec() in Figure 2 & 3"
    },
    "term-sf-varphi": {
        "sym": "Timoshenko rotation shape functions φ₁..φ₄",
        "unit": "1/m, —",
        "desc": "Quadratic cross-section tilt shapes matching unit end displacements and rotations; shrink toward linear slope as Φ → ∞.",
        "code": "varphiVec() in Figure 2"
    },
    "term-sf-axtor": {
        "sym": "Linear Lagrange axial & torsional shapes",
        "unit": "m, rad",
        "desc": "Exact solutions of EA u_z'' = 0 and G_s J θ'' = 0 with constant end-averaged properties A_e and J_e.",
        "code": "Mam, Mts, Kam, Kts (lines 672–710, 879–917)"
    },
    "term-axial-ke": {
        "sym": "Continuous axial bar kinetic energy",
        "unit": "J",
        "desc": "Integrates ½ ρ A_e u̇_z(ξ)² along the element rather than lumping 50% at each node.",
        "code": "Mam derivation"
    },
    "term-mam-block": {
        "sym": "Consistent 2×2 axial bar mass matrix M_am",
        "unit": "kg",
        "desc": "Diagonal entry is (2/6)m = 33.3% and off-diagonal coupling is (1/6)m = 16.7%, summing to 50% per node (100% rigid-body mass).",
        "code": "Mam (shaft_element.py:675–688)"
    },
    "term-mt-integral": {
        "sym": "Consistent translational bending mass integral",
        "unit": "kg, kg·m, kg·m²",
        "desc": "Shape-function overlap weighted by conical mass per unit length ρ A(ξ); gives 156/420 and 54/420 for a uniform Euler–Bernoulli beam.",
        "code": "M() translational block (lines 554–613)"
    },
    "term-ke-trans": {
        "sym": "Translational + axial kinetic energy",
        "unit": "J",
        "desc": "Kinetic energy of centerline motion (u̇_x, u̇_y, u̇_z), producing M_t and M_am.",
        "code": "M() lines 554–613, 672–690"
    },
    "term-ke-rot": {
        "sym": "Rotary-inertia kinetic energy",
        "unit": "J",
        "desc": "Rotational kinetic energy of pitching/yawing cross-sections (α̇, β̇), producing M_r (controlled by rotary_inertia=True).",
        "code": "Mr (shaft_element.py:616–670)"
    },
    "term-ke-torsion": {
        "sym": "Torsional kinetic energy",
        "unit": "J",
        "desc": "Rotational kinetic energy of elastic twist θ̇ about the spin axis, producing M_ts.",
        "code": "Mts (shaft_element.py:693–710)"
    },
    "term-ke-gyro": {
        "sym": "Gyroscopic coupling kinetic energy",
        "unit": "J",
        "desc": "Coriolis/gyroscopic cross-term −Ω ∫ ρ J β̇ α dz arising from spinning angular momentum Ω J; Lagrange produces skew-symmetric Ω G_e q̇_e.",
        "code": "ShaftElement.G() (lines 1018–1089)"
    },
    "term-pe-bend": {
        "sym": "Flexural bending strain energy",
        "unit": "J",
        "desc": "Elastic energy stored in cross-section curvature (β'² + α'²), producing bending stiffness K₁.",
        "code": "K1 (shaft_element.py:781–833)"
    },
    "term-pe-shear": {
        "sym": "Transverse shear strain energy",
        "unit": "J",
        "desc": "Elastic energy stored in shear angles γ_xz = u_x' − β and γ_yz = u_y' + α, producing shear stiffness K₂.",
        "code": "K2 (shaft_element.py:835–851)"
    },
    "term-pe-axtor": {
        "sym": "Axial & torsional strain energy",
        "unit": "J",
        "desc": "Elastic extension and twist energy producing bar stiffness blocks K_am and K_ts.",
        "code": "Kam, Kts (shaft_element.py:879–917)"
    },
    "term-pe-preload": {
        "sym": "Axial preload geometric potential",
        "unit": "J",
        "desc": "Second-order foreshortening work under static axial force F_a, producing geometric stiffness K_af.",
        "code": "Kaf (shaft_element.py:853–874)"
    },
    "term-lagrange": {
        "sym": "Euler–Lagrange equations of motion",
        "unit": "N, N·m",
        "desc": "Differentiating T and U with respect to nodal coordinates q_e and velocities q̇_e generates every element matrix automatically.",
        "code": "M(), K(), G(), C()"
    },
    "term-eom-inertia": {
        "sym": "Inertial force M_e q̈_e",
        "unit": "N, N·m",
        "desc": "Consistent translational, rotary, axial, and torsional inertia resisting nodal acceleration.",
        "code": "ShaftElement.M() (lines 515–712)"
    },
    "term-eom-vel": {
        "sym": "Gyroscopic & damping force (Ω G_e + C_e) q̇_e",
        "unit": "N, N·m",
        "desc": "Conservative skew-symmetric gyroscopic cross-coupling Ω G_e plus dissipative proportional damping C_e.",
        "code": "G() & C() (lines 962–1089)"
    },
    "term-eom-stiff": {
        "sym": "Elastic & geometric restoring force K_e q_e",
        "unit": "N, N·m",
        "desc": "Bending, shear, axial preload, static torque, axial, and torsional restoring forces.",
        "code": "ShaftElement.K() (lines 744–919)"
    },
    "term-k-block": {
        "sym": "Cylindrical Timoshenko bending+shear stiffness K_xz",
        "unit": "N/m, N, N·m",
        "desc": "Notice the 1/(1+Φ) softening factor: as Φ grows on stubby shafts, lateral stiffness drops below the Euler–Bernoulli value 12EI/L³.",
        "code": "K1 + K2 (shaft_element.py:781–851)"
    },
    "term-mt-block": {
        "sym": "Cylindrical translational mass block M_t,xz",
        "unit": "kg, kg·m, kg·m²",
        "desc": "Consistent mass for horizontal bending; reduces to (ρAL/420)[156, 22L, 54, −13L; ...] when Φ = 0.",
        "code": "M() translational (shaft_element.py:554–613)"
    },
    "term-mr-block": {
        "sym": "Cylindrical rotary inertia mass block M_r,xz",
        "unit": "kg, kg·m, kg·m²",
        "desc": "Adds rotational inertia of pitching cross-sections; omitted when rotary_inertia=False.",
        "code": "Mr (shaft_element.py:616–670)"
    },
    "term-g-block": {
        "sym": "Skew-symmetric gyroscopic coupling block G_xz,yz",
        "unit": "kg, kg·m, kg·m²",
        "desc": "Reuses the exact rotary-inertia scalars × 2 (J = 2I) across x↔y and α↔β with opposite signs (Gᵀ = −G), splitting forward and backward whirl.",
        "code": "ShaftElement.G() (lines 1027–1084)"
    },
    "term-c-rayleigh": {
        "sym": "Rayleigh proportional damping C_e = α_d M_e + β_d K_e",
        "unit": "N·s/m, N·s, N·m·s",
        "desc": "Linear combination of mass and stiffness matrices; overridden if global proportional damping is set on Rotor.",
        "code": "ShaftElement.C() (shaft_element.py:987)"
    },
    "term-kaf-block": {
        "sym": "Axial preload geometric stiffness K_af,xz",
        "unit": "N/m, N, N·m",
        "desc": "Proportional to F_a / [30 L (1+Φ)²]; positive tension stiffens bending, compression softens it.",
        "code": "Kaf (shaft_element.py:854–874)"
    }
};

  // =========================================================================
  // Verbatim Source Slices for Right-Side Code Inspector (CODE_DB)
  // =========================================================================
  const CODE_DB = {
    "dof-mapping": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:21-38, 474-513", "shortBadge": "12-DOF layout", "symbol": "ShaftElement & dof_mapping()", "eqLabel": "Sec. 1 · 12-DOF Coordinate Vector", "eqAnchor": "#eq-dof-vector", "summary": "Defines the 2-node, 12-DOF local coordinate ordering [x0, y0, z0, alpha0, beta0, theta0, x1, y1, z1, alpha1, beta1, theta1] used by every element matrix and global assembly.", "hunks": [{"label": "ShaftElement class header & DOF convention", "start": 21, "focus": [31, 32, 33, 34, 35, 36, 37, 38], "folds": [], "code": "class ShaftElement(Element):\n    r\"\"\"A shaft element with 12 degrees of freedom.\n\n    This class will create a shaft element that may take into\n    account shear, rotary inertia and gyroscopic effects. The object can be\n    cylindrical or conical and the formulation is based on :cite:`genta1988conical`\n    The matrices will be defined considering the following local\n    coordinate vector:\n\n    .. math::\n\n        [x_0, y_0, z_0, \\alpha_0, \\beta_0, \\theta_0, x_1, y_1, z_1, \\alpha_1, \\beta_1, \\theta_1]^T\n    Where :math:`\\x_0` and :math:`\\x_1` correspond to horizontal translation,\n    :math:`\\y_0` and :math:`\\y_1` correspond to vertical translation,\n    :math:`\\z_0` and :math:`\\z_1` correspond to axial translation,\n    :math:`\\alpha_0` and :math:`\\alpha_1` correspond to bending on the yz plane,\n    :math:`\\beta_0` and :math:`\\beta_1` correspond to bending on the xz plane\n    and :math:`\\theta_0` and :math:`\\theta_1` correspond to torsion around z axis."}, {"label": "dof_mapping() — local index dict (0..11)", "start": 474, "focus": [500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512], "folds": [{"start": 475, "end": 499, "label": "dof_mapping() docstring & example"}], "code": "    def dof_mapping(self):\n        \"\"\"Degrees of freedom mapping.\n\n        Returns a dictionary with a mapping between degree of freedom and its index.\n\n        The available keys corresponding to the degrees of freedom are as follows:\n        x_0 - horizontal translation\n        y_0 - vertical translation\n        z_0 - axial translation\n        alpha_0 - rotation around horizontal\n        beta_0  - rotation around vertical\n        theta_0 - torsion around axial\n\n        Returns\n        -------\n        dof_mapping : dict\n            A dictionary containing the degrees of freedom and their indexes.\n\n        Examples\n        --------\n        >>> from ross.materials import steel\n        >>> sh = ShaftElement(L=0.5, idl=0.05, odl=0.1, material=steel,\n        ...                   rotary_inertia=True, shear_effects=True)\n        >>> sh.dof_mapping()[\"x_0\"]\n        0\n        \"\"\"\n        return dict(\n            x_0=0,\n            y_0=1,\n            z_0=2,\n            alpha_0=3,\n            beta_0=4,\n            theta_0=5,\n            x_1=6,\n            y_1=7,\n            z_1=8,\n            alpha_1=9,\n            beta_1=10,\n            theta_1=11,\n        )"}], "lineLinks": {"sym-qe": [32, 500], "sym-ux": [33, 501, 507], "sym-uy": [34, 502, 508], "sym-uz": [35, 503, 509], "sym-alpha": [36, 504, 510], "sym-beta": [37, 505, 511], "sym-theta": [38, 506, 512], "term-dof-vec": [32, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512]}, "lineNotes": {"32": ["term-dof-vec", "local coordinate vector q_e (12 DOFs)"], "501": ["sym-ux", "Node 0 translations (x₀, y₀, z₀) → indices 0..2"], "504": ["sym-alpha", "Node 0 rotations (α₀, β₀, θ₀) → indices 3..5"], "507": ["sym-ux", "Node 1 DOFs mirror Node 0 at indices 6..11"]}},
    "taper-geometry": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:201-269", "shortBadge": "conical taper", "symbol": "ShaftElement.__init__ (taper, A, Ie, m, sld)", "eqLabel": "Sec. 2 · Conical Taper & Cross-Section", "eqAnchor": "#eq-taper-poly", "summary": "Evaluates end-section areas and inertias, exact frustum volume and mass, Genta-Gugliotta taper polynomial coefficients (a1, b1, a2, b2, gama, delta), mid-element (A, Ie), center of gravity, and slenderness ratio.", "hunks": [{"label": "Conical frustum geometry, taper coefficients & slenderness", "start": 201, "focus": [203, 210, 216, 217, 226, 227, 228, 229, 230, 231, 242, 246, 256, 260], "folds": [{"start": 263, "end": 269, "label": "polar mass moment of inertia Im"}], "code": "\n        # A_l = cross section area from the left side of the element\n        # A_r = cross section area from the right side of the element\n        A_l = np.pi * (odl**2 - idl**2) / 4\n        A_r = np.pi * (odr**2 - idr**2) / 4\n        self.A_l = A_l\n        self.A_r = A_r\n\n        # Second moment of area of the cross section from the left side\n        # of the element\n        Ie_l = np.pi * (odl**4 - idl**4) / 64\n        Ie_r = np.pi * (odr**4 - idr**4) / 64\n        self.Ie_l = Ie_l\n        self.Ie_r = Ie_r\n\n        outer = self.odl**2 + self.odl * self.odr + self.odr**2\n        inner = self.idl**2 + self.idl * self.idr + self.idr**2\n        self.volume = np.pi * (self.L / 12) * (outer - inner)\n        self.m = self.material.rho * self.volume\n\n        roj = odl / 2\n        rij = idl / 2\n        rok = odr / 2\n        rik = idr / 2\n\n        # geometrical coefficients\n        delta_ro = rok - roj\n        delta_ri = rik - rij\n        a1 = 2 * np.pi * (roj * delta_ro - rij * delta_ri) / A_l\n        a2 = np.pi * (roj**3 * delta_ro - rij**3 * delta_ri) / Ie_l\n        b1 = np.pi * (delta_ro**2 - delta_ri**2) / A_l\n        b2 = 3 * np.pi * (roj**2 * delta_ro**2 - rij**2 * delta_ri**2) / (2 * Ie_l)\n        gama = np.pi * (roj * delta_ro**3 - rij * delta_ri**3) / Ie_l\n        delta = np.pi * (delta_ro**4 - delta_ri**4) / (4 * Ie_l)\n\n        self.a1 = a1\n        self.a2 = a2\n        self.b1 = b1\n        self.b2 = b2\n        self.gama = gama\n        self.delta = delta\n\n        # the area is calculated from the cross section located in the middle\n        # of the element\n        self.A = A_l * (1 + a1 * 0.5 + b1 * 0.5**2)\n\n        # Ie is the second moment of area of the cross section - located in\n        # the middle of the element - about the neutral plane\n        Ie = Ie_l * (1 + a2 * 0.5 + b2 * 0.5**2 + gama * 0.5**3 + delta * 0.5**4)\n        self.Ie = Ie\n\n        phi = 0\n\n        # geometric center\n        c1 = roj**2 + 2 * roj * rok + 3 * rok**2 - rij**2 - 2 * rij * rik - 3 * rik**2\n        c2 = (roj**2 + roj * rok + rok**2) - (rij**2 + rij * rik + rik**2)\n        self.beam_cg = L * c1 / (4 * c2)\n        self.axial_cg_pos = None\n\n        # Slenderness ratio of beam elements (G*A*L**2) / (E*I)\n        sld = (self.material.G_s * self.A * self.L**2) / (self.material.E * Ie)\n        self.slenderness_ratio = sld\n\n        # Moment of inertia\n        # fmt: off\n        self.Im = (\n            (np.pi * L * (self.m / self.volume) / 10) *\n            ((roj ** 4 + roj ** 3 * rok + roj ** 2 * rok ** 2 + roj * rok ** 3 + rok ** 4) -\n             (rij ** 4 + rij ** 3 * rik + rij ** 2 * rik ** 2 + rij * rik ** 3 + rik ** 4))"}], "lineLinks": {"sym-al": [203, 226, 228, 242], "sym-ar": [204], "sym-iel": [210, 227, 229, 230, 231, 246], "sym-ier": [211], "sym-mass": [217], "sym-rho": [217], "sym-l": [216, 256, 260], "sym-odl": [203, 210, 214, 219], "sym-odr": [204, 211, 214, 221], "sym-idl": [203, 210, 215, 220], "sym-idr": [204, 211, 215, 222], "sym-taper": [226, 227, 228, 229, 230, 231], "sym-area": [242, 260], "sym-ie": [246, 260], "sym-sld": [260, 261], "sym-gs": [260], "sym-emod": [260], "term-taper-a": [226, 228, 242], "term-taper-i": [227, 229, 230, 231, 246], "term-sld": [260]}, "lineNotes": {"203": ["sym-al", "left-end area A_l = π(d_ol² − d_il²)/4"], "216": ["sym-mass", "exact conical hollow frustum volume"], "226": ["term-taper-a", "area taper coefficients a₁, b₁"], "227": ["term-taper-i", "inertia taper coefficients a₂, b₂, γ, δ"], "242": ["sym-area", "mid-element cross-section A(ξ = 0.5)"], "246": ["sym-ie", "mid-element second moment I_e = I(ξ = 0.5)"], "260": ["term-sld", "slenderness ratio sld = G_s A L² / (E I_e)"]}},
    "shear-phi": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:271-308", "shortBadge": "κ & shear Φ", "symbol": "ShaftElement.__init__ (Cowper / Hutchinson κ & Φ)", "eqLabel": "Sec. 2 · Shear Factor κ & Parameter Φ", "eqAnchor": "#eq-shear-phi", "summary": "Computes Timoshenko shear correction factor kappa using Cowper (1966) or Hutchinson (2001) from diameter ratio r = d_i/d_o and Poisson's ratio nu, then evaluates phi = 12 E Ie / (G_s kappa A L^2).", "hunks": [{"label": "Cowper & Hutchinson κ and dimensionless shear Φ", "start": 271, "focus": [276, 277, 278, 283, 284, 285, 291, 292, 293, 303, 305, 307], "folds": [], "code": "        # fmt: on\n\n        # picking a method to calculate the shear coefficient\n        # List of available methods:\n        # hutchinson - kappa as per Hutchinson (2001)\n        # cowper - kappa as per Cowper (1996)\n        if shear_effects:\n            r = ((idl + idr) / 2) / ((odl + odr) / 2)\n            r2 = r * r\n            r12 = (1 + r2) ** 2\n            if shear_method_calc == \"hutchinson\":\n                # Shear coefficient (phi)\n                # kappa as per Hutchinson (2001)\n                # fmt: off\n                kappa = 6 * r12 * ((1 + self.material.Poisson) /\n                        ((r12 * (7 + 12 * self.material.Poisson + 4 * self.material.Poisson ** 2) +\n                        4 * r2 * (5 + 6 * self.material.Poisson + 2 * self.material.Poisson ** 2))))\n                # fmt: on\n            elif shear_method_calc == \"cowper\":\n                # kappa as per Cowper (1996)\n                # fmt: off\n                kappa = 6 * r12 * (\n                    (1 + self.material.Poisson)\n                    / (r12 * (7 + 6 * self.material.Poisson) + r2 * (20 + 12 * self.material.Poisson))\n                )\n                # fmt: on\n            else:\n                raise Warning(\n                    \"This method of calculating shear coefficients is not implemented. See guide for futher informations.\"\n                )\n\n            # fmt: off\n            phi = 12 * self.material.E * self.Ie / (self.material.G_s * kappa * self.A * L ** 2)\n            # fmt: on\n            self.kappa = kappa\n\n        self.phi = phi\n        self.dof_global_index = None"}], "lineLinks": {"sym-rdiam": [276, 277, 278], "sym-nu": [283, 284, 285, 292, 293], "sym-kappa": [283, 291, 303, 305], "sym-phi": [303, 307], "sym-emod": [303], "sym-ie": [303], "sym-gs": [303], "sym-area": [303], "sym-l": [303], "term-phi-def": [303], "term-kappa-cowper": [291, 292, 293, 294], "term-kappa-hutch": [283, 284, 285]}, "lineNotes": {"276": ["sym-rdiam", "mean bore-to-outer ratio r = d_i / d_o"], "283": ["term-kappa-hutch", "Hutchinson (2001) hollow-cylinder κ"], "291": ["term-kappa-cowper", "Cowper (1966) default hollow-cylinder κ"], "303": ["term-phi-def", "Φ = 12 E I_e / (κ G_s A L²) (0 when shear_effects=False)"]}},
    "mass-matrix": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:545-712", "shortBadge": "M() mass matrix", "symbol": "ShaftElement.M()", "eqLabel": "Sec. 4 & 6 · Consistent Mass Matrix M_e", "eqAnchor": "#eq-mass-blocks", "summary": "Assembles the 12×12 consistent element mass matrix from translational bending (m1..m10), optional rotary inertia Mr (m11..m16), consistent axial bar mass Mam, and torsional inertia Mts.", "hunks": [{"label": "M() — translational M_t (m1..m10) & rotary inertia M_r (m11..m16)", "start": 545, "focus": [554, 564, 599, 613, 616, 618, 655, 668, 670], "folds": [{"start": 559, "end": 597, "label": "conical translational scalars m2..m10"}, {"start": 619, "end": 653, "label": "conical rotary inertia scalars m12..m16"}], "code": "        delta = self.delta\n        gama = self.gama\n\n        m1 = (\n            (468 + 882 * phi + 420 * phi**2)\n            + a1 * (108 + 210 * phi + 105 * phi**2)\n            + b1 * (38 + 78 * phi + 42 * phi**2)\n        )\n        m2 = (\n            (66 + 115.5 * phi + 52.5 * phi**2)\n            + a1 * (21 + 40.5 * phi + 21 * phi**2)\n            + b1 * (8.5 + 18 * phi + 10.5 * phi**2)\n        ) * L\n        m3 = (\n            (162 + 378 * phi + 210 * phi**2)\n            + a1 * (81 + 189 * phi + 105 * phi**2)\n            + b1 * (46 + 111 * phi + 63 * phi**2)\n        )\n        m4 = (\n            (39 + 94.5 * phi + 52.5 * phi**2)\n            + a1 * (18 + 40.5 * phi + 21 * phi**2)\n            + b1 * (9.5 + 21 * phi + 10.5 * phi**2)\n        ) * L\n        m5 = (\n            (12 + 21 * phi + 10.5 * phi**2)\n            + a1 * (4.5 + 9 * phi + 5.25 * phi**2)\n            + b1 * (2 + 4.5 * phi + 3 * phi**2)\n        ) * L**2\n        m6 = (\n            (39 + 94.5 * phi + 52.5 * phi**2)\n            + a1 * (21 + 54 * phi + 31.5 * phi**2)\n            + b1 * (12.5 + 34.5 * phi + 21 * phi**2)\n        ) * L\n        m7 = (\n            (9 + 21 * phi + 10.5 * phi**2)\n            + a1 * (4.5 + 10.5 * phi + 5.25 * phi**2)\n            + b1 * (2.5 + 6 * phi + 3 * phi**2)\n        ) * L**2\n        m8 = (\n            (468 + 882 * phi + 420 * phi**2)\n            + a1 * (360 + 672 * phi + 315 * phi**2)\n            + b1 * (290 + 540 * phi + 252 * phi**2)\n        )\n        m9 = (\n            (66 + 115.5 * phi + 52.5 * phi**2)\n            + a1 * (45 + 75 * phi + 31.5 * phi**2)\n            + b1 * (32.5 + 52.5 * phi + 21 * phi**2)\n        ) * L\n        m10 = (\n            (12 + 21 * phi + 10.5 * phi**2)\n            + a1 * (7.5 + 12 * phi + 5.25 * phi**2)\n            + b1 * (5 + 7.5 * phi + 3 * phi**2)\n        ) * L**2\n\n        # fmt: off\n        M = np.array([\n            [ m1,   0, 0,   0,  m2, 0,  m3,   0, 0,   0, -m4, 0],\n            [  0,  m1, 0, -m2,   0, 0,   0,  m3, 0,  m4,   0, 0],\n            [  0,   0, 0,   0,   0, 0,   0,   0, 0,   0,   0, 0],\n            [  0, -m2, 0,  m5,   0, 0,   0, -m6, 0, -m7,   0, 0],\n            [ m2,   0, 0,   0,  m5, 0,  m6,   0, 0,   0, -m7, 0],\n            [  0,   0, 0,   0,   0, 0,   0,   0, 0,   0,   0, 0],\n            [ m3,   0, 0,   0,  m6, 0,  m8,   0, 0,   0, -m9, 0],\n            [  0,  m3, 0, -m6,   0, 0,   0,  m8, 0,  m9,   0, 0],\n            [  0,   0, 0,   0,   0, 0,   0,   0, 0,   0,   0, 0],\n            [  0,  m4, 0, -m7,   0, 0,   0,  m9, 0, m10,   0, 0],\n            [-m4,   0, 0,   0, -m7, 0, -m9,   0, 0,   0, m10, 0],\n            [  0,   0, 0,   0,   0, 0,   0,   0, 0,   0,   0, 0],\n        ]) * self.material.rho * self.A_l * L / (1260 * (1 + phi) ** 2)\n        # fmt: on\n\n        if self.rotary_inertia:\n            # fmt: off\n            m11 = 252 + 126 * a2 + 72 * b2 + 45 * gama + 30 * delta\n            m12 = (\n                21 - 105 * phi\n                + a2 * (21 - 42 * phi)\n                + b2 * (15 - 21 * phi)\n                + gama * (10.5 - 12 * phi)\n                + delta * (7.5 - 7.5 * phi)\n            ) * L\n            m13 = (\n                21 - 105 * phi\n                - 63 * a2 * phi\n                - b2 * (6 + 42 * phi)\n                - gama * (7.5 + 30 * phi)\n                - delta * (7.5 + 22.5 * phi)\n            ) * L\n            m14 = (\n                28 + 35 * phi + 70 * phi ** 2\n                + a2 * (7 - 7 * phi + 17.5 * phi ** 2)\n                + b2 * (4 - 7 * phi + 7 * phi ** 2)\n                + gama * (2.75 - 5 * phi + 3.5 * phi ** 2)\n                + delta * (2 - 3.5 * phi + 2 * phi ** 2)\n            ) * L ** 2\n            m15 = (\n                7 + 35 * phi - 35 * phi ** 2\n                + a2 * (3.5 + 17.5 * phi - 17.5 * phi ** 2)\n                + b2 * (3 + 10.5 * phi - 10.5 * phi ** 2)\n                + gama * (2.75 + 7 * phi - 7 * phi ** 2)\n                + delta * (2.5 + 5 * phi - 5 * phi ** 2)\n            ) * L ** 2\n            m16 = (\n                28 + 35 * phi + 70 * phi ** 2\n                + a2 * (21 + 42 * phi + 52.5 * phi ** 2)\n                + b2 * (18 + 42 * phi + 42 * phi ** 2)\n                + gama * (16.25 + 40 * phi + 35 * phi ** 2)\n                + delta * (15 + 37.5 * phi + 30 * phi ** 2)\n            ) * L ** 2\n\n            Mr = np.array([\n                [ m11,    0, 0,    0,  m12, 0, -m11,    0, 0,    0,  m13, 0],\n                [   0,  m11, 0, -m12,    0, 0,    0, -m11, 0, -m13,    0, 0],\n                [   0,    0, 0,    0,    0, 0,    0,    0, 0,    0,    0, 0],\n                [   0, -m12, 0,  m14,    0, 0,    0,  m12, 0, -m15,    0, 0],\n                [ m12,    0, 0,    0,  m14, 0, -m12,    0, 0,    0, -m15, 0],\n                [   0,    0, 0,    0,    0, 0,    0,    0, 0,    0,    0, 0],\n                [-m11,    0, 0,    0, -m12, 0,  m11,    0, 0,    0, -m13, 0],\n                [   0, -m11, 0,  m12,    0, 0,    0,  m11, 0,  m13,    0, 0],\n                [   0,    0, 0,    0,    0, 0,    0,    0, 0,    0,    0, 0],\n                [   0, -m13, 0, -m15,    0, 0,    0,  m13, 0,  m16,    0, 0],\n                [ m13,    0, 0,    0, -m15, 0, -m13,    0, 0,    0,  m16, 0],\n                [   0,    0, 0,    0,    0, 0,    0,    0, 0,    0,    0, 0],\n            ]) * self.material.rho * self.Ie_l / (210 * L * (1 + phi) ** 2)\n            # fmt: on\n            M += Mr"}, {"label": "M() — axial bar M_am & torsional inertia M_ts", "start": 672, "focus": [673, 678, 684, 688, 693, 701, 707, 708, 712], "folds": [], "code": "        # axial motion\n        Ae = (self.A_l + self.A_r) / 2\n        # fmt: off\n        Mam = np.array([\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n        ]) * self.material.rho * Ae * L / 6\n        # fmt: on\n        M += Mam\n\n        # torsion\n        Je = 2 * (self.Ie_l + self.Ie_r) / 2\n        # fmt: off\n        Mts = np.array([\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2],\n        ]) * self.material.rho * Je * L / 6\n        # fmt: on\n        M += Mts\n\n        return M"}], "lineLinks": {"sym-mmat": [600, 655, 670, 675, 695, 712], "sym-phi": [555, 613, 668], "sym-taper": [556, 557, 618], "sym-rho": [613, 668, 688, 708], "sym-al": [613, 673], "sym-ar": [673], "sym-ae": [673, 688], "sym-iel": [668, 693], "sym-ier": [693], "sym-je": [693, 708], "sym-l": [613, 668, 688, 708], "term-mt-block": [554, 600, 613], "term-mr-block": [616, 618, 655, 668], "term-mam-block": [673, 678, 684, 688], "term-axial-ke": [678, 684, 688]}, "lineNotes": {"554": ["term-mt-block", "m₁ = 468 + 882Φ + 420Φ² + taper (156/420 at Φ=0)"], "601": ["term-mt-block", "xz (+m₂) vs yz (−m₂) sign flip from β=+x', α=−y'"], "613": ["term-mt-block", "prefactor ρ A_l L / [1260 (1 + Φ)²]"], "618": ["term-mr-block", "m₁₁ = 252 + taper (36/30 at Φ=0)"], "668": ["term-mr-block", "prefactor ρ I_l / [210 L (1 + Φ)²]"], "688": ["term-mam-block", "consistent axial bar mass (ρ A_e L / 6) [2, 1; 1, 2]"], "708": ["sym-je", "consistent torsional mass (ρ J_e L / 6) [2, 1; 1, 2]"]}},
    "stiffness-matrix": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:771-919", "shortBadge": "K() stiffness", "symbol": "ShaftElement.K()", "eqLabel": "Sec. 6 · Bending, Shear, Preload, Axial & Torsion K_e", "eqAnchor": "#eq-stiffness-block", "summary": "Combines conical bending K1 (k1..k6), transverse shear K2 (k7..k9), axial preload geometric stiffness Kaf, static torque Ktq, axial bar Kam, and torsional stiffness Kts.", "hunks": [{"label": "K() — bending K1, transverse shear K2 & prefactor", "start": 771, "focus": [781, 816, 820, 833, 835, 848, 851], "folds": [{"start": 782, "end": 815, "label": "conical bending scalars k2..k6"}], "code": "        a2 = self.a2\n        b1 = self.b1\n        b2 = self.b2\n        delta = self.delta\n        gama = self.gama\n\n        # fmt: off\n        k1 = 1260 + 630 * a2 + 504 * b2 + 441 * gama + 396 * delta\n        k2 = (\n            630\n            + 210 * a2\n            + 147 * b2\n            + 126 * gama\n            + 114 * delta\n            - phi * (105 * a2 + 105 * b2 + 94.5 * gama + 84 * delta)\n        ) * L\n        k3 = (\n            630\n            + 420 * a2\n            + 357 * b2\n            + 315 * gama\n            + 282 * delta\n            + phi * (105 * a2 + 105 * b2 + 94.5 * gama + 84 * delta)\n        ) * L\n        k4 = (\n            420 + 210 * phi + 105 * phi ** 2\n            + a2 * (105 + 52.5 * phi ** 2)\n            + b2 * (56 - 35 * phi + 35 * phi ** 2)\n            + gama * (42 - 42 * phi + 26.25 * phi ** 2)\n            + delta * (36 - 42 * phi + 21 * phi ** 2)\n        ) * L ** 2\n        k5 = (\n            210 - 210 * phi - 105 * phi ** 2\n            + a2 * (105 - 105 * phi - 52.5 * phi ** 2)\n            + b2 * (91 - 70 * phi - 35 * phi ** 2)\n            + gama * (84 - 52.5 * phi - 26.25 * phi ** 2)\n            + delta * (78 - 42 * phi - 21 * phi ** 2)\n        ) * L ** 2\n        k6 = (\n            420 + 210 * phi + 105 * phi ** 2\n            + a2 * (315 + 210 * phi + 52.5 * phi ** 2)\n            + b2 * (266 + 175 * phi + 35 * phi ** 2)\n            + gama * (231 + 147 * phi + 26.25 * phi ** 2)\n            + delta * (204 + 126 * phi + 21 * phi ** 2)\n        ) * L ** 2\n        k7 = 12 + 6 * a1 + 4 * b1\n        k8 = (6 + 3 * a1 + 2 * b1) * L\n        k9 = (3 + 1.5 * a1 + b1) * L ** 2\n\n        K1 = np.array([\n            [ k1,   0,  0,   0,  k2,  0, -k1,   0,  0,   0,  k3,  0],\n            [  0,  k1,  0, -k2,   0,  0,   0, -k1,  0, -k3,   0,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            [  0, -k2,  0,  k4,   0,  0,   0,  k2,  0,  k5,   0,  0],\n            [ k2,   0,  0,   0,  k4,  0, -k2,   0,  0,   0,  k5,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            [-k1,   0,  0,   0, -k2,  0,  k1,   0,  0,   0, -k3,  0],\n            [  0, -k1,  0,  k2,   0,  0,   0,  k1,  0,  k3,   0,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            [  0, -k3,  0,  k5,   0,  0,   0,  k3,  0,  k6,   0,  0],\n            [ k3,   0,  0,   0,  k5,  0, -k3,   0,  0,   0,  k6,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n        ]) * self.Ie_l / 105 \n\n        K2 = np.array([\n            [ k7,   0,  0,   0,  k8,  0, -k7,   0,  0,   0,  k8,  0],\n            [  0,  k7,  0, -k8,   0,  0,   0, -k7,  0, -k8,   0,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            [  0, -k8,  0,  k9,   0,  0,   0,  k8,  0,  k9,   0,  0],\n            [ k8,   0,  0,   0,  k9,  0, -k8,   0,  0,   0,  k9,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            [-k7,   0,  0,   0, -k8,  0,  k7,   0,  0,   0, -k8,  0],\n            [  0, -k7,  0,  k8,   0,  0,   0,  k7,  0,  k8,   0,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            [  0, -k8,  0,  k9,   0,  0,   0,  k8,  0,  k9,   0,  0],\n            [ k8,   0,  0,   0,  k9,  0, -k8,   0,  0,   0,  k9,  0],\n            [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n        ]) * self.Ie * phi * self.A_l / self.A\n        # fmt: on\n\n        K = self.material.E * L ** (-3) * (1 + phi) ** (-2) * (K1 + K2)"}, {"label": "K() — axial preload K_af, torque K_tq, axial K_am & torsion K_ts", "start": 853, "focus": [854, 872, 874, 877, 880, 895, 900, 915, 919], "folds": [{"start": 859, "end": 871, "label": "12×12 Kaf matrix layout"}, {"start": 882, "end": 894, "label": "12×12 Kam matrix layout"}, {"start": 902, "end": 914, "label": "12×12 Kts matrix layout"}], "code": "        # axial force\n        k10 = 36 + 60 * phi + 30 * phi**2\n        k11 = 3 * L\n        k12 = (4 + 5 * phi + 2.5 * phi**2) * L**2\n        k13 = (1 + 5 * phi + 2.5 * phi**2) * L**2\n        # fmt: off\n        Kaf = np.array([\n            [ k10,    0,  0,    0,  k11,  0, -k10,    0,  0,    0,  k11,  0],\n            [   0,  k10,  0, -k11,    0,  0,    0, -k10,  0, -k11,    0,  0],\n            [   0,    0,  0,    0,    0,  0,    0,    0,  0,    0,    0,  0],\n            [   0, -k11,  0,  k12,    0,  0,    0,  k11,  0, -k13,    0,  0],\n            [ k11,    0,  0,    0,  k12,  0, -k11,    0,  0,    0, -k13,  0],\n            [   0,    0,  0,    0,    0,  0,    0,    0,  0,    0,    0,  0],\n            [-k10,    0,  0,    0, -k11,  0,  k10,    0,  0,    0, -k11,  0],\n            [   0, -k10,  0,  k11,    0,  0,    0,  k10,  0,  k11,    0,  0],\n            [   0,    0,  0,    0,    0,  0,    0,    0,  0,    0,    0,  0],\n            [   0, -k11,  0, -k13,    0,  0,    0,  k11,  0,  k12,    0,  0],\n            [ k11,    0,  0,    0, -k13,  0, -k11,    0,  0,    0,  k12,  0],\n            [   0,    0,  0,    0,    0,  0,    0,    0,  0,    0,    0,  0],\n        ]) * self.axial_force / (30 * L * (1 + phi) ** 2)\n        # fmt: on\n        K += Kaf\n\n        # torque\n        K += self.Ktq() * self.torque\n\n        # axial motion\n        Ae = (self.A_l + self.A_r) / 2\n        # fmt: off\n        Kam = np.array([\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  1,  0,  0,  0,  0,  0, -1,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0, -1,  0,  0,  0,  0,  0,  1,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n        ]) * self.material.E * Ae / L\n        # fmt: on\n        K += Kam\n\n        # torsion\n        Je = 2 * (self.Ie_l + self.Ie_r) / 2\n        # fmt: off\n        Kts = np.array([\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0, -1],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],\n            [0,  0,  0,  0,  0, -1,  0,  0,  0,  0,  0,  1],\n        ]) * self.material.G_s * Je / L\n        # fmt: on\n        K += Kts\n\n        return K"}], "lineLinks": {"sym-kmat": [820, 835, 851, 874, 877, 897, 917, 919], "sym-emod": [851, 895], "sym-gs": [915], "sym-phi": [848, 851, 854, 872], "sym-iel": [833, 900], "sym-ie": [848], "sym-al": [848, 880], "sym-area": [848], "sym-ae": [880, 895], "sym-je": [900, 915], "sym-fa": [872], "sym-torq": [877], "sym-l": [851, 872, 895, 915], "term-k-block": [781, 820, 833, 835, 848, 851], "term-pe-bend": [820, 833], "term-pe-shear": [835, 848], "term-pe-preload": [854, 872, 874], "term-pe-axtor": [895, 915]}, "lineNotes": {"781": ["term-k-block", "k₁ = 1260 + taper (gives 12 EI / L³ at Φ=0)"], "816": ["term-pe-shear", "transverse shear scalars k₇, k₈, k₉"], "851": ["term-k-block", "K = E / [L³ (1 + Φ)²] · (K₁ + K₂)"], "872": ["term-pe-preload", "axial-force geometric stiffness K_af (F_a > 0 stiffens)"], "877": ["sym-torq", "adds static torque lateral coupling T · K_tq"], "895": ["term-pe-axtor", "axial bar stiffness (E A_e / L) [1, −1; −1, 1]"], "915": ["term-pe-axtor", "torsional bar stiffness (G_s J_e / L) [1, −1; −1, 1]"]}},
    "torque-transient": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:714-742, 921-960", "shortBadge": "Ktq & Kst", "symbol": "ShaftElement.Ktq() & ShaftElement.Kst()", "eqLabel": "Sec. 5 & 6 · Torque & Transient Stiffness", "eqAnchor": "#eq-stiffness-block", "summary": "Builds Ktq() for lateral bending cross-plane coupling under static/time-varying torque, and Kst() for transient angular-acceleration stiffness (multiplied by dΩ/dt during run-up/coast-down).", "hunks": [{"label": "Ktq() — lateral cross-plane coupling under torque", "start": 714, "focus": [726, 727, 729, 730, 738], "folds": [{"start": 715, "end": 723, "label": "Ktq() docstring"}], "code": "    def Ktq(self):\n        \"\"\"Stiffness matrix for an instance of a shaft element due to torque.\n\n        It needs to be multiplied by the torque when considered in time dependent analyses.\n\n        Returns\n        -------\n        Ktq : np.ndarray\n            Stiffness matrix for the shaft element.\n        \"\"\"\n        L = self.L\n        # fmt: off\n        Ktq = np.array([\n            [ 0,  0,  0,    1,    0,  0,  0,  0,  0,   -1,    0,  0],\n            [ 0,  0,  0,    0,    1,  0,  0,  0,  0,    0,   -1,  0],\n            [ 0,  0,  0,    0,    0,  0,  0,  0,  0,    0,    0,  0],\n            [ 1,  0,  0,    0, -L/2,  0, -1,  0,  0,    0,  L/2,  0],\n            [ 0,  1,  0,  L/2,    0,  0,  0, -1,  0, -L/2,    0,  0],\n            [ 0,  0,  0,    0,    0,  0,  0,  0,  0,    0,    0,  0],\n            [ 0,  0,  0,   -1,    0,  0,  0,  0,  0,    1,    0,  0],\n            [ 0,  0,  0,    0,   -1,  0,  0,  0,  0,    0,    1,  0],\n            [ 0,  0,  0,    0,    0,  0,  0,  0,  0,    0,    0,  0],\n            [-1,  0,  0,    0, -L/2,  0,  1,  0,  0,    0,  L/2,  0],\n            [ 0, -1,  0,  L/2,    0,  0,  0,  1,  0, -L/2,    0,  0],\n            [ 0,  0,  0,    0,    0,  0,  0,  0,  0,    0,    0,  0],\n        ]) / L\n        # fmt: on\n\n        return Ktq"}, {"label": "Kst() — transient angular-acceleration stiffness", "start": 921, "focus": [942, 945, 949, 957], "folds": [{"start": 922, "end": 940, "label": "Kst() docstring & example"}], "code": "    def Kst(self):\n        \"\"\"Dynamic stiffness matrix for an instance of a shaft element.\n\n        Stiffness matrix for the shaft element associated with\n        the transient motion. It needs to be multiplied by the angular\n        acceleration when considered in time dependent analyses.\n\n        Returns\n        -------\n        Kst : np.ndarray\n            Dynamic stiffness matrix for the shaft element.\n\n        Examples\n        --------\n        >>> from ross.materials import steel\n        >>> Timoshenko_Element = ShaftElement(0.25, 0, 0.05, material=steel)\n        >>> Timoshenko_Element.Kst().shape\n        (12, 12)\n        \"\"\"\n        L = self.L\n        Ie = (self.Ie_l + self.Ie_r) / 2\n\n        # fmt: off\n        Kst = np.array([\n            [0,  -36,  0,    3*L,  0,  0,  0,  36,  0,    3*L,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0, -3*L,  0, 4*L**2,  0,  0,  0, 3*L,  0,  -L**2,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0,   36,  0,   -3*L,  0,  0,  0, -36,  0,   -3*L,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n            [0, -3*L,  0,  -L**2,  0,  0,  0, 3*L,  0, 4*L**2,  0,  0],\n            [0,    0,  0,      0,  0,  0,  0,   0,  0,      0,  0,  0],\n        ]) * self.material.rho * Ie / (15 * L) \n        # fmt: on\n\n        return Kst"}], "lineLinks": {"sym-torq": [714, 726], "sym-l": [724, 738, 941, 957], "sym-rho": [957], "sym-ie": [942, 957]}, "lineNotes": {"726": ["sym-torq", "couples (x, α) and (y, β) under applied shaft torque"], "957": ["sym-ie", "multiplied by angular acceleration Ω̇ in transient runs"]}},
    "gyro-damping": {"file": "ross/shaft_element.py", "badge": "shaft_element.py:962-1089", "shortBadge": "G() & C()", "symbol": "ShaftElement.C() & ShaftElement.G()", "eqLabel": "Sec. 6 · Gyroscopic G_e & Rayleigh Damping C_e", "eqAnchor": "#eq-gyro-damping", "summary": "Computes Rayleigh proportional damping C = alpha*M + beta*K and the skew-symmetric gyroscopic matrix G = -G^T reusing the exact six rotary-inertia scalars multiplied by 2 (since J = 2 I).", "hunks": [{"label": "C() — Rayleigh proportional damping α M + β K", "start": 962, "focus": [987, 989], "folds": [{"start": 963, "end": 985, "label": "C() docstring & example"}], "code": "    def C(self):\n        \"\"\"Stiffness matrix for an instance of a shaft element.\n\n        Returns\n        -------\n        C : np.array\n           Damping matrix for the shaft element.\n\n        Examples\n        --------\n        >>> from ross.materials import steel\n        >>> Timoshenko_Element = ShaftElement(\n        ...                         L=0.5, idl=0.05, idr=0.05, odl=0.1,\n        ...                         odr=0.15, material=steel,\n        ...                         rotary_inertia=True,\n        ...                         shear_effects=True)\n        >>> Timoshenko_Element.C()[:6, :6]\n        array([[ 0.,  0.,  0.,  0.,  0.,  0.],\n               [ 0.,  0.,  0., -0.,  0.,  0.],\n               [ 0.,  0.,  0.,  0.,  0.,  0.],\n               [ 0., -0.,  0.,  0.,  0.,  0.],\n               [ 0.,  0.,  0.,  0.,  0.,  0.],\n               [ 0.,  0.,  0.,  0.,  0.,  0.]])\n        \"\"\"\n        # proportional damping matrix\n        C = self.alpha * self.M() + self.beta * self.K()\n\n        return C"}, {"label": "G() — skew-symmetric gyroscopic matrix (g1..g6)", "start": 1018, "focus": [1018, 1027, 1070, 1071, 1083, 1087], "folds": [{"start": 1028, "end": 1068, "label": "conical gyroscopic scalars g2..g6 (same as m12..m16)"}], "code": "            L = self.L\n            a2 = self.a2\n            b2 = self.b2\n            delta = self.delta\n            gama = self.gama\n\n            # fmt: off\n            g1 = 252 + 126 * a2 + 72 * b2 + 45 * gama + 30 * delta\n            g2 = (\n                21\n                - 105 * phi\n                + a2 * (21 - 42 * phi)\n                + b2 * (15 - 21 * phi)\n                + gama * (10.5 - 12 * phi)\n                + delta * (7.5 - 7.5 * phi)\n            ) * L\n            g3 = (\n                21\n                - 105 * phi\n                - 63 * a2 * phi\n                - b2 * (6 + 42 * phi)\n                - gama * (7.5 + 30 * phi)\n                - delta * (7.5 + 22.5 * phi)\n            ) * L\n            g4 = (\n                28\n                + 35 * phi\n                + 70 * phi ** 2\n                + a2 * (7 - 7 * phi + 17.5 * phi ** 2)\n                + b2 * (4 - 7 * phi + 7 * phi ** 2)\n                + gama * (2.75 - 5 * phi + 3.5 * phi ** 2)\n                + delta * (2 - 3.5 * phi + 2 * phi ** 2)\n            ) * L ** 2\n            g5 = (\n                7\n                + 35 * phi\n                - 35 * phi ** 2\n                + a2 * (3.5 + 17.5 * phi - 17.5 * phi ** 2)\n                + b2 * (3 + 10.5 * phi - 10.5 * phi ** 2)\n                + gama * (2.75 + 7 * phi - 7 * phi ** 2)\n                + delta * (2.5 + 5 * phi - 5 * phi ** 2)\n            ) * L ** 2\n            g6 = (\n                28\n                + 35 * phi\n                + 70 * phi**2\n                + a2 * (21 + 42 * phi + 52.5 * phi ** 2)\n                + b2 * (18 + 42 * phi + 42 * phi ** 2)\n                + gama * (16.25 + 40 * phi + 35 * phi ** 2)\n                + delta * (15 + 37.5 * phi + 30 * phi ** 2)\n            ) * L ** 2\n\n            G = np.array([\n                [  0,  g1,  0, -g2,   0,  0,   0, -g1,  0, -g3,   0,  0],\n                [-g1,   0,  0,   0, -g2,  0,  g1,   0,  0,   0, -g3,  0],\n                [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n                [ g2,   0,  0,   0,  g4,  0, -g2,   0,  0,   0, -g5,  0],\n                [  0,  g2,  0, -g4,   0,  0,   0, -g2,  0,  g5,   0,  0],\n                [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n                [  0, -g1,  0,  g2,   0,  0,   0,  g1,  0,  g3,   0,  0],\n                [ g1,   0,  0,   0,  g2,  0, -g1,   0,  0,   0,  g3,  0],\n                [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n                [ g3,   0,  0,   0, -g5,  0, -g3,   0,  0,   0,  g6,  0],\n                [  0,  g3,  0,  g5,   0,  0,   0, -g3,  0, -g6,   0,  0],\n                [  0,   0,  0,   0,   0,  0,   0,   0,  0,   0,   0,  0],\n            ]) * self.material.rho * self.Ie_l * 2 / (210 * L * (1 + phi) ** 2)\n            # fmt: on\n\n        else:\n            G = np.zeros((12, 12))\n\n        return G"}], "lineLinks": {"sym-cmat": [987], "sym-alphad": [987], "sym-betad": [987], "sym-mmat": [987], "sym-kmat": [987], "sym-gmat": [1070, 1087], "sym-rho": [1083], "sym-iel": [1083], "sym-phi": [1083], "sym-l": [1083], "term-c-rayleigh": [987], "term-g-block": [1027, 1070, 1071, 1083], "term-ke-gyro": [1070, 1083]}, "lineNotes": {"987": ["term-c-rayleigh", "Rayleigh damping C_e = α_d M_e + β_d K_e"], "1027": ["term-g-block", "g₁..g₆ match rotary inertia m₁₁..m₁₆ identically"], "1070": ["term-g-block", "skew-symmetric cross-plane coupling: Gᵀ = −G"], "1083": ["term-g-block", "factor of 2 from polar inertia J = 2 I"]}},
    "dual-diameter-assembly": {"file": "ross/rotor_assembly.py", "badge": "rotor_assembly.py:1060-1119 · shaft_element.py:1519-1564", "shortBadge": "Rotor & DualDiam", "symbol": "Rotor._build_base_matrices & DualDiameterShaftElement", "eqLabel": "Sec. 7 · Global Assembly & Dual-Diameter Split", "eqAnchor": "#eq-global-assembly", "summary": "Stamps every 12×12 element matrix into global 6(N+1)×6(N+1) rotor matrices via np.ix_, resolves damping precedence, and shows DualDiameterShaftElement's separate mass/stiffness delegation.", "hunks": [{"label": "rotor_assembly.py — _build_base_matrices() global np.ix_ stamp", "start": 1060, "focus": [1060, 1074, 1075, 1077, 1078, 1079, 1080, 1083, 1112, 1118], "folds": [{"start": 1094, "end": 1110, "label": "multi-damping precedence warning"}], "code": "        C0 = np.zeros((self.ndof, self.ndof))\n        G0 = np.zeros((self.ndof, self.ndof))\n        Ksdt0 = np.zeros((self.ndof, self.ndof))\n\n        elements = list(set(self.elements).difference(self.bearing_elements))\n\n        # Ids of the shaft and disk elements, to tell each element's type by identity (faster).\n        shaft_ids = {id(elm) for elm in self.shaft_elements}\n        disk_ids = {id(elm) for elm in self.disk_elements}\n\n        for elm in elements:\n            dofs = list(elm.dof_global_index.values())\n\n            M0[np.ix_(dofs, dofs)] += elm.M()\n            K0[np.ix_(dofs, dofs)] += elm.K()\n            C0[np.ix_(dofs, dofs)] += elm.C()\n            G0[np.ix_(dofs, dofs)] += elm.G()\n\n            if id(elm) in shaft_ids:\n                Ksdt0[np.ix_(dofs, dofs)] += elm.Kst()\n            elif id(elm) in disk_ids:\n                Ksdt0[np.ix_(dofs, dofs)] += elm.Kdt()\n\n        self.M0 = M0\n        self.K0 = K0\n        self.G0 = G0\n        self.Ksdt0 = Ksdt0\n\n        # Damping configuration\n        damping_global = (alpha != 0) or (beta != 0)\n        damping_elemental = np.any(C0)\n        damping_modal = modal_damping_ratio is not None\n\n        self.modal_damping_ratio = modal_damping_ratio\n        self.default_damping_ratio = default_damping_ratio\n\n        self.alpha = float(alpha) if alpha is not None else 0.0\n        self.beta = float(beta) if beta is not None else 0.0\n\n        if sum((damping_global, damping_elemental, damping_modal)) > 1:\n            warnings.warn(\n                \"More than one type of damping was provided. \"\n                \"Global proportional damping has been chosen as the default, \"\n                \"and the others will be ignored.\",\n                category=UserWarning,\n            )\n            damping_elemental = False\n            damping_modal = False\n\n        if damping_elemental:\n            self.alpha = 0.0\n            self.beta = 0.0\n        elif damping_modal:\n            self.alpha = 0.0\n            self.beta = 0.0\n            C0 = self._compute_modal_damping(modal_damping_ratio, default_damping_ratio)\n        else:\n            C0 = self.alpha * M0 + self.beta * K0\n\n        self.C0 = C0"}, {"label": "shaft_element.py — DualDiameterShaftElement mass vs. stiffness split", "start": 1519, "focus": [1542, 1545, 1553, 1563], "folds": [{"start": 1528, "end": 1539, "label": "common material/option kwargs"}, {"start": 1554, "end": 1562, "label": "K() docstring"}], "code": "        idr_m = idl if idr is None else idr\n        odr_m = odl if odr is None else odr\n        # missing left stiffness diameters -> mass geometry at the left node;\n        # missing right ones -> left stiffness diameter if that was given\n        # (cylindrical), otherwise mass geometry at the right node\n        idr_k = (idr_m if idl_k is None else idl_k) if idr_k is None else idr_k\n        odr_k = (odr_m if odl_k is None else odl_k) if odr_k is None else odr_k\n        idl_k = idl if idl_k is None else idl_k\n        odl_k = odl if odl_k is None else odl_k\n        common = dict(\n            material=material,\n            axial_force=axial_force,\n            torque=torque,\n            shear_effects=shear_effects,\n            rotary_inertia=rotary_inertia,\n            gyroscopic=gyroscopic,\n            shear_method_calc=shear_method_calc,\n            alpha=alpha,\n            beta=beta,\n        )\n        # element with the stiffness geometry; created first so that K() is\n        # available even if the base class uses it during initialisation\n        self._stiffness_element = ShaftElement(\n            L=L, idl=idl_k, odl=odl_k, idr=idr_k, odr=odr_k, **common\n        )\n        super().__init__(\n            L=L, idl=idl, odl=odl, idr=idr, odr=odr, n=n, tag=tag, **common\n        )\n        # stored under the argument names so that save()/load() round-trip\n        self.idl_k = float(idl_k)\n        self.odl_k = float(odl_k)\n        self.idr_k = float(idr_k)\n        self.odr_k = float(odr_k)\n\n    def K(self):\n        \"\"\"Stiffness matrix from the stiffness geometry (``*_k`` diameters).\n\n        Returns\n        -------\n        K : np.ndarray\n            Element stiffness matrix, identical to the one of a\n            :class:`ShaftElement` built with ``idl_k``, ``odl_k``, ``idr_k``\n            and ``odr_k``.\n        \"\"\"\n        return self._stiffness_element.K()\n", "file": "ross/shaft_element.py"}], "lineLinks": {"sym-mmat": [1077], "sym-kmat": [1078, 1563], "sym-cmat": [1079, 1118], "sym-gmat": [1080], "sym-alphad": [1118], "sym-betad": [1118]}, "lineNotes": {"1075": ["sym-qe", "maps local 0..11 DOFs to global indices 6n..6n+11"], "1077": ["sym-mmat", "stamps element M, K, C, G into global block-tridiagonal arrays"], "1083": ["sym-ie", "accumulates transient stiffness K_st for shaft elements"], "1118": ["sym-cmat", "global Rayleigh damping C₀ = α M₀ + β K₀"], "1542": ["sym-kmat", "internal ShaftElement built with stiffness diameters (*_k)"], "1563": ["sym-kmat", "K() delegates to stiffness geometry; M/G inherit mass geometry"]}}
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports.CODE_DB = CODE_DB;
    module.exports.SYMBOL_DB = SYMBOL_DB;
    module.exports.TERM_DB = TERM_DB;
  }

  function initAll() {
    initSandbox();
    initShapeExplorer();
    initMassExplorer();
    initMatrixExplorer();
    initCalculator();
    if (window.RossCodeInspector && document.getElementById("sandbox-svg")) {
      window.RossCodeInspector.initWalkthroughUI({
        prefix: "se",
        codeDb: CODE_DB,
        symbolDb: SYMBOL_DB,
        termDb: TERM_DB,
        symbolDrawer: {
          ariaLabel: "ShaftElement symbol and variable reference",
          noteBannerHtml:
            "<strong>Key conventions:</strong> <code>(α, β)</code> are cross-section bending rotations (<code>α ≈ −∂y/∂z</code>, <code>β ≈ +∂x/∂z</code>), while <code>(α_d, β_d)</code> denote Rayleigh damping factors (<code>self.alpha, self.beta</code>). <code>Φ = 0</code> recovers Euler–Bernoulli theory; all taper scalars vanish for a cylinder.",
          searchPlaceholder:
            "Filter symbol, meaning, or Python variable (e.g. phi, kappa, a1, G, Kst)…",
          categories: [
            "All",
            "Geometry & Taper",
            "Material & Shear",
            "Kinematics & DOFs",
            "Shape Functions",
            "Energies & Matrices",
          ],
        },
      });
    }
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initAll);
    } else {
      initAll();
    }
  }
})();
