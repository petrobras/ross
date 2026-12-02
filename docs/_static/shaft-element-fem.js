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
              inspector.innerHTML = `
                <h4>${mat}[${r}, ${c}] · (${dofs[r]}, ${dofs[c]})</h4>
                <p><strong>Term:</strong> <code>${info[0]}</code></p>
                <p>${info[2]}</p>
                <p><strong>Source:</strong> <code>${info[3]}</code></p>`;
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

  function initAll() {
    initSandbox();
    initShapeExplorer();
    initMassExplorer();
    initMatrixExplorer();
    initCalculator();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
