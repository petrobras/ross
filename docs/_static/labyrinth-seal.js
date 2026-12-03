/* Interactive SVG figures & live physics solvers for
   docs/theory_and_code/labyrinth_seal.md */

(function () {
  // ---------- Shared compressible ideal-gas labyrinth physics (mirrors labyrinth_seal.py) ----------
  const R_AIR = 8314.0 / 28.97;
  const GAMMA = 1.4;
  const MU_AIR = 1.77e-5;
  const BLASIUS_C = 0.079;
  const BLASIUS_N = -0.25;

  function brentq(f, a, b, tol = 1e-10, maxIter = 80) {
    let fa = f(a), fb = f(b);
    if (fa === 0) return a;
    if (fb === 0) return b;
    if (fa * fb > 0) return 0.5 * (a + b);
    let lo = a, hi = b, flo = fa;
    for (let i = 0; i < maxIter; i++) {
      const mid = 0.5 * (lo + hi);
      const fm = f(mid);
      if (Math.abs(fm) < tol || 0.5 * (hi - lo) < tol) return mid;
      if (flo * fm <= 0) {
        hi = mid;
      } else {
        lo = mid;
        flo = fm;
      }
    }
    return 0.5 * (lo + hi);
  }

  function solveLabyrinthBaseFlow({
    nTeeth = 16,
    pIn = 308000,
    pOut = 94300,
    tIn = 283.15,
    cr = 0.0003,
    pitch = 0.003175,
    toothHeight = 0.003175,
    toothWidth = 0.0001524,
    radius = 0.0725,
    sealType = "inter",
    rpm = 8000,
    preswirl = 0.98,
    useJennyKanki = false,
  }) {
    const wCr = toothWidth / cr;
    const cd =
      0.67675 -
      0.08519 * wCr +
      0.0878 * wCr ** 2 -
      0.01819 * wCr ** 3 +
      0.00111 * wCr ** 4;
    let carry = 8.52 / ((pitch - toothWidth) / cr + 7.23);
    if (sealType === "inter") carry = 0;
    carry = Math.min(0.95, Math.max(0, carry));

    const prOverall = pOut / pIn;
    const g = GAMMA;
    const prCrit = (2 / (g + 1)) ** (g / (g - 1)); // ideal-gas critical pressure ratio (~0.5283)

    // Vermes initial mdot estimate
    const n = nTeeth - 1;
    const flowDeriv = (r) => (-2 * (n + 1) + 2 * r * Math.log(r) + 1 / r - r);
    const prChokeVermes = brentq(flowDeriv, 1e-3, 0.99);
    const rEval = prOverall < prChokeVermes ? prChokeVermes : prOverall;
    const eta = Math.sqrt((1 - rEval * rEval) / (nTeeth - Math.log(rEval)));
    let vf = 1.014 * cd * (1 / Math.sqrt(1 - carry)) * eta;
    if (sealType === "inter") vf /= 1.014;
    let mdot = (vf * pIn * cr) / Math.sqrt(R_AIR * tIn);

    // Ideal-gas throttle mass flux per unit circumference (St. Venant + carry-over)
    const carryMult = 1 / Math.sqrt(1 - carry);
    function throttleFlux(pUp, pr, rhoUp) {
      const term = (2 * g / (g - 1)) * (pr ** (2 / g) - pr ** ((g + 1) / g));
      if (term <= 0) return 0;
      return cd * carryMult * cr * Math.sqrt(pUp * rhoUp * term);
    }

    const p = new Array(nTeeth + 1).fill(pIn);
    const rho = new Array(nTeeth + 1).fill(pIn / (R_AIR * tIn));
    const prArr = new Array(nTeeth).fill(1);

    function march(mVal) {
      p[0] = pIn;
      rho[0] = pIn / (R_AIR * tIn);
      for (let i = 1; i <= nTeeth; i++) {
        const res = (r) => mVal - throttleFlux(p[i - 1], r, rho[i - 1]);
        if (res(prCrit) >= 0) return i; // choked before passing mVal
        const prSol = brentq(res, prCrit, 0.999999, 1e-11, 70);
        prArr[i - 1] = prSol;
        p[i] = prSol * p[i - 1];
        rho[i] = rho[i - 1] * prSol ** (1 / g);
      }
      return null;
    }

    // Bisection on mdot matching labyrinth_seal.py:_solve_pressure_distribution
    let lo = 0, hi = mdot * 5;
    let choked = false;
    for (let iter = 0; iter < 80; iter++) {
      const chkStation = march(mdot);
      if (chkStation === null) {
        const err = (p[nTeeth] - pOut) / pOut;
        const nearChoked = Math.abs(prArr[nTeeth - 1] - prCrit) / prCrit <= 0.005;
        if (Math.abs(err) < 1e-4 || (nearChoked && err > 0)) {
          choked = nearChoked && err > 0;
          break;
        }
        if (err < 0) {
          hi = mdot;
          mdot = 0.5 * (lo + mdot);
        } else {
          lo = mdot;
          mdot = 0.5 * (mdot + hi);
        }
      } else {
        hi = mdot;
        mdot = 0.5 * (lo + mdot);
        if (hi - lo < 1e-8 * Math.max(1e-6, lo)) {
          mdot = lo;
          march(mdot);
          choked = chkStation === nTeeth;
          break;
        }
      }
    }
    if (Math.abs(prArr[nTeeth - 1] - prCrit) / prCrit <= 0.01) choked = true;

    const totalLeakage = mdot * 2 * Math.PI * (radius + 0.5 * cr);

    // Swirl velocity balance (Blasius friction, mirrors _solve_swirl_velocities)
    const omega = (rpm * 2 * Math.PI) / 60;
    const uSurface = radius * omega;
    const jkMap = { stator: 0.15, rotor: 0.35, inter: 0.90 };
    const mFactor = useJennyKanki ? jkMap[sealType] : 1.0;

    let ar = 1.0, as_ = 1.0;
    if (sealType === "inter") {
      ar = (toothHeight + pitch) / pitch;
      as_ = ar;
    } else if (sealType === "rotor") {
      ar = (2 * toothHeight + pitch) / pitch;
    } else {
      as_ = (2 * toothHeight + pitch) / pitch;
    }

    const cavH = cr + toothHeight;
    const dh = (2 * cavH * pitch) / (cavH + pitch);
    const v = new Array(nTeeth).fill(0);
    v[0] = preswirl * uSurface;
    let vOutPrev = v[0];

    for (let i = 1; i < nTeeth; i++) {
      const vIn = vOutPrev;
      const nu = MU_AIR / Math.max(1e-6, rho[i]);
      const wallShear = (vel) => {
        const av = Math.max(1e-6, Math.abs(vel));
        return (
          0.5 *
          rho[i] *
          vel *
          vel *
          BLASIUS_C *
          ((av * dh) / nu) ** BLASIUS_N *
          Math.sign(vel || 1)
        );
      };
      const resid = (vg) =>
        mdot * (vg - vIn) -
        pitch * (wallShear(uSurface - vg) * ar - wallShear(vg) * as_);
      const cSound = Math.sqrt(g * R_AIR * tIn);
      const vSol = brentq(resid, -cSound, cSound, 1e-8, 70);
      v[i] = vSol;
      vOutPrev = vIn * (1 - mFactor) + vSol * mFactor;
    }

    return {
      p,
      prArr,
      prCrit,
      choked,
      mdot,
      totalLeakage,
      carry,
      cd,
      ar,
      as: as_,
      v,
      uSurface,
    };
  }

  // ---------- Figure 1: Interactive Labyrinth Seal Anatomy & Seal-Type Explorer ----------
  function initSealAnatomy() {
    const svg = document.getElementById("lab-anatomy-svg");
    if (!svg) return;
    const btns = document.querySelectorAll(".seg-btn[data-sealtype]");
    let sealType = "stator";

    function render() {
      const cr = 0.0003, pitch = 0.003175, th = 0.003175, tw = 0.0001524;
      const carry = sealType === "inter" ? 0 : 8.52 / ((pitch - tw) / cr + 7.23);
      const ar = sealType === "rotor" ? (2 * th + pitch) / pitch : sealType === "inter" ? (th + pitch) / pitch : 1.0;
      const as_ = sealType === "stator" ? (2 * th + pitch) / pitch : sealType === "inter" ? (th + pitch) / pitch : 1.0;
      const jk = { stator: 0.15, rotor: 0.35, inter: 0.90 }[sealType];

      document.getElementById("anat-carry").textContent = carry.toFixed(3);
      document.getElementById("anat-ar").textContent = ar.toFixed(2);
      document.getElementById("anat-as").textContent = as_.toFixed(2);
      document.getElementById("anat-jk").textContent = jk.toFixed(2);

      // Build clean annotated technical cross-section SVG (4 teeth -> 3 cavities)
      const toothXs = [190, 315, 440, 565];
      let html = `
        <defs>
          <marker id="lab-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" />
          </marker>
          <marker id="lab-arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-orange)" />
          </marker>
          <marker id="lab-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-muted)" />
          </marker>
        </defs>`;

      // Stator top casing
      html += `<rect x="115" y="26" width="530" height="32" rx="3" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />`;
      html += `<text x="130" y="46" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11" font-weight="600">STATOR CASING (stationary, τₛ)</text>`;

      // Rotor bottom shaft
      html += `<rect x="115" y="198" width="530" height="44" rx="3" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />`;
      html += `<text x="130" y="224" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">SPINNING ROTOR SHAFT (radius R, surface speed Ω·R, τᵣ)</text>`;

      // Draw teeth according to sealType
      toothXs.forEach((tx, idx) => {
        const onStator = sealType === "stator" || (sealType === "inter" && idx % 2 === 0);
        if (onStator) {
          // Tapered tooth hanging down from stator (y=58 to y=168), leaving clearance 168..198
          html += `<polygon points="${tx - 11},58 ${tx + 11},58 ${tx + 5},168 ${tx - 5},168" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />`;
        } else {
          // Tapered tooth rising up from rotor (y=198 to y=88), leaving clearance 58..88
          html += `<polygon points="${tx - 11},198 ${tx + 11},198 ${tx + 5},88 ${tx - 5},88" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.5" />`;
        }
        // Tooth station index
        html += `<text x="${tx}" y="18" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">Tooth ${idx + 1}</text>`;
      });

      // Cavity labels & recirculating vortex loops
      for (let c = 0; c < 3; c++) {
        const cx = 0.5 * (toothXs[c] + toothXs[c + 1]);
        const vy = sealType === "rotor" ? 138 : sealType === "stator" ? 116 : 128;
        // Vortex circle
        html += `<path d="M ${cx - 24} ${vy} A 24 22 0 1 1 ${cx - 18} ${vy + 16}" fill="none" stroke="var(--plot-cyan)" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#lab-arr-blue)" />`;
        html += `<text x="${cx}" y="${vy + 4}" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">Cavity ${c + 1}</text>`;
        html += `<text x="${cx}" y="${vy + 17}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">p${c + 1}, v${c + 1}</text>`;
      }

      // Main leakage jet & carry-over path
      if (sealType === "stator") {
        html += `<path d="M 55 183 L 175 183 Q 252 183 315 183 Q 378 183 440 183 Q 502 183 565 183 L 690 183" fill="none" stroke="var(--plot-orange)" stroke-width="2.4" marker-end="url(#lab-arr-orange)" />`;
        html += `<text x="378" y="177" text-anchor="middle" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">carry-over jet (γ &gt; 0)</text>`;
      } else if (sealType === "rotor") {
        html += `<path d="M 55 73 L 175 73 Q 252 73 315 73 Q 378 73 440 73 Q 502 73 565 73 L 690 73" fill="none" stroke="var(--plot-orange)" stroke-width="2.4" marker-end="url(#lab-arr-orange)" />`;
        html += `<text x="378" y="68" text-anchor="middle" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">carry-over jet (γ &gt; 0)</text>`;
      } else {
        // Interlocking zig-zag path (carry-over blocked!)
        html += `<path d="M 55 183 L 190 183 C 235 183 255 73 315 73 C 375 73 390 183 440 183 C 495 183 510 73 565 73 L 690 73" fill="none" stroke="var(--plot-orange)" stroke-width="2.4" marker-end="url(#lab-arr-orange)" />`;
        html += `<text x="378" y="264" text-anchor="middle" fill="var(--success-700)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">Interlocking teeth force zig-zag expansion → zero direct carry-over (γ = 0)</text>`;
      }

      // Inlet & Outlet labels
      html += `<text x="26" y="130" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11" font-weight="600">INLET</text>`;
      html += `<text x="26" y="144" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">p₀, T₀</text>`;
      html += `<text x="26" y="158" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10">v₀ (preswirl)</text>`;

      html += `<text x="666" y="130" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11" font-weight="600">OUTLET</text>`;
      html += `<text x="666" y="144" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">p_out</text>`;
      html += `<text x="666" y="158" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10">mdot</text>`;

      // Dimension callouts: Pitch L_i, Clearance C_r, Tooth height B
      html += `<line x1="190" y1="252" x2="315" y2="252" stroke="var(--text-muted)" stroke-width="1.1" marker-start="url(#lab-arr-muted)" marker-end="url(#lab-arr-muted)" />`;
      html += `<text x="252" y="268" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10.5">pitch Lᵢ</text>`;

      if (sealType !== "rotor") {
        html += `<line x1="168" y1="168" x2="168" y2="198" stroke="var(--plot-red)" stroke-width="1.4" />`;
        html += `<text x="150" y="187" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">Cᵣ</text>`;
      } else {
        html += `<line x1="168" y1="58" x2="168" y2="88" stroke="var(--plot-red)" stroke-width="1.4" />`;
        html += `<text x="150" y="77" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">Cᵣ</text>`;
      }

      svg.innerHTML = html;
    }

    btns.forEach((b) => {
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        sealType = b.dataset.sealtype;
        render();
      });
    });
    render();
  }

  // ---------- Figure 2: Interactive Cavity Pressure & Choking Explorer ----------
  function initPressureExplorer() {
    const svg = document.getElementById("lab-press-svg");
    if (!svg) return;
    const sNt = document.getElementById("lp-nt");
    const sPr = document.getElementById("lp-pr");
    const sCr = document.getElementById("lp-cr");
    const typeBtns = document.querySelectorAll(".seg-btn[data-ptype]");
    let sealType = "inter";

    function render() {
      const nTeeth = parseInt(sNt.value, 10);
      const prRatio = parseFloat(sPr.value);
      const crMm = parseFloat(sCr.value);
      document.getElementById("lp-nt-val").textContent = String(nTeeth);
      document.getElementById("lp-pr-val").textContent = prRatio.toFixed(2);
      document.getElementById("lp-cr-val").textContent = crMm.toFixed(2) + " mm";

      const pIn = 308000;
      const pOut = pIn * prRatio;
      const sol = solveLabyrinthBaseFlow({
        nTeeth,
        pIn,
        pOut,
        cr: crMm * 1e-3,
        sealType,
      });

      document.getElementById("lp-leak").textContent = sol.totalLeakage.toFixed(4) + " kg/s";
      document.getElementById("lp-choke").textContent = sol.choked ? "CHOKED (last tooth)" : "Unchoked";
      document.getElementById("lp-lastpr").textContent = sol.prArr[nTeeth - 1].toFixed(3);
      document.getElementById("lp-carry").textContent = sol.carry.toFixed(3);

      const W = 760, H = 245;
      const pad = { l: 56, r: 28, t: 22, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const sx = (i) => pad.l + (i / nTeeth) * pw;
      const sy = (val) => pad.t + (1 - val) * ph;

      let html = "";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((gv) => {
        const gy = sy(gv);
        html += `<line x1="${pad.l}" y1="${gy.toFixed(1)}" x2="${W - pad.r}" y2="${gy.toFixed(1)}" stroke="${gv === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${pad.l - 8}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">${gv.toFixed(2)}</text>`;
      });

      // Target outlet pressure dashed line
      const yOut = sy(prRatio);
      html += `<line x1="${pad.l}" y1="${yOut.toFixed(1)}" x2="${W - pad.r}" y2="${yOut.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="1.3" stroke-dasharray="5 4" />`;
      html += `<text x="${W - pad.r - 4}" y="${(yOut - 5).toFixed(1)}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10">p_out / p_in = ${prRatio.toFixed(2)}</text>`;

      // Staircase pressure curve
      let path = "";
      let area = `M${sx(0).toFixed(1)},${sy(0).toFixed(1)} `;
      for (let i = 0; i <= nTeeth; i++) {
        const pn = sol.p[i] / pIn;
        const x = sx(i), y = sy(pn);
        if (i === 0) {
          path += `M${x.toFixed(1)},${y.toFixed(1)} `;
          area += `L${x.toFixed(1)},${y.toFixed(1)} `;
        } else {
          const prevX = sx(i - 1);
          const midX = prevX + 0.15 * (x - prevX);
          path += `L${midX.toFixed(1)},${y.toFixed(1)} L${x.toFixed(1)},${y.toFixed(1)} `;
          area += `L${midX.toFixed(1)},${y.toFixed(1)} L${x.toFixed(1)},${y.toFixed(1)} `;
        }
      }
      area += `L${sx(nTeeth).toFixed(1)},${sy(0).toFixed(1)} Z`;

      html += `<path d="${area}" fill="var(--plot-blue)" fill-opacity="0.14" />`;
      html += `<path d="${path}" fill="none" stroke="var(--plot-blue)" stroke-width="2.4" />`;

      // Station dots
      for (let i = 0; i <= nTeeth; i++) {
        const pn = sol.p[i] / pIn;
        const isLastChoked = sol.choked && i === nTeeth;
        html += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(pn).toFixed(1)}" r="${isLastChoked ? 5 : 3.4}" fill="${isLastChoked ? "var(--plot-red)" : "var(--plot-blue)"}" />`;
      }

      // X axis labels
      const step = Math.max(1, Math.round(nTeeth / 8));
      for (let i = 0; i <= nTeeth; i += step) {
        html += `<text x="${sx(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10">st ${i}</text>`;
      }
      html += `<text x="${pad.l}" y="14" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">NORMALIZED CAVITY PRESSURE pᵢ / p_in ACROSS ${nTeeth} TEETH</text>`;

      svg.innerHTML = html;
    }

    typeBtns.forEach((b) => {
      b.addEventListener("click", () => {
        typeBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        sealType = b.dataset.ptype;
        render();
      });
    });
    [sNt, sPr, sCr].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // ---------- Figure 3: Interactive Swirl & Destabilizing Follower-Force Explorer ----------
  function initSwirlExplorer() {
    const svg = document.getElementById("lab-swirl-svg");
    if (!svg) return;
    const sPre = document.getElementById("sw-pre");
    const sRpm = document.getElementById("sw-rpm");
    const cJk = document.getElementById("sw-jk");

    function render() {
      const preswirl = parseFloat(sPre.value);
      const rpm = parseFloat(sRpm.value);
      const useJK = cJk.checked;
      document.getElementById("sw-pre-val").textContent = preswirl.toFixed(2);
      document.getElementById("sw-rpm-val").textContent = rpm.toFixed(0) + " RPM";

      const sol = solveLabyrinthBaseFlow({
        nTeeth: 16,
        rpm,
        preswirl,
        useJennyKanki: useJK,
        sealType: "inter",
      });

      const ratios = sol.v.map((vi) => vi / Math.max(1e-6, sol.uSurface));
      const meanSwirl = ratios.slice(1).reduce((a, b) => a + b, 0) / (ratios.length - 1);

      document.getElementById("sw-vin").textContent = sol.v[0].toFixed(1) + " m/s";
      document.getElementById("sw-vout").textContent = sol.v[sol.v.length - 1].toFixed(1) + " m/s";
      document.getElementById("sw-mean").textContent = meanSwirl.toFixed(2) + " · ΩR";
      document.getElementById("sw-risk").textContent =
        meanSwirl > 0.55 ? "High cross-coupling (+kxy)" : meanSwirl > 0.2 ? "Moderate (+kxy)" : "Swirl-braked (low kxy)";

      // Dual-panel SVG: Left = eccentric rotor & follower force; Right = swirl profile V_i / (Omega*R)
      let html = `
        <defs>
          <marker id="sw-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-red)" />
          </marker>
          <marker id="sw-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-green)" />
          </marker>
          <marker id="sw-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" />
          </marker>
        </defs>`;

      // Left panel (x: 0..275): Eccentric rotor cross-section
      const cx = 135, cy = 138, rStator = 84, rRotor = 50, ecc = 15;
      const rx = cx + ecc, ry = cy;
      html += `<text x="14" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">WHY SWIRL DRIVES +kₓᵧ</text>`;
      // Stator circle
      html += `<circle cx="${cx}" cy="${cy}" r="${rStator}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.6" />`;
      // High-pressure lobe dragged by swirl ahead of minimum clearance (at angle 0 -> shifted CCW by swirl)
      const shiftDeg = Math.max(-25, Math.min(55, meanSwirl * 55));
      const ang1 = (-25 - shiftDeg) * Math.PI / 180;
      const ang2 = (25 - shiftDeg) * Math.PI / 180;
      const lx1 = cx + (rStator - 6) * Math.cos(ang1), ly1 = cy + (rStator - 6) * Math.sin(ang1);
      const lx2 = cx + (rStator - 6) * Math.cos(ang2), ly2 = cy + (rStator - 6) * Math.sin(ang2);
      html += `<path d="M ${lx1.toFixed(1)} ${ly1.toFixed(1)} A ${rStator - 6} ${rStator - 6} 0 0 1 ${lx2.toFixed(1)} ${ly2.toFixed(1)}" fill="none" stroke="var(--plot-orange)" stroke-width="8" stroke-opacity="0.45" stroke-linecap="round" />`;
      // Eccentric rotor
      html += `<circle cx="${rx}" cy="${ry}" r="${rRotor}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.8" />`;
      html += `<circle cx="${rx}" cy="${ry}" r="3.5" fill="var(--plot-blue)" />`;
      // Spin arrow CCW
      html += `<path d="M ${rx + 20} ${ry - 18} A 26 26 0 0 0 ${rx - 20} ${ry - 18}" fill="none" stroke="var(--plot-blue)" stroke-width="1.5" marker-end="url(#sw-arr-blue)" />`;
      html += `<text x="${rx}" y="${ry - 26}" text-anchor="middle" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">Ω</text>`;

      // Destabilizing follower force F_t = k_xy * e (vertical, scaled by meanSwirl)
      const ftLen = Math.max(-42, Math.min(58, meanSwirl * 64));
      if (Math.abs(ftLen) > 4) {
        html += `<line x1="${rx}" y1="${ry}" x2="${rx}" y2="${(ry - ftLen).toFixed(1)}" stroke="var(--plot-red)" stroke-width="2.4" marker-end="url(#sw-arr-red)" />`;
        html += `<text x="${rx + 8}" y="${(ry - ftLen + (ftLen > 0 ? 4 : 10)).toFixed(1)}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">Fₜ (kₓᵧ·e)</text>`;
      }
      // Stabilizing direct damping force F_d = -c_xx * w * e (opposing forward whirl)
      html += `<line x1="${rx - 14}" y1="${ry}" x2="${rx - 14}" y2="${ry + 32}" stroke="var(--plot-green)" stroke-width="2" marker-end="url(#sw-arr-green)" />`;
      html += `<text x="${rx - 18}" y="${ry + 43}" text-anchor="end" fill="var(--plot-green)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">F_d (−cₓₓωe)</text>`;

      // Right panel (x: 310..740): Swirl velocity ratio V_i / (Omega*R) along cavities
      const pL = 338, pR = 736, pT = 34, pB = 216;
      const pW = pR - pL, pH = pB - pT;
      const yMin = -0.3, yMax = 1.1;
      const sx = (i) => pL + (i / (ratios.length - 1)) * pW;
      const sy = (val) => pT + ((yMax - val) / (yMax - yMin)) * pH;

      html += `<text x="${pL}" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">CAVITY SWIRL RATIO Vᵢ / (Ω·R) ALONG SEAL</text>`;

      [-0.2, 0.0, 0.5, 1.0].forEach((gv) => {
        const gy = sy(gv);
        html += `<line x1="${pL}" y1="${gy.toFixed(1)}" x2="${pR}" y2="${gy.toFixed(1)}" stroke="${gv === 0 ? "var(--border-strong)" : gv === 0.5 ? "var(--plot-orange)" : "var(--grid-line)"}" stroke-width="${gv === 0.5 ? 1.2 : 1}" ${gv === 0.5 ? 'stroke-dasharray="4 3"' : ""} />`;
        html += `<text x="${pL - 6}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${gv.toFixed(1)}</text>`;
      });
      html += `<text x="${pR - 4}" y="${(sy(0.5) - 5).toFixed(1)}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5">asymptotic ~0.5 ΩR</text>`;

      let dPath = "";
      ratios.forEach((rv, i) => {
        dPath += `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(rv).toFixed(1)} `;
      });
      html += `<path d="${dPath}" fill="none" stroke="var(--plot-blue)" stroke-width="2.4" />`;
      ratios.forEach((rv, i) => {
        html += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(rv).toFixed(1)}" r="${i === 0 ? 4.5 : 3}" fill="${i === 0 ? "var(--plot-orange)" : "var(--plot-blue)"}" />`;
      });
      [0, 5, 10, 15].forEach((i) => {
        html += `<text x="${sx(i).toFixed(1)}" y="${pB + 16}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">cav ${i}</text>`;
      });

      svg.innerHTML = html;
    }

    [sPre, sRpm, cJk].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // ---------- Figure 4: Interactive 8x8 Cavity Perturbation Block Explorer ----------
  function initPerturbationExplorer() {
    const grid = document.getElementById("pert-grid");
    if (!grid) return;
    const inspector = document.getElementById("pert-inspector");
    const tabBtns = document.querySelectorAll(".seg-btn[data-pblock]");
    let mode = "diag";

    const rowNames = ["C₀", "C₁", "C₂", "C₃", "M₀", "M₁", "M₂", "M₃"];
    const colNames = ["p₀", "p₁", "p₂", "p₃", "v₀", "v₁", "v₂", "v₃"];

    const diagEntries = {
      "0,0": ["cf₁", "nz-xz", "Continuity unsteady + convective pressure term: ω·cg[0] + cg[1].", "labyrinth_seal.py:663, 674"],
      "0,1": ["cf₂", "nz-xz", "Continuity through-flow pressure gradient: cg[3].", "labyrinth_seal.py:664, 675"],
      "0,4": ["cf₃", "nz-yz", "Continuity swirl-velocity divergence coupling: cg[2].", "labyrinth_seal.py:665, 676"],
      "1,0": ["cf₂", "nz-xz", "Continuity through-flow pressure gradient: cg[3].", "labyrinth_seal.py:664, 677"],
      "1,1": ["−cf₁", "nz-xz", "Sine harmonic counterpart: −(ω·cg[0] + cg[1]).", "labyrinth_seal.py:678"],
      "1,5": ["−cf₃", "nz-yz", "Continuity swirl-velocity coupling: −cg[2].", "labyrinth_seal.py:679"],
      "2,2": ["cf₄", "nz-xz", "Backward-whirl harmonic continuity term: −ω·cg[0] + cg[1].", "labyrinth_seal.py:666, 680"],
      "2,3": ["cf₂", "nz-xz", "Continuity through-flow pressure gradient: cg[3].", "labyrinth_seal.py:681"],
      "2,6": ["cf₃", "nz-yz", "Continuity swirl-velocity coupling: cg[2].", "labyrinth_seal.py:682"],
      "3,2": ["cf₂", "nz-xz", "Continuity through-flow pressure gradient: cg[3].", "labyrinth_seal.py:683"],
      "3,3": ["−cf₄", "nz-xz", "Backward-whirl harmonic counterpart: −(−ω·cg[0] + cg[1]).", "labyrinth_seal.py:684"],
      "3,7": ["−cf₃", "nz-yz", "Continuity swirl-velocity coupling: −cg[2].", "labyrinth_seal.py:685"],
      "4,0": ["cf₅", "nz-tor", "Tangential pressure gradient driving swirl: cx[0] = A / R.", "labyrinth_seal.py:593, 686"],
      "4,1": ["cf₆", "nz-tor", "Pressure sensitivity of shear & momentum exchange: cx[6].", "labyrinth_seal.py:613, 687"],
      "4,4": ["cf₇", "nz-gyro", "Momentum unsteady + convective swirl inertia: ω·cx[1] + cx[2].", "labyrinth_seal.py:669, 688"],
      "4,5": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping on swirl: cx[3].", "labyrinth_seal.py:608, 689"],
      "5,0": ["cf₆", "nz-tor", "Pressure sensitivity of shear & momentum exchange: cx[6].", "labyrinth_seal.py:690"],
      "5,1": ["−cf₅", "nz-tor", "Harmonic tangential pressure gradient: −cx[0].", "labyrinth_seal.py:691"],
      "5,4": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping: cx[3].", "labyrinth_seal.py:692"],
      "5,5": ["−cf₇", "nz-gyro", "Harmonic momentum inertia: −(ω·cx[1] + cx[2]).", "labyrinth_seal.py:693"],
      "6,2": ["cf₅", "nz-tor", "Backward-whirl tangential pressure gradient: cx[0].", "labyrinth_seal.py:694"],
      "6,3": ["cf₆", "nz-tor", "Pressure sensitivity of momentum: cx[6].", "labyrinth_seal.py:695"],
      "6,6": ["cf₉", "nz-gyro", "Backward-whirl swirl inertia: −ω·cx[1] + cx[2].", "labyrinth_seal.py:671, 696"],
      "6,7": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping: cx[3].", "labyrinth_seal.py:697"],
      "7,2": ["cf₆", "nz-tor", "Pressure sensitivity of momentum: cx[6].", "labyrinth_seal.py:698"],
      "7,3": ["−cf₅", "nz-tor", "Backward-whirl pressure gradient: −cx[0].", "labyrinth_seal.py:699"],
      "7,6": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping: cx[3].", "labyrinth_seal.py:700"],
      "7,7": ["−cf₉", "nz-gyro", "Backward-whirl swirl inertia: −(−ω·cx[1] + cx[2]).", "labyrinth_seal.py:701"],
    };

    const upMap = {
      "0,1": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:588, 655"],
      "1,0": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:655"],
      "2,3": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:655"],
      "3,2": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:655"],
      "4,1": ["cg₈", "nz-tor", "Upstream pressure momentum-flux coupling: cg[8].", "labyrinth_seal.py:591, 653"],
      "5,0": ["cg₈", "nz-tor", "Upstream pressure momentum-flux coupling: cg[8].", "labyrinth_seal.py:653"],
      "6,3": ["cg₈", "nz-tor", "Upstream pressure momentum-flux coupling: cg[8].", "labyrinth_seal.py:653"],
      "7,2": ["cg₈", "nz-tor", "Upstream pressure momentum-flux coupling: cg[8].", "labyrinth_seal.py:653"],
      "4,5": ["cx₄", "nz-gyro", "Swirl convected from cavity i−1 into cavity i: cx[4] = −mdot·kout[i−1].", "labyrinth_seal.py:611, 651"],
      "5,4": ["cx₄", "nz-gyro", "Swirl convected from cavity i−1 into cavity i: cx[4].", "labyrinth_seal.py:651"],
      "6,7": ["cx₄", "nz-gyro", "Swirl convected from cavity i−1 into cavity i: cx[4].", "labyrinth_seal.py:651"],
      "7,6": ["cx₄", "nz-gyro", "Swirl convected from cavity i−1 into cavity i: cx[4].", "labyrinth_seal.py:651"],
    };

    const dnMap = {
      "0,1": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow across tooth i+1: cg[4].", "labyrinth_seal.py:583, 659"],
      "1,0": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow: cg[4].", "labyrinth_seal.py:659"],
      "2,3": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow: cg[4].", "labyrinth_seal.py:659"],
      "3,2": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow: cg[4].", "labyrinth_seal.py:659"],
    };

    function render() {
      const map = mode === "diag" ? diagEntries : mode === "up" ? upMap : dnMap;
      grid.style.gridTemplateColumns = "36px repeat(8, 34px)";
      grid.innerHTML = "";
      const corner = document.createElement("div");
      corner.className = "mat-hdr";
      corner.textContent = mode === "diag" ? "Aᵢ,ᵢ" : mode === "up" ? "Aᵢ,ᵢ₋₁" : "Aᵢ,ᵢ₊₁";
      grid.appendChild(corner);
      colNames.forEach((c) => {
        const h = document.createElement("div");
        h.className = "mat-hdr";
        h.textContent = c;
        grid.appendChild(h);
      });
      for (let r = 0; r < 8; r++) {
        const rh = document.createElement("div");
        rh.className = "mat-hdr";
        rh.textContent = rowNames[r];
        grid.appendChild(rh);
        for (let c = 0; c < 8; c++) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "mat-cell";
          btn.style.width = "34px";
          const info = map[`${r},${c}`];
          if (info) {
            btn.classList.add(info[1]);
            btn.textContent = info[0];
          } else {
            btn.textContent = "·";
          }
          btn.addEventListener("click", () => {
            grid.querySelectorAll(".mat-cell.selected").forEach((el) => el.classList.remove("selected"));
            btn.classList.add("selected");
            const eqType = r < 4 ? "Continuity equation" : "Tangential momentum equation";
            if (info) {
              inspector.innerHTML = `
                <h4>${corner.textContent}[${r}, ${c}] · (${rowNames[r]}, ${colNames[c]})</h4>
                <p><strong>Equation:</strong> ${eqType}</p>
                <p><strong>Entry:</strong> <code>${info[0]}</code></p>
                <p>${info[2]}</p>
                <p><strong>Source:</strong> <code>${info[3]}</code></p>`;
            } else {
              inspector.innerHTML = `
                <h4>${corner.textContent}[${r}, ${c}] = 0</h4>
                <p>No coupling between <code>${rowNames[r]}</code> (${eqType}) and <code>${colNames[c]}</code> in this block.</p>`;
            }
          });
          grid.appendChild(btn);
        }
      }
    }

    tabBtns.forEach((b) => {
      b.addEventListener("click", () => {
        tabBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        mode = b.dataset.pblock;
        render();
      });
    });
    render();
  }

  function initAll() {
    initSealAnatomy();
    initPressureExplorer();
    initSwirlExplorer();
    initPerturbationExplorer();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
