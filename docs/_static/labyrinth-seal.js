/* Interactive 3D/2D figures, animations, live LabyrinthSolver port, equation hover
   tooltips & symbol drawer for docs/theory_and_code/labyrinth_seal.md */

(function () {
  // ---------- Constants mirroring ross/seals/labyrinth_seal.py ----------
  const R_UNIVERSAL = 8314.0;
  const BLASIUS_C = 0.079;
  const BLASIUS_N = -0.25;
  const JK_MAP = { stator: 0.15, rotor: 0.35, inter: 0.90 };
  const MAX_LEAKAGE_ITERATIONS = 200;
  const PERT_DOFS = 8;
  const CONTINUITY_ROWS = [0, 1, 2, 3];
  const MOMENTUM_ROWS = [4, 5, 6, 7];
  const SWAPPED_PRESSURE_COLS = [1, 0, 3, 2];
  const SWAPPED_VELOCITY_COLS = [5, 4, 7, 6];
  const RHS_ROWS = [1, 3, 4, 6];

  // Childs & Scharrer (1986) 16-tooth air benchmark defaults (COMMON_PARAMS in test_labyrinth.py)
  const AIR_DEFAULTS = {
    nTeeth: 16,
    pIn: 308000,
    pOut: 94300,
    tIn: 283.15,
    cr: 0.0003,
    pitch: 0.003175,
    toothHeight: 0.003175,
    toothWidth: 0.0001524,
    radius: 0.0725,
    sealType: "inter",
    rpm: 8000,
    preswirl: 0.98,
    useJennyKanki: false,
    molarMass: 28.96807,
    gamma: 1.41,
    refT: [283.15, 282.60903080958565],
    refMu: [1.7746561138374613e-5, 1.7687886306966975e-5],
  };

  // Precomputed HEOS methane 1-D inlet isentrope tables for Figure 3 (RealGas vs IdealGas)
  const REALGAS_METHANE = {
    ch4_20_10: {
      title: "Methane 20 → 10 MPa (300 K, dense supercritical)",
      pIn: 20.0,
      pOut: 10.0,
      pMin: 5.0,
      tIn: 300.0,
      gammaIn: 1.9097,
      p: [5.0, 5.239, 5.553, 5.886, 6.239, 6.613, 7.01, 7.43, 7.876, 8.348, 8.849, 9.379, 9.942, 10.538, 11.17, 11.84, 12.55, 13.303, 14.101, 14.947, 15.843, 16.793, 17.801, 18.868, 20.0],
      tReal: [211.0, 213.72, 217.17, 220.65, 224.17, 227.72, 231.31, 234.92, 238.57, 242.25, 245.96, 249.69, 253.45, 257.23, 261.03, 264.86, 268.7, 272.56, 276.44, 280.33, 284.24, 288.16, 292.09, 296.04, 300.0],
      tIdeal: [155.0, 158.48, 162.94, 167.52, 172.24, 177.08, 182.06, 187.19, 192.45, 197.87, 203.43, 209.16, 215.04, 221.09, 227.31, 233.71, 240.28, 247.04, 253.99, 261.14, 268.49, 276.04, 283.81, 291.79, 300.0],
      rhoReal: [68.54, 70.82, 73.74, 76.75, 79.84, 83.0, 86.25, 89.57, 92.97, 96.45, 99.99, 103.6, 107.27, 111.01, 114.8, 118.65, 122.55, 126.5, 130.49, 134.53, 138.61, 142.73, 146.88, 151.06, 155.28],
      rhoIdeal: [62.25, 63.78, 65.76, 67.79, 69.89, 72.06, 74.29, 76.59, 78.96, 81.41, 83.93, 86.53, 89.21, 91.97, 94.82, 97.76, 100.79, 103.91, 107.13, 110.44, 113.87, 117.39, 121.03, 124.78, 128.64],
      zReal: [0.6671, 0.6678, 0.6691, 0.6707, 0.6727, 0.6751, 0.678, 0.6813, 0.6851, 0.6894, 0.6943, 0.6997, 0.7056, 0.7121, 0.7193, 0.727, 0.7354, 0.7445, 0.7543, 0.7648, 0.7759, 0.7879, 0.8006, 0.8141, 0.8285],
      pKappaT: [1.6515, 1.6347, 1.612, 1.5874, 1.5611, 1.5332, 1.5036, 1.4727, 1.4406, 1.4073, 1.3732, 1.3383, 1.3028, 1.267, 1.231, 1.195, 1.1591, 1.1235, 1.0883, 1.0537, 1.0198, 0.9867, 0.9545, 0.9232, 0.8929],
      note: "At 20 MPa / 300 K, Z_in = 0.829 lifts real density +20.7% above ideal gas; p·κ_T spans 0.89 → 1.65 along the table.",
    },
    ch4_8_3: {
      title: "Methane 8 → 3 MPa (300 K, test_labyrinth.py DENSE_GAS)",
      pIn: 8.0,
      pOut: 3.0,
      pMin: 1.5,
      tIn: 300.0,
      gammaIn: 1.5778,
      p: [1.5, 1.587, 1.702, 1.827, 1.96, 2.102, 2.256, 2.42, 2.596, 2.785, 2.988, 3.206, 3.44, 3.69, 3.959, 4.248, 4.557, 4.89, 5.246, 5.628, 6.038, 6.478, 6.95, 7.457, 8.0],
      tReal: [192.66, 195.57, 199.27, 203.04, 206.89, 210.81, 214.8, 218.88, 223.03, 227.25, 231.56, 235.94, 240.4, 244.94, 249.57, 254.26, 259.04, 263.9, 268.83, 273.84, 278.93, 284.09, 289.32, 294.63, 300.0],
      tIdeal: [162.52, 165.9, 170.23, 174.67, 179.23, 183.9, 188.7, 193.62, 198.68, 203.86, 209.18, 214.64, 220.24, 225.98, 231.88, 237.93, 244.14, 250.51, 257.04, 263.75, 270.63, 277.69, 284.94, 292.37, 300.0],
      rhoReal: [16.96, 17.7, 18.67, 19.7, 20.77, 21.91, 23.1, 24.36, 25.68, 27.07, 28.54, 30.08, 31.7, 33.4, 35.19, 37.06, 39.03, 41.1, 43.27, 45.54, 47.92, 50.41, 53.02, 55.74, 58.59],
      rhoIdeal: [17.81, 18.46, 19.3, 20.18, 21.1, 22.06, 23.07, 24.12, 25.22, 26.37, 27.57, 28.82, 30.14, 31.51, 32.95, 34.45, 36.02, 37.66, 39.38, 41.18, 43.05, 45.02, 47.07, 49.21, 51.46],
      zReal: [0.8856, 0.8843, 0.8828, 0.8813, 0.8798, 0.8784, 0.8771, 0.8759, 0.8747, 0.8736, 0.8726, 0.8718, 0.8711, 0.8705, 0.8701, 0.8698, 0.8697, 0.8699, 0.8702, 0.8708, 0.8717, 0.8728, 0.8743, 0.8761, 0.8783],
      pKappaT: [1.1417, 1.1433, 1.1452, 1.147, 1.1486, 1.1502, 1.1515, 1.1527, 1.1536, 1.1543, 1.1548, 1.1549, 1.1547, 1.1542, 1.1533, 1.1519, 1.15, 1.1477, 1.1448, 1.1413, 1.1371, 1.1323, 1.1268, 1.1205, 1.1134],
      note: "Standard dense-gas unit test in test_labyrinth.py: Z ≈ 0.87–0.88 raises real leakage +4.5% and |k_xx| +13.3%.",
    },
    ch4_35_15: {
      title: "Methane 35 → 15 MPa (350 K, strong p·κ_T swing)",
      pIn: 35.0,
      pOut: 15.0,
      pMin: 7.5,
      tIn: 350.0,
      gammaIn: 1.6586,
      p: [7.5, 7.899, 8.427, 8.99, 9.591, 10.233, 10.917, 11.647, 12.426, 13.256, 14.143, 15.088, 16.097, 17.174, 18.322, 19.547, 20.854, 22.249, 23.736, 25.323, 27.017, 28.823, 30.75, 32.806, 35.0],
      tReal: [242.12, 245.49, 249.74, 254.03, 258.35, 262.72, 267.11, 271.54, 276.0, 280.49, 285.0, 289.53, 294.09, 298.66, 303.26, 307.87, 312.5, 317.14, 321.8, 326.47, 331.15, 335.84, 340.55, 345.27, 350.0],
      tIdeal: [189.86, 193.8, 198.84, 204.02, 209.33, 214.78, 220.37, 226.11, 232.0, 238.04, 244.23, 250.59, 257.12, 263.81, 270.68, 277.72, 284.95, 292.37, 299.98, 307.79, 315.81, 324.03, 332.46, 341.12, 350.0],
      rhoReal: [83.18, 86.05, 89.72, 93.49, 97.35, 101.3, 105.34, 109.46, 113.66, 117.93, 122.28, 126.69, 131.17, 135.71, 140.31, 144.96, 149.66, 154.4, 159.19, 164.02, 168.89, 173.8, 178.74, 183.71, 188.71],
      rhoIdeal: [76.23, 78.64, 81.77, 85.03, 88.41, 91.93, 95.59, 99.39, 103.35, 107.46, 111.74, 116.18, 120.81, 125.62, 130.61, 135.81, 141.22, 146.84, 152.68, 158.76, 165.07, 171.64, 178.47, 185.58, 192.96],
      zReal: [0.7186, 0.7215, 0.7257, 0.7305, 0.7359, 0.7419, 0.7487, 0.7561, 0.7643, 0.7733, 0.7831, 0.7937, 0.8052, 0.8176, 0.8309, 0.8452, 0.8604, 0.8767, 0.8941, 0.9125, 0.9321, 0.9529, 0.9748, 0.998, 1.0225],
      pKappaT: [1.3815, 1.3609, 1.3337, 1.3053, 1.2756, 1.245, 1.2135, 1.1813, 1.1487, 1.1158, 1.0828, 1.0499, 1.0171, 0.9848, 0.953, 0.9218, 0.8913, 0.8617, 0.833, 0.8052, 0.7784, 0.7526, 0.7278, 0.7041, 0.6813],
      note: "Above the Z(p) minimum (~16 MPa), p·κ_T drops to 0.68 at 35 MPa — using (p/R)·cg0 instead of ρA/R would mis-scale cg2 by >30%.",
    },
  };

  const prefersReducedMotion =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- 1. Exact Brent root finder (mirrors scipy.optimize.brentq) ----------
  function brentq(f, a, b, xtol = 1e-14, maxIter = 120) {
    let fa = f(a);
    let fb = f(b);
    if (fa === 0) return a;
    if (fb === 0) return b;
    let c = a;
    let fc = fa;
    let d = b - a;
    let e = d;
    for (let iter = 0; iter < maxIter; iter++) {
      if ((fb > 0 && fc > 0) || (fb < 0 && fc < 0)) {
        c = a;
        fc = fa;
        d = e = b - a;
      }
      if (Math.abs(fc) < Math.abs(fb)) {
        a = b;
        b = c;
        c = a;
        fa = fb;
        fb = fc;
        fc = fa;
      }
      const tol1 = 2e-15 * Math.abs(b) + 0.5 * xtol;
      const xm = 0.5 * (c - b);
      if (Math.abs(xm) <= tol1 || fb === 0) return b;
      if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
        const s = fb / fa;
        let p, q;
        if (a === c) {
          p = 2 * xm * s;
          q = 1 - s;
        } else {
          q = fa / fc;
          const r = fb / fc;
          p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1));
          q = (q - 1) * (r - 1) * (s - 1);
        }
        if (p > 0) q = -q;
        p = Math.abs(p);
        const min1 = 3 * xm * q - Math.abs(tol1 * q);
        const min2 = Math.abs(e * q);
        if (2 * p < (min1 < min2 ? min1 : min2)) {
          e = d;
          d = p / q;
        } else {
          d = xm;
          e = d;
        }
      } else {
        d = xm;
        e = d;
      }
      a = b;
      fa = fb;
      if (Math.abs(d) > tol1) b += d;
      else b += xm > 0 ? tol1 : -tol1;
      fb = f(b);
    }
    return b;
  }

  // ---------- 2. Geometry closures (exact mirrors of labyrinth_seal.py) ----------
  function vermesDischargeCoeff(toothWidth, cr) {
    const wCr = toothWidth / cr;
    return (
      0.67675 -
      0.08519 * wCr +
      0.0878 * wCr * wCr -
      0.01819 * wCr * wCr * wCr +
      0.00111 * wCr * wCr * wCr * wCr
    );
  }

  function vermesCarryover(pitch, toothWidth, cr, sealType) {
    if (sealType === "inter") return 0.0;
    return 8.52 / ((pitch - toothWidth) / cr + 7.23);
  }

  function wettedAreaRatios(sealType, toothHeight, pitch) {
    if (sealType === "inter") {
      const a = (toothHeight + pitch) / pitch;
      return { ar: a, as: a };
    }
    if (sealType === "rotor") {
      return { ar: (2 * toothHeight + pitch) / pitch, as: 1.0 };
    }
    return { ar: 1.0, as: (2 * toothHeight + pitch) / pitch };
  }

  // ---------- 3. Exact IdealGas + LabyrinthSolver base-flow port ----------
  function solveLabyrinthBaseFlow(rawOpts) {
    const opts = Object.assign({}, AIR_DEFAULTS, rawOpts || {});
    const {
      nTeeth,
      pIn,
      pOut,
      tIn,
      cr,
      pitch,
      toothHeight,
      toothWidth,
      radius,
      sealType,
      rpm,
      preswirl,
      useJennyKanki,
      molarMass,
      gamma,
      refT,
      refMu,
    } = opts;

    const R = R_UNIVERSAL / molarMass;
    const gam1 = 1.0 / gamma;
    const gam2 = (gamma - 1.0) / gamma;
    const gam3 = 2.0 / gam2;
    const gam4 = R * gam3;
    const gam5 = 1.0 / gam2;
    const gam7 = 2.0 / (gamma + 1.0);

    const nStations = nTeeth + 1;
    const nCavities = nTeeth - 1;
    const ndof = PERT_DOFS * nCavities;

    const cd = vermesDischargeCoeff(toothWidth, cr);
    const carryRaw = vermesCarryover(pitch, toothWidth, cr, sealType);
    const carry = Math.min(0.99, Math.max(0.0, carryRaw));

    // Stage 1: Vermes initial leakage estimate (_vermes_leakage, lines 245-290)
    const overallPR = pOut / pIn;
    const n = nTeeth - 1;
    const flowDeriv = (r) => {
      const num = -2 * (n + 1) + 2 * r * Math.log(r) + 1 / r - r;
      const den = Math.sqrt(1 - r * r) * Math.pow(n - Math.log(r), 1.5);
      return num / den;
    };
    const prChokeVermes = brentq(flowDeriv, 1e-3, 0.99, 1e-12, 100);
    const rEval = overallPR < prChokeVermes ? prChokeVermes : overallPR;
    const eta = Math.sqrt((1 - rEval * rEval) / (nTeeth - Math.log(rEval)));
    const carryVelRatio = 1.0 / Math.sqrt(1.0 - carry);
    let vf = 1.014 * cd * carryVelRatio * eta;
    if (sealType === "inter") vf /= 1.014;
    let mdot = (vf * pIn * cr) / Math.sqrt(R * tIn);
    const mdotVermes = mdot;

    // IdealGas throttle touch points (gas_model.py:1490-1523)
    function throttleMassFlux(pPrev, pr, rhoPrev, tPrev, wPrev) {
      const head = carry * wPrev * wPrev + gam4 * tPrev * (1.0 - Math.pow(pr, gam2));
      if (head <= 0) return 0.0;
      return cd * cr * rhoPrev * Math.pow(pr, gam1) * Math.sqrt(head);
    }

    function throatVelocity(mVal, pPrev, pr, tPrev) {
      return (mVal * R * tPrev) / (cd * pPrev * Math.pow(pr, gam1) * cr);
    }

    function criticalPr(wPrev, tPrev) {
      return Math.pow(gam7 + (carry * wPrev * wPrev) / (gam4 * tPrev), gam5);
    }

    const pr = new Float64Array(nTeeth);
    const prCritArr = new Float64Array(nTeeth);
    const p = new Float64Array(nStations);
    const w = new Float64Array(nStations);
    const rho = new Float64Array(nStations);
    const t = new Float64Array(nStations);

    function march(mVal) {
      w[0] = 0.0;
      p[0] = pIn;
      t[0] = tIn;
      rho[0] = pIn / (R * tIn);
      for (let i = 1; i <= nTeeth; i++) {
        const cpr = criticalPr(w[i - 1], t[i - 1]);
        prCritArr[i - 1] = cpr;
        const prHigh = 0.9999999;
        const res = (r) => mVal - throttleMassFlux(p[i - 1], r, rho[i - 1], t[i - 1], w[i - 1]);
        if (res(cpr) >= 0) return i;
        let prSol;
        if (res(prHigh) <= 0) {
          prSol = prHigh;
        } else {
          prSol = brentq(res, cpr, prHigh, 1e-14, 100);
        }
        pr[i - 1] = prSol;
        p[i] = prSol * p[i - 1];
        w[i] = throatVelocity(mVal, p[i - 1], prSol, t[i - 1]);
        rho[i] = rho[i - 1] * Math.pow(prSol, gam1);
        t[i] = t[i - 1] * Math.pow(prSol, gam2);
      }
      return null;
    }

    // Stage 2: Outer leakage bisection (_solve_pressure_distribution, lines 377-469)
    const tolOutlet = 1e-5;
    const tolChoked = 0.005;
    let mLow = 0.0;
    let mHigh = mdot * 5.0;
    let lastChokesAtHigh = false;
    let chokeOnset = false;
    let errOut = 0.0;

    for (let iter = 0; iter < MAX_LEAKAGE_ITERATIONS; iter++) {
      const chokedStation = march(mdot);
      if (chokedStation === null) {
        const outCrit = criticalPr(w[nTeeth - 1], t[nTeeth - 1]);
        errOut = (p[nTeeth] - pOut) / pOut;
        const nearChoked = Math.abs(pr[nTeeth - 1] - outCrit) / outCrit <= tolChoked;
        if (Math.abs(errOut) < tolOutlet || (nearChoked && errOut > 0)) {
          break;
        }
      }
      const mOld = mdot;
      if (chokedStation !== null || errOut < 0) {
        mdot = 0.5 * (mLow + mdot);
        mHigh = mOld;
        lastChokesAtHigh = chokedStation === nTeeth;
      } else {
        mdot = 0.5 * (mHigh + mdot);
        mLow = mOld;
      }
      if (mdot === mOld) {
        if (lastChokesAtHigh && mLow > 0) {
          mdot = mLow;
          march(mdot);
          chokeOnset = true;
          break;
        }
        mLow = 0.0;
        mHigh = mdot * 5.0;
        lastChokesAtHigh = false;
      }
    }

    const outletCrit = criticalPr(w[nTeeth - 1], t[nTeeth - 1]);
    const choked =
      chokeOnset || Math.abs(pr[nTeeth - 1] - outletCrit) / outletCrit <= tolChoked;
    const totalLeakage = mdot * 2.0 * Math.PI * (radius + 0.5 * cr);

    // Stage 3: Swirl velocities & cg/cx base-flow gradients (_solve_swirl_velocities, lines 471-625)
    const omegaRot = (rpm * 2.0 * Math.PI) / 60.0;
    const uSurface = radius * omegaRot;
    const mFactor = useJennyKanki ? JK_MAP[sealType] : 1.0;
    const { ar, as: as_ } = wettedAreaRatios(sealType, toothHeight, pitch);
    const cavityHeight = cr + toothHeight;
    const dh = (2.0 * cavityHeight * pitch) / (cavityHeight + pitch);
    const area = cavityHeight * pitch;

    const v = new Float64Array(nStations);
    const vin = new Float64Array(nStations);
    const vout = new Float64Array(nStations);
    const kout = new Float64Array(nStations);
    const taur = new Float64Array(nStations);
    const taus = new Float64Array(nStations);
    const cg = Array.from({ length: 9 }, () => new Float64Array(nStations));
    const cx = Array.from({ length: 8 }, () => new Float64Array(nStations));

    const v0 = preswirl * uSurface;
    v[0] = v0;
    vin[0] = v0;
    vout[0] = v0;
    kout[0] = useJennyKanki ? 0.0 : 1.0;

    // Two-point Sutherland fit (labyrinth_seal.py:516-522)
    const phi1 = Math.pow(refT[0], 1.5) / refMu[0];
    const phi2 = Math.pow(refT[1], 1.5) / refMu[1];
    const suthB = (refT[1] - refT[0]) / (phi2 - phi1);
    const suthS = suthB * phi1 - refT[0];

    if (omegaRot !== 0 || v0 !== 0) {
      for (let i = 1; i < nTeeth; i++) {
        vin[i] = vout[i - 1];
        const mu = (suthB * Math.sqrt(t[i])) / (1.0 + suthS / t[i]);
        const nu = mu / rho[i];

        const wallShear = (vel) => {
          const av = Math.abs(vel);
          if (av === 0) return 0.0;
          const sign = vel >= 0 ? 1.0 : -1.0;
          return (
            0.5 *
            rho[i] *
            vel *
            vel *
            BLASIUS_C *
            Math.pow((av * dh) / nu, BLASIUS_N) *
            sign
          );
        };

        const momRes = (vg) =>
          mdot * (vg - vin[i]) -
          pitch * (wallShear(uSurface - vg) * ar - wallShear(vg) * as_);

        const cSound = Math.sqrt(gamma * R * t[i]);
        const vSwirl = brentq(momRes, -cSound, cSound, 1e-12, 120);
        const vRel = uSurface - vSwirl;

        v[i] = vSwirl;
        vout[i] = vin[i] * (1.0 - mFactor) + vSwirl * mFactor;
        kout[i] = useJennyKanki ? vout[i] / vSwirl : 1.0;
        taur[i] = wallShear(vRel);
        taus[i] = wallShear(vSwirl);

        // Continuity gradient table cg[0..8, i] (lines 570-591)
        cg[0][i] = area / (R * t[i]);
        cg[1][i] = (v[i] / radius) * cg[0][i];
        cg[2][i] = (p[i] / radius) * (area / (R * t[i]));
        cg[3][i] =
          mdot *
          p[i] *
          (1.0 / (p[i] * p[i] - p[i + 1] * p[i + 1]) +
            1.0 / (p[i - 1] * p[i - 1] - p[i] * p[i]));
        cg[4][i] = (-mdot * p[i + 1]) / (p[i] * p[i] - p[i + 1] * p[i + 1]);
        cg[5][i] = -rho[i] * pitch;
        cg[6][i] = (v[i] / radius) * cg[5][i];
        cg[7][i] = (-mdot * p[i - 1]) / (p[i - 1] * p[i - 1] - p[i] * p[i]);
        cg[8][i] = -cg[7][i] * mFactor * (v[i] - vin[i]);

        // Tangential momentum gradient table cx[0..7, i] (lines 593-625)
        cx[0][i] = area / radius;
        cx[1][i] = rho[i] * area;
        cx[2][i] = (v[i] / radius) * cx[1][i];
        const shearGradS =
          ((2.0 + BLASIUS_N) * taus[i] * as_ * pitch) / v[i];
        const shearGradR =
          ((2.0 + BLASIUS_N) * taur[i] * ar * pitch) / vRel;
        cx[3][i] = mdot * kout[i] + shearGradS + shearGradR;
        cx[4][i] = -mdot * kout[i - 1];
        cx[5][i] = 0.0;
        cx[6][i] =
          (-mdot * mFactor * (v[i] - vin[i]) * p[i]) /
            (p[i - 1] * p[i - 1] - p[i] * p[i]) +
          ((taus[i] * as_ - taur[i] * ar) * pitch) / p[i];
        const shearClearGrad =
          (-BLASIUS_N * taus[i] * as_ + BLASIUS_N * taur[i] * ar) *
          ((pitch * dh) / (2.0 * cavityHeight * cavityHeight));
        cx[7][i] =
          (mdot / cr) * mFactor * (vin[i] - v[i]) + shearClearGrad;
      }
    }

    return {
      opts,
      R,
      gamma,
      nTeeth,
      nStations,
      nCavities,
      ndof,
      cd,
      carry,
      carryRaw,
      ar,
      as: as_,
      dh,
      area,
      cavityHeight,
      mFactor,
      omegaRot,
      uSurface,
      mdot,
      mdotVermes,
      totalLeakage,
      choked,
      outletCrit,
      pr,
      prCritArr,
      p,
      w,
      rho,
      t,
      v,
      vin,
      vout,
      kout,
      taur,
      taus,
      cg,
      cx,
    };
  }

  // ---------- 4. Dense LU factorization & multi-RHS solve (mirrors lu_factor / lu_solve) ----------
  function luFactorSolve(A, rhsCols, n, wantCond) {
    // A is flat Float64Array(n * n) row-major; rhsCols is array of Float64Array(n)
    const lu = Float64Array.from(A);
    const piv = new Int32Array(n);
    for (let i = 0; i < n; i++) piv[i] = i;

    let normA = 0.0;
    if (wantCond) {
      for (let i = 0; i < n; i++) {
        let rowSum = 0.0;
        const off = i * n;
        for (let j = 0; j < n; j++) rowSum += Math.abs(A[off + j]);
        if (rowSum > normA) normA = rowSum;
      }
    }

    for (let k = 0; k < n; k++) {
      let maxR = k;
      let maxV = Math.abs(lu[k * n + k]);
      for (let i = k + 1; i < n; i++) {
        const av = Math.abs(lu[i * n + k]);
        if (av > maxV) {
          maxV = av;
          maxR = i;
        }
      }
      if (maxV < 1e-30) {
        return { sol: rhsCols.map(() => new Float64Array(n)), condEst: Infinity };
      }
      if (maxR !== k) {
        const tmpP = piv[k];
        piv[k] = piv[maxR];
        piv[maxR] = tmpP;
        const offK = k * n;
        const offM = maxR * n;
        for (let j = 0; j < n; j++) {
          const tmp = lu[offK + j];
          lu[offK + j] = lu[offM + j];
          lu[offM + j] = tmp;
        }
      }
      const diag = lu[k * n + k];
      for (let i = k + 1; i < n; i++) {
        const f = lu[i * n + k] / diag;
        lu[i * n + k] = f;
        if (f !== 0) {
          const offI = i * n;
          const offK = k * n;
          for (let j = k + 1; j < n; j++) {
            lu[offI + j] -= f * lu[offK + j];
          }
        }
      }
    }

    function solveVec(b) {
      const x = new Float64Array(n);
      for (let i = 0; i < n; i++) x[i] = b[piv[i]];
      for (let i = 1; i < n; i++) {
        let s = x[i];
        const off = i * n;
        for (let j = 0; j < i; j++) s -= lu[off + j] * x[j];
        x[i] = s;
      }
      for (let i = n - 1; i >= 0; i--) {
        let s = x[i];
        const off = i * n;
        for (let j = i + 1; j < n; j++) s -= lu[off + j] * x[j];
        x[i] = s / lu[off + i];
      }
      return x;
    }

    const sol = rhsCols.map((b) => solveVec(b));

    let condEst = NaN;
    if (wantCond) {
      // Exact ||A^-1||_inf via n solves for small n (e.g. n <= 160 -> ~1 ms)
      let normInv = 0.0;
      const e = new Float64Array(n);
      const rowSums = new Float64Array(n);
      for (let col = 0; col < n; col++) {
        e[col] = 1.0;
        const invCol = solveVec(e);
        e[col] = 0.0;
        for (let r = 0; r < n; r++) rowSums[r] += Math.abs(invCol[r]);
      }
      for (let r = 0; r < n; r++) {
        if (rowSums[r] > normInv) normInv = rowSums[r];
      }
      condEst = normA * normInv;
    }
    return { sol, condEst };
  }

  // ---------- 5. Exact perturbation assembly & dynamic coefficient extraction ----------
  function solveLabyrinthWhirl(base, omegaWhirl, wantCond = false) {
    const nCav = base.nCavities;
    const ndof = base.ndof;
    const A = new Float64Array(ndof * ndof);
    const rhs0 = new Float64Array(ndof);
    const rhs1 = new Float64Array(ndof);

    const ecc = 0.6;
    const ampD = ecc * base.opts.cr;
    const ampC = ecc * base.opts.cr;
    const cg = base.cg;
    const cx = base.cx;

    const midStation = Math.max(1, Math.min(nCav, Math.floor(0.5 * base.nTeeth)));
    let cfSample = null;

    for (let i = 0; i < nCav; i++) {
      const row0 = PERT_DOFS * i;
      const st = i + 1;

      if (i > 0) {
        const up0 = PERT_DOFS * (i - 1);
        for (let k = 0; k < 4; k++) {
          A[(row0 + MOMENTUM_ROWS[k]) * ndof + (up0 + SWAPPED_VELOCITY_COLS[k])] = cx[4][st];
          A[(row0 + MOMENTUM_ROWS[k]) * ndof + (up0 + SWAPPED_PRESSURE_COLS[k])] = cg[8][st];
          A[(row0 + CONTINUITY_ROWS[k]) * ndof + (up0 + SWAPPED_PRESSURE_COLS[k])] = cg[7][st];
        }
      }
      if (i < nCav - 1) {
        const dn0 = PERT_DOFS * (i + 1);
        for (let k = 0; k < 4; k++) {
          A[(row0 + CONTINUITY_ROWS[k]) * ndof + (dn0 + SWAPPED_PRESSURE_COLS[k])] = cg[4][st];
          A[(row0 + MOMENTUM_ROWS[k]) * ndof + (dn0 + SWAPPED_PRESSURE_COLS[k])] = cx[5][st];
        }
      }

      const cf1 = omegaWhirl * cg[0][st] + cg[1][st];
      const cf2 = cg[3][st];
      const cf3 = cg[2][st];
      const cf4 = -omegaWhirl * cg[0][st] + cg[1][st];
      const cf5 = cx[0][st];
      const cf6 = cx[6][st];
      const cf7 = omegaWhirl * cx[1][st] + cx[2][st];
      const cf8 = cx[3][st];
      const cf9 = -omegaWhirl * cx[1][st] + cx[2][st];

      if (st === midStation) {
        cfSample = {
          station: st,
          cf1, cf2, cf3, cf4, cf5, cf6, cf7, cf8, cf9,
          cg4: cg[4][st],
          cg7: cg[7][st],
          cg8: cg[8][st],
          cx4: cx[4][st],
        };
      }

      const diagEntries = [
        [0, 0, cf1], [0, 1, cf2], [0, 4, cf3],
        [1, 0, cf2], [1, 1, -cf1], [1, 5, -cf3],
        [2, 2, cf4], [2, 3, cf2], [2, 6, cf3],
        [3, 2, cf2], [3, 3, -cf4], [3, 7, -cf3],
        [4, 0, cf5], [4, 1, cf6], [4, 4, cf7], [4, 5, cf8],
        [5, 0, cf6], [5, 1, -cf5], [5, 4, cf8], [5, 5, -cf7],
        [6, 2, cf5], [6, 3, cf6], [6, 6, cf9], [6, 7, cf8],
        [7, 2, cf6], [7, 3, -cf5], [7, 6, cf8], [7, 7, -cf9],
      ];
      for (let d = 0; d < diagEntries.length; d++) {
        const [r, c, val] = diagEntries[d];
        A[(row0 + r) * ndof + (row0 + c)] = val;
      }

      const fD = [
        0.5 * (omegaWhirl * cg[5][st] + cg[6][st]),
        0.5 * (-omegaWhirl * cg[5][st] + cg[6][st]),
        -0.5 * cx[7][st],
        -0.5 * cx[7][st],
      ];
      const fC = [-fD[0], fD[1], -fD[3], fD[2]];
      for (let k = 0; k < 4; k++) {
        const r = RHS_ROWS[k];
        rhs0[row0 + r] = (ampD / ecc) * fD[k];
        rhs1[row0 + r] = (ampC / ecc) * fC[k];
      }
    }

    const { sol, condEst } = luFactorSolve(A, [rhs0, rhs1], ndof, wantCond);
    const solD = sol[0];
    const solC = sol[1];

    let sKxx = 0.0;
    let sKxy = 0.0;
    let sCxx = 0.0;
    let sCxy = 0.0;
    for (let i = 0; i < nCav; i++) {
      const o = PERT_DOFS * i;
      sKxx += solD[o + 1] + solD[o + 3];
      sKxy += solC[o + 0] - solC[o + 2];
      sCxx += solD[o + 0] - solD[o + 2];
      sCxy += solC[o + 1] + solC[o + 3];
    }

    const scaleD = Math.PI * base.opts.radius * base.opts.pitch * (ecc / ampD);
    const scaleC = Math.PI * base.opts.radius * base.opts.pitch * (ecc / ampC);

    const kxx = scaleD * sKxx;
    const kxy = scaleC * sKxy;
    const cxx = omegaWhirl !== 0 ? (-scaleD / omegaWhirl) * sCxx : 0.0;
    const cxy = omegaWhirl !== 0 ? (scaleC / omegaWhirl) * sCxy : 0.0;
    const ceff = omegaWhirl !== 0 ? cxx - kxy / omegaWhirl : -Infinity;

    return {
      kxx,
      kyy: kxx,
      kxy,
      kyx: -kxy,
      cxx,
      cyy: cxx,
      cxy,
      cyx: -cxy,
      ceff,
      condEst,
      cfSample,
    };
  }

  // Expose exact solver for Node numerical parity verification
  if (typeof module !== "undefined" && module.exports) {
    Object.assign(module.exports, {
      vermesDischargeCoeff,
      vermesCarryover,
      wettedAreaRatios,
      solveLabyrinthBaseFlow,
      solveLabyrinthWhirl,
    });
  }

  // =========================================================================
  // Lazy Three.js ESM loader (shared single Three.js module instance, AMD-safe)
  // =========================================================================
  let threeLibPromise = null;
  function loadThreeLib() {
    if (!threeLibPromise) {
      threeLibPromise = Promise.all([
        import("https://cdn.jsdelivr.net/npm/three@0.175.0/+esm"),
        import("https://cdn.jsdelivr.net/npm/three@0.175.0/examples/jsm/controls/OrbitControls.js/+esm"),
        import("https://cdn.jsdelivr.net/npm/three@0.175.0/examples/jsm/environments/RoomEnvironment.js/+esm"),
      ]).then(([THREE, ctrl, env]) => ({
        THREE,
        OrbitControls: ctrl.OrbitControls,
        RoomEnvironment: env.RoomEnvironment,
      }));
    }
    return threeLibPromise;
  }

  // =========================================================================
  // Three.js 3D Labyrinth Seal Cutaway Viewer
  // Consistent with ross/interface/frontend/components/rotor3d_shapes.js & rotor3d_parts.js
  // =========================================================================
  function createLabyrinth3DViewer(stageEl, statusEl) {
    if (!stageEl) return null;

    const CUT = { from: Math.PI, to: 2.5 * Math.PI };
    const SEAL_FLANGE = 1.2;
    const SEAL_HEX = 0x77aca2;
    const SHAFT_HEX = 0x9aa7b4;
    const STEEL_HEX = 0xb4bcc4;

    let lib = null;
    let renderer = null;
    let scene = null;
    let camera = null;
    let controls = null;
    let rootGroup = null;
    let statorGroup = null;
    let rotorGroup = null;
    let cavityGroup = null;
    let whirlRingGroup = null;
    let flowGroup = null;
    let outlineMat = null;

    let cavitySectors = []; // [{ mesh, cavIdx, theta }]
    let flowArrows = [];
    let disposables = [];

    let sealType = "stator";
    let rotorMode = "full"; // "full" | "cut" | "ghost" | "none"
    let currentGeomKey = "";
    let currentClearDrawn = 0.055;
    let currentToothDrawn = 0.14;
    let currentNTeeth = 6;
    let currentZRange = [-0.75, 0.45];
    let currentPressNorm = [];
    let spinAngle = 0;
    let lastSpinPhase = 0;
    let isReady = false;
    let isVisible = true;

    function track(item) {
      if (item) disposables.push(item);
      return item;
    }

    function clearModelDisposables() {
      disposables.forEach((d) => {
        if (d && typeof d.dispose === "function") d.dispose();
      });
      disposables = [];
      cavitySectors = [];
      flowArrows = [];
      if (statorGroup) statorGroup.clear();
      if (rotorGroup) rotorGroup.clear();
      if (cavityGroup) cavityGroup.clear();
      if (whirlRingGroup) whirlRingGroup.clear();
      if (flowGroup) flowGroup.clear();
    }

    function themeToken(name, fallback) {
      const v = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    }

    function ensureCCW(profile) {
      let area = 0;
      for (let i = 0; i + 1 < profile.length; i++) {
        area += profile[i][0] * profile[i + 1][1] - profile[i + 1][0] * profile[i][1];
      }
      return area >= 0 ? profile : profile.slice().reverse();
    }

    // Full 360° solid of revolution around z-axis with sharp corner normals
    function revolveFull(THREE, rawProfile, segments) {
      const profile = ensureCCW(rawProfile);
      const bands = profile.length - 1;
      const position = new Float32Array(bands * segments * 18);
      const normal = new Float32Array(bands * segments * 18);
      const cos = [];
      const sin = [];
      for (let j = 0; j <= segments; j++) {
        const a = (j / segments) * Math.PI * 2;
        cos.push(Math.cos(a));
        sin.push(Math.sin(a));
      }
      let k = 0;
      for (let i = 0; i < bands; i++) {
        const [ra, za] = profile[i];
        const [rb, zb] = profile[i + 1];
        const len = Math.hypot(rb - ra, zb - za) || 1;
        const nr = (zb - za) / len;
        const nz = -(rb - ra) / len;
        for (let j = 0; j < segments; j++) {
          const quad = [
            [ra, za, j],
            [rb, zb, j + 1],
            [rb, zb, j],
            [ra, za, j],
            [ra, za, j + 1],
            [rb, zb, j + 1],
          ];
          for (const [r, z, m] of quad) {
            position[k] = r * cos[m];
            position[k + 1] = r * sin[m];
            position[k + 2] = z;
            normal[k] = nr * cos[m];
            normal[k + 1] = nr * sin[m];
            normal[k + 2] = nz;
            k += 3;
          }
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(position, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
      return track(g);
    }

    // Watertight 270° cutaway revolved solid from a0=π to a1=2.5π with exact planar section caps
    function revolveSector(THREE, rawProfile, a0, a1, segments) {
      const profile = ensureCCW(rawProfile);
      const bands = profile.length - 1;
      const sideVerts = bands * segments * 6;

      // Build planar cross-section cap triangles in (r, z) using ShapeGeometry
      const shape = new THREE.Shape();
      shape.moveTo(profile[0][0], profile[0][1]);
      for (let i = 1; i < profile.length - 1; i++) {
        shape.lineTo(profile[i][0], profile[i][1]);
      }
      shape.closePath();
      const capRaw = new THREE.ShapeGeometry(shape);
      const capFlat = capRaw.index ? capRaw.toNonIndexed() : capRaw;
      if (capFlat !== capRaw) capRaw.dispose();
      const capPos = capFlat.attributes.position.array;
      const capVerts = capPos.length / 3;

      const totalVerts = sideVerts + 2 * capVerts;
      const position = new Float32Array(totalVerts * 3);
      const normal = new Float32Array(totalVerts * 3);

      const cos = [];
      const sin = [];
      for (let j = 0; j <= segments; j++) {
        const a = a0 + (j / segments) * (a1 - a0);
        cos.push(Math.cos(a));
        sin.push(Math.sin(a));
      }

      let k = 0;
      for (let i = 0; i < bands; i++) {
        const [ra, za] = profile[i];
        const [rb, zb] = profile[i + 1];
        const len = Math.hypot(rb - ra, zb - za) || 1;
        const nr = (zb - za) / len;
        const nz = -(rb - ra) / len;
        for (let j = 0; j < segments; j++) {
          const quad = [
            [ra, za, j],
            [rb, zb, j + 1],
            [rb, zb, j],
            [ra, za, j],
            [ra, za, j + 1],
            [rb, zb, j + 1],
          ];
          for (const [r, z, m] of quad) {
            position[k] = r * cos[m];
            position[k + 1] = r * sin[m];
            position[k + 2] = z;
            normal[k] = nr * cos[m];
            normal[k + 1] = nr * sin[m];
            normal[k + 2] = nz;
            k += 3;
          }
        }
      }

      // Cap at a0 = π: (r, z) -> (-r, 0, z), outward normal (0, +1, 0)
      const ca0 = Math.cos(a0), sa0 = Math.sin(a0);
      const n0x = sa0, n0y = -ca0;
      for (let i = 0; i < capPos.length; i += 3) {
        const r = capPos[i];
        const z = capPos[i + 1];
        position[k] = r * ca0;
        position[k + 1] = r * sa0;
        position[k + 2] = z;
        normal[k] = n0x;
        normal[k + 1] = n0y;
        normal[k + 2] = 0;
        k += 3;
      }

      // Cap at a1 = 2.5π: (r, z) -> (0, +r, z), reversed winding gives outward normal (-1, 0, 0)
      const ca1 = Math.cos(a1), sa1 = Math.sin(a1);
      const n1x = -sa1, n1y = ca1;
      for (let i = 0; i < capPos.length; i += 9) {
        const verts = [
          [capPos[i], capPos[i + 1]],
          [capPos[i + 6], capPos[i + 7]],
          [capPos[i + 3], capPos[i + 4]],
        ];
        for (const [r, z] of verts) {
          position[k] = r * ca1;
          position[k + 1] = r * sa1;
          position[k + 2] = z;
          normal[k] = n1x;
          normal[k + 1] = n1y;
          normal[k + 2] = 0;
          k += 3;
        }
      }
      capFlat.dispose();

      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(position, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
      return track(g);
    }

    function addOutline(THREE, parent, geom) {
      if (!outlineMat) return;
      const edges = track(new THREE.EdgesGeometry(geom, 28));
      parent.add(new THREE.LineSegments(edges, outlineMat));
    }

    function rebuildGeometry(nTeeth, crMm, heightMm) {
      if (!isReady || !lib) return;
      const { THREE } = lib;
      const nDrawn = Math.min(10, Math.max(4, Math.round(nTeeth)));
      const key = `${sealType}|${rotorMode}|${nDrawn}|${crMm.toFixed(2)}|${heightMm.toFixed(2)}`;
      if (key === currentGeomKey) return;
      currentGeomKey = key;

      clearModelDisposables();

      const rShaft = 1.0;
      const w = 1.62;
      const z0 = -0.5 * w;
      const z1 = 0.5 * w;
      const zFlange = z0 + 0.80 * w; // 80/20 barrel-to-flange split (cutAwayStator)
      const landLen = zFlange - z0;

      // Exaggerate tiny physical radial clearance (~0.004 R) for clear visual inspection
      const clearDrawn = 0.036 + ((crMm - 0.15) / 0.45) * 0.056;
      const toothDrawn = 0.095 + ((heightMm - 1.5) / 3.5) * 0.095;
      currentClearDrawn = clearDrawn;
      currentToothDrawn = toothDrawn;
      currentNTeeth = nDrawn;
      currentZRange = [z0, zFlange];

      // Radial stations:
      // - Stator teeth project inward from rStatorRoot = rShaft + clearDrawn + toothDrawn down to rShaft + clearDrawn
      // - Rotor teeth project outward from rShaft up to rShaft + toothDrawn, leaving clearDrawn below rStatorRoot
      const rStatorTip = rShaft + clearDrawn;
      const rRotorTip = rShaft + toothDrawn;
      const rBore = rShaft + clearDrawn + toothDrawn; // cavity outer roof radius
      const rOuter = Math.max(1.32 * rShaft, rBore + 0.14);
      const rFlange = SEAL_FLANGE * rOuter;
      const rFlangeIn = sealType === "rotor" ? rBore : rStatorTip;

      // Tooth axial coordinates evenly spaced inside z0 .. zFlange
      const margin = 0.085 * landLen;
      const pitchDrawn = (landLen - 2 * margin) / (nDrawn - 1);
      const toothZs = [];
      for (let i = 0; i < nDrawn; i++) toothZs.push(z0 + margin + i * pitchDrawn);
      const halfBase = Math.min(0.24 * pitchDrawn, 0.044);
      const halfTip = Math.max(0.011, 0.34 * halfBase);

      // Compute normalized steady cavity pressures for shading
      const sol = solveLabyrinthBaseFlow({
        nTeeth: nDrawn,
        cr: crMm * 1e-3,
        toothHeight: heightMm * 1e-3,
        sealType,
      });
      currentPressNorm = [];
      for (let c = 1; c < nDrawn; c++) {
        currentPressNorm.push(sol.p[c] / sol.opts.pIn);
      }

      const statorMat = track(
        new THREE.MeshStandardMaterial({
          color: SEAL_HEX,
          metalness: 0.78,
          roughness: 0.30,
        })
      );
      const steelMat = track(
        new THREE.MeshStandardMaterial({
          color: STEEL_HEX,
          metalness: 0.78,
          roughness: 0.30,
        })
      );

      // 1. Cutaway Stator Barrel + Integrated Stator Teeth + Bolted Flange
      // Build CCW profile in (r, z): inner bore from zFlange down to z0 (tracing stator teeth), then outer ribbed wall from z0 to zFlange
      const statorProf = [];
      const hasStatorTooth = (idx) =>
        sealType === "stator" || (sealType === "inter" && idx % 2 === 0);

      statorProf.push([rBore, z0]);
      // Walk outer barrel left-to-right with subtle external seal gland ribs (consistent with sealPieces)
      statorProf.push([rOuter, z0]);
      const nRibs = 4;
      const ribPitch = landLen / nRibs;
      const rGroove = rOuter - 0.045;
      for (let rb = 0; rb < nRibs; rb++) {
        const za = z0 + rb * ribPitch;
        statorProf.push([rOuter, za + 0.62 * ribPitch]);
        statorProf.push([rGroove, za + 0.62 * ribPitch]);
        statorProf.push([rGroove, za + ribPitch]);
        if (rb < nRibs - 1) statorProf.push([rOuter, za + ribPitch]);
      }
      // Walk inner bore right-to-left (zFlange -> z0) carving inward tapered stator teeth
      statorProf.push([rBore, zFlange]);
      for (let idx = nDrawn - 1; idx >= 0; idx--) {
        if (!hasStatorTooth(idx)) continue;
        const tz = toothZs[idx];
        statorProf.push([rBore, tz + halfBase]);
        statorProf.push([rStatorTip, tz + halfTip]);
        statorProf.push([rStatorTip, tz - halfTip]);
        statorProf.push([rBore, tz - halfBase]);
      }
      statorProf.push([rBore, z0]);

      const statorGeom = revolveSector(THREE, statorProf, CUT.from, CUT.to, 56);
      const statorMesh = new THREE.Mesh(statorGeom, statorMat);
      statorMesh.castShadow = true;
      statorMesh.receiveShadow = true;
      statorGroup.add(statorMesh);
      addOutline(THREE, statorGroup, statorGeom);

      // Outlet bolted flange collar (zFlange .. z1)
      const flangeProf = [
        [rFlangeIn, zFlange],
        [rFlange - 0.025, zFlange],
        [rFlange, zFlange + 0.025],
        [rFlange, z1 - 0.025],
        [rFlange - 0.025, z1],
        [rFlangeIn, z1],
        [rFlangeIn, zFlange],
      ];
      const flangeGeom = revolveSector(THREE, flangeProf, CUT.from, CUT.to, 56);
      const flangeMesh = new THREE.Mesh(flangeGeom, statorMat);
      flangeMesh.castShadow = true;
      flangeMesh.receiveShadow = true;
      statorGroup.add(flangeMesh);
      addOutline(THREE, statorGroup, flangeGeom);

      // 6 steel hex bolts on outer flange face
      const nBolts = 6;
      const rBoltCircle = 0.5 * (1 + SEAL_FLANGE) * rOuter;
      const boltRadius = 0.055 * rOuter;
      const boltHeight = 0.048 * rOuter;
      for (let i = 0; i < nBolts; i++) {
        const a = CUT.from + ((i + 0.5) / nBolts) * (CUT.to - CUT.from);
        const boltG = track(new THREE.CylinderGeometry(boltRadius, boltRadius, boltHeight, 6));
        boltG.rotateX(Math.PI / 2);
        boltG.translate(rBoltCircle * Math.cos(a), rBoltCircle * Math.sin(a), z1 + 0.5 * boltHeight);
        const flatBolt = boltG.index ? track(boltG.toNonIndexed()) : boltG;
        flatBolt.computeVertexNormals();
        statorGroup.add(new THREE.Mesh(flatBolt, steelMat));
        addOutline(THREE, statorGroup, flatBolt);
      }

      // 2. Spinning Rotor Shaft (with integrated rotor teeth for "rotor" and "inter")
      if (rotorMode !== "none") {
        const zS0 = rotorMode === "cut" ? z0 + 0.46 * landLen : -0.68 * w;
        const zS1 = 0.68 * w;
        const ch = 0.042;
        const hasRotorTooth = (idx) =>
          sealType === "rotor" || (sealType === "inter" && idx % 2 === 1);

        const shaftProf = [
          [0, zS0],
          [rShaft - ch, zS0],
          [rShaft, zS0 + ch],
        ];
        for (let idx = 0; idx < nDrawn; idx++) {
          if (!hasRotorTooth(idx)) continue;
          const tz = toothZs[idx];
          if (tz - halfBase <= zS0 + ch + 0.01) continue;
          shaftProf.push([rShaft, tz - halfBase]);
          shaftProf.push([rRotorTip, tz - halfTip]);
          shaftProf.push([rRotorTip, tz + halfTip]);
          shaftProf.push([rShaft, tz + halfBase]);
        }
        shaftProf.push([rShaft, zS1 - ch], [rShaft - ch, zS1], [0, zS1], [0, zS0]);

        const shaftGeo = revolveFull(THREE, shaftProf, 64);
        const isGhost = rotorMode === "ghost";
        const shaftMat = track(
          new THREE.MeshStandardMaterial({
            color: SHAFT_HEX,
            metalness: isGhost ? 0.35 : 0.78,
            roughness: 0.26,
            transparent: isGhost,
            opacity: isGhost ? 0.28 : 1.0,
            depthWrite: !isGhost,
          })
        );
        const shaftMesh = new THREE.Mesh(shaftGeo, shaftMat);
        shaftMesh.castShadow = !isGhost;
        shaftMesh.receiveShadow = !isGhost;
        rotorGroup.add(shaftMesh);
        if (!isGhost) addOutline(THREE, rotorGroup, shaftGeo);

        // Axial spin-reference bars on the exposed end journals so shaft spin Ω is obvious
        if (!isGhost) {
          const barMat = track(
            new THREE.MeshStandardMaterial({ color: 0x3b556e, metalness: 0.65, roughness: 0.38 })
          );
          const spans = [];
          if (rotorMode === "full") spans.push([zS0 + ch + 0.02, z0 - 0.02]);
          spans.push([z1 + 0.02, zS1 - ch - 0.02]);
          for (const [za, zb] of spans) {
            const blen = zb - za;
            if (blen < 0.04) continue;
            const zMid = 0.5 * (za + zb);
            for (let b = 0; b < 6; b++) {
              const ba = (b / 6) * Math.PI * 2;
              const barG = track(new THREE.BoxGeometry(0.032, 0.012, blen));
              barG.translate(0, rShaft + 0.002, zMid);
              barG.rotateZ(ba - 0.5 * Math.PI);
              rotorGroup.add(new THREE.Mesh(barG, barMat));
            }
          }
        }
      }

      // 3. Circumferential Cavity Pressure Bands (live shaded in both Steady & Whirl modes)
      const nArcSeg = 18;
      const dA = (CUT.to - CUT.from) / nArcSeg;
      const rBandIn = rBore - 0.55 * toothDrawn;
      const rBandOut = rBore - 0.004;
      for (let c = 0; c < nDrawn - 1; c++) {
        const zA = toothZs[c] + halfBase + 0.006;
        const zB = toothZs[c + 1] - halfBase - 0.006;
        if (zB <= zA + 0.01) continue;
        const prof = [
          [rBandIn, zA],
          [rBandOut, zA],
          [rBandOut, zB],
          [rBandIn, zB],
          [rBandIn, zA],
        ];
        for (let s = 0; s < nArcSeg; s++) {
          const a0 = CUT.from + s * dA + 0.004;
          const a1 = CUT.from + (s + 1) * dA - 0.004;
          const g = revolveSector(THREE, prof, a0, a1, 3);
          const m = track(
            new THREE.MeshBasicMaterial({
              color: 0xff7f0e,
              transparent: true,
              opacity: 0.36,
              depthWrite: false,
            })
          );
          const mesh = new THREE.Mesh(g, m);
          cavityGroup.add(mesh);
          cavitySectors.push({ mesh, cavIdx: c, theta: 0.5 * (a0 + a1) });
        }
      }

      // 4. Front Whirl-Orbit Ring & Eccentricity Indicator
      const zOrbitPlane = (rotorMode === "cut" ? z0 + 0.46 * landLen : -0.68 * w) - 0.015;
      const rVis = 0.36 * clearDrawn * 4.0;
      const orbitPts = [];
      for (let i = 0; i <= 64; i++) {
        const a = (i / 64) * Math.PI * 2;
        orbitPts.push(new THREE.Vector3(rVis * Math.cos(a), rVis * Math.sin(a), zOrbitPlane));
      }
      whirlRingGroup.add(
        new THREE.Line(
          track(new THREE.BufferGeometry().setFromPoints(orbitPts)),
          track(new THREE.LineBasicMaterial({ color: 0xd62728, transparent: true, opacity: 0.78 }))
        )
      );
      const vecLine = new THREE.Line(
        track(
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(0, 0, zOrbitPlane),
            new THREE.Vector3(rVis, 0, zOrbitPlane),
          ])
        ),
        track(new THREE.LineBasicMaterial({ color: 0xd62728 }))
      );
      vecLine.name = "orbit-vec";
      whirlRingGroup.add(vecLine);

      const tipMesh = new THREE.Mesh(
        track(new THREE.SphereGeometry(0.022, 14, 10)),
        track(new THREE.MeshBasicMaterial({ color: 0xd62728 }))
      );
      tipMesh.name = "orbit-tip";
      tipMesh.userData.zPlane = zOrbitPlane;
      whirlRingGroup.add(tipMesh);

      // 5. Animated Helical Leakage & Carry-Over Jet Streamline Cones
      const coneGeo = track(new THREE.ConeGeometry(0.026, 0.082, 10));
      const nStream = 20;
      for (let s = 0; s < nStream; s++) {
        const mat = track(
          new THREE.MeshBasicMaterial({ color: 0xff7f0e, transparent: true, opacity: 0.92 })
        );
        const cone = new THREE.Mesh(coneGeo, mat);
        flowGroup.add(cone);
        flowArrows.push({
          mesh: cone,
          seedU: s / nStream,
          baseTheta: 0.62 * Math.PI + (s % 4) * 0.14 * Math.PI,
          toothZs,
          rStatorTip,
          rRotorTip,
          rBore,
        });
      }
    }

    function updateFrame(tPhase, mode, nTeeth, crMm, heightMm) {
      if (!isReady || !lib || !renderer) return;
      rebuildGeometry(nTeeth, crMm, heightMm);

      const { THREE } = lib;

      let dPhase = tPhase - lastSpinPhase;
      if (dPhase < -Math.PI) dPhase += 2 * Math.PI;
      if (Math.abs(dPhase) < 1.0) spinAngle = (spinAngle + dPhase * 1.8) % (2 * Math.PI);
      lastSpinPhase = tPhase;

      // Eccentric forward whirl orbit
      const eWhirl = mode === "whirl" ? 0.36 * currentClearDrawn : 0.0;
      const ex = eWhirl * Math.cos(tPhase);
      const ey = eWhirl * Math.sin(tPhase);
      rotorGroup.position.set(ex, ey, 0);
      rotorGroup.rotation.z = spinAngle;

      const showWhirl = mode === "whirl" && rotorMode !== "none";
      whirlRingGroup.visible = showWhirl;
      flowGroup.visible = rotorMode !== "none";
      if (showWhirl) {
        const rVis = 0.36 * currentClearDrawn * 4.0;
        const vecLine = whirlRingGroup.getObjectByName("orbit-vec");
        const tipMesh = whirlRingGroup.getObjectByName("orbit-tip");
        if (vecLine) {
          const arr = vecLine.geometry.attributes.position.array;
          arr[3] = rVis * Math.cos(tPhase);
          arr[4] = rVis * Math.sin(tPhase);
          vecLine.geometry.attributes.position.needsUpdate = true;
        }
        if (tipMesh) {
          tipMesh.position.set(rVis * Math.cos(tPhase), rVis * Math.sin(tPhase), tipMesh.userData.zPlane || -0.8);
        }
      }

      // Shade cavity pressure rings
      const cHigh = new THREE.Color(0xff7f0e);
      const cLow = new THREE.Color(0x1f77b4);
      const cExp = new THREE.Color(0x17becf);
      const cBase = new THREE.Color(0x1b2a38);
      const tmp = new THREE.Color();

      for (const cs of cavitySectors) {
        if (mode === "whirl") {
          // Swirl drags high-pressure lobe +40° ahead of minimum clearance (producing +k_xy follower force!)
          const p1 = Math.cos(cs.theta - (tPhase + 0.68));
          if (p1 >= 0) {
            tmp.copy(cBase).lerp(cHigh, 0.25 + 0.75 * p1);
            cs.mesh.material.opacity = 0.22 + 0.45 * p1;
          } else {
            tmp.copy(cBase).lerp(cExp, 0.25 + 0.75 * (-p1));
            cs.mesh.material.opacity = 0.22 + 0.42 * (-p1);
          }
          cs.mesh.material.color.copy(tmp);
        } else {
          const pn = currentPressNorm[cs.cavIdx] !== undefined ? currentPressNorm[cs.cavIdx] : 0.5;
          tmp.copy(cLow).lerp(cHigh, Math.min(1, Math.max(0, (pn - 0.3) / 0.7)));
          cs.mesh.material.color.copy(tmp);
          cs.mesh.material.opacity = 0.42;
        }
      }

      // Animate jet cones (straight carry-over vs interlocking zig-zag!)
      const upVec = new THREE.Vector3(0, 1, 0);
      const tang = new THREE.Vector3();
      const prog = (tPhase / (2 * Math.PI)) % 1.0;
      const [zA, zB] = currentZRange;
      const spanZ = (zB - zA) + 0.34;
      const zStart = zA - 0.17;

      for (const fa of flowArrows) {
        const s = (fa.seedU + prog) % 1.0;
        const z = zStart + s * spanZ;
        const theta = fa.baseTheta + 0.58 * (z - zStart);

        let rFlow;
        let drDz = 0.0;
        if (sealType === "stator") {
          rFlow = 1.0 + 0.48 * currentClearDrawn;
        } else if (sealType === "rotor") {
          rFlow = fa.rBore - 0.48 * currentClearDrawn;
        } else {
          // Interlocking zig-zag: cosine wave synced to alternating tooth locations
          const tzs = fa.toothZs;
          const rLo = 1.0 + 0.48 * currentClearDrawn;
          const rHi = fa.rBore - 0.48 * currentClearDrawn;
          const pitchZ = tzs.length > 1 ? tzs[1] - tzs[0] : 0.25;
          const phaseZ = ((z - tzs[0]) / pitchZ) * Math.PI;
          const wave = 0.5 * (1.0 - Math.cos(phaseZ));
          rFlow = rLo + wave * (rHi - rLo);
          drDz = 0.5 * (rHi - rLo) * (Math.PI / pitchZ) * Math.sin(phaseZ);
        }

        const x = rFlow * Math.cos(theta) + 0.35 * ex;
        const y = rFlow * Math.sin(theta) + 0.35 * ey;
        fa.mesh.position.set(x, y, z);
        tang
          .set(
            drDz * Math.cos(theta) - rFlow * 0.58 * Math.sin(theta),
            drDz * Math.sin(theta) + rFlow * 0.58 * Math.cos(theta),
            1.0
          )
          .normalize();
        fa.mesh.quaternion.setFromUnitVectors(upVec, tang);

        if (mode === "whirl") {
          const p1 = Math.cos(theta - (tPhase + 0.68));
          fa.mesh.material.color.copy(p1 >= 0 ? cHigh : cExp);
        } else {
          fa.mesh.material.color.copy(cLow).lerp(cHigh, 1.0 - s);
        }
      }

      if (isVisible) renderer.render(scene, camera);
    }

    function setCameraPreset(preset) {
      if (!camera || !controls) return;
      if (preset === "cavity") {
        camera.position.set(-1.42, 0.96, -1.16);
        controls.target.set(0.18, -0.18, -0.10);
      } else if (preset === "axial") {
        camera.position.set(-0.08, 0.08, -4.65);
        controls.target.set(0, -0.04, 0);
      } else {
        camera.position.set(-3.65, 2.22, -3.75);
        controls.target.set(0.06, -0.06, 0.04);
      }
      controls.update();
    }

    function resize() {
      if (!renderer || !camera || !stageEl) return;
      const rect = stageEl.getBoundingClientRect();
      const w = Math.max(100, rect.width);
      const h = Math.max(100, rect.height);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }

    function restyleTheme() {
      if (!outlineMat) return;
      outlineMat.color.set(themeToken("--text-strong", "#0b1826"));
    }

    const initPromise = loadThreeLib()
      .then((loaded) => {
        lib = loaded;
        const { THREE, OrbitControls, RoomEnvironment } = lib;

        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.06;
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;

        if (statusEl) statusEl.style.display = "none";
        stageEl.insertBefore(renderer.domElement, stageEl.firstChild);

        scene = new THREE.Scene();
        const pmrem = new THREE.PMREMGenerator(renderer);
        const room = new RoomEnvironment();
        scene.environment = pmrem.fromScene(room, 0.04).texture;
        room.dispose();
        pmrem.dispose();

        camera = new THREE.PerspectiveCamera(34, 1, 0.05, 40);
        scene.add(camera);

        const fill = new THREE.DirectionalLight(0xffffff, 0.65);
        fill.position.set(0.6, 0.9, 0.4);
        camera.add(fill);

        const sun = new THREE.DirectionalLight(0xffffff, 1.35);
        sun.position.set(-2.2, 4.2, -1.8);
        sun.castShadow = true;
        sun.shadow.mapSize.set(1024, 1024);
        sun.shadow.camera.near = 0.5;
        sun.shadow.camera.far = 12;
        const sh = 2.4;
        sun.shadow.camera.left = -sh;
        sun.shadow.camera.right = sh;
        sun.shadow.camera.top = sh;
        sun.shadow.camera.bottom = -sh;
        sun.shadow.bias = -0.0008;
        scene.add(sun);

        const floor = new THREE.Mesh(
          new THREE.PlaneGeometry(8, 8),
          new THREE.ShadowMaterial({ opacity: 0.18 })
        );
        floor.rotation.x = -Math.PI / 2;
        floor.position.y = -1.72;
        floor.receiveShadow = true;
        scene.add(floor);

        outlineMat = new THREE.LineBasicMaterial({
          color: themeToken("--text-strong", "#0b1826"),
          transparent: true,
          opacity: 0.28,
          depthWrite: false,
        });

        rootGroup = new THREE.Group();
        statorGroup = new THREE.Group();
        rotorGroup = new THREE.Group();
        cavityGroup = new THREE.Group();
        whirlRingGroup = new THREE.Group();
        flowGroup = new THREE.Group();
        rootGroup.add(statorGroup, rotorGroup, cavityGroup, whirlRingGroup, flowGroup);
        scene.add(rootGroup);

        controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = false;
        controls.minDistance = 1.05;
        controls.maxDistance = 8.5;
        controls.screenSpacePanning = true;

        setCameraPreset("iso");
        resize();
        isReady = true;

        if (typeof ResizeObserver !== "undefined") {
          const ro = new ResizeObserver(() => {
            resize();
            if (isReady && isVisible) renderer.render(scene, camera);
          });
          ro.observe(stageEl);
        } else {
          window.addEventListener("resize", resize);
        }

        if (typeof IntersectionObserver !== "undefined") {
          const io = new IntersectionObserver((entries) => {
            entries.forEach((e) => {
              isVisible = e.isIntersecting;
            });
          });
          io.observe(stageEl);
        }

        if (typeof MutationObserver !== "undefined") {
          const mo = new MutationObserver(() => {
            restyleTheme();
            if (isReady && isVisible) renderer.render(scene, camera);
          });
          mo.observe(document.documentElement, {
            attributes: true,
            attributeFilter: ["data-theme", "data-mode"],
          });
        }
      })
      .catch((err) => {
        if (statusEl) {
          statusEl.textContent =
            "3D WebGL view unavailable (" + (err && err.message ? err.message : "check connection") + ")";
        }
      });

    return {
      ready: initPromise,
      onChange(fn) {
        initPromise.then(() => {
          if (controls) controls.addEventListener("change", fn);
        });
      },
      setSealType(next) {
        sealType = next;
        currentGeomKey = "";
      },
      setRotorMode(next) {
        rotorMode = next;
        currentGeomKey = "";
      },
      setCameraPreset,
      resize,
      updateFrame,
    };
  }

  // =========================================================================
  // Figure 1 · Interactive 3D & 2D Labyrinth Seal Anatomy & seal_type Explorer
  // =========================================================================
  function initSealAnatomy() {
    const svg = document.getElementById("lab-anatomy-svg");
    if (!svg) return;

    const panel3d = document.getElementById("lab-3d-panel");
    const panel2d = document.getElementById("lab-2d-panel");
    const stage3d = document.getElementById("lab-3d-stage");
    const status3d = document.getElementById("lab-3d-status");
    const legend3d = document.getElementById("lab-3d-legend");

    const viewBtns = document.querySelectorAll(".seg-btn[data-lab-view]");
    const modeBtns = document.querySelectorAll(".seg-btn[data-lab-mode]");
    const typeBtns = document.querySelectorAll(".seg-btn[data-sealtype]");
    const rotorBtns = document.querySelectorAll(".seg-btn[data-lab3d-rotor]");
    const camBtns = document.querySelectorAll("[data-lab3d-cam]");
    const playBtn = document.getElementById("lab-anat-play");

    const sNt = document.getElementById("lab-anat-nt");
    const sCr = document.getElementById("lab-anat-cr");
    const sBh = document.getElementById("lab-anat-bh");

    let viewMode = "3d";
    let mode = "steady";
    let sealType = "stator";
    let playing = !prefersReducedMotion;
    let phase = 0;
    let lastTs = null;
    let rafId = null;

    const viewer3d = createLabyrinth3DViewer(stage3d, status3d);
    if (viewer3d) {
      viewer3d.ready.then(() => render(phase));
      viewer3d.onChange(() => {
        if (!playing) render(phase);
      });
    }

    function updateLegendHud() {
      if (!legend3d) return;
      const baseChip = `<span class="seal3d-chip"><span class="seal3d-dot" style="background:#77ACA2;"></span>Stator (#77ACA2)</span>`;
      if (mode === "whirl") {
        legend3d.innerHTML =
          baseChip +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>+p' swirl-shifted high pressure</span>` +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-cyan);"></span>−p' low pressure</span>`;
      } else {
        legend3d.innerHTML =
          baseChip +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>High p₀ (inlet)</span>` +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-blue);"></span>Low p_out (exit)</span>`;
      }
    }

    function applyViewVisibility() {
      if (panel3d) panel3d.style.display = viewMode === "2d" ? "none" : "";
      if (panel2d) panel2d.style.display = viewMode === "3d" ? "none" : "";
      if (viewer3d && viewMode !== "2d") viewer3d.resize();
    }

    function updatePlayBtn() {
      if (!playBtn) return;
      playBtn.textContent = playing ? "⏸ Pause" : "▶ Animate";
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    }

    function render(tPhase) {
      const nTeeth = parseInt(sNt.value, 10);
      const crMm = parseFloat(sCr.value);
      const bhMm = parseFloat(sBh.value);

      document.getElementById("lab-anat-nt-val").textContent = String(nTeeth);
      document.getElementById("lab-anat-cr-val").textContent = crMm.toFixed(2) + " mm";
      document.getElementById("lab-anat-bh-val").textContent = bhMm.toFixed(2) + " mm";

      const cr = crMm * 1e-3;
      const pitch = 0.003175;
      const tw = 0.0001524;
      const bh = bhMm * 1e-3;
      const carry = vermesCarryover(pitch, tw, cr, sealType);
      const cd = vermesDischargeCoeff(tw, cr);
      const { ar, as: as_ } = wettedAreaRatios(sealType, bh, pitch);
      const jk = JK_MAP[sealType];

      document.getElementById("anat-carry").textContent = carry.toFixed(3);
      document.getElementById("anat-cd").textContent = cd.toFixed(3);
      document.getElementById("anat-areas").textContent = `${ar.toFixed(2)} / ${as_.toFixed(2)}`;
      document.getElementById("anat-jk").textContent = jk.toFixed(2);

      if (viewer3d && viewMode !== "2d") {
        viewer3d.updateFrame(tPhase, mode, nTeeth, crMm, bhMm);
      }
      if (viewMode === "3d") return;

      // 2D animated cross-section SVG (draws up to 6 teeth cleanly so callouts never crowd)
      const nDraw = Math.min(6, Math.max(4, Math.min(nTeeth, 6)));
      const xStart = 148;
      const xEnd = 612;
      const dx = (xEnd - xStart) / (nDraw - 1);
      const toothXs = Array.from({ length: nDraw }, (_, i) => xStart + i * dx);

      const clearPx = 18 + ((crMm - 0.15) / 0.45) * 18;
      const toothPx = 68 + ((bhMm - 1.5) / 3.5) * 32;
      const yStatorBot = 58;
      const whirlShift = mode === "whirl" ? Math.sin(tPhase) * (0.34 * clearPx) : 0;
      const yRotorTop = yStatorBot + toothPx + clearPx + whirlShift;

      let html = `
        <defs>
          <marker id="lab-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" />
          </marker>
          <marker id="lab-arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-orange)" />
          </marker>
          <marker id="lab-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-muted)" />
          </marker>
        </defs>`;

      // Stator casing
      html += `<rect x="108" y="24" width="544" height="${yStatorBot - 24}" rx="3" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />`;
      html += `<text x="122" y="45" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="11" font-weight="600">STATOR CASING (stationary, wetted area aₛ = ${as_.toFixed(2)})</text>`;

      // Cavity pressure fills between teeth
      for (let c = 0; c < nDraw - 1; c++) {
        const x0 = toothXs[c];
        const x1 = toothXs[c + 1];
        if (mode === "whirl") {
          const pWave = -Math.sin(tPhase - 0.65);
          const alpha = Math.min(0.32, Math.abs(pWave) * 0.28).toFixed(2);
          const col = pWave >= 0 ? "var(--plot-orange)" : "var(--plot-cyan)";
          html += `<rect x="${x0.toFixed(1)}" y="${yStatorBot}" width="${(x1 - x0).toFixed(1)}" height="${(yRotorTop - yStatorBot).toFixed(1)}" fill="${col}" fill-opacity="${alpha}" />`;
        } else {
          const frac = 1.0 - (c + 0.5) / nDraw;
          html += `<rect x="${x0.toFixed(1)}" y="${yStatorBot}" width="${(x1 - x0).toFixed(1)}" height="${(yRotorTop - yStatorBot).toFixed(1)}" fill="var(--plot-orange)" fill-opacity="${(0.05 + 0.16 * frac).toFixed(2)}" />`;
        }
      }

      // Rotor shaft
      html += `<rect x="108" y="${yRotorTop.toFixed(1)}" width="544" height="38" rx="3" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />`;
      html += `<text x="122" y="${(yRotorTop + 23).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11" font-weight="600">SPINNING ROTOR (radius R, surface speed Ω·R, wetted area aᵣ = ${ar.toFixed(2)})</text>`;

      // Draw tapered teeth
      toothXs.forEach((tx, idx) => {
        const onStator = sealType === "stator" || (sealType === "inter" && idx % 2 === 0);
        if (onStator) {
          const yTip = yStatorBot + toothPx;
          html += `<polygon points="${(tx - 10).toFixed(1)},${yStatorBot} ${(tx + 10).toFixed(1)},${yStatorBot} ${(tx + 4).toFixed(1)},${yTip.toFixed(1)} ${(tx - 4).toFixed(1)},${yTip.toFixed(1)}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />`;
        } else {
          const yTip = yRotorTop - toothPx;
          html += `<polygon points="${(tx - 10).toFixed(1)},${yRotorTop.toFixed(1)} ${(tx + 10).toFixed(1)},${yRotorTop.toFixed(1)} ${(tx + 4).toFixed(1)},${yTip.toFixed(1)} ${(tx - 4).toFixed(1)},${yTip.toFixed(1)}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.5" />`;
        }
        html += `<text x="${tx.toFixed(1)}" y="16" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">Tooth ${idx + 1}</text>`;
      });

      // Recirculating cavity vortices
      const rotDeg = ((tPhase * 55) % 360).toFixed(1);
      for (let c = 0; c < nDraw - 1; c++) {
        const cx = 0.5 * (toothXs[c] + toothXs[c + 1]);
        const vy = yStatorBot + 0.5 * (yRotorTop - yStatorBot);
        const vr = Math.min(20, 0.24 * dx, 0.30 * toothPx);
        html += `<g transform="rotate(${rotDeg} ${cx.toFixed(1)} ${vy.toFixed(1)})"><path d="M ${(cx - vr).toFixed(1)} ${vy.toFixed(1)} A ${vr.toFixed(1)} ${vr.toFixed(1)} 0 1 1 ${(cx - 0.65 * vr).toFixed(1)} ${(vy + 0.72 * vr).toFixed(1)}" fill="none" stroke="var(--plot-cyan)" stroke-width="1.4" stroke-dasharray="4 3" marker-end="url(#lab-arr-blue)" /></g>`;
        html += `<text x="${cx.toFixed(1)}" y="${(vy - 2).toFixed(1)}" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Cav ${c + 1}</text>`;
        html += `<text x="${cx.toFixed(1)}" y="${(vy + 10).toFixed(1)}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">p${c + 1}, V${c + 1}</text>`;
      }

      // Main leakage jet & carry-over path with animated dash offset
      const dashOff = (-(tPhase * 18) % 24).toFixed(1);
      const yJetBot = yRotorTop - 0.5 * clearPx;
      const yJetTop = yStatorBot + 0.5 * clearPx;
      if (sealType === "stator") {
        html += `<path d="M 62 ${yJetBot.toFixed(1)} L 692 ${yJetBot.toFixed(1)}" fill="none" stroke="var(--plot-orange)" stroke-width="2.4" stroke-dasharray="10 5" stroke-dashoffset="${dashOff}" marker-end="url(#lab-arr-orange)" />`;
        html += `<text x="380" y="${(yJetBot - 6).toFixed(1)}" text-anchor="middle" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">direct carry-over jet (γ_co = ${carry.toFixed(3)})</text>`;
      } else if (sealType === "rotor") {
        html += `<path d="M 62 ${yJetTop.toFixed(1)} L 692 ${yJetTop.toFixed(1)}" fill="none" stroke="var(--plot-orange)" stroke-width="2.4" stroke-dasharray="10 5" stroke-dashoffset="${dashOff}" marker-end="url(#lab-arr-orange)" />`;
        html += `<text x="380" y="${(yJetTop + 14).toFixed(1)}" text-anchor="middle" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">direct carry-over jet (γ_co = ${carry.toFixed(3)})</text>`;
      } else {
        let d = `M 62 ${yJetBot.toFixed(1)} L ${toothXs[0].toFixed(1)} ${yJetBot.toFixed(1)} `;
        for (let idx = 0; idx < nDraw - 1; idx++) {
          const yFrom = idx % 2 === 0 ? yJetBot : yJetTop;
          const yTo = idx % 2 === 0 ? yJetTop : yJetBot;
          const xm = 0.5 * (toothXs[idx] + toothXs[idx + 1]);
          d += `C ${xm.toFixed(1)} ${yFrom.toFixed(1)} ${xm.toFixed(1)} ${yTo.toFixed(1)} ${toothXs[idx + 1].toFixed(1)} ${yTo.toFixed(1)} `;
        }
        const yEnd = (nDraw - 1) % 2 === 0 ? yJetBot : yJetTop;
        d += `L 692 ${yEnd.toFixed(1)}`;
        html += `<path d="${d}" fill="none" stroke="var(--plot-orange)" stroke-width="2.4" stroke-dasharray="10 5" stroke-dashoffset="${dashOff}" marker-end="url(#lab-arr-orange)" />`;
      }

      // Inlet & Outlet annotations (placed well clear of clearance callout C_r)
      html += `<text x="14" y="78" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">INLET</text>`;
      html += `<text x="14" y="92" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">p₀, T₀</text>`;
      html += `<text x="14" y="106" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5">V₀ (preswirl)</text>`;

      html += `<text x="668" y="124" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">OUTLET</text>`;
      html += `<text x="668" y="138" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">p_out</text>`;
      html += `<text x="668" y="152" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5">ṁ</text>`;

      // Dimension callouts: Pitch L_i, Clearance C_r, Tooth height B
      const yDim = Math.min(264, yRotorTop + 50);
      html += `<line x1="${toothXs[0].toFixed(1)}" y1="${yDim.toFixed(1)}" x2="${toothXs[1].toFixed(1)}" y2="${yDim.toFixed(1)}" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#lab-arr-muted)" marker-end="url(#lab-arr-muted)" />`;
      html += `<text x="${(0.5 * (toothXs[0] + toothXs[1])).toFixed(1)}" y="${(yDim + 13).toFixed(1)}" text-anchor="middle" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10">pitch Lᵢ</text>`;

      if (sealType === "inter") {
        html += `<text x="485" y="${(yDim + 13).toFixed(1)}" text-anchor="middle" fill="var(--success-700)" font-family="var(--font-mono)" font-size="10" font-weight="600">zig-zag path blocks carry-over (γ_co = 0)</text>`;
      }

      const xCr = toothXs[0] - 20;
      if (sealType !== "rotor") {
        html += `<line x1="${xCr.toFixed(1)}" y1="${(yStatorBot + toothPx).toFixed(1)}" x2="${xCr.toFixed(1)}" y2="${yRotorTop.toFixed(1)}" stroke="var(--plot-red)" stroke-width="1.5" />`;
        html += `<text x="${(xCr - 5).toFixed(1)}" y="${(0.5 * (yStatorBot + toothPx + yRotorTop) + 3.5).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">Cᵣ</text>`;
        html += `<line x1="${xCr.toFixed(1)}" y1="${yStatorBot}" x2="${xCr.toFixed(1)}" y2="${(yStatorBot + toothPx).toFixed(1)}" stroke="var(--text-muted)" stroke-width="1.2" />`;
        html += `<text x="${(xCr - 5).toFixed(1)}" y="${(yStatorBot + 0.5 * toothPx + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">B</text>`;
      } else {
        html += `<line x1="${xCr.toFixed(1)}" y1="${yStatorBot}" x2="${xCr.toFixed(1)}" y2="${(yRotorTop - toothPx).toFixed(1)}" stroke="var(--plot-red)" stroke-width="1.5" />`;
        html += `<text x="${(xCr - 5).toFixed(1)}" y="${(0.5 * (yStatorBot + yRotorTop - toothPx) + 3.5).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">Cᵣ</text>`;
        html += `<line x1="${xCr.toFixed(1)}" y1="${(yRotorTop - toothPx).toFixed(1)}" x2="${xCr.toFixed(1)}" y2="${yRotorTop.toFixed(1)}" stroke="var(--text-muted)" stroke-width="1.2" />`;
        html += `<text x="${(xCr - 5).toFixed(1)}" y="${(yRotorTop - 0.5 * toothPx + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">B</text>`;
      }

      svg.innerHTML = html;
    }

    function step(ts) {
      if (!playing) {
        rafId = null;
        return;
      }
      if (lastTs === null) lastTs = ts;
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      phase = (phase + dt * 2.2) % (2 * Math.PI);
      render(phase);
      rafId = window.requestAnimationFrame(step);
    }

    function startLoop() {
      if (rafId !== null) return;
      lastTs = null;
      rafId = window.requestAnimationFrame(step);
    }

    function stopLoop() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    viewBtns.forEach((b) => {
      b.addEventListener("click", () => {
        viewBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        viewMode = b.dataset.labView;
        applyViewVisibility();
        render(phase);
      });
    });

    modeBtns.forEach((b) => {
      b.addEventListener("click", () => {
        modeBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        mode = b.dataset.labMode;
        updateLegendHud();
        render(phase);
      });
    });

    typeBtns.forEach((b) => {
      b.addEventListener("click", () => {
        typeBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        sealType = b.dataset.sealtype;
        if (viewer3d) viewer3d.setSealType(sealType);
        render(phase);
      });
    });

    rotorBtns.forEach((b) => {
      b.addEventListener("click", () => {
        rotorBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        if (viewer3d) viewer3d.setRotorMode(b.dataset.lab3dRotor);
        render(phase);
      });
    });

    camBtns.forEach((b) => {
      b.addEventListener("click", () => {
        if (viewer3d) {
          viewer3d.setCameraPreset(b.dataset.lab3dCam);
          render(phase);
        }
      });
    });

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        playing = !playing;
        updatePlayBtn();
        if (playing) startLoop();
        else stopLoop();
      });
    }

    [sNt, sCr, sBh].forEach((el) => {
      if (el) el.addEventListener("input", () => render(phase));
    });

    updatePlayBtn();
    updateLegendHud();
    applyViewVisibility();
    render(phase);
    if (playing) startLoop();
  }

  // =========================================================================
  // Figure 2 · Interactive Vermes Closures Explorer (C_d, γ_co, a_r, a_s, D_h)
  // =========================================================================
  function initClosuresExplorer() {
    const svg = document.getElementById("lab-closures-svg");
    if (!svg) return;

    const sTw = document.getElementById("lc-tw");
    const sCr = document.getElementById("lc-cr");
    const sLi = document.getElementById("lc-li");
    const sBh = document.getElementById("lc-bh");
    const typeBtns = document.querySelectorAll(".seg-btn[data-cltype]");
    const presetBtns = document.querySelectorAll("[data-clpreset]");
    let sealType = "stator";

    const PRESETS = {
      cs16: { tw: 0.15, cr: 0.30, li: 3.18, bh: 3.18, type: "stator" },
      tight: { tw: 0.15, cr: 0.15, li: 3.18, bh: 3.18, type: "stator" },
      wide: { tw: 0.15, cr: 0.50, li: 3.18, bh: 3.18, type: "stator" },
      inter: { tw: 0.15, cr: 0.30, li: 3.18, bh: 3.18, type: "inter" },
      thick: { tw: 0.45, cr: 0.20, li: 4.50, bh: 3.50, type: "rotor" },
    };

    function render() {
      const twMm = parseFloat(sTw.value);
      const crMm = parseFloat(sCr.value);
      const liMm = parseFloat(sLi.value);
      const bhMm = parseFloat(sBh.value);

      document.getElementById("lc-tw-val").textContent = twMm.toFixed(2) + " mm";
      document.getElementById("lc-cr-val").textContent = crMm.toFixed(2) + " mm";
      document.getElementById("lc-li-val").textContent = liMm.toFixed(2) + " mm";
      document.getElementById("lc-bh-val").textContent = bhMm.toFixed(2) + " mm";

      const wCr = twMm / crMm;
      const cd = vermesDischargeCoeff(twMm * 1e-3, crMm * 1e-3);
      const gapRatio = (liMm - twMm) / crMm;
      const carry = vermesCarryover(liMm * 1e-3, twMm * 1e-3, crMm * 1e-3, sealType);
      const mult = carry < 1 ? 1.0 / Math.sqrt(1.0 - carry) : Infinity;
      const { ar, as: as_ } = wettedAreaRatios(sealType, bhMm * 1e-3, liMm * 1e-3);
      const hcMm = crMm + bhMm;
      const dhMm = (2 * hcMm * liMm) / (hcMm + liMm);

      document.getElementById("lc-stat-wcr").textContent = `${wCr.toFixed(2)} → C_d = ${cd.toFixed(3)}`;
      document.getElementById("lc-stat-carry").textContent =
        carry >= 1 ? `${carry.toFixed(3)} (ValueError!)` : `${carry.toFixed(3)} (${mult.toFixed(2)}×)`;
      document.getElementById("lc-stat-area").textContent = `aᵣ = ${ar.toFixed(2)}, aₛ = ${as_.toFixed(2)}`;
      document.getElementById("lc-stat-dh").textContent = `${dhMm.toFixed(2)} mm`;

      // Left panel (x: 52..354): Discharge coefficient C_d(t / C_r) over t/C_r in [0, 4]
      const lL = 52, lR = 350, pT = 34, pB = 224;
      const lW = lR - lL, pH = pB - pT;
      const sxL = (x) => lL + (Math.min(4.0, Math.max(0.0, x)) / 4.0) * lW;
      const syL = (y) => pB - ((Math.min(0.85, Math.max(0.55, y)) - 0.55) / 0.30) * pH;

      // Right panel (x: 430..736): Carry-over factor γ_co & 1/sqrt(1-γ_co) vs (L_i - t)/C_r in [2, 35]
      const rL = 430, rR = 736;
      const rW = rR - rL;
      const sxR = (x) => rL + ((Math.min(35, Math.max(2, x)) - 2) / 33) * rW;
      const syR = (y) => pB - (Math.min(1.0, Math.max(0.0, y)) / 1.0) * pH;

      let html = "";

      // Left grid & axes
      html += `<text x="${lL}" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">DISCHARGE COEFF C_d(t / Cᵣ)</text>`;
      [0.55, 0.65, 0.75, 0.85].forEach((v) => {
        const y = syL(v);
        html += `<line x1="${lL}" y1="${y.toFixed(1)}" x2="${lR}" y2="${y.toFixed(1)}" stroke="${v === 0.55 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${lL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${v.toFixed(2)}</text>`;
      });
      [0, 1, 2, 3, 4].forEach((v) => {
        const x = sxL(v);
        html += `<line x1="${x.toFixed(1)}" y1="${pT}" x2="${x.toFixed(1)}" y2="${pB}" stroke="var(--grid-line)" stroke-width="1" />`;
        html += `<text x="${x.toFixed(1)}" y="${pB + 15}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${v}</text>`;
      });
      html += `<text x="${(0.5 * (lL + lR)).toFixed(1)}" y="256" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">Tip-width ratio t / Cᵣ</text>`;

      let cdPath = "";
      for (let i = 0; i <= 80; i++) {
        const x = (i / 80) * 4.0;
        const y = 0.67675 - 0.08519 * x + 0.0878 * x * x - 0.01819 * x ** 3 + 0.00111 * x ** 4;
        cdPath += `${i === 0 ? "M" : "L"}${sxL(x).toFixed(1)},${syL(y).toFixed(1)} `;
      }
      html += `<path d="${cdPath}" fill="none" stroke="var(--plot-blue)" stroke-width="2.4" />`;
      const cxL = sxL(wCr), cyL = syL(cd);
      html += `<line x1="${cxL.toFixed(1)}" y1="${pB}" x2="${cxL.toFixed(1)}" y2="${cyL.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="1.2" stroke-dasharray="3 3" />`;
      html += `<circle cx="${cxL.toFixed(1)}" cy="${cyL.toFixed(1)}" r="5" fill="var(--plot-orange)" stroke="var(--surface-card)" stroke-width="1.5" />`;
      const lblYL = cyL < pT + 30 ? cyL + 18 : cyL - 14;
      const lblXL = cxL > lR - 80 ? cxL - 8 : cxL + 6;
      const ancL = cxL > lR - 80 ? "end" : "start";
      html += `<text x="${lblXL.toFixed(1)}" y="${lblYL.toFixed(1)}" text-anchor="${ancL}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">C_d = ${cd.toFixed(3)}</text>`;

      // Right grid & axes
      html += `<text x="${rL}" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">VERMES CARRY-OVER FACTOR γ_co</text>`;
      [0.0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = syR(v);
        html += `<line x1="${rL}" y1="${y.toFixed(1)}" x2="${rR}" y2="${y.toFixed(1)}" stroke="${v === 0 ? "var(--border-strong)" : v === 1 ? "var(--plot-red)" : "var(--grid-line)"}" stroke-width="${v === 1 ? 1.3 : 1}" ${v === 1 ? 'stroke-dasharray="4 3"' : ""} />`;
        html += `<text x="${rL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${v.toFixed(2)}</text>`;
      });
      [5, 10, 15, 20, 25, 30, 35].forEach((v) => {
        const x = sxR(v);
        html += `<line x1="${x.toFixed(1)}" y1="${pT}" x2="${x.toFixed(1)}" y2="${pB}" stroke="var(--grid-line)" stroke-width="1" />`;
        html += `<text x="${x.toFixed(1)}" y="${pB + 15}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${v}</text>`;
      });
      html += `<text x="${(0.5 * (rL + rR)).toFixed(1)}" y="256" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">Cavity gap ratio (Lᵢ − t) / Cᵣ</text>`;

      // Straight-through Vermes curve
      let coPath = "";
      for (let i = 0; i <= 80; i++) {
        const x = 2 + (i / 80) * 33;
        const g = Math.min(1.0, 8.52 / (x + 7.23));
        coPath += `${i === 0 ? "M" : "L"}${sxR(x).toFixed(1)},${syR(g).toFixed(1)} `;
      }
      html += `<path d="${coPath}" fill="none" stroke="var(--plot-blue)" stroke-width="${sealType === "inter" ? 1.5 : 2.4}" ${sealType === "inter" ? 'stroke-dasharray="5 3" opacity="0.55"' : ""} />`;
      // Interlocking γ_co = 0 line
      html += `<line x1="${rL}" y1="${syR(0).toFixed(1)}" x2="${rR}" y2="${syR(0).toFixed(1)}" stroke="var(--plot-green)" stroke-width="${sealType === "inter" ? 2.6 : 1.4}" />`;

      // Guard annotation at γ_co = 1
      html += `<text x="${rR - 4}" y="${(syR(1.0) + 12).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9">guard: γ_co ≥ 1 raises ValueError</text>`;
      html += `<text x="${rR - 4}" y="${(syR(0.0) - 6).toFixed(1)}" text-anchor="end" fill="var(--plot-green)" font-family="var(--font-mono)" font-size="9">interlocking: γ_co = 0</text>`;

      // Active operating point
      const cxR = sxR(gapRatio);
      const cyR = syR(Math.min(1.0, carry));
      html += `<line x1="${cxR.toFixed(1)}" y1="${pB}" x2="${cxR.toFixed(1)}" y2="${cyR.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="1.2" stroke-dasharray="3 3" />`;
      html += `<circle cx="${cxR.toFixed(1)}" cy="${cyR.toFixed(1)}" r="5" fill="${carry >= 1 ? "var(--plot-red)" : "var(--plot-orange)"}" stroke="var(--surface-card)" stroke-width="1.5" />`;
      const lblX = cxR > rR - 95 ? cxR - 8 : cxR + 8;
      const lblAnchor = cxR > rR - 95 ? "end" : "start";
      const lblY = cyR < pT + 26 ? cyR + 16 : cyR - 8;
      html += `<text x="${lblX.toFixed(1)}" y="${lblY.toFixed(1)}" text-anchor="${lblAnchor}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">γ_co = ${carry.toFixed(3)}</text>`;

      svg.innerHTML = html;
    }

    typeBtns.forEach((b) => {
      b.addEventListener("click", () => {
        typeBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        sealType = b.dataset.cltype;
        render();
      });
    });

    presetBtns.forEach((b) => {
      b.addEventListener("click", () => {
        const pr = PRESETS[b.dataset.clpreset];
        if (!pr) return;
        sTw.value = pr.tw;
        sCr.value = pr.cr;
        sLi.value = pr.li;
        sBh.value = pr.bh;
        sealType = pr.type;
        typeBtns.forEach((x) => x.classList.toggle("active", x.dataset.cltype === sealType));
        render();
      });
    });

    [sTw, sCr, sLi, sBh].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // =========================================================================
  // Figure 3 · RealGas 1-D Inlet Isentrope Table & Non-Ideal Factor p·κ_T
  // =========================================================================
  function initRealGasDiagram() {
    const svg = document.getElementById("lab-gas-svg");
    if (!svg) return;
    const btns = document.querySelectorAll(".seg-btn[data-gascase]");
    let caseKey = "ch4_20_10";

    function render() {
      const d = REALGAS_METHANE[caseKey];
      if (!d) return;

      const zMin = Math.min(...d.zReal);
      const zMax = Math.max(...d.zReal);
      const pkMin = Math.min(...d.pKappaT);
      const pkMax = Math.max(...d.pKappaT);
      const rhoLastReal = d.rhoReal[d.rhoReal.length - 1];
      const rhoLastIdeal = d.rhoIdeal[d.rhoIdeal.length - 1];
      const rhoDiffPct = ((rhoLastReal / rhoLastIdeal - 1.0) * 100).toFixed(1);

      document.getElementById("lab-gas-range").textContent = `${d.pMin.toFixed(1)} → ${d.pIn.toFixed(0)} MPa (120 pts)`;
      document.getElementById("lab-gas-z").textContent = `${zMin.toFixed(3)} – ${zMax.toFixed(3)}`;
      document.getElementById("lab-gas-rho").textContent = `${rhoLastReal.toFixed(1)} vs ${rhoLastIdeal.toFixed(1)} kg/m³ (${rhoDiffPct >= 0 ? "+" : ""}${rhoDiffPct}%)`;
      document.getElementById("lab-gas-pkt").textContent = `${pkMin.toFixed(2)} – ${pkMax.toFixed(2)} (ideal = 1.00)`;

      const pT = 36, pB = 220;
      const pH = pB - pT;

      // Left panel (x: 54..356): Real vs Ideal Density ρ(p) along inlet isentrope
      const lL = 54, lR = 356, lW = lR - lL;
      const pLo = d.pMin, pHi = d.pIn;
      const sxL = (pv) => lL + ((pv - pLo) / (pHi - pLo)) * lW;
      const rhoMax = Math.ceil(Math.max(...d.rhoReal, ...d.rhoIdeal) / 20) * 20;
      const syL = (rv) => pB - (rv / rhoMax) * pH;

      // Right panel (x: 428..738): Compressibility Z(p) and p·κ_T(p) vs ideal 1.0
      const rL = 428, rR = 738, rW = rR - rL;
      const sxR = (pv) => rL + ((pv - pLo) / (pHi - pLo)) * rW;
      const yMinR = 0.5, yMaxR = 1.8;
      const syR = (val) => pB - ((val - yMinR) / (yMaxR - yMinR)) * pH;

      let html = "";

      // Left panel title & shaded choked-margin zone [0.5*pOut, pOut]
      html += `<text x="${lL}" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">INLET ISENTROPE DENSITY ρ(p) (kg/m³)</text>`;
      const xOutL = sxL(d.pOut);
      html += `<rect x="${lL}" y="${pT}" width="${(xOutL - lL).toFixed(1)}" height="${pH}" fill="var(--surface-tint)" fill-opacity="0.55" />`;
      html += `<line x1="${xOutL.toFixed(1)}" y1="${pT}" x2="${xOutL.toFixed(1)}" y2="${pB}" stroke="var(--plot-orange)" stroke-width="1.2" stroke-dasharray="4 3" />`;
      html += `<text x="${(0.5 * (lL + xOutL)).toFixed(1)}" y="${pT + 14}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="8.5">choke margin</text>`;
      html += `<text x="${(xOutL + 4).toFixed(1)}" y="${pT + 14}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9">p_out</text>`;

      for (let g = 0; g <= 4; g++) {
        const rv = (g / 4) * rhoMax;
        const y = syL(rv);
        html += `<line x1="${lL}" y1="${y.toFixed(1)}" x2="${lR}" y2="${y.toFixed(1)}" stroke="${g === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${lL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${rv.toFixed(0)}</text>`;
      }

      let pathReal = "";
      let pathIdeal = "";
      for (let i = 0; i < d.p.length; i++) {
        pathReal += `${i === 0 ? "M" : "L"}${sxL(d.p[i]).toFixed(1)},${syL(d.rhoReal[i]).toFixed(1)} `;
        pathIdeal += `${i === 0 ? "M" : "L"}${sxL(d.p[i]).toFixed(1)},${syL(d.rhoIdeal[i]).toFixed(1)} `;
      }
      html += `<path d="${pathIdeal}" fill="none" stroke="var(--text-muted)" stroke-width="1.8" stroke-dasharray="5 3" />`;
      html += `<path d="${pathReal}" fill="none" stroke="var(--plot-blue)" stroke-width="2.5" />`;
      // Mark log-spaced table nodes along bottom
      for (let i = 0; i < d.p.length; i += 2) {
        html += `<circle cx="${sxL(d.p[i]).toFixed(1)}" cy="${syL(d.rhoReal[i]).toFixed(1)}" r="2.6" fill="var(--plot-blue)" />`;
      }
      html += `<text x="${lR - 4}" y="${pB - 24}" text-anchor="end" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">RealGas (HEOS)</text>`;
      html += `<text x="${lR - 4}" y="${pB - 10}" text-anchor="end" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">IdealGas (Z = 1)</text>`;

      // X ticks left
      [d.pMin, d.pOut, d.pIn].forEach((pv) => {
        html += `<text x="${sxL(pv).toFixed(1)}" y="${pB + 15}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${pv.toFixed(1)}</text>`;
      });
      html += `<text x="${(0.5 * (lL + lR)).toFixed(1)}" y="252" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">Pressure p (MPa)</text>`;

      // Right panel: Z(p) and p·κ_T(p)
      html += `<text x="${rL}" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">REAL-GAS FACTORS Z(p) &amp; p·κ_T(p)</text>`;
      const xOutR = sxR(d.pOut);
      html += `<rect x="${rL}" y="${pT}" width="${(xOutR - rL).toFixed(1)}" height="${pH}" fill="var(--surface-tint)" fill-opacity="0.55" />`;
      html += `<line x1="${xOutR.toFixed(1)}" y1="${pT}" x2="${xOutR.toFixed(1)}" y2="${pB}" stroke="var(--plot-orange)" stroke-width="1.2" stroke-dasharray="4 3" />`;

      [0.6, 0.8, 1.0, 1.2, 1.4, 1.6].forEach((v) => {
        const y = syR(v);
        html += `<line x1="${rL}" y1="${y.toFixed(1)}" x2="${rR}" y2="${y.toFixed(1)}" stroke="${v === 1.0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="${v === 1.0 ? 1.4 : 1}" ${v === 1.0 ? 'stroke-dasharray="4 3"' : ""} />`;
        html += `<text x="${rL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${v.toFixed(1)}</text>`;
      });
      html += `<text x="${rR - 4}" y="${(syR(1.0) - 5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9">ideal limit = 1.0</text>`;

      let pathZ = "";
      let pathPK = "";
      for (let i = 0; i < d.p.length; i++) {
        pathZ += `${i === 0 ? "M" : "L"}${sxR(d.p[i]).toFixed(1)},${syR(d.zReal[i]).toFixed(1)} `;
        pathPK += `${i === 0 ? "M" : "L"}${sxR(d.p[i]).toFixed(1)},${syR(d.pKappaT[i]).toFixed(1)} `;
      }
      html += `<path d="${pathZ}" fill="none" stroke="var(--plot-cyan)" stroke-width="2.4" />`;
      html += `<path d="${pathPK}" fill="none" stroke="var(--plot-red)" stroke-width="2.4" />`;

      html += `<text x="${rL + 6}" y="${pT + 14}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">p·κ_T (cg2 error if (p/R)·cg0)</text>`;
      html += `<text x="${rR - 4}" y="${pB - 10}" text-anchor="end" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Compressibility Z</text>`;

      [d.pMin, d.pOut, d.pIn].forEach((pv) => {
        html += `<text x="${sxR(pv).toFixed(1)}" y="${pB + 15}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${pv.toFixed(1)}</text>`;
      });
      html += `<text x="${(0.5 * (rL + rR)).toFixed(1)}" y="252" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">Pressure p (MPa)</text>`;

      svg.innerHTML = html;
    }

    btns.forEach((b) => {
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        caseKey = b.dataset.gascase;
        render();
      });
    });
    render();
  }

  // =========================================================================
  // Figure 4 · Interactive Single-Control-Volume Cavity Balance (A · R dθ)
  // =========================================================================
  function initControlVolumeExplorer() {
    const svg = document.getElementById("lab-cv-svg");
    const breakdown = document.getElementById("lab-cv-breakdown");
    if (!svg || !breakdown) return;

    const lawBtns = document.querySelectorAll(".seg-btn[data-cv-law]");
    let activeLaw = "mass";

    const LAW_COPY = {
      mass: {
        color: "var(--plot-blue)",
        cvEq: "∂ₜ(ρᵢ Aᵢ) + (1/R)∂_θ(ρᵢ Vᵢ Aᵢ) + ṁ_{i+1} − ṁᵢ = 0",
        cvNote: "Mass accumulated inside cavity cross-section Aᵢ = (Hᵢ + B)Lᵢ plus circumferential swirl divergence balances axial inflow ṁᵢ through tooth i minus outflow ṁ_{i+1} through tooth i+1.",
        s3Eq: "∂ₜ = ∂_θ = 0  ⇒  ṁ_{i+1} = ṁᵢ = ṁ (constant across every tooth)",
        s3Note: "In steady centered flow, every tooth passes the exact same mass flux ṁ; _solve_pressure_distribution() bisects ṁ until p[Nₜ] = p_out or the last tooth chokes.",
        s4Eq: "A(∂ρ/∂p)_T (∂ₜ + (Vᵢ/R)∂_θ)p'ᵢ + (ρᵢA/R)∂_θ v'ᵢ + ṁ'_{i+1} − ṁ'ᵢ = −ρᵢLᵢ(∂ₜ + (Vᵢ/R)∂_θ)h₁",
        s4Note: "Rows 0–3 of matrix A (CONTINUITY_ROWS, lines 655–685). Populates cg[0..7, i] — note isothermal (∂ρ/∂p)_T in cg0 and cavity density ρᵢA/R in cg2.",
      },
      momentum: {
        color: "var(--plot-red)",
        cvEq: "∂ₜ(ρᵢ Vᵢ Aᵢ) + (1/R)∂_θ(ρᵢ Vᵢ² Aᵢ) + ṁ_{i+1} V_{out,i} − ṁᵢ V_{in,i} = −(Aᵢ/R)∂_θ pᵢ + Lᵢ(τ_{r,i} aᵣ − τ_{s,i} aₛ)",
        cvNote: "Circumferential momentum stored and convected across cavity i balances the circumferential pressure push −(Aᵢ/R)∂_θ pᵢ plus rotor drag Lᵢ τ_r a_r minus stator braking Lᵢ τ_s a_s.",
        s3Eq: "∂ₜ = ∂_θ = 0  ⇒  ṁ(Vᵢ − V_{in,i}) = Lᵢ(τ_{r,i} aᵣ − τ_{s,i} aₛ)",
        s3Note: "Solved cavity by cavity with brentq in _solve_swirl_velocities() (lines 540–566). With use_jenny_kanki=True, V_{out,i} = (1−m_f)V_{in,i} + m_f Vᵢ.",
        s4Eq: "ρᵢA(∂ₜ + (Vᵢ/R)∂_θ)v'ᵢ + (A/R)∂_θ p'ᵢ + cx₃ v'ᵢ + cx₄ v'_{i-1} + cx₆ p'ᵢ + cg₈ p'_{i-1} = −cx₇ h₁",
        s4Note: "Rows 4–7 of matrix A (MOMENTUM_ROWS, lines 651–701). Couples upstream swirl (cx4), upstream pressure (cg8), Blasius shear gradients (cx3, cx6, cx7), and tangential pressure push (cx0 = A/R).",
      },
      throttle: {
        color: "var(--plot-orange)",
        cvEq: "ṁᵢ = C_d Hᵢ ρ_{i-1} rᵢ^(1/γ) √[ γ_co w_{i-1}² + (2γ/(γ−1)) R_gas T_{i-1}(1 − rᵢ^((γ−1)/γ)) ]",
        cvNote: "Gas expands isentropically across tooth i from upstream state (p_{i-1}, ρ_{i-1}, T_{i-1}) while carrying over fraction γ_co of upstream throat kinetic energy ½w_{i-1}².",
        s3Eq: "Tooth i solved by brentq on rᵢ ∈ [r_{crit,i}, 1), with r_{crit,i} = [ 2/(γ+1) + γ_co w_{i-1}² / (2c_p T_{i-1}) ]^(γ/(γ-1))",
        s3Note: "IdealGas.throttle_mass_flux & critical_pr (gas_model.py:1502–1519); RealGas substitutes 2(h(p_{i-1}) − h(pᵢ)) and bisects w_throat = a(pᵢ) on the 1-D inlet isentrope.",
        s4Eq: "∂ṁᵢ/∂p_{i-1} = ṁ p_{i-1}/(p_{i-1}² − pᵢ²),   ∂ṁᵢ/∂pᵢ = −ṁ pᵢ/(p_{i-1}² − pᵢ²),   ∂ṁᵢ/∂H = ṁ/Cᵣ",
        s4Note: "Neumann-form leakage derivatives populate cg[3], cg[4], cg[7], cg[8], cx[6], and cx[7] (labyrinth_seal.py:576–625), creating the block-tridiagonal coupling A_{i,i-1} and A_{i,i+1}.",
      },
    };

    function renderCV() {
      // Isometric projection: (uz in [0,1] along cavity pitch L_i, ut in [0,1] along R dθ, upPx radial)
      const ox = 186, oy = 198;
      const vzx = 166, vzy = 34;   // +z axial across cavity pitch L_i
      const vtx = 114, vty = -48;  // +θ circumferential along R dθ
      const hClear = 24;
      const hTooth = 58;
      const hCav = hClear + hTooth;

      const pt = (uz, ut, upPx) => [
        ox + uz * vzx + ut * vtx,
        oy + uz * vzy + ut * vty - upPx,
      ];
      const poly = (pts) => pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");

      const isM = activeLaw === "mass";
      const isP = activeLaw === "momentum";
      const isT = activeLaw === "throttle";

      // Rotor slab below cavity
      const R00 = pt(-0.12, -0.06, 0), R10 = pt(1.12, -0.06, 0), R11 = pt(1.12, 1.06, 0), R01 = pt(-0.12, 1.06, 0);
      const RB00 = pt(-0.12, -0.06, -18), RB10 = pt(1.12, -0.06, -18), RB11 = pt(1.12, 1.06, -18);

      // Cavity prism (0..1 in z, 0..1 in θ, 0..hCav)
      const B00 = pt(0, 0, 0), B10 = pt(1, 0, 0), B11 = pt(1, 1, 0), B01 = pt(0, 1, 0);
      const T00 = pt(0, 0, hCav), T10 = pt(1, 0, hCav), T11 = pt(1, 1, hCav), T01 = pt(0, 1, hCav);

      // Stator tooth i (left wall, uz in -0.06..0.06, hanging from hCav down to hClear)
      const L0 = pt(-0.06, 0, hCav), L1 = pt(0.06, 0, hCav), L2 = pt(0.03, 0, hClear), L3 = pt(-0.03, 0, hClear);
      const L0b = pt(-0.06, 1, hCav), L1b = pt(0.06, 1, hCav), L2b = pt(0.03, 1, hClear);
      // Stator tooth i+1 (right wall, uz in 0.94..1.06, hanging from hCav down to hClear)
      const K0 = pt(0.94, 0, hCav), K1 = pt(1.06, 0, hCav), K2 = pt(1.03, 0, hClear), K3 = pt(0.97, 0, hClear);
      const K1b = pt(1.06, 1, hCav), K2b = pt(1.03, 1, hClear);

      let s = `
        <defs>
          <marker id="lcv-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" /></marker>
          <marker id="lcv-arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-cyan)" /></marker>
          <marker id="lcv-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-red)" /></marker>
          <marker id="lcv-arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-orange)" /></marker>
          <marker id="lcv-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-muted)" /></marker>
        </defs>`;

      // Coordinate triad (bottom-left)
      s += `
        <g transform="translate(24, 244)">
          <line x1="0" y1="0" x2="38" y2="8" stroke="var(--text-muted)" stroke-width="1.4" marker-end="url(#lcv-arr-muted)" />
          <text x="43" y="12" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">z (axial)</text>
          <line x1="0" y1="0" x2="29" y2="-12" stroke="var(--text-muted)" stroke-width="1.4" marker-end="url(#lcv-arr-muted)" />
          <text x="34" y="-10" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">R·dθ</text>
          <line x1="0" y1="0" x2="0" y2="-32" stroke="var(--text-muted)" stroke-width="1.4" marker-end="url(#lcv-arr-muted)" />
          <text x="-4" y="-36" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">r</text>
        </g>`;

      // 1. Rotor slab
      s += `
        <polygon points="${poly([R00, R10, R11, R01])}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.3" />
        <polygon points="${poly([R00, R10, RB10, RB00])}" fill="var(--surface-sunken)" stroke="var(--plot-blue)" stroke-width="1.2" />
        <polygon points="${poly([R10, R11, RB11, RB10])}" fill="var(--surface-sunken)" stroke="var(--plot-blue)" stroke-width="1.2" />`;

      const rwA = pt(1.06, 0.14, -9), rwB = pt(1.06, 0.86, -9);
      s += `<line x1="${rwA[0].toFixed(1)}" y1="${rwA[1].toFixed(1)}" x2="${rwB[0].toFixed(1)}" y2="${rwB[1].toFixed(1)}" stroke="${isP ? "var(--plot-orange)" : "var(--plot-blue)"}" stroke-width="${isP ? "2.4" : "1.6"}" marker-end="url(#${isP ? "lcv-arr-orange" : "lcv-arr-blue"})" />`;
      s += `<text x="${(rwA[0] + 18).toFixed(1)}" y="${(rwA[1] + 22).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Rotor wall speed ΩR</text>`;

      // 2. Translucent Cavity Control Volume A_i = (C_r + B) * L_i
      s += `
        <line x1="${B01[0]}" y1="${B01[1]}" x2="${T01[0]}" y2="${T01[1]}" stroke="var(--border-strong)" stroke-width="1.1" stroke-dasharray="3 3" />
        <line x1="${B00[0]}" y1="${B00[1]}" x2="${B01[0]}" y2="${B01[1]}" stroke="var(--border-strong)" stroke-width="1.1" stroke-dasharray="3 3" />
        <line x1="${B01[0]}" y1="${B01[1]}" x2="${B11[0]}" y2="${B11[1]}" stroke="var(--border-strong)" stroke-width="1.1" stroke-dasharray="3 3" />
        <polygon points="${poly([B00, B10, T10, T00])}" fill="var(--plot-blue)" fill-opacity="0.08" stroke="var(--text-muted)" stroke-width="1.3" />
        <polygon points="${poly([B10, B11, T11, T10])}" fill="var(--plot-blue)" fill-opacity="0.11" stroke="var(--text-muted)" stroke-width="1.3" />`;

      // 3. Stator teeth i (left) & i+1 (right) plus stator roof
      s += `
        <polygon points="${poly([L1, L1b, L2b, L2])}" fill="var(--surface-sunken)" fill-opacity="0.65" stroke="var(--border-strong)" stroke-width="1.1" />
        <polygon points="${poly([L0, L1, L2, L3])}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />
        <polygon points="${poly([K1, K1b, K2b, K2])}" fill="var(--surface-sunken)" fill-opacity="0.72" stroke="var(--border-strong)" stroke-width="1.2" />
        <polygon points="${poly([K0, K1, K2, K3])}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />
        <polygon points="${poly([L0, K1, K1b, L0b])}" fill="var(--surface-sunken)" fill-opacity="0.75" stroke="var(--text-strong)" stroke-width="1.4" />`;

      s += `<text x="${(L0[0] + 6).toFixed(1)}" y="${(L0[1] - 10).toFixed(1)}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Tooth i</text>`;
      s += `<text x="${(K0[0] - 8).toFixed(1)}" y="${(K0[1] - 8).toFixed(1)}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Tooth i+1</text>`;

      // Dimension callouts: pitch L_i, R dθ, clearance H_i = C_r + h_1, height B
      const dZ0 = pt(0, -0.14, -22), dZ1 = pt(1, -0.14, -22);
      s += `<line x1="${dZ0[0]}" y1="${dZ0[1]}" x2="${dZ1[0]}" y2="${dZ1[1]}" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#lcv-arr-muted)" marker-end="url(#lcv-arr-muted)" />`;
      s += `<text x="${(0.5 * (dZ0[0] + dZ1[0]) - 6).toFixed(1)}" y="${(0.5 * (dZ0[1] + dZ1[1]) + 14).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">pitch Lᵢ</text>`;

      const dT0 = pt(1.18, 0, -18), dT1 = pt(1.18, 1, -18);
      s += `<line x1="${dT0[0]}" y1="${dT0[1]}" x2="${dT1[0]}" y2="${dT1[1]}" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#lcv-arr-muted)" marker-end="url(#lcv-arr-muted)" />`;
      s += `<text x="${(0.5 * (dT0[0] + dT1[0]) + 10).toFixed(1)}" y="${(0.5 * (dT0[1] + dT1[1]) + 4).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">R·dθ</text>`;

      // Clearance & tooth height along left edge (offset cleanly from left flow arrows)
      s += `<line x1="${B00[0] - 12}" y1="${B00[1]}" x2="${B00[0] - 12}" y2="${B00[1] - hClear}" stroke="var(--plot-red)" stroke-width="1.4" />`;
      s += `<text x="${B00[0] - 18}" y="${(B00[1] - 0.5 * hClear + 4).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">Hᵢ = Cᵣ+h₁</text>`;
      s += `<line x1="${B00[0] - 12}" y1="${B00[1] - hClear}" x2="${T00[0] - 12}" y2="${T00[1]}" stroke="var(--text-muted)" stroke-width="1.2" />`;
      s += `<text x="${B00[0] - 18}" y="${(B00[1] - hClear - 0.72 * hTooth).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">B</text>`;

      // Clean right-side callout box (x: 522..748)
      const bx = 522, by = 18, bw = 226, bh = 96;
      s += `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="5" fill="var(--surface-sunken)" stroke="var(--border-default)" stroke-width="1.2" />`;

      if (isM) {
        // Axial throttle inflow ṁ_i and outflow ṁ_{i+1} under teeth
        const mInA = pt(-0.36, 0.45, 0.5 * hClear), mInB = pt(0.12, 0.45, 0.5 * hClear);
        const mOutA = pt(0.88, 0.45, 0.5 * hClear), mOutB = pt(1.38, 0.45, 0.5 * hClear);
        s += `<line x1="${mInA[0]}" y1="${mInA[1]}" x2="${mInB[0]}" y2="${mInB[1]}" stroke="var(--plot-blue)" stroke-width="2.6" marker-end="url(#lcv-arr-blue)" />`;
        s += `<text x="${(mInA[0] - 8).toFixed(1)}" y="${(mInA[1] + 4).toFixed(1)}" text-anchor="end" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">ṁᵢ (in)</text>`;
        s += `<line x1="${mOutA[0]}" y1="${mOutA[1]}" x2="${mOutB[0]}" y2="${mOutB[1]}" stroke="var(--plot-blue)" stroke-width="2.6" marker-end="url(#lcv-arr-blue)" />`;
        s += `<text x="${(mOutB[0] + 10).toFixed(1)}" y="${(mOutB[1] + 4).toFixed(1)}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">ṁ_{i+1} (out)</text>`;

        // Circumferential swirl mass flux in/out across R dθ faces
        const mtInA = pt(0.48, -0.28, 0.55 * hCav), mtInB = pt(0.48, 0.08, 0.55 * hCav);
        const mtOutA = pt(0.48, 0.92, 0.55 * hCav), mtOutB = pt(0.48, 1.24, 0.55 * hCav);
        s += `<line x1="${mtInA[0]}" y1="${mtInA[1]}" x2="${mtInB[0]}" y2="${mtInB[1]}" stroke="var(--plot-cyan)" stroke-width="2.2" marker-end="url(#lcv-arr-cyan)" />`;
        s += `<text x="${(mtInA[0] - 4).toFixed(1)}" y="${(mtInA[1] + 13).toFixed(1)}" text-anchor="end" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">ρᵢVᵢAᵢ</text>`;
        s += `<line x1="${mtOutA[0]}" y1="${mtOutA[1]}" x2="${mtOutB[0]}" y2="${mtOutB[1]}" stroke="var(--plot-cyan)" stroke-width="2.2" marker-end="url(#lcv-arr-cyan)" />`;
        s += `<text x="${(mtOutB[0] + 6).toFixed(1)}" y="${(mtOutB[1] - 10).toFixed(1)}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">+ ∂_θ(ρᵢVᵢAᵢ)dθ</text>`;

        s += `<text x="${bx + 12}" y="${by + 20}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="700">CAVITY CONTINUITY (÷ R dθ)</text>`;
        s += `<text x="${bx + 12}" y="${by + 39}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Storage: ∂ₜ(ρᵢAᵢ) (isothermal cg0)</text>`;
        s += `<text x="${bx + 12}" y="${by + 56}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Swirl div: (1/R)∂_θ(ρᵢVᵢAᵢ)</text>`;
        s += `<text x="${bx + 12}" y="${by + 73}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Axial net: ṁ_{i+1} − ṁᵢ</text>`;
        s += `<text x="${bx + 12}" y="${by + 88}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="8.5">  Area Aᵢ = (Cᵣ + h₁ + B)·Lᵢ</text>`;
      } else if (isP) {
        // Circumferential pressure push across R dθ
        const pInA = pt(0.50, -0.32, 0.56 * hCav), pInB = pt(0.50, 0.04, 0.56 * hCav);
        const pOutA = pt(0.50, 1.24, 0.56 * hCav), pOutB = pt(0.50, 0.96, 0.56 * hCav);
        s += `<line x1="${pInA[0]}" y1="${pInA[1]}" x2="${pInB[0]}" y2="${pInB[1]}" stroke="var(--plot-red)" stroke-width="2.5" marker-end="url(#lcv-arr-red)" />`;
        s += `<text x="${(pInA[0] - 6).toFixed(1)}" y="${(pInA[1] + 12).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">+pᵢ Aᵢ</text>`;
        s += `<line x1="${pOutA[0]}" y1="${pOutA[1]}" x2="${pOutB[0]}" y2="${pOutB[1]}" stroke="var(--plot-red)" stroke-width="2.5" marker-end="url(#lcv-arr-red)" />`;
        s += `<text x="${(pOutA[0] - 4).toFixed(1)}" y="${(pOutA[1] - 12).toFixed(1)}" text-anchor="middle" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">−(pᵢ+∂_θpᵢ dθ)Aᵢ</text>`;

        // Rotor drag (+θ) & Stator braking (-θ) wall shear arrows
        const trA = pt(0.50, 0.22, 8), trB = pt(0.50, 0.80, 8);
        const tsA = pt(0.50, 0.78, hCav - 6), tsB = pt(0.50, 0.22, hCav - 6);
        s += `<line x1="${trA[0]}" y1="${trA[1]}" x2="${trB[0]}" y2="${trB[1]}" stroke="var(--plot-orange)" stroke-width="2.4" marker-end="url(#lcv-arr-orange)" />`;
        s += `<line x1="${tsA[0]}" y1="${tsA[1]}" x2="${tsB[0]}" y2="${tsB[1]}" stroke="var(--plot-cyan)" stroke-width="2.4" marker-end="url(#lcv-arr-cyan)" />`;

        s += `<text x="${bx + 12}" y="${by + 20}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="700">SWIRL MOMENTUM (÷ R dθ)</text>`;
        s += `<text x="${bx + 12}" y="${by + 39}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Pressure: −(Aᵢ/R)∂_θ pᵢ</text>`;
        s += `<text x="${bx + 12}" y="${by + 56}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Rotor drag: +Lᵢ τ_{r,i} aᵣ</text>`;
        s += `<text x="${bx + 12}" y="${by + 73}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Stator brake: −Lᵢ τ_{s,i} aₛ</text>`;
        s += `<text x="${bx + 12}" y="${by + 88}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="8.5">  Through-flow: ṁ(V_{out}−V_{in})</text>`;
      } else if (isT) {
        // Carry-over jet skimming under tooth i -> tooth i+1 + cavity vortex dissipation
        const j0 = pt(-0.36, 0.45, 0.5 * hClear), j1 = pt(0.50, 0.45, 0.5 * hClear), j2 = pt(1.38, 0.45, 0.5 * hClear);
        s += `<line x1="${j0[0]}" y1="${j0[1]}" x2="${j1[0]}" y2="${j1[1]}" stroke="var(--plot-orange)" stroke-width="2.8" marker-end="url(#lcv-arr-orange)" />`;
        s += `<line x1="${j1[0]}" y1="${j1[1]}" x2="${j2[0]}" y2="${j2[1]}" stroke="var(--plot-orange)" stroke-width="2.4" stroke-dasharray="6 3" marker-end="url(#lcv-arr-orange)" />`;
        s += `<text x="${(j0[0] - 8).toFixed(1)}" y="${(j0[1] + 4).toFixed(1)}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">w_{i-1} jet</text>`;
        s += `<text x="${(j2[0] + 10).toFixed(1)}" y="${(j2[1] + 4).toFixed(1)}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">wᵢ = √(γ_co w² + 2Δh)</text>`;

        // Upward vortex expansion arrow into cavity
        const vA = pt(0.32, 0.48, hClear + 4), vB = pt(0.55, 0.48, hCav - 14);
        s += `<line x1="${vA[0]}" y1="${vA[1]}" x2="${vB[0]}" y2="${vB[1]}" stroke="var(--plot-cyan)" stroke-width="2.0" stroke-dasharray="4 3" marker-end="url(#lcv-arr-cyan)" />`;

        s += `<text x="${bx + 12}" y="${by + 20}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="700">THROTTLE &amp; CARRY-OVER</text>`;
        s += `<text x="${bx + 12}" y="${by + 39}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Jet KE kept: γ_co · ½w_{i-1}²</text>`;
        s += `<text x="${bx + 12}" y="${by + 56}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Dissipated: (1−γ_co)·½w_{i-1}²</text>`;
        s += `<text x="${bx + 12}" y="${by + 73}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">• Choke: w_throat = a(pᵢ)</text>`;
        s += `<text x="${bx + 12}" y="${by + 88}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="8.5">  Tooth 1 has w₀ = 0 (no carry-over)</text>`;
      }

      svg.innerHTML = s;

      const copy = LAW_COPY[activeLaw];
      breakdown.innerHTML = `
        <div class="cv-col" style="border-left: 3px solid ${copy.color};">
          <div class="cv-col-label">Parent Cavity Balance (1-CV)</div>
          <div class="cv-col-eq">${copy.cvEq}</div>
          <div class="cv-col-note">${copy.cvNote}</div>
        </div>
        <div class="cv-col">
          <div class="cv-col-label">→ Sec. 3 Steady Base Flow (∂ₜ = ∂_θ = 0)</div>
          <div class="cv-col-eq">${copy.s3Eq}</div>
          <div class="cv-col-note">${copy.s3Note}</div>
        </div>
        <div class="cv-col">
          <div class="cv-col-label">→ Sec. 4 Linearized Whirl (cg, cx, A)</div>
          <div class="cv-col-eq">${copy.s4Eq}</div>
          <div class="cv-col-note">${copy.s4Note}</div>
        </div>`;
    }

    lawBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        lawBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeLaw = btn.dataset.cvLaw;
        renderCV();
      });
    });

    renderCV();
  }

  // =========================================================================
  // Figure 5 · Interactive Cavity Pressure Distribution & Choking Explorer
  // =========================================================================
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

      document.getElementById("lp-leak").textContent = sol.totalLeakage.toFixed(5) + " kg/s";
      document.getElementById("lp-choke").textContent = sol.choked ? "CHOKED (last tooth)" : "Unchoked";
      document.getElementById("lp-lastpr").textContent =
        `${sol.pr[nTeeth - 1].toFixed(3)} (r_crit = ${sol.outletCrit.toFixed(3)})`;
      document.getElementById("lp-carry").textContent = sol.carry.toFixed(3);

      // Dual-panel SVG: Left = staircase pressure p_i / p_in; Right = per-tooth PR r_i vs r_crit,i
      const pT = 32, pB = 218;
      const pH = pB - pT;

      const lL = 50, lR = 452, lW = lR - lL;
      const sxL = (i) => lL + (i / nTeeth) * lW;
      const syL = (v) => pT + (1 - v) * pH;

      const rL = 516, rR = 740, rW = rR - rL;
      const sxR = (i) => rL + (nTeeth > 1 ? ((i - 1) / (nTeeth - 1)) * rW : 0.5 * rW);
      const syR = (v) => pT + ((1.0 - Math.max(0.45, Math.min(1.0, v))) / 0.55) * pH;

      let html = "";
      html += `<text x="${lL}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">NORMALIZED CAVITY PRESSURE pᵢ / p_in (${nTeeth} TEETH)</text>`;
      [0, 0.25, 0.5, 0.75, 1.0].forEach((gv) => {
        const gy = syL(gv);
        html += `<line x1="${lL}" y1="${gy.toFixed(1)}" x2="${lR}" y2="${gy.toFixed(1)}" stroke="${gv === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${lL - 6}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${gv.toFixed(2)}</text>`;
      });

      const yOut = syL(prRatio);
      html += `<line x1="${lL}" y1="${yOut.toFixed(1)}" x2="${lR}" y2="${yOut.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="1.3" stroke-dasharray="5 4" />`;
      html += `<text x="${lR - 4}" y="${(yOut - 5).toFixed(1)}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9.5">p_out/p_in = ${prRatio.toFixed(2)}</text>`;

      let path = "";
      let area = `M${sxL(0).toFixed(1)},${syL(0).toFixed(1)} `;
      for (let i = 0; i <= nTeeth; i++) {
        const pn = sol.p[i] / pIn;
        const x = sxL(i), y = syL(pn);
        if (i === 0) {
          path += `M${x.toFixed(1)},${y.toFixed(1)} `;
          area += `L${x.toFixed(1)},${y.toFixed(1)} `;
        } else {
          const prevX = sxL(i - 1);
          const midX = prevX + 0.14 * (x - prevX);
          path += `L${midX.toFixed(1)},${y.toFixed(1)} L${x.toFixed(1)},${y.toFixed(1)} `;
          area += `L${midX.toFixed(1)},${y.toFixed(1)} L${x.toFixed(1)},${y.toFixed(1)} `;
        }
      }
      area += `L${sxL(nTeeth).toFixed(1)},${syL(0).toFixed(1)} Z`;
      html += `<path d="${area}" fill="var(--plot-blue)" fill-opacity="0.14" />`;
      html += `<path d="${path}" fill="none" stroke="var(--plot-blue)" stroke-width="2.3" />`;

      for (let i = 0; i <= nTeeth; i++) {
        const pn = sol.p[i] / pIn;
        const isLastChoked = sol.choked && i === nTeeth;
        html += `<circle cx="${sxL(i).toFixed(1)}" cy="${syL(pn).toFixed(1)}" r="${isLastChoked ? 5 : 3}" fill="${isLastChoked ? "var(--plot-red)" : "var(--plot-blue)"}" />`;
      }

      const step = Math.max(1, Math.round(nTeeth / 6));
      for (let i = 0; i <= nTeeth; i += step) {
        html += `<text x="${sxL(i).toFixed(1)}" y="${pB + 16}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">st ${i}</text>`;
      }

      // Right panel: per-tooth pressure ratio r_i vs momentum-augmented critical PR r_crit,i
      html += `<text x="${rL}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">PER-TOOTH rᵢ vs. r_crit,ᵢ</text>`;
      [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((gv) => {
        const gy = syR(gv);
        html += `<line x1="${rL}" y1="${gy.toFixed(1)}" x2="${rR}" y2="${gy.toFixed(1)}" stroke="${gv === 0.5 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${rL - 6}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9">${gv.toFixed(1)}</text>`;
      });

      let pRPath = "";
      let pCPath = "";
      for (let i = 1; i <= nTeeth; i++) {
        pRPath += `${i === 1 ? "M" : "L"}${sxR(i).toFixed(1)},${syR(sol.pr[i - 1]).toFixed(1)} `;
        pCPath += `${i === 1 ? "M" : "L"}${sxR(i).toFixed(1)},${syR(sol.prCritArr[i - 1]).toFixed(1)} `;
      }
      html += `<path d="${pCPath}" fill="none" stroke="var(--plot-red)" stroke-width="1.8" stroke-dasharray="4 3" />`;
      html += `<path d="${pRPath}" fill="none" stroke="var(--plot-cyan)" stroke-width="2.3" />`;
      for (let i = 1; i <= nTeeth; i++) {
        const isLastChoked = sol.choked && i === nTeeth;
        html += `<circle cx="${sxR(i).toFixed(1)}" cy="${syR(sol.pr[i - 1]).toFixed(1)}" r="${isLastChoked ? 4.8 : 2.6}" fill="${isLastChoked ? "var(--plot-red)" : "var(--plot-cyan)"}" />`;
      }
      html += `<text x="${rL + 8}" y="${syR(0.62).toFixed(1)}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9">r_crit,ᵢ (dashed)</text>`;
      html += `<text x="${rL + 8}" y="${syR(0.79).toFixed(1)}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="9" font-weight="600">rᵢ = pᵢ / pᵢ₋₁</text>`;

      [1, Math.round(nTeeth / 2), nTeeth].forEach((i) => {
        html += `<text x="${sxR(i).toFixed(1)}" y="${pB + 16}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">T${i}</text>`;
      });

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

  // =========================================================================
  // Figure 6 · Interactive Swirl Profile, Jenny–Kanki & Follower-Force Explorer
  // =========================================================================
  function initSwirlExplorer() {
    const svg = document.getElementById("lab-swirl-svg");
    if (!svg) return;
    const sPre = document.getElementById("sw-pre");
    const sRpm = document.getElementById("sw-rpm");
    const cJk = document.getElementById("sw-jk");
    const typeBtns = document.querySelectorAll(".seg-btn[data-swtype]");
    let sealType = "stator";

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
        sealType,
      });
      const dyn = solveLabyrinthWhirl(sol, sol.omegaRot, false);

      const ratios = [];
      const outRatios = [];
      for (let i = 0; i < sol.nTeeth; i++) {
        ratios.push(sol.v[i] / Math.max(1e-6, sol.uSurface));
        outRatios.push(sol.vout[i] / Math.max(1e-6, sol.uSurface));
      }
      const meanSwirl = ratios.slice(1).reduce((a, b) => a + b, 0) / (ratios.length - 1);

      document.getElementById("sw-vin").textContent = `${sol.v[0].toFixed(1)} m/s (${ratios[0].toFixed(2)} ΩR)`;
      document.getElementById("sw-vout").textContent = `${sol.v[sol.nTeeth - 1].toFixed(1)} m/s (${ratios[ratios.length - 1].toFixed(2)} ΩR)`;
      document.getElementById("sw-kxy").textContent = `${(dyn.kxy / 1e3).toFixed(2)} kN/m`;
      document.getElementById("sw-cxx").textContent = `${dyn.cxx.toFixed(2)} N·s/m`;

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

      // Left panel: eccentric rotor cross-section with exact scaled k_xy vs c_xx*omega arrows
      const cx = 142, cy = 124, rStator = 78, rRotor = 45, ecc = 14;
      const rx = cx + ecc, ry = cy;
      html += `<text x="14" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">SWIRL-DRIVEN FOLLOWER FORCE</text>`;
      html += `<circle cx="${cx}" cy="${cy}" r="${rStator}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.6" />`;

      const shiftDeg = Math.max(-30, Math.min(58, meanSwirl * 58));
      const ang1 = ((-25 - shiftDeg) * Math.PI) / 180;
      const ang2 = ((25 - shiftDeg) * Math.PI) / 180;
      const lx1 = cx + (rStator - 6) * Math.cos(ang1), ly1 = cy + (rStator - 6) * Math.sin(ang1);
      const lx2 = cx + (rStator - 6) * Math.cos(ang2), ly2 = cy + (rStator - 6) * Math.sin(ang2);
      html += `<path d="M ${lx1.toFixed(1)} ${ly1.toFixed(1)} A ${rStator - 6} ${rStator - 6} 0 0 1 ${lx2.toFixed(1)} ${ly2.toFixed(1)}" fill="none" stroke="var(--plot-orange)" stroke-width="8" stroke-opacity="0.48" stroke-linecap="round" />`;

      html += `<circle cx="${rx}" cy="${ry}" r="${rRotor}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.8" />`;
      html += `<circle cx="${rx}" cy="${ry}" r="3.5" fill="var(--plot-blue)" />`;
      html += `<path d="M ${rx + 17} ${ry - 16} A 23 23 0 0 0 ${rx - 17} ${ry - 16}" fill="none" stroke="var(--plot-blue)" stroke-width="1.5" marker-end="url(#sw-arr-blue)" />`;
      html += `<text x="${rx}" y="${ry - 24}" text-anchor="middle" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">Ω</text>`;

      // Scale follower force & damping force proportionally to actual solved k_xy and c_xx * Ω
      const fScale = 1.0 / 1200.0;
      const ftLen = Math.max(-42, Math.min(54, dyn.kxy * fScale));
      const fdLen = Math.max(8, Math.min(50, dyn.cxx * sol.omegaRot * fScale));
      if (Math.abs(ftLen) > 4) {
        html += `<line x1="${rx + 5}" y1="${ry}" x2="${rx + 5}" y2="${(ry - ftLen).toFixed(1)}" stroke="var(--plot-red)" stroke-width="2.5" marker-end="url(#sw-arr-red)" />`;
      }
      html += `<line x1="${rx - 11}" y1="${ry}" x2="${rx - 11}" y2="${(ry + fdLen).toFixed(1)}" stroke="var(--plot-green)" stroke-width="2.2" marker-end="url(#sw-arr-green)" />`;

      // Clean legend below stator circle so labels never overlap rotor rim
      html += `<line x1="22" y1="226" x2="36" y2="226" stroke="var(--plot-red)" stroke-width="2.4" />`;
      html += `<text x="42" y="229.5" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Fₜ = kₓᵧ·e</text>`;
      html += `<line x1="138" y1="226" x2="152" y2="226" stroke="var(--plot-green)" stroke-width="2.4" />`;
      html += `<text x="158" y="229.5" fill="var(--plot-green)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">F_d = −cₓₓωe</text>`;

      // Right panel: cavity swirl velocity ratio V_i / (Ω R)
      const pL = 336, pR = 738, pT = 34, pB = 216;
      const pW = pR - pL, pH = pB - pT;
      const yMin = -0.3, yMax = 1.1;
      const sx = (i) => pL + (i / (ratios.length - 1)) * pW;
      const sy = (val) => pT + ((yMax - val) / (yMax - yMin)) * pH;

      html += `<text x="${pL}" y="18" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">CAVITY SWIRL RATIO Vᵢ / (Ω·R) (${sealType.toUpperCase()})</text>`;

      [-0.2, 0.0, 0.5, 1.0].forEach((gv) => {
        const gy = sy(gv);
        html += `<line x1="${pL}" y1="${gy.toFixed(1)}" x2="${pR}" y2="${gy.toFixed(1)}" stroke="${gv === 0 ? "var(--border-strong)" : gv === 0.5 ? "var(--plot-orange)" : "var(--grid-line)"}" stroke-width="${gv === 0.5 ? 1.2 : 1}" ${gv === 0.5 ? 'stroke-dasharray="4 3"' : ""} />`;
        html += `<text x="${pL - 6}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${gv.toFixed(1)}</text>`;
      });

      const asymp = sol.ar / (sol.ar + sol.as);
      html += `<text x="${pR - 4}" y="${(sy(0.5) - 5).toFixed(1)}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9">0.5 ΩR reference (aᵣ/(aᵣ+aₛ) = ${asymp.toFixed(2)})</text>`;

      if (useJK) {
        let oPath = "";
        outRatios.forEach((rv, i) => {
          oPath += `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(rv).toFixed(1)} `;
        });
        html += `<path d="${oPath}" fill="none" stroke="var(--plot-purple)" stroke-width="1.8" stroke-dasharray="5 3" />`;
        html += `<text x="${pL + 8}" y="${pB - 10}" fill="var(--plot-purple)" font-family="var(--font-mono)" font-size="9.5">dashed: V_out,ᵢ (m_f = ${sol.mFactor.toFixed(2)})</text>`;
      }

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

    typeBtns.forEach((b) => {
      b.addEventListener("click", () => {
        typeBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        sealType = b.dataset.swtype;
        render();
      });
    });
    [sPre, sRpm, cJk].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // =========================================================================
  // Figure 7 · Interactive 8×8 Cavity Block of Perturbation Matrix A
  // =========================================================================
  function initPerturbationExplorer() {
    const grid = document.getElementById("pert-grid");
    if (!grid) return;
    const inspector = document.getElementById("pert-inspector");
    const tabBtns = document.querySelectorAll(".seg-btn[data-pblock]");
    let mode = "diag";

    // Precompute live reference values at Cavity 8 of Childs & Scharrer 16-tooth air seal (8000 RPM)
    const refBase = solveLabyrinthBaseFlow(AIR_DEFAULTS);
    const refWhirl = solveLabyrinthWhirl(refBase, refBase.omegaRot, false);
    const cf = refWhirl.cfSample || {};
    const fmt = (v) => (Number.isFinite(v) ? v.toExponential(3) : "—");

    const rowNames = ["C₀", "C₁", "C₂", "C₃", "M₀", "M₁", "M₂", "M₃"];
    const colNames = ["p₀", "p₁", "p₂", "p₃", "v₀", "v₁", "v₂", "v₃"];

    const diagEntries = {
      "0,0": ["cf₁", "nz-xz", "Forward-whirl unsteady + convective continuity pressure term: ω·cg[0] + cg[1].", "labyrinth_seal.py:663, 674", cf.cf1],
      "0,1": ["cf₂", "nz-xz", "Continuity through-flow pressure sensitivity: cg[3] = ṁ·pᵢ·(1/(pᵢ²−pᵢ₊₁²) + 1/(pᵢ₋₁²−pᵢ²)).", "labyrinth_seal.py:576–582, 664", cf.cf2],
      "0,4": ["cf₃", "nz-yz", "Continuity swirl-velocity divergence coupling: cg[2] = ρᵢ·A / R.", "labyrinth_seal.py:572–574, 665", cf.cf3],
      "1,0": ["cf₂", "nz-xz", "Continuity through-flow pressure sensitivity: cg[3].", "labyrinth_seal.py:664, 677", cf.cf2],
      "1,1": ["−cf₁", "nz-xz", "Sine-harmonic counterpart: −(ω·cg[0] + cg[1]).", "labyrinth_seal.py:678", -cf.cf1],
      "1,5": ["−cf₃", "nz-yz", "Continuity swirl-velocity coupling: −cg[2].", "labyrinth_seal.py:679", -cf.cf3],
      "2,2": ["cf₄", "nz-xz", "Backward-whirl unsteady + convective pressure term: −ω·cg[0] + cg[1].", "labyrinth_seal.py:666, 680", cf.cf4],
      "2,3": ["cf₂", "nz-xz", "Continuity through-flow pressure sensitivity: cg[3].", "labyrinth_seal.py:681", cf.cf2],
      "2,6": ["cf₃", "nz-yz", "Continuity swirl-velocity coupling: cg[2].", "labyrinth_seal.py:682", cf.cf3],
      "3,2": ["cf₂", "nz-xz", "Continuity through-flow pressure sensitivity: cg[3].", "labyrinth_seal.py:683", cf.cf2],
      "3,3": ["−cf₄", "nz-xz", "Backward-whirl sine counterpart: −(−ω·cg[0] + cg[1]).", "labyrinth_seal.py:684", -cf.cf4],
      "3,7": ["−cf₃", "nz-yz", "Continuity swirl-velocity coupling: −cg[2].", "labyrinth_seal.py:685", -cf.cf3],
      "4,0": ["cf₅", "nz-tor", "Circumferential pressure gradient pushing swirl: cx[0] = A / R.", "labyrinth_seal.py:593, 686", cf.cf5],
      "4,1": ["cf₆", "nz-tor", "Pressure sensitivity of momentum flux & Blasius shear: cx[6].", "labyrinth_seal.py:613–618, 687", cf.cf6],
      "4,4": ["cf₇", "nz-gyro", "Forward-whirl unsteady + convective swirl inertia: ω·cx[1] + cx[2].", "labyrinth_seal.py:669, 688", cf.cf7],
      "4,5": ["cf₈", "nz-gyro", "Through-flow + Blasius rotor/stator shear damping on swirl: cx[3].", "labyrinth_seal.py:608–610, 689", cf.cf8],
      "5,0": ["cf₆", "nz-tor", "Pressure sensitivity of momentum flux & wall shear: cx[6].", "labyrinth_seal.py:690", cf.cf6],
      "5,1": ["−cf₅", "nz-tor", "Harmonic circumferential pressure gradient: −cx[0].", "labyrinth_seal.py:691", -cf.cf5],
      "5,4": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping: cx[3].", "labyrinth_seal.py:692", cf.cf8],
      "5,5": ["−cf₇", "nz-gyro", "Forward-whirl sine inertia counterpart: −(ω·cx[1] + cx[2]).", "labyrinth_seal.py:693", -cf.cf7],
      "6,2": ["cf₅", "nz-tor", "Backward-whirl circumferential pressure gradient: cx[0].", "labyrinth_seal.py:694", cf.cf5],
      "6,3": ["cf₆", "nz-tor", "Pressure sensitivity of momentum flux & wall shear: cx[6].", "labyrinth_seal.py:695", cf.cf6],
      "6,6": ["cf₉", "nz-gyro", "Backward-whirl swirl inertia: −ω·cx[1] + cx[2].", "labyrinth_seal.py:671, 696", cf.cf9],
      "6,7": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping: cx[3].", "labyrinth_seal.py:697", cf.cf8],
      "7,2": ["cf₆", "nz-tor", "Pressure sensitivity of momentum flux & wall shear: cx[6].", "labyrinth_seal.py:698", cf.cf6],
      "7,3": ["−cf₅", "nz-tor", "Backward-whirl circumferential pressure gradient: −cx[0].", "labyrinth_seal.py:699", -cf.cf5],
      "7,6": ["cf₈", "nz-gyro", "Through-flow + Blasius wall-shear damping: cx[3].", "labyrinth_seal.py:700", cf.cf8],
      "7,7": ["−cf₉", "nz-gyro", "Backward-whirl sine inertia counterpart: −(−ω·cx[1] + cx[2]).", "labyrinth_seal.py:701", -cf.cf9],
    };

    const upMap = {
      "0,1": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow across tooth i: cg[7] = −ṁ·pᵢ₋₁/(pᵢ₋₁² − pᵢ²).", "labyrinth_seal.py:588–590, 655", cf.cg7],
      "1,0": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:655", cf.cg7],
      "2,3": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:655", cf.cg7],
      "3,2": ["cg₇", "nz-xz", "Upstream cavity pressure driving mass inflow: cg[7].", "labyrinth_seal.py:655", cf.cg7],
      "4,1": ["cg₈", "nz-tor", "Upstream pressure coupling into tangential momentum flux: cg[8] = −cg[7]·m_f·(Vᵢ − V_in,ᵢ).", "labyrinth_seal.py:591, 653", cf.cg8],
      "5,0": ["cg₈", "nz-tor", "Upstream pressure coupling into tangential momentum flux: cg[8].", "labyrinth_seal.py:653", cf.cg8],
      "6,3": ["cg₈", "nz-tor", "Upstream pressure coupling into tangential momentum flux: cg[8].", "labyrinth_seal.py:653", cf.cg8],
      "7,2": ["cg₈", "nz-tor", "Upstream pressure coupling into tangential momentum flux: cg[8].", "labyrinth_seal.py:653", cf.cg8],
      "4,5": ["cx₄", "nz-gyro", "Swirl velocity convected from cavity i−1 into cavity i: cx[4] = −ṁ·k_out[i−1].", "labyrinth_seal.py:611, 651", cf.cx4],
      "5,4": ["cx₄", "nz-gyro", "Swirl velocity convected from cavity i−1: cx[4].", "labyrinth_seal.py:651", cf.cx4],
      "6,7": ["cx₄", "nz-gyro", "Swirl velocity convected from cavity i−1: cx[4].", "labyrinth_seal.py:651", cf.cx4],
      "7,6": ["cx₄", "nz-gyro", "Swirl velocity convected from cavity i−1: cx[4].", "labyrinth_seal.py:651", cf.cx4],
    };

    const dnMap = {
      "0,1": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow across tooth i+1: cg[4] = −ṁ·pᵢ₊₁/(pᵢ² − pᵢ₊₁²).", "labyrinth_seal.py:583–585, 659", cf.cg4],
      "1,0": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow: cg[4].", "labyrinth_seal.py:659", cf.cg4],
      "2,3": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow: cg[4].", "labyrinth_seal.py:659", cf.cg4],
      "3,2": ["cg₄", "nz-ax", "Downstream cavity pressure affecting outflow: cg[4].", "labyrinth_seal.py:659", cf.cg4],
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
const lnMatch = info[3].match(/:(\d+)/);
              const firstLn = lnMatch ? parseInt(lnMatch[1], 10) : 663;
              const cid = firstLn < 630 ? "gradient-tables" : "perturbation-system";
              inspector.innerHTML = `
                <h4>${corner.textContent}[${r}, ${c}] · (${rowNames[r]}, ${colNames[c]})</h4>
                <p><strong>Equation:</strong> ${eqType}</p>
                <p><strong>Entry:</strong> <code>${info[0]}</code> = <code>${fmt(info[4])}</code> (at Cav ${cf.station || 8}, 8000 RPM)</p>
                <p>${info[2]}</p>
                <p><strong>Source:</strong> <button type="button" class="inline-code-ref" data-code-id="${cid}" data-code-line="${firstLn}">${info[3]}</button></p>`;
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

  // =========================================================================
  // Figure 8 · Live Whirl-Frequency Sweep & Animated Orbit Force Explorer
  // =========================================================================
  function initFrequencyExplorer() {
    const orbitSvg = document.getElementById("lab-orbit-svg");
    const freqSvg = document.getElementById("lab-freq-svg");
    if (!orbitSvg || !freqSvg) return;

    const presetBtns = document.querySelectorAll("[data-freq-preset]");
    const playBtn = document.getElementById("lab-fq-play");
    const sPre = document.getElementById("lab-fq-pre");
    const sRpm = document.getElementById("lab-fq-rpm");
    const sHz = document.getElementById("lab-fq-hz");

    const PRESETS = {
      cs_inter: { sealType: "inter", preswirl: 0.98, rpm: 8000, cr: 0.0003, useJennyKanki: false, label: "Inter (preswirl 0.98)" },
      braked: { sealType: "inter", preswirl: 0.00, rpm: 8000, cr: 0.0003, useJennyKanki: false, label: "Swirl-braked inter (0.00)" },
      stator_jk: { sealType: "stator", preswirl: 0.98, rpm: 8000, cr: 0.0003, useJennyKanki: true, label: "Stator + Jenny-Kanki" },
      rotor_025: { sealType: "rotor", preswirl: 0.30, rpm: 9000, cr: 0.00025, useJennyKanki: false, label: "Rotor (0.25 mm, preswirl 0.30)" },
    };

    let activeCfg = Object.assign({}, PRESETS.cs_inter);
    let playing = !prefersReducedMotion;
    let orbitAngle = 0.55;
    let lastTs = null;
    let rafId = null;

    let cachedSweepKey = "";
    let cachedBase = null;
    let cachedSweep = null;
    let activePoint = null;

    const FREQ_GRID = [20, 35, 50, 65, 80, 100, 120, 133.33, 150, 175, 200, 230, 260];

    function updatePlayBtn() {
      if (!playBtn) return;
      playBtn.textContent = playing ? "⏸ Pause Orbit" : "▶ Animate Orbit";
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    }

    function recomputePhysics() {
      const preswirl = parseFloat(sPre.value);
      const rpm = parseFloat(sRpm.value);
      const hz = parseFloat(sHz.value);
      document.getElementById("lab-fq-pre-val").textContent = preswirl.toFixed(2);
      document.getElementById("lab-fq-rpm-val").textContent = `${rpm.toFixed(0)} RPM`;
      document.getElementById("lab-fq-hz-val").textContent = `${hz.toFixed(0)} Hz`;

      const sweepKey = `${activeCfg.sealType}|${activeCfg.cr}|${activeCfg.useJennyKanki}|${preswirl.toFixed(3)}|${rpm.toFixed(0)}`;
      if (sweepKey !== cachedSweepKey) {
        cachedSweepKey = sweepKey;
        cachedBase = solveLabyrinthBaseFlow({
          sealType: activeCfg.sealType,
          cr: activeCfg.cr,
          useJennyKanki: activeCfg.useJennyKanki,
          preswirl,
          rpm,
        });
        cachedSweep = FREQ_GRID.map((f) => {
          const w = 2 * Math.PI * f;
          const r = solveLabyrinthWhirl(cachedBase, w, false);
          return { f, kxx: r.kxx, kxy: r.kxy, cxx: r.cxx, cxy: r.cxy, ceff: r.ceff };
        });
      }

      const wCur = 2 * Math.PI * hz;
      activePoint = solveLabyrinthWhirl(cachedBase, wCur, true);

      document.getElementById("lab-fq-leak").textContent = `${cachedBase.totalLeakage.toFixed(5)} kg/s`;
      document.getElementById("lab-fq-kk").textContent = `${(activePoint.kxx / 1e3).toFixed(1)} / ${(activePoint.kxy / 1e3).toFixed(1)} kN/m`;
      document.getElementById("lab-fq-cc").textContent = `${activePoint.cxx.toFixed(2)} / ${activePoint.cxy.toFixed(2)} N·s/m`;
      document.getElementById("lab-fq-ceff").textContent =
        `${activePoint.ceff.toFixed(1)} N·s/m · cond ≈ ${activePoint.condEst.toExponential(1)}`;

      renderSweepPlot(hz, rpm / 60);
      renderOrbit(orbitAngle, hz);
    }

    function renderSweepPlot(curHz, syncHz) {
      const sw = cachedSweep;
      if (!sw) return;

      const panels = [
        { x0: 54, x1: 252, title: "Direct k_xx (kN/m)", data: sw.map((p) => p.kxx / 1e3), color: "var(--plot-blue)" },
        { x0: 306, x1: 504, title: "Cross-Coupled k_xy (kN/m)", data: sw.map((p) => p.kxy / 1e3), color: "var(--plot-orange)" },
        { x0: 558, x1: 744, title: "c_xx & C_eff (N·s/m)", data: sw.map((p) => p.cxx), data2: sw.map((p) => p.ceff), color: "var(--plot-green)", color2: "var(--plot-red)" },
      ];

      const pT = 30, pB = 196;
      const pH = pB - pT;
      const fMin = FREQ_GRID[0], fMax = FREQ_GRID[FREQ_GRID.length - 1];
      let html = "";

      panels.forEach((pn) => {
        const allVals = pn.data2 ? pn.data.concat(pn.data2) : pn.data;
        let yLo = Math.min(0, ...allVals);
        let yHi = Math.max(0, ...allVals);
        // Clamp extreme low-frequency Ceff asymptote so panel 3 remains easy to read
        if (pn.data2) {
          yLo = Math.max(-180, yLo);
          yHi = Math.max(45, yHi * 1.15);
        } else {
          const pad = 0.12 * Math.max(10, yHi - yLo);
          yLo -= pad;
          yHi += pad;
        }
        const sx = (f) => pn.x0 + ((f - fMin) / (fMax - fMin)) * (pn.x1 - pn.x0);
        const sy = (v) => pB - ((Math.min(yHi, Math.max(yLo, v)) - yLo) / (yHi - yLo)) * pH;

        html += `<text x="${pn.x0}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10" font-weight="600">${pn.title}</text>`;
        for (let g = 0; g <= 4; g++) {
          const val = yLo + (g / 4) * (yHi - yLo);
          const y = sy(val);
          html += `<line x1="${pn.x0}" y1="${y.toFixed(1)}" x2="${pn.x1}" y2="${y.toFixed(1)}" stroke="${g === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
          html += `<text x="${pn.x0 - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="8.5">${val.toFixed(0)}</text>`;
        }
        // Zero line
        if (yLo < 0 && yHi > 0) {
          const y0 = sy(0);
          html += `<line x1="${pn.x0}" y1="${y0.toFixed(1)}" x2="${pn.x1}" y2="${y0.toFixed(1)}" stroke="var(--border-strong)" stroke-width="1.2" stroke-dasharray="3 3" />`;
        }
        // Synchronous speed line (f = Ω / 2π)
        if (syncHz >= fMin && syncHz <= fMax) {
          const xs = sx(syncHz);
          html += `<line x1="${xs.toFixed(1)}" y1="${pT}" x2="${xs.toFixed(1)}" y2="${pB}" stroke="var(--plot-purple)" stroke-width="1.1" stroke-dasharray="3 3" />`;
          html += `<text x="${(xs + 3).toFixed(1)}" y="${pT + 10}" fill="var(--plot-purple)" font-family="var(--font-mono)" font-size="8">1X</text>`;
        }
        // Active whirl frequency cursor
        const xc = sx(curHz);
        html += `<line x1="${xc.toFixed(1)}" y1="${pT}" x2="${xc.toFixed(1)}" y2="${pB}" stroke="var(--accent)" stroke-width="1.4" />`;

        let path1 = "";
        sw.forEach((pt, idx) => {
          path1 += `${idx === 0 ? "M" : "L"}${sx(pt.f).toFixed(1)},${sy(pn.data[idx]).toFixed(1)} `;
        });
        html += `<path d="${path1}" fill="none" stroke="${pn.color}" stroke-width="2.2" />`;

        if (pn.data2) {
          let path2 = "";
          sw.forEach((pt, idx) => {
            path2 += `${idx === 0 ? "M" : "L"}${sx(pt.f).toFixed(1)},${sy(pn.data2[idx]).toFixed(1)} `;
          });
          html += `<path d="${path2}" fill="none" stroke="${pn.color2}" stroke-width="2.0" stroke-dasharray="5 3" />`;
          html += `<text x="${pn.x0 + 6}" y="${pT + 12}" fill="${pn.color}" font-family="var(--font-mono)" font-size="8.5" font-weight="600">c_xx (solid)</text>`;
          html += `<text x="${pn.x1 - 4}" y="${pB - 7}" text-anchor="end" fill="${pn.color2}" font-family="var(--font-mono)" font-size="8.5" font-weight="600">C_eff (dashed)</text>`;
        }

        [50, 150, 250].forEach((f) => {
          html += `<text x="${sx(f).toFixed(1)}" y="${pB + 15}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9">${f}</text>`;
        });
        html += `<text x="${(0.5 * (pn.x0 + pn.x1)).toFixed(1)}" y="224" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">Whirl freq. ω/(2π) (Hz)</text>`;
      });

      freqSvg.innerHTML = html;
    }

    function renderOrbit(ang, curHz) {
      if (!activePoint) return;
      const wCur = 2 * Math.PI * curHz;
      const kxx = activePoint.kxx;
      const kxy = activePoint.kxy;
      const cxx = activePoint.cxx;
      const ceff = activePoint.ceff;

      const cx = 152, cy = 100, rStator = 78, rOrb = 26, rRot = 30;
      const rx = cx + rOrb * Math.cos(ang);
      const ry = cy - rOrb * Math.sin(ang); // CCW forward whirl in math coords

      // Unit radial outward e_r and unit forward-whirl tangential e_t (CCW)
      const erx = Math.cos(ang), ery = -Math.sin(ang);
      const etx = -Math.sin(ang), ety = -Math.cos(ang);

      // Force components per unit e: F_r = -kxx (outward when kxx < 0!), F_t_kxy = +kxy (forward), F_t_cxx = -cxx * w (backward)
      const scale = 38 / Math.max(30000, Math.abs(kxx), Math.abs(kxy), Math.abs(cxx * wCur));
      const lenR = Math.max(-44, Math.min(44, -kxx * scale));
      const lenKxy = Math.max(-44, Math.min(44, kxy * scale));
      const lenCxx = Math.max(-44, Math.min(44, -cxx * wCur * scale));

      let html = `
        <defs>
          <marker id="lo-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" /></marker>
          <marker id="lo-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-red)" /></marker>
          <marker id="lo-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-green)" /></marker>
        </defs>`;

      html += `<text x="16" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10" font-weight="600">FORWARD WHIRL ORBIT (ω = ${curHz.toFixed(0)} Hz)</text>`;
      html += `<circle cx="${cx}" cy="${cy}" r="${rStator}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />`;
      html += `<circle cx="${cx}" cy="${cy}" r="${rOrb}" fill="none" stroke="var(--border-strong)" stroke-width="1.2" stroke-dasharray="4 3" />`;
      html += `<line x1="${cx}" y1="${cy}" x2="${rx.toFixed(1)}" y2="${ry.toFixed(1)}" stroke="var(--text-subtle)" stroke-width="1.1" />`;
      html += `<circle cx="${rx.toFixed(1)}" cy="${ry.toFixed(1)}" r="${rRot}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />`;
      html += `<circle cx="${rx.toFixed(1)}" cy="${ry.toFixed(1)}" r="3.5" fill="var(--text-strong)" />`;

      // Force vectors drawn from rotor center (rx, ry)
      if (Math.abs(lenR) > 3) {
        html += `<line x1="${rx.toFixed(1)}" y1="${ry.toFixed(1)}" x2="${(rx + erx * lenR).toFixed(1)}" y2="${(ry + ery * lenR).toFixed(1)}" stroke="var(--plot-blue)" stroke-width="2.4" marker-end="url(#lo-blue)" />`;
      }
      if (Math.abs(lenKxy) > 3) {
        html += `<line x1="${rx.toFixed(1)}" y1="${ry.toFixed(1)}" x2="${(rx + etx * lenKxy).toFixed(1)}" y2="${(ry + ety * lenKxy).toFixed(1)}" stroke="var(--plot-red)" stroke-width="2.5" marker-end="url(#lo-red)" />`;
      }
      if (Math.abs(lenCxx) > 3) {
        html += `<line x1="${rx.toFixed(1)}" y1="${ry.toFixed(1)}" x2="${(rx + etx * lenCxx).toFixed(1)}" y2="${(ry + ety * lenCxx).toFixed(1)}" stroke="var(--plot-green)" stroke-width="2.3" marker-end="url(#lo-green)" />`;
      }

      // Dedicated right-hand force readout & balance box (never collides with orbiting vectors or right edge)
      const bx = 266, by = 22, bw = 480, bh = 152;
      html += `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="6" fill="var(--surface-sunken)" stroke="var(--border-default)" stroke-width="1.2" />`;
      html += `<text x="${bx + 14}" y="${by + 24}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="700">WHIRL FORCE BALANCE · ${activeCfg.label}</text>`;

      html += `<circle cx="${bx + 20}" cy="${by + 48}" r="4.2" fill="var(--plot-blue)" />`;
      html += `<text x="${bx + 32}" y="${by + 51.5}" fill="var(--text-body)" font-family="var(--font-mono)" font-size="9.5">Radial Fᵣ/e = −k_xx = ${(-kxx / 1e3).toFixed(1)} kN/m (${kxx < 0 ? "decentering, typical gas seal" : "centering"})</text>`;

      html += `<circle cx="${bx + 20}" cy="${by + 74}" r="4.2" fill="var(--plot-red)" />`;
      html += `<text x="${bx + 32}" y="${by + 77.5}" fill="var(--text-body)" font-family="var(--font-mono)" font-size="9.5">Follower Fₜ/e = +k_xy = ${(kxy / 1e3).toFixed(1)} kN/m (${kxy >= 0 ? "pushes forward whirl" : "opposes forward whirl"})</text>`;

      html += `<circle cx="${bx + 20}" cy="${by + 100}" r="4.2" fill="var(--plot-green)" />`;
      html += `<text x="${bx + 32}" y="${by + 103.5}" fill="var(--text-body)" font-family="var(--font-mono)" font-size="9.5">Direct damping F_d/e = −c_xx·ω = ${(-(cxx * wCur) / 1e3).toFixed(1)} kN/m (opposes whirl)</text>`;

      const stable = ceff > 0;
      const badgeCol = stable ? "var(--success-700)" : "var(--danger-700)";
      const badgeBg = stable ? "var(--success-100)" : "var(--danger-100)";
      html += `<rect x="${bx + 14}" y="${by + 116}" width="${bw - 28}" height="26" rx="4" fill="${badgeBg}" />`;
      html += `<text x="${bx + 22}" y="${by + 132.5}" fill="${badgeCol}" font-family="var(--font-mono)" font-size="9.5" font-weight="700">Net C_eff = c_xx − k_xy/ω = ${ceff.toFixed(1)} N·s/m → ${stable ? "STABILIZING (C_eff > 0)" : "DESTABILIZING (C_eff < 0)"}</text>`;

      orbitSvg.innerHTML = html;
    }

    function step(ts) {
      if (!playing) {
        rafId = null;
        return;
      }
      if (lastTs === null) lastTs = ts;
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      orbitAngle = (orbitAngle + dt * 2.1) % (2 * Math.PI);
      renderOrbit(orbitAngle, parseFloat(sHz.value));
      rafId = window.requestAnimationFrame(step);
    }

    function startLoop() {
      if (rafId !== null) return;
      lastTs = null;
      rafId = window.requestAnimationFrame(step);
    }

    function stopLoop() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    presetBtns.forEach((b) => {
      b.addEventListener("click", () => {
        const pr = PRESETS[b.dataset.freqPreset];
        if (!pr) return;
        activeCfg = Object.assign({}, pr);
        sPre.value = pr.preswirl;
        sRpm.value = pr.rpm;
        cachedSweepKey = "";
        recomputePhysics();
      });
    });

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        playing = !playing;
        updatePlayBtn();
        if (playing) startLoop();
        else stopLoop();
      });
    }

    [sPre, sRpm, sHz].forEach((el) => el.addEventListener("input", recomputePhysics));

    updatePlayBtn();
    recomputePhysics();
    if (playing) startLoop();
  }

  // =========================================================================
  // Symbol & Equation-Term Dictionaries (used by Hover Tooltips & ? Symbols Drawer)
  // =========================================================================
  const SYMBOL_DB = {
    // Geometry
    "sym-nt": {
      sym: "Nₜ",
      cat: "Geometry",
      unit: "—",
      desc: "Number of labyrinth teeth (throttling knives); must be at least 2.",
      ideal: "n_teeth >= 2",
      code: "self.n_teeth (labyrinth_seal.py:85)",
    },
    "sym-ncav": {
      sym: "N_cav = Nₜ − 1",
      cat: "Geometry",
      unit: "—",
      desc: "Number of interior expansion cavities between adjacent teeth; each cavity adds 8 real perturbation DOFs.",
      ideal: "ndof = 8 · (Nₜ − 1)",
      code: "self.n_cavities (labyrinth_seal.py:120)",
    },
    "sym-nstat": {
      sym: "N_stat = Nₜ + 1",
      cat: "Geometry",
      unit: "—",
      desc: "Total axial stations: station 0 is inlet reservoir, 1..Nₜ−1 are interior cavities, and station Nₜ is outlet.",
      ideal: "len(self.p) = Nₜ + 1",
      code: "self.n_stations (labyrinth_seal.py:119)",
    },
    "sym-r": {
      sym: "R (shaft radius)",
      cat: "Geometry",
      unit: "m",
      desc: "Rotor shaft outer radius (half of shaft_diameter). Distinct from the specific gas constant R_gas.",
      ideal: "shaft_diameter / 2",
      code: "self.shaft_radius (labyrinth_seal.py:101)",
    },
    "sym-cr": {
      sym: "Cᵣ",
      cat: "Geometry",
      unit: "m",
      desc: "Nominal centered radial clearance under each tooth tip.",
      ideal: "Typically 0.1–0.5 mm",
      code: "self.radial_clearance (labyrinth_seal.py:102)",
    },
    "sym-li": {
      sym: "Lᵢ",
      cat: "Geometry",
      unit: "m",
      desc: "Axial pitch (center-to-center tooth spacing / cavity length).",
      ideal: "Constant across cavities",
      code: "self.pitch (labyrinth_seal.py:104)",
    },
    "sym-b": {
      sym: "B",
      cat: "Geometry",
      unit: "m",
      desc: "Radial height of each labyrinth tooth strip.",
      ideal: "Cavity depth H_c = Cᵣ + B",
      code: "self.tooth_height (labyrinth_seal.py:105)",
    },
    "sym-tw": {
      sym: "t (tooth tip width)",
      cat: "Geometry",
      unit: "m",
      desc: "Axial thickness of the throttle tip entering C_d(t/Cᵣ) and γ_co. Distinct from time t in ∂ₜ.",
      ideal: "Typically 0.15–0.40 mm",
      code: "self.tooth_width (labyrinth_seal.py:106)",
    },
    "sym-acav": {
      sym: "A = (Cᵣ + B) Lᵢ",
      cat: "Geometry",
      unit: "m²",
      desc: "Meridional cross-sectional area of one cavity (radial depth times axial pitch).",
      ideal: "cavity_height * pitch",
      code: "area (labyrinth_seal.py:505)",
    },
    "sym-hcav": {
      sym: "H_c = Cᵣ + B",
      cat: "Geometry",
      unit: "m",
      desc: "Total radial height of one expansion cavity from rotor surface to stator root.",
      ideal: "radial_clearance + tooth_height",
      code: "cavity_height (labyrinth_seal.py:501)",
    },
    "sym-dh": {
      sym: "D_h",
      cat: "Geometry",
      unit: "m",
      desc: "Cavity hydraulic diameter 2 H_c Lᵢ / (H_c + Lᵢ) used in the Blasius turbulent Reynolds number.",
      ideal: "2(Cᵣ+B)Lᵢ / (Cᵣ+B+Lᵢ)",
      code: "hydraulic_diameter (labyrinth_seal.py:502)",
    },
    "sym-ar": {
      sym: "aᵣ",
      cat: "Geometry",
      unit: "—",
      desc: "Dimensionless rotor wetted wall-area ratio: 1 (stator), (B+Lᵢ)/Lᵢ (inter), or (2B+Lᵢ)/Lᵢ (rotor).",
      ideal: "Scales rotor shear torque Lᵢ τᵣ aᵣ",
      code: "area_ratio_rotor (labyrinth_seal.py:491–499)",
    },
    "sym-as": {
      sym: "aₛ",
      cat: "Geometry",
      unit: "—",
      desc: "Dimensionless stator wetted wall-area ratio: (2B+Lᵢ)/Lᵢ (stator), (B+Lᵢ)/Lᵢ (inter), or 1 (rotor).",
      ideal: "Scales stator braking torque Lᵢ τₛ aₛ",
      code: "area_ratio_stator (labyrinth_seal.py:491–499)",
    },
    "sym-theta": {
      sym: "θ",
      cat: "Geometry",
      unit: "rad",
      desc: "Circumferential angular coordinate around the rotor shaft (arc length R dθ).",
      ideal: "0 to 2π",
      code: "First circumferential harmonic cos/sin θ",
    },
    "sym-time": {
      sym: "t (time)",
      cat: "Geometry",
      unit: "s",
      desc: "Time coordinate in unsteady cavity continuity and momentum derivatives ∂ₜ. Distinct from tooth width t.",
      ideal: "Harmonic oscillation at whirl frequency ω",
      code: "∂/∂t → ±ω harmonic swap",
    },

    // Flow & Closures
    "sym-bigomega": {
      sym: "Ω (rotor speed)",
      cat: "Flow & Closures",
      unit: "rad/s",
      desc: "Shaft rotational speed driving inlet preswirl V₀ = preswirl·ΩR and rotor surface drag; affects ONLY the base flow.",
      ideal: "RPM × 2π / 60",
      code: "self.speed (labyrinth_seal.py:164)",
    },
    "sym-omega": {
      sym: "ω (whirl frequency)",
      cat: "Flow & Closures",
      unit: "rad/s",
      desc: "Rotor lateral whirl / excitation frequency; enters ONLY the unsteady perturbation blocks cf₁, cf₄, cf₇, cf₉ and damping division.",
      ideal: "Defaults to Ω (synchronous) or passed via frequency=",
      code: "self.whirl_frequency (labyrinth_seal.py:173)",
    },
    "sym-mdot": {
      sym: "ṁ",
      cat: "Flow & Closures",
      unit: "kg/(m·s)",
      desc: "Steady leakage mass flux per unit circumference, identical across every tooth in steady state.",
      ideal: "ṁ_tot / (2π(R + Cᵣ/2))",
      code: "self.mdot (labyrinth_seal.py:290, 419)",
    },
    "sym-mdottot": {
      sym: "ṁ_tot",
      cat: "Flow & Closures",
      unit: "kg/s",
      desc: "Total seal leakage mass flow rate around the full circumference 2π(R + Cᵣ/2).",
      ideal: "ṁ · 2π(R + Cᵣ/2)",
      code: "seal.seal_leakage / _circumferential_leakage (line 209)",
    },
    "sym-mdotv": {
      sym: "ṁ_Vermes",
      cat: "Flow & Closures",
      unit: "kg/(m·s)",
      desc: "Closed-form Vermes (1961) mass-flux estimate used to seed and bracket the tooth-by-tooth pressure bisection.",
      ideal: "Initial guess for [0, 5·ṁ_Vermes]",
      code: "self.mdot_vermes (labyrinth_seal.py:281)",
    },
    "sym-cd": {
      sym: "C_d",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Tooth throttle vena-contracta discharge coefficient given by a 4th-order polynomial in t / Cᵣ.",
      ideal: "0.67675 − 0.08519(t/Cᵣ) + …",
      code: "self.discharge_coefficient / alphav (line 251)",
    },
    "sym-carry": {
      sym: "γ_co (carry-over)",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Vermes kinetic-energy carry-over fraction passing directly from tooth i−1 to tooth i (0 for interlocking seals). Distinct from specific-heat ratio γ.",
      ideal: "8.52 / ((Lᵢ−t)/Cᵣ + 7.23); ≥ 1 raises ValueError",
      code: "self.carryover_factor / vnu (line 258)",
    },
    "sym-eta": {
      sym: "η(r)",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Vermes multi-tooth compressible flow function √((1 − r²) / (Nₜ − ln r)) capped at its choked maximum.",
      ideal: "Maximized at r_choke,V via brentq",
      code: "self.flow_function_last_tooth (line 234)",
    },
    "sym-rall": {
      sym: "r = p_out / p_in",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Overall static pressure ratio across the entire labyrinth seal.",
      ideal: "outlet_pressure / inlet_pressure",
      code: "self.overall_pressure_ratio (line 207)",
    },
    "sym-rchokev": {
      sym: "r_choke,V",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Overall pressure ratio maximizing the Vermes flow function η(r), located by solving dη/dr = 0 with brentq.",
      ideal: "Used only in Stage 1 initial guess",
      code: "self.choked_pressure_ratio (line 228)",
    },
    "sym-ri": {
      sym: "rᵢ = pᵢ / pᵢ₋₁",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Local pressure ratio across tooth i, solved by brentq inside [r_crit,i, 1) during _march().",
      ideal: "Drops sharpest on the final teeth",
      code: "self.pr[i - 1] (labyrinth_seal.py:359)",
    },
    "sym-rcriti": {
      sym: "r_crit,i",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Local sonic (choked) critical pressure ratio of tooth i, augmented by upstream carry-over velocity γ_co w²ᵢ₋₁.",
      ideal: "(2/(γ+1) + γ_co w²ᵢ₋₁/(2c_p Tᵢ₋₁))^(γ/(γ−1))",
      code: "_critical_pr(i) / gas.critical_pr (gas_model.py:1517, 1685)",
    },
    "sym-wi": {
      sym: "wᵢ (throat velocity)",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Axial gas jet velocity through throttle i (w₀ = 0 at inlet). Distinct from cavity circumferential swirl velocity Vᵢ.",
      ideal: "ṁ / (C_d Cᵣ ρᵢ)",
      code: "self.w[i] / gas.throat_velocity (line 361)",
    },
    "sym-vi": {
      sym: "Vᵢ (cavity swirl)",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Circumferential bulk swirl velocity inside cavity i; primary driver of destabilizing cross-coupled stiffness k_xy.",
      ideal: "Approaches ~0.5 ΩR (inter) along many teeth",
      code: "self.v[i] (labyrinth_seal.py:561)",
    },
    "sym-vin": {
      sym: "V_in,i",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Circumferential swirl velocity of the jet entering cavity i from tooth i (= V_out,i−1).",
      ideal: "Equals Vᵢ₋₁ in classic model (m_f = 1)",
      code: "self.vin[i] (labyrinth_seal.py:524)",
    },
    "sym-vout": {
      sym: "V_out,i",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Circumferential swirl velocity leaving cavity i into tooth i+1: (1−m_f)V_in,i + m_f Vᵢ.",
      ideal: "Equals Vᵢ when use_jenny_kanki=False",
      code: "self.vout[i] (labyrinth_seal.py:562)",
    },
    "sym-v0": {
      sym: "V₀",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Inlet circumferential swirl velocity entering the first tooth: preswirl · Ω · R.",
      ideal: "Reduced toward 0 by swirl brakes",
      code: "self.inlet_swirl_velocity (line 165)",
    },
    "sym-preswirl": {
      sym: "preswirl",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Dimensionless inlet swirl ratio V₀ / (ΩR); positive with shaft rotation, negative against rotation.",
      ideal: "0 = swirl-braked, 0.5–1.0 unshunted impeller exit",
      code: "self.preswirl (labyrinth_seal.py:110)",
    },
    "sym-mf": {
      sym: "m_f (Jenny–Kanki)",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Tangential momentum exchange factor: 1.0 (classic) or 0.15 stator / 0.35 rotor / 0.90 inter when use_jenny_kanki=True.",
      ideal: "Limits cavity-to-jet swirl mixing",
      code: "momentum_factor (labyrinth_seal.py:19, 486)",
    },
    "sym-kout": {
      sym: "k_out,i",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Outflow swirl ratio V_out,i / Vᵢ (1.0 in classic model; kout[0] = 0 under Jenny–Kanki) scaling perturbation swirl convection cx₄.",
      ideal: "1.0 when use_jenny_kanki=False",
      code: "self.kout[i] (labyrinth_seal.py:514, 566)",
    },
    "sym-taur": {
      sym: "τ_r,i",
      cat: "Flow & Closures",
      unit: "Pa",
      desc: "Turbulent Blasius shear stress exerted by the spinning rotor on the gas in cavity i (positive when ΩR > Vᵢ).",
      ideal: "τ(ΩR − Vᵢ)",
      code: "self.taur[i] (labyrinth_seal.py:567)",
    },
    "sym-taus": {
      sym: "τ_s,i",
      cat: "Flow & Closures",
      unit: "Pa",
      desc: "Turbulent Blasius shear stress exerted by the stationary stator wall braking cavity swirl Vᵢ.",
      ideal: "τ(Vᵢ)",
      code: "self.taus[i] (labyrinth_seal.py:568)",
    },
    "sym-tau": {
      sym: "τ(u)",
      cat: "Flow & Closures",
      unit: "Pa",
      desc: "Signed Blasius turbulent wall shear stress ½ ρ u |u| · 0.079 (|u| D_h / ν)^(-0.25).",
      ideal: "Scales as |u|^1.75",
      code: "wall_shear() (labyrinth_seal.py:528–538)",
    },
    "sym-blasc": {
      sym: "n_B = 0.079",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Blasius smooth-pipe turbulent friction prefactor used on both rotor and stator cavity walls.",
      ideal: "Constant 0.079",
      code: "BLASIUS_FRICTION_COEFFICIENT (line 17)",
    },
    "sym-blasm": {
      sym: "m_B = −0.25",
      cat: "Flow & Closures",
      unit: "—",
      desc: "Blasius Reynolds exponent; sets linearized shear-velocity slope (2 + m_B) = 1.75 in cx₃ and clearance slope −m_B = 0.25 in cx₇.",
      ideal: "Constant −0.25",
      code: "BLASIUS_FRICTION_EXPONENT (line 18)",
    },
    "sym-ur": {
      sym: "u_r = ΩR − Vᵢ",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Rotor surface velocity relative to cavity gas swirl Vᵢ.",
      ideal: "Positive drags gas forward",
      code: "v_relative (labyrinth_seal.py:560)",
    },
    "sym-us": {
      sym: "u_s = Vᵢ",
      cat: "Flow & Closures",
      unit: "m/s",
      desc: "Gas swirl speed relative to the stationary stator wall.",
      ideal: "Equals cavity swirl Vᵢ",
      code: "v_swirl (labyrinth_seal.py:561)",
    },
    "sym-pin": {
      sym: "p_in, T_in",
      cat: "Flow & Closures",
      unit: "Pa, K",
      desc: "Upstream stagnation reservoir pressure and temperature at station 0.",
      ideal: "p[0] = inlet_pressure, t[0] = inlet_temperature",
      code: "inlet_pressure, inlet_temperature",
    },
    "sym-pout": {
      sym: "p_out",
      cat: "Flow & Closures",
      unit: "Pa",
      desc: "Downstream discharge pressure matched by p[Nₜ] (within 10⁻⁵) when unchoked, or exceeded by p[Nₜ] when choked.",
      ideal: "outlet_pressure",
      code: "self.outlet_pressure (line 108)",
    },
    "sym-pi": {
      sym: "pᵢ",
      cat: "Flow & Closures",
      unit: "Pa",
      desc: "Steady static pressure in cavity i (station i = 1..Nₜ−1); drops progressively across each tooth.",
      ideal: "pᵢ = rᵢ · pᵢ₋₁",
      code: "self.p[i] (labyrinth_seal.py:360)",
    },
    "sym-rhoi": {
      sym: "ρᵢ",
      cat: "Flow & Closures",
      unit: "kg/m³",
      desc: "Steady gas density in cavity i updated along the inlet isentrope.",
      ideal: "ρᵢ₋₁ · rᵢ^(1/γ) (ideal) or ρ(pᵢ) on isentrope (real)",
      code: "self.rho[i] (labyrinth_seal.py:369)",
    },
    "sym-ti": {
      sym: "Tᵢ",
      cat: "Flow & Closures",
      unit: "K",
      desc: "Steady gas temperature in cavity i updated along the inlet isentrope.",
      ideal: "Tᵢ₋₁ · rᵢ^((γ−1)/γ) (ideal) or T(pᵢ) on isentrope (real)",
      code: "self.t[i] (labyrinth_seal.py:372)",
    },

    // Gas Model
    "sym-rgas": {
      sym: "R_gas = 8314 / M",
      cat: "Gas Model",
      unit: "J/(kg·K)",
      desc: "Specific gas constant of the working gas (287.0 J/(kg·K) for air). Distinct from shaft radius R.",
      ideal: "R_UNIVERSAL / molar_mass",
      code: "self.R (labyrinth_seal.py:112, gas_model.py:55)",
    },
    "sym-molarmass": {
      sym: "M",
      cat: "Gas Model",
      unit: "kg/kmol",
      desc: "Gas molecular mass (g/mol = kg/kmol); derived via ccp.State when gas_composition is supplied.",
      ideal: "28.97 for dry air, 16.04 for methane",
      code: "self.molar_mass (labyrinth_seal.py:1010)",
    },
    "sym-gammagas": {
      sym: "γ = c_p / c_v",
      cat: "Gas Model",
      unit: "—",
      desc: "Isentropic specific-heat ratio of the gas (1.40–1.41 for air). Distinct from Vermes carry-over factor γ_co.",
      ideal: "Constant in IdealGas; inlet state value for RealGas",
      code: "self.gamma (gas_model.py:1482)",
    },
    "sym-mu": {
      sym: "μ",
      cat: "Gas Model",
      unit: "Pa·s",
      desc: "Dynamic gas viscosity evaluated at cavity temperature Tᵢ from the two-point Sutherland fit.",
      ideal: "b Tᵢ^(1/2) / (1 + S / Tᵢ)",
      code: "mu (labyrinth_seal.py:525)",
    },
    "sym-nu": {
      sym: "ν = μ / ρᵢ",
      cat: "Gas Model",
      unit: "m²/s",
      desc: "Kinematic viscosity entering the cavity Blasius Reynolds number |u| D_h / ν.",
      ideal: "mu / rho[i]",
      code: "nu (labyrinth_seal.py:526)",
    },
    "sym-suthb": {
      sym: "b (Sutherland)",
      cat: "Gas Model",
      unit: "Pa·s/K^0.5",
      desc: "Sutherland viscosity prefactor fitted through the two reference (T, μ) points.",
      ideal: "(T₂ − T₁) / (φ₂ − φ₁)",
      code: "sutherland_b (labyrinth_seal.py:518)",
    },
    "sym-suths": {
      sym: "S (Sutherland)",
      cat: "Gas Model",
      unit: "K",
      desc: "Sutherland reference temperature fitted through the two reference (T, μ) points.",
      ideal: "b·φ₁ − T₁ (~110.4 K for air)",
      code: "sutherland_s (labyrinth_seal.py:521)",
    },
    "sym-a": {
      sym: "a (sound speed)",
      cat: "Gas Model",
      unit: "m/s",
      desc: "Local speed of sound bracketing the swirl root finder and defining sonic choking w_throat = a(pᵢ).",
      ideal: "√(γ R_gas T) (IdealGas) or tabulated a(p) (RealGas)",
      code: "gas.sound_speed() (gas_model.py:1521, 1717)",
    },
    "sym-henth": {
      sym: "h(p)",
      cat: "Gas Model",
      unit: "J/kg",
      desc: "Specific enthalpy tabulated along the inlet isentrope s = s_in in RealGas; 2(h(pᵢ₋₁) − h(pᵢ)) replaces γ₄ T(1 − r^γ₂).",
      ideal: "c_p T for perfect gas",
      code: "self.h_grid / _h(p) (gas_model.py:1653, 1662)",
    },
    "sym-sent": {
      sym: "s_in",
      cat: "Gas Model",
      unit: "J/(kg·K)",
      desc: "Specific entropy of the inlet reservoir held constant when RealGas constructs its 120-point isentrope table.",
      ideal: "Constant along isentropic throttles",
      code: "s_inlet (gas_model.py:1614)",
    },
    "sym-kappat": {
      sym: "κ_T",
      cat: "Gas Model",
      unit: "1/Pa",
      desc: "Isothermal compressibility (1/ρ)(∂ρ/∂p)_T read analytically from ccp.State to build RealGas.cg0.",
      ideal: "1 / p for an ideal gas",
      code: "kappa_t (gas_model.py:1631)",
    },
    "sym-rhop": {
      sym: "(∂ρ/∂p)_T",
      cat: "Gas Model",
      unit: "s²/m²",
      desc: "Isothermal density derivative ρ·κ_T used in cavity storage cg₀ (distinct from the isentropic through-flow path).",
      ideal: "1 / (R_gas T) for ideal gas",
      code: "drhodp_grid (gas_model.py:1646, 1721)",
    },
    "sym-zcomp": {
      sym: "Z = p/(ρ R_gas T)",
      cat: "Gas Model",
      unit: "—",
      desc: "Real-gas compressibility factor; Z < 1 in dense high-pressure gases raises density and seal leakage above ideal-gas predictions.",
      ideal: "1.0 in IdealGas",
      code: "state.z() (HEOS / REFPROP)",
    },
    "sym-pkappat": {
      sym: "p · κ_T",
      cat: "Gas Model",
      unit: "—",
      desc: "Dimensionless ratio (p/ρ)(∂ρ/∂p)_T = 1 − (p/Z)(∂Z/∂p)_T; equals 1 only for an ideal gas, which is why RealGas.cg2 uses ρA/R directly.",
      ideal: "1.0 for ideal gas; 0.62–1.65 for dense methane",
      code: "RealGas.cg2 docstring (gas_model.py:1723–1730)",
    },

    // Perturbation
    "sym-hfilm": {
      sym: "Hᵢ = Cᵣ + h₁",
      cat: "Perturbation",
      unit: "m",
      desc: "Perturbed local radial clearance around centered clearance Cᵣ during rotor whirl.",
      ideal: "Cᵣ − e cos(θ − ωt) for circular orbit",
      code: "Perturbed around radial_clearance",
    },
    "sym-h1": {
      sym: "h₁(θ, t)",
      cat: "Perturbation",
      unit: "m",
      desc: "First-order circumferential clearance perturbation driving the RHS forcing of the linearized perturbation matrix.",
      ideal: "Amplitude pert_amplitude = 0.6 · Cᵣ",
      code: "forcing_direct / forcing_cross (lines 705–718)",
    },
    "sym-p1": {
      sym: "p'ᵢ(θ, t)",
      cat: "Perturbation",
      unit: "Pa",
      desc: "First-order harmonic pressure perturbation in cavity i (4 real components p₀..p₃ per cavity); integrated around 2πRLᵢ to get seal forces.",
      ideal: "Columns 0..3 of each 8-DOF cavity block",
      code: "solution_direct[:, 0:4] (line 759)",
    },
    "sym-v1": {
      sym: "v'ᵢ(θ, t)",
      cat: "Perturbation",
      unit: "m/s",
      desc: "First-order harmonic circumferential swirl perturbation in cavity i (4 real components v₀..v₃ per cavity).",
      ideal: "Columns 4..7 of each 8-DOF cavity block",
      code: "solution_direct[:, 4:8] (line 759)",
    },
    "sym-m1": {
      sym: "ṁ'ᵢ",
      cat: "Perturbation",
      unit: "kg/(m·s)",
      desc: "First-order axial mass-flux perturbation across tooth i linearized in (h₁, p'ᵢ₋₁, p'ᵢ) using the Neumann formula.",
      ideal: "(ṁ/Cᵣ)h₁ + ṁ(pᵢ₋₁p'ᵢ₋₁ − pᵢp'ᵢ)/(p²ᵢ₋₁ − p²ᵢ)",
      code: "Feeds cg[3], cg[4], cg[7] (lines 576–590)",
    },
    "sym-ecc": {
      sym: "e",
      cat: "Perturbation",
      unit: "m",
      desc: "Small rotor orbit eccentricity amplitude (normalized out by scale_direct / scale_cross in the linear model).",
      ideal: "Linear coefficients are independent of e",
      code: "perturbation_eccentricity (line 123)",
    },
    "sym-cg": {
      sym: "cg[0..8, i]",
      cat: "Perturbation",
      unit: "SI table",
      desc: "9 base-flow partial derivatives of cavity continuity (plus upstream momentum-pressure coupling cg₈), independent of whirl frequency ω.",
      ideal: "Shape (9, n_stations)",
      code: "self.cg (labyrinth_seal.py:570–591)",
    },
    "sym-cx": {
      sym: "cx[0..7, i]",
      cat: "Perturbation",
      unit: "SI table",
      desc: "8 base-flow partial derivatives of cavity tangential momentum (pressure gradient, inertia, Blasius shear, clearance), independent of ω.",
      ideal: "Shape (8, n_stations)",
      code: "self.cx (labyrinth_seal.py:593–625)",
    },
    "sym-cg0": {
      sym: "cg₀ = A (∂ρ/∂p)_T",
      cat: "Perturbation",
      unit: "m·s²/m = s²",
      desc: "Isothermal cavity pressure-storage coefficient multiplying (∂ₜ + (Vᵢ/R)∂_θ)p'ᵢ in linearized continuity.",
      ideal: "A / (R_gas Tᵢ) (IdealGas) or A ρᵢ κ_T (RealGas)",
      code: "self.cg[0, i] / gas.cg0() (gas_model.py:1525, 1720)",
    },
    "sym-cg2": {
      sym: "cg₂ = ρᵢ A / R",
      cat: "Perturbation",
      unit: "kg/m²",
      desc: "Swirl-velocity divergence coefficient multiplying ∂_θ v'ᵢ in linearized continuity; must use cavity density ρᵢ directly for real gases.",
      ideal: "(pᵢ/R)(A/(R_gas Tᵢ)) in IdealGas; ρᵢ A / R in RealGas",
      code: "self.cg[2, i] / gas.cg2() (gas_model.py:1535, 1723)",
    },
    "sym-amat": {
      sym: "A",
      cat: "Perturbation",
      unit: "8N_cav × 8N_cav",
      desc: "Global block-tridiagonal linearized perturbation matrix coupling each cavity i to cavities i−1 and i+1.",
      ideal: "Factored once via scipy.linalg.lu_factor",
      code: "A (_assemble_perturbation_system, line 641)",
    },
    "sym-rhs": {
      sym: "b (rhs)",
      cat: "Perturbation",
      unit: "(8N_cav, 2)",
      desc: "Two-column right-hand side forcing array solving direct (col 0) and cross (col 1) whirl orbits in one LU solve.",
      ideal: "Driven by cg₅, cg₆, cx₇ clearance terms",
      code: "rhs (_assemble_perturbation_system, line 642)",
    },
    "sym-cf": {
      sym: "cf₁..cf₉",
      cat: "Perturbation",
      unit: "SI scalars",
      desc: "9 harmonic block coefficients assembled per cavity; only cf₁, cf₄, cf₇, cf₉ depend linearly on whirl frequency ω.",
      ideal: "cf₁ = ω·cg₀ + cg₁, cf₄ = −ω·cg₀ + cg₁, …",
      code: "cf1..cf9 (labyrinth_seal.py:663–671)",
    },
    "sym-cond": {
      sym: "κ(A)",
      cat: "Perturbation",
      unit: "—",
      desc: "2-norm condition number of perturbation matrix A; warns if κ(A) ≥ 10⁶ and raises ValueError if κ(A) ≥ 3×10⁸.",
      ideal: "Typically 10⁴ – 10⁶",
      code: "self.pert_condition_number (line 744)",
    },

    // Coefficients
    "sym-fx": {
      sym: "F_x, F_y",
      cat: "Coefficients",
      unit: "N",
      desc: "Integrated lateral gas reaction force acting on the whirling rotor shaft (summed over all interior cavities).",
      ideal: "−[F_x, F_y]^T = K [x, y]^T + C [ẋ, ẏ]^T",
      code: "Integrated from p' over 2π R Lᵢ (lines 762–789)",
    },
    "sym-kxx": {
      sym: "k_xx = k_yy",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Isotropic direct radial stiffness; typically negative (decentering) for labyrinth gas seals, growing more negative with ω.",
      ideal: "scale_direct · Σ(p₁ + p₃)_direct",
      code: "self.kxx (labyrinth_seal.py:778)",
    },
    "sym-kxy": {
      sym: "k_xy = −k_yx",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Skew-symmetric cross-coupled stiffness driven by circumferential swirl Vᵢ; positive k_xy feeds destabilizing energy into forward whirl.",
      ideal: "scale_cross · Σ(p₀ − p₂)_cross",
      code: "self.kxy (labyrinth_seal.py:779)",
    },
    "sym-cxx": {
      sym: "c_xx = c_yy",
      cat: "Coefficients",
      unit: "N·s/m",
      desc: "Isotropic direct damping opposing lateral whirl velocity; competes directly against k_xy / ω for rotor stability.",
      ideal: "−(scale_direct / ω) · Σ(p₀ − p₂)_direct",
      code: "self.cxx (labyrinth_seal.py:782)",
    },
    "sym-cxy": {
      sym: "c_xy = −c_yx",
      cat: "Coefficients",
      unit: "N·s/m",
      desc: "Skew-symmetric cross-coupled damping coefficient (acts radially like a gyroscopic/inertia term in circular whirl).",
      ideal: "(scale_cross / ω) · Σ(p₁ + p₃)_cross",
      code: "self.cxy (labyrinth_seal.py:783)",
    },
    "sym-ceff": {
      sym: "C_eff(ω) = c_xx − k_xy / ω",
      cat: "Coefficients",
      unit: "N·s/m",
      desc: "Net tangential effective damping for forward circular whirl at frequency ω; negative C_eff destabilizes the rotor mode.",
      ideal: "Improved dramatically by swirl brakes (preswirl → 0)",
      code: "cxx - kxy / whirl_frequency",
    },
    "sym-ft": {
      sym: "F_t = k_xy · e",
      cat: "Coefficients",
      unit: "N",
      desc: "Destabilizing tangential follower force pushing the eccentric shaft forward along its whirl orbit.",
      ideal: "Proportional to cavity swirl velocity Vᵢ",
      code: "kxy * e",
    },
    "sym-fd": {
      sym: "F_d = −c_xx · ω · e",
      cat: "Coefficients",
      unit: "N",
      desc: "Stabilizing tangential damping force opposing forward whirl motion.",
      ideal: "Opposes F_t; stabilizes when |F_d| > |F_t|",
      code: "-cxx * omega * e",
    },
    "sym-mxx": {
      sym: "m_xx = 0",
      cat: "Coefficients",
      unit: "kg",
      desc: "LabyrinthSeal stores zero added mass; whirl-frequency dependence of k_xx(ω) and c_xx(ω) is captured directly in 2-D (speed, frequency) tables.",
      ideal: "mxx = myy = mxy = myx = 0",
      code: "Inherited SealElement default (0.0)",
    },
  };

  const TERM_DB = {
    // Section 1 closures
    "term-cd-poly": {
      sym: "Vermes discharge-coefficient polynomial",
      unit: "—",
      desc: "Empirical 4th-order fit of throttle vena-contracta contraction C_d as a function of tip-width-to-clearance ratio t / Cᵣ.",
      code: "_vermes_leakage (labyrinth_seal.py:251–257)",
    },
    "term-carry-piece": {
      sym: "Vermes carry-over factor definition",
      unit: "—",
      desc: "Fraction of jet kinetic energy carried directly across a straight-through cavity; drops to 0 when interlocking teeth force a zig-zag path.",
      code: "self.carryover_factor (labyrinth_seal.py:258–268)",
    },
    "term-blasius-tau": {
      sym: "Blasius turbulent cavity wall shear",
      unit: "Pa",
      desc: "Smooth-wall turbulent shear law ½ρu|u|·0.079·Re^(-0.25) applied to both rotor (u = ΩR − Vᵢ) and stator (u = Vᵢ) surfaces.",
      code: "wall_shear() (labyrinth_seal.py:528–538)",
    },
    "term-suth-mu": {
      sym: "Two-point Sutherland viscosity law",
      unit: "Pa·s",
      desc: "Evaluates cavity gas dynamic viscosity μ(Tᵢ) from the two reference (T, μ) states supplied or extracted from ccp.",
      code: "mu (labyrinth_seal.py:516–525)",
    },

    // Section 3 parent control-volume PDEs
    "term-cv-mass-stor": {
      sym: "Unsteady cavity mass accumulation",
      unit: "kg/(m·s)",
      desc: "Time rate of gas mass stored per unit circumference inside cavity cross-section Aᵢ = (Hᵢ + B)Lᵢ; drops out in steady flow, yields cg₀ and cg₅ in Sec. 4.",
      code: "∂_t(ρ_i A_i)",
    },
    "term-cv-mass-circ": {
      sym: "Circumferential swirl mass flux gradient",
      unit: "kg/(m·s)",
      desc: "Net swirl mass leaving the cavity circumferentially per unit arc length; produces convective terms cg₁, cg₂, cg₆ when linearized.",
      code: "(1/R) ∂_θ(ρ_i V_i A_i)",
    },
    "term-cv-mass-ax": {
      sym: "Net axial throttle mass imbalance",
      unit: "kg/(m·s)",
      desc: "Outflow across tooth i+1 minus inflow across tooth i; equals 0 in steady state (ṁ_{i+1} = ṁᵢ = ṁ), and yields block-tridiagonal cg₃, cg₄, cg₇ when perturbed.",
      code: "m_dot_{i+1} - m_dot_i",
    },
    "term-cv-mom-stor": {
      sym: "Unsteady + convective swirl momentum",
      unit: "N/m",
      desc: "Time and circumferential acceleration of gas swirl momentum inside cavity i; yields inertia terms cx₁, cx₂ in Sec. 4.",
      code: "∂_t(ρ_i V_i A_i) + (1/R)∂_θ(ρ_i V_i² A_i)",
    },
    "term-cv-mom-ax": {
      sym: "Net axial swirl-momentum transport",
      unit: "N/m",
      desc: "Tangential momentum carried out into tooth i+1 minus momentum brought in from tooth i; simplifies to ṁ(Vᵢ − V_in,i) in steady flow.",
      code: "m_dot_{i+1} V_out,i - m_dot_i V_in,i",
    },
    "term-cv-mom-pres": {
      sym: "Circumferential pressure torque force",
      unit: "N/m",
      desc: "Circumferential pressure push −(Aᵢ/R)∂_θ pᵢ acting across cavity area Aᵢ; vanishes in axisymmetric base flow and becomes cx₀ = A/R in Sec. 4.",
      code: "cx[0, i] = area / shaft_radius (line 593)",
    },
    "term-cv-mom-shear": {
      sym: "Net rotor-minus-stator wall shear torque",
      unit: "N/m",
      desc: "Competition between spinning rotor drag Lᵢ τ_r a_r accelerating swirl and stationary stator drag Lᵢ τ_s a_s braking swirl.",
      code: "pitch * (tau_r * ar - tau_s * as) (lines 541–543)",
    },

    // Section 3.1 steady leakage & choking equations
    "term-vermes-mdot": {
      sym: "Vermes (1961) closed-form initial mass flux",
      unit: "kg/(m·s)",
      desc: "Combines discharge coefficient C_d, carry-over multiplier 1/√(1−γ_co), and Vermes flow function η(r) to seed the outer pressure bisection.",
      code: "_vermes_leakage (labyrinth_seal.py:272–286)",
    },
    "term-throttle-carry": {
      sym: "Carried-over upstream kinetic head",
      unit: "m²/s²",
      desc: "Fraction γ_co of upstream throat velocity squared w²ᵢ₋₁ preserved across the cavity into tooth i (zero at tooth 1 where w₀ = 0, and zero for interlocking seals).",
      code: "(vnu * w_prev) * w_prev (gas_model.py:1508)",
    },
    "term-throttle-isen": {
      sym: "Isentropic expansion kinetic head 2Δh",
      unit: "m²/s²",
      desc: "Specific kinetic energy gained by isentropic expansion across tooth i: (2γ/(γ−1))R_gas Tᵢ₋₁(1 − rᵢ^((γ−1)/γ)) in IdealGas, or 2(h(pᵢ₋₁) − h(pᵢ)) in RealGas.",
      code: "gam4 * T_prev * (1 - pr**gam2) (gas_model.py:1508)",
    },
    "term-rcrit-mom": {
      sym: "Momentum-augmented critical pressure ratio",
      unit: "—",
      desc: "Local sonic pressure ratio at tooth i raised above (2/(γ+1))^(γ/(γ−1)) whenever carry-over velocity γ_co w²ᵢ₋₁ > 0 enters the throttle.",
      code: "IdealGas.critical_pr (gas_model.py:1517–1519)",
    },

    // Section 3.2 steady swirl & Jenny-Kanki
    "term-swirl-conv": {
      sym: "Steady through-flow swirl momentum gain",
      unit: "N/m",
      desc: "Rate at which leakage mass flux ṁ raises gas swirl velocity from inlet V_in,i to cavity swirl Vᵢ.",
      code: "self.mdot * (v_guess - self.vin[i]) (line 541)",
    },
    "term-swirl-torque": {
      sym: "Steady net cavity wall shear force",
      unit: "N/m",
      desc: "Net circumferential force per unit circumference exerted by rotor drag minus stator braking across pitch Lᵢ.",
      code: "self.pitch * (taur * ar - taus * as) (lines 541–543)",
    },
    "term-jk-mix": {
      sym: "Jenny–Kanki jet-to-cavity mixing recursion",
      unit: "m/s",
      desc: "Blends entering jet swirl V_in,i with cavity vortex swirl Vᵢ using weight m_f (0.15 stator, 0.35 rotor, 0.90 inter; 1.0 classic).",
      code: "self.vout[i] (labyrinth_seal.py:562–564)",
    },

    // Section 3 derivation equations
    "term-d3-vermes-deriv": {
      sym: "Numerator of Vermes flow-function derivative dη/dr = 0",
      unit: "—",
      desc: "Setting dη/dr = 0 gives the choked Vermes pressure ratio r_choke,V solved by brentq in _solve_choked_flow_function().",
      code: "flow_function_derivative (labyrinth_seal.py:223–226)",
    },
    "term-d3-sonic-bal": {
      sym: "Sonic throat choking condition w_throat = a",
      unit: "m²/s²",
      desc: "Equating carry-over-augmented throat velocity squared γ_co w²ᵢ₋₁ + 2Δh to local sound speed squared a² = γ R_gas Tᵢ yields r_crit,i directly.",
      code: "IdealGas.critical_pr & RealGas.critical_pr",
    },
    "term-d3-suth-fit": {
      sym: "Two-point linear Sutherland inversion",
      unit: "K / (Pa·s)",
      desc: "Transforming μ = b T^(3/2)/(S + T) into φ = T^(3/2)/μ = (S + T)/b makes (b, S) an exact two-point linear solve.",
      code: "phi1, phi2, sutherland_b, sutherland_s (lines 516–521)",
    },

    // Section 4 perturbation equations & derivations
    "term-s4-cont-stor": {
      sym: "Linearized cavity storage + swirl advection of p'ᵢ",
      unit: "kg/(m·s)",
      desc: "Combines unsteady storage cg₀ ∂ₜp'ᵢ and circumferential advection cg₁ ∂_θ p'ᵢ into harmonic block entries cf₁ = ω cg₀ + cg₁ and cf₄ = −ω cg₀ + cg₁.",
      code: "cf1, cf4 (labyrinth_seal.py:663, 666)",
    },
    "term-s4-cont-swirl": {
      sym: "Linearized swirl-velocity divergence",
      unit: "kg/(m·s)",
      desc: "Links circumferential swirl gradient ∂_θ v'ᵢ into continuity via cg₂ = ρᵢ A / R (populates cf₃ in columns 4..7).",
      code: "cf3 = cg[2, station] (labyrinth_seal.py:665)",
    },
    "term-s4-cont-leak": {
      sym: "Linearized tridiagonal pressure-driven leakage",
      unit: "kg/(m·s)",
      desc: "Couples cavity pressure p'ᵢ (cg₃) to upstream cavity p'ᵢ₋₁ (cg₇) and downstream cavity p'ᵢ₊₁ (cg₄) via linearized throttle flux.",
      code: "cg[3], cg[4], cg[7] (lines 576–590)",
    },
    "term-s4-cont-rhs": {
      sym: "Clearance squeeze forcing on continuity",
      unit: "kg/(m·s)",
      desc: "Unsteady and swirl-advected cavity volume change −ρᵢ Lᵢ (∂ₜ + (Vᵢ/R)∂_θ)h₁; populates RHS rows 1 and 3 via cg₅, cg₆.",
      code: "forcing_direct[0..1] (labyrinth_seal.py:705–709)",
    },
    "term-s4-mom-inert": {
      sym: "Linearized swirl inertia + advection",
      unit: "N/m",
      desc: "Cavity gas inertia ρᵢ A (∂ₜ + (Vᵢ/R)∂_θ)v'ᵢ forming diagonal momentum entries cf₇ = ω cx₁ + cx₂ and cf₉ = −ω cx₁ + cx₂.",
      code: "cf7, cf9 (labyrinth_seal.py:669, 671)",
    },
    "term-s4-mom-pres": {
      sym: "Linearized circumferential pressure push",
      unit: "N/m",
      desc: "Local pressure gradient (A/R) ∂_θ p'ᵢ accelerating gas circumferentially away from the high-pressure lobe (populates cf₅ = cx₀).",
      code: "cf5 = cx[0, station] (labyrinth_seal.py:593, 667)",
    },
    "term-s4-mom-damp": {
      sym: "Linearized through-flow & Blasius shear damping",
      unit: "N/m",
      desc: "Through-flow outflow ṁ k_out,i plus Blasius rotor/stator shear velocity slopes (2+m_B)τ a Lᵢ / u (populates cf₈ = cx₃) and upstream swirl convection cx₄.",
      code: "cx[3], cx[4] (labyrinth_seal.py:596–611)",
    },
    "term-s4-mom-pflux": {
      sym: "Pressure sensitivity of momentum flux & shear",
      unit: "N/m",
      desc: "Sensitivity of axial momentum transport and Blasius wall shear to p'ᵢ (cx₆ = cf₆) and upstream p'ᵢ₋₁ (cg₈).",
      code: "cx[6], cg[8] (labyrinth_seal.py:591, 613–618)",
    },
    "term-s4-mom-rhs": {
      sym: "Clearance forcing on tangential momentum",
      unit: "N/m",
      desc: "Modulation of axial swirl momentum (ṁ/Cᵣ)m_f(V_in−Vᵢ) and hydraulic-diameter Blasius shear sensitivity cx₇ multiplying h₁; populates RHS rows 4 and 6.",
      code: "cx[7], forcing_direct[2..3] (lines 619–625, 710–711)",
    },
    "term-d4-neumann": {
      sym: "Neumann throttle-flux linearization",
      unit: "kg/(m·s)",
      desc: "Differentiating the Childs–Scharrer / Neumann form ṁᵢ ∝ Hᵢ √(p²ᵢ₋₁ − p²ᵢ) gives closed-form derivatives in h₁, p'ᵢ₋₁, and p'ᵢ.",
      code: "cg[3], cg[4], cg[7] (lines 576–590)",
    },
    "term-d4-harm": {
      sym: "Forward & backward whirl 4-harmonic basis",
      unit: "Pa",
      desc: "Expands p'ᵢ(θ, t) into cos/sin(θ + ωt) and cos/sin(θ − ωt) so ∂ₜ and ∂_θ become algebraic sign/column swaps with 8 real DOFs per cavity.",
      code: "_assemble_perturbation_system (lines 663–701)",
    },
    "term-d4-extract": {
      sym: "Circumferential pressure integration for K and C",
      unit: "N/m, N·s/m",
      desc: "Integrates cavity pressure harmonics over 2π R Lᵢ across all interior cavities and divides the quadrature component by ω to extract cxx and cxy.",
      code: "_solve_perturbation_system (lines 762–789)",
    },
    "term-force-mat": {
      sym: "Isotropic skew-symmetric gas-seal force model",
      unit: "N",
      desc: "Centered axisymmetry forces k_yy = k_xx, k_yx = −k_xy, c_yy = c_xx, c_yx = −c_xy; positive k_xy drives forward whirl while positive c_xx damps it.",
      code: "kxx, kxy, kyx, cxx, cxy, cyx (lines 778–788)",
    },
  };

  // =========================================================================
  // Verbatim Source Slices for Right-Side Code Inspector (CODE_DB)
  // =========================================================================
  const CODE_DB = {
    "solver-entry": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:119-189", "shortBadge": "solve / grid", "symbol": "LabyrinthSolver.solve / solve_row / solve_grid", "eqLabel": "Sec. 1 & 4 · Speed vs. Whirl Split", "eqAnchor": "#eq-perturbation", "summary": "Maps n_teeth to n_stations = N_t + 1 and n_cavities = N_t - 1 (ndof = 8 N_cav), and separates rotor-speed base flow (_solve_base_flow) from whirl-frequency perturbation (_solve_whirl).", "hunks": [{"label": "Indexing & solve / solve_row / solve_grid", "start": 119, "focus": [119, 120, 121, 137, 138, 146, 147, 156, 157], "folds": [{"start": 128, "end": 136, "label": "solve() docstring"}, {"start": 141, "end": 145, "label": "solve_row() docstring"}, {"start": 150, "end": 155, "label": "solve_grid() docstring"}], "code": "        self.n_stations = n_teeth + 1\n        self.n_cavities = n_teeth - 1\n        self.ndof = PERTURBATION_DOFS * self.n_cavities\n\n        self.perturbation_eccentricity = 0.6\n        self.pert_amplitude_direct = self.perturbation_eccentricity * radial_clearance\n        self.pert_amplitude_cross = self.perturbation_eccentricity * radial_clearance\n\n    def solve(self, speed, frequency=None):\n        \"\"\"Solve the seal at one rotor speed and whirl frequency (rad/s).\n\n        The base flow is solved for the rotor ``speed`` and the perturbation\n        system for the whirl ``frequency``, which defaults to the rotor speed\n        (synchronous whirl).\n\n        Returns a dict with the dynamic coefficients, the leakage, the cavity\n        pressure distribution and the conditioning of the perturbation system.\n        \"\"\"\n        self._solve_base_flow(speed)\n        return self._solve_whirl(speed if frequency is None else frequency)\n\n    def solve_row(self, speed, frequencies):\n        \"\"\"Solve one rotor speed at several whirl frequencies (rad/s).\n\n        The base flow is solved once and the perturbation system is solved\n        for each whirl frequency. Returns one result dict per frequency.\n        \"\"\"\n        self._solve_base_flow(speed)\n        return [self._solve_whirl(frequency) for frequency in frequencies]\n\n    def solve_grid(self, speeds, frequencies, parallel_threshold=4):\n        \"\"\"Solve a (speed, whirl frequency) grid.\n\n        Returns a nested list ``rows[i][j]`` with the result dict of\n        ``speeds[i]`` and ``frequencies[j]``. Speeds are solved in parallel\n        when there are more than ``parallel_threshold`` of them.\n        \"\"\"\n        return solve_frequencies(\n            partial(self.solve_row, frequencies=frequencies),\n            speeds,\n            parallel_threshold=parallel_threshold,\n        )"}, {"label": "_solve_base_flow (Ω) & _solve_whirl (ω)", "start": 162, "focus": [165, 167, 168, 169, 173, 174], "folds": [], "code": "    def _solve_base_flow(self, speed):\n        \"\"\"Solve the leakage, cavity pressures and swirl for one rotor speed.\"\"\"\n        self.speed = speed\n        self.inlet_swirl_velocity = self.preswirl * speed * self.shaft_radius\n        self._reset_state()\n        self._vermes_leakage()\n        self._solve_pressure_distribution()\n        self._solve_swirl_velocities()\n\n    def _solve_whirl(self, frequency):\n        \"\"\"Solve the perturbation system at one whirl frequency (rad/s).\"\"\"\n        self.whirl_frequency = frequency\n        self._solve_perturbation_system()\n\n        return {\n            \"kxx\": self.kxx,\n            \"kyy\": self.kxx,\n            \"kxy\": self.kxy,\n            \"kyx\": self.kyx,\n            \"cxx\": self.cxx,\n            \"cyy\": self.cxx,\n            \"cxy\": self.cxy,\n            \"cyx\": self.cyx,\n            \"pressure\": self.p,\n            \"seal_leakage\": self._circumferential_leakage(self.mdot),\n            \"pert_rcond\": self.pert_rcond,\n            \"pert_condition_number\": self.pert_condition_number,\n        }"}], "lineLinks": {"sym-nstat": [119], "sym-ncav": [120, 121], "sym-nt": [119, 120], "sym-bigomega": [164, 165], "sym-preswirl": [165], "sym-v0": [165], "sym-r": [165], "sym-omega": [173], "sym-kxx": [177], "sym-kxy": [179], "sym-cxx": [181], "sym-cxy": [183], "sym-mdottot": [186], "sym-cond": [188]}, "lineNotes": {"119": ["sym-nstat", "N_stat = N_t + 1 axial stations"], "120": ["sym-ncav", "N_cav = N_t − 1 interior cavities"], "121": ["sym-ncav", "ndof = 8 · N_cav perturbation DOFs"], "146": ["sym-bigomega", "1 base-flow solve reused across all ω"], "165": ["sym-v0", "V₀ = preswirl · Ω · R"], "173": ["sym-omega", "whirl frequency ω enters only here"]}},
    "vermes-closures": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:213-290", "shortBadge": "Vermes C_d / γ_co", "symbol": "_solve_choked_flow_function & _vermes_leakage", "eqLabel": "Sec. 1 & 3.1 · Vermes Closures & Seed", "eqAnchor": "#eq-vermes-closures", "summary": "Computes Vermes quartic discharge coefficient C_d(t/C_r), straight-through carry-over factor γ_co (with >= 1 ValueError guard), choked flow-function maximum r_choke,V, and initial leakage mdot_vermes.", "hunks": [{"label": "_solve_choked_flow_function — dη/dr = 0 root", "start": 213, "focus": [224, 228, 229, 231, 232, 236, 237, 240, 241], "folds": [{"start": 214, "end": 220, "label": "_solve_choked_flow_function docstring"}], "code": "    def _solve_choked_flow_function(self):\n        \"\"\"Find the choked pressure ratio and the seal flow function.\n\n        The choked pressure ratio maximizes the Vermes flow function\n        ``eta(r) = sqrt((1 - r**2) / (n_teeth - ln(r)))``; it is located by\n        finding the root of ``d(eta)/d(r)``. If the overall pressure ratio is\n        below the choked ratio the seal is choked and the flow function is\n        evaluated at the choked ratio instead.\n        \"\"\"\n        n = self.n_teeth - 1\n\n        def flow_function_derivative(r):\n            num = -2 * (n + 1) + 2 * r * np.log(r) + 1 / r - r\n            den = ((1 - r**2) ** 0.5) * ((n - np.log(r)) ** 1.5)\n            return num / den\n\n        self.choked_pressure_ratio = brentq(\n            flow_function_derivative, 1e-3, 0.99, xtol=1e-12\n        )\n        self.flow_function_choke = (\n            (1 - self.choked_pressure_ratio**2)\n            / (self.n_teeth - np.log(self.choked_pressure_ratio))\n        ) ** 0.5\n\n        if self.overall_pressure_ratio < self.choked_pressure_ratio:\n            self.flow_function_last_tooth = self.flow_function_choke\n        else:\n            self.flow_function_last_tooth = (\n                (1 - self.overall_pressure_ratio**2)\n                / (self.n_teeth - np.log(self.overall_pressure_ratio))\n            ) ** 0.5"}, {"label": "_vermes_leakage — C_d, γ_co, guard & ṁ_Vermes", "start": 245, "focus": [251, 252, 258, 261, 263, 270, 272, 281], "folds": [{"start": 246, "end": 249, "label": "_vermes_leakage docstring"}], "code": "    def _vermes_leakage(self):\n        \"\"\"Estimate the initial leakage with the Vermes model.\n\n        Provides the starting mass flux for the pressure distribution solver.\n        \"\"\"\n        width_to_clearance_ratio = self.tooth_width / self.radial_clearance\n        self.discharge_coefficient = (\n            0.67675\n            - (0.08519 * width_to_clearance_ratio)\n            + (0.0878 * (width_to_clearance_ratio**2))\n            - (0.01819 * (width_to_clearance_ratio**3))\n            + (0.00111 * (width_to_clearance_ratio**4))\n        )\n        self.carryover_factor = 8.52 / (\n            ((self.pitch - self.tooth_width) / self.radial_clearance) + 7.23\n        )\n        if self.seal_type == \"inter\":\n            self.carryover_factor = 0\n        if self.carryover_factor >= 1:\n            raise ValueError(\n                f\"The Vermes carry-over factor is {self.carryover_factor:.4f}; \"\n                \"values >= 1 are not physical. Check the seal geometry \"\n                \"(pitch, tooth_width, radial_clearance).\"\n            )\n\n        carryover_velocity_ratio = 1 / (1 - self.carryover_factor) ** 0.5\n        self._solve_choked_flow_function()\n        self.vermes_flow_factor = (\n            1.014\n            * self.discharge_coefficient\n            * carryover_velocity_ratio\n            * self.flow_function_last_tooth\n        )\n\n        if self.seal_type == \"inter\":\n            self.vermes_flow_factor = self.vermes_flow_factor / 1.014\n        self.mdot_vermes = (\n            self.vermes_flow_factor\n            * self.inlet_pressure\n            * self.radial_clearance\n            / (self.R * self.inlet_temperature) ** 0.5\n        )\n        if self.print_results:\n            leakage_vermes = self._circumferential_leakage(self.mdot_vermes)\n            print(f\"{'   Leakage':<40} {leakage_vermes:>15.8f} kg/s \\n \\n\")\n        self.mdot = self.mdot_vermes"}], "lineLinks": {"sym-nt": [221, 233, 241], "sym-rall": [236, 240, 241], "sym-rchokev": [228, 232, 236], "sym-eta": [231, 237, 239], "sym-tw": [250, 259], "sym-cr": [250, 259, 284], "sym-li": [259], "sym-cd": [251, 274], "sym-carry": [258, 262, 263, 270], "sym-mdotv": [281, 290], "sym-pin": [283, 285], "sym-rgas": [285], "term-d3-vermes-deriv": [224, 228, 229], "term-cd-poly": [251, 252, 253, 254, 255, 256], "term-carry-piece": [258, 259, 261, 262], "term-vermes-mdot": [272, 273, 274, 275, 276, 281, 282, 283, 284, 285]}, "lineNotes": {"225": ["term-d3-vermes-deriv", "numerator of dη/dr = 0"], "228": ["sym-rchokev", "r_choke,V via brentq(1e-3, 0.99)"], "251": ["term-cd-poly", "Vermes 4th-order polynomial for C_d(t/C_r)"], "258": ["term-carry-piece", "γ_co = 8.52 / ((L_i − t)/C_r + 7.23)"], "262": ["term-carry-piece", "interlocking seal blocks carry-over: γ_co = 0"], "263": ["sym-carry", "guard: γ_co ≥ 1 is unphysical"], "281": ["term-vermes-mdot", "initial mass-flux seed ṁ_Vermes"]}},
    "ideal-gas": {"file": "ross/seals/gas_model.py", "badge": "gas_model.py:1480-1561", "shortBadge": "IdealGas", "symbol": "IdealGas (9 touch points)", "eqLabel": "Sec. 2.1 · Perfect-Gas Closures", "eqAnchor": "#eq-pressure-march", "summary": "Implements all 9 labyrinth gas touch points for a perfect gas: precomputed gamma exponents, carry-over isentropic throttle flux, momentum-augmented critical PR, isothermal cg0, and swirl cg2.", "hunks": [{"label": "IdealGas — exponents, throttle, critical_pr, cg0 & cg2", "start": 1480, "focus": [1492, 1496, 1500, 1504, 1515, 1519, 1523, 1533, 1561], "folds": [{"start": 1526, "end": 1532, "label": "cg0() isothermal vs. isentropic docstring"}, {"start": 1536, "end": 1560, "label": "cg2() docstring & parameters"}], "code": "    def __init__(self, R, gamma):\n        self.R = R\n        self.gamma = gamma\n        self.gam1 = 1 / gamma\n        self.gam2 = (gamma - 1) / gamma\n        self.gam3 = 2 / self.gam2\n        self.gam4 = R * self.gam3\n        self.gam5 = 1 / self.gam2\n        self.gam7 = 2 / (gamma + 1)\n\n    def inlet_density(self, p, T):\n        \"\"\"Return the inlet density ``p / (R T)`` (touch point 1).\"\"\"\n        return p / (self.R * T)\n\n    def density_isentropic(self, p_prev, pr, rho_prev):\n        \"\"\"Return the isentropic density update ``rho_prev * pr**(1/gamma)`` (touch point 3).\"\"\"\n        return rho_prev * (pr**self.gam1)\n\n    def temperature_isentropic(self, p_prev, pr, T_prev):\n        \"\"\"Return the isentropic temperature update ``T_prev * pr**((gamma-1)/gamma)`` (touch point 4).\"\"\"\n        return T_prev * (pr**self.gam2)\n\n    def throttle_mass_flux(self, alphav, Cr, p_prev, pr, rho_prev, T_prev, w_prev, vnu):\n        \"\"\"Return the throttle mass-flux term of the regula-falsi residual (touch point 5).\"\"\"\n        return (\n            alphav\n            * Cr\n            * rho_prev\n            * (pr**self.gam1)\n            * (((vnu * w_prev) * w_prev) + (self.gam4 * T_prev * (1 - (pr**self.gam2))))\n            ** 0.5\n        )\n\n    def throat_velocity(self, mdot, alphav, Cr, p_prev, pr, T_prev):\n        \"\"\"Return the tooth (throat) velocity (touch point 2).\"\"\"\n        return (mdot * self.R * T_prev) / (alphav * p_prev * (pr**self.gam1) * Cr)\n\n    def critical_pr(self, p_prev, w_prev, vnu, T_prev):\n        \"\"\"Return the (momentum-augmented) critical pressure ratio (touch point 6).\"\"\"\n        return (self.gam7 + (vnu * w_prev * w_prev / (self.gam4 * T_prev))) ** self.gam5\n\n    def sound_speed(self, p, T):\n        \"\"\"Return the speed of sound ``sqrt(gamma R T)`` (touch point 7).\"\"\"\n        return (self.gamma * self.R * T) ** 0.5\n\n    def cg0(self, area, p, T):\n        \"\"\"Return the cavity-storage coefficient ``area / (R T)`` (touch point 8).\n\n        This is the *isothermal* density derivative ``area * (d rho / d p)_T``: the\n        cavity-storage perturbation is linearized isothermally in the bulk-flow\n        theory, distinct from the isentropic through-flow relations above. Do not\n        replace it with the isentropic derivative ``1 / (gamma R T)``.\n        \"\"\"\n        return area / (self.R * T)\n\n    def cg2(self, area, shaft_radius, p, T, rho):\n        \"\"\"Return the swirl-velocity coefficient of the cavity continuity equation (touch point 9).\n\n        Linearizing the circumferential term ``d(rho V area) / (shaft_radius d theta)``\n        with respect to the swirl velocity ``V`` gives ``rho * area / shaft_radius``.\n        This backend returns the legacy perfect-gas form\n        ``(p / shaft_radius) * area / (R T)`` and does not use ``rho``.\n\n        Parameters\n        ----------\n        area : float\n            Cavity cross-section area (m**2).\n        shaft_radius : float\n            Shaft radius (m).\n        p : float\n            Cavity pressure (Pa).\n        T : float\n            Cavity temperature (deg K).\n        rho : float\n            Cavity density of the base flow (kg/m**3).\n\n        Returns\n        -------\n        float\n            Coefficient of the swirl-velocity perturbation (kg/m**2).\n        \"\"\"\n        return (p / shaft_radius) * (area / (self.R * T))"}], "lineLinks": {"sym-rgas": [1481, 1486, 1492, 1515, 1523, 1533, 1561], "sym-gammagas": [1482, 1483, 1484, 1488, 1523], "sym-cd": [1505, 1515], "sym-cr": [1506, 1515], "sym-rhoi": [1492, 1496, 1507], "sym-ri": [1496, 1500, 1508, 1509, 1515], "sym-carry": [1509, 1519], "sym-wi": [1509, 1515, 1519], "sym-rcriti": [1519], "sym-a": [1523], "sym-cg0": [1533], "sym-cg2": [1561], "sym-acav": [1533, 1561], "term-throttle-carry": [1509], "term-throttle-isen": [1509], "term-rcrit-mom": [1519], "term-d3-sonic-bal": [1519]}, "lineNotes": {"1509": ["term-throttle-isen", "√(γ_co w² + 2γ/(γ−1) R T (1 − r^((γ−1)/γ)))"], "1515": ["sym-wi", "axial throat speed w_i from mass conservation"], "1519": ["term-rcrit-mom", "momentum-augmented critical PR r_crit,i"], "1533": ["sym-cg0", "isothermal storage cg₀ = A / (R_gas T)"], "1561": ["sym-cg2", "ideal-gas swirl coupling (p/R) · A/(R_gas T)"]}},
    "real-gas": {"file": "ross/seals/gas_model.py", "badge": "gas_model.py:1596-1730", "shortBadge": "RealGas (HEOS)", "symbol": "RealGas.__init__ / critical_pr / cg0 / cg2", "eqLabel": "Sec. 2.2 · 1-D Inlet Isentrope Table", "eqAnchor": "#lab-gas-svg", "summary": "Walks a 120-point log-spaced inlet isentrope s = s_in down to 0.5 p_out via ccp.State, solves real-gas sonic choking by 60-step bisection, and computes cg0 = A ρ κ_T and cg2 = ρ A / R directly.", "hunks": [{"label": "RealGas.__init__ — 120-point log-spaced inlet isentrope", "start": 1596, "focus": [1609, 1611, 1613, 1614, 1624, 1631, 1647], "folds": [{"start": 1633, "end": 1642, "label": "single-phase RuntimeError guards"}], "code": "    def __init__(\n        self,\n        R,\n        gamma,\n        gas_composition,\n        inlet_pressure,\n        inlet_temperature,\n        outlet_pressure,\n        n_points=120,\n        pressure_margin=0.5,\n    ):\n        super().__init__(R, gamma)\n\n        p_lo = pressure_margin * outlet_pressure\n        p_hi = inlet_pressure\n        p_grid = np.logspace(np.log10(p_lo), np.log10(p_hi), n_points)\n\n        state = ccp.State(p=inlet_pressure, T=inlet_temperature, fluid=gas_composition)\n        s_inlet = state.s().m\n\n        T_grid = np.zeros(n_points)\n        rho_grid = np.zeros(n_points)\n        a_grid = np.zeros(n_points)\n        h_grid = np.zeros(n_points)\n        drhodp_grid = np.zeros(n_points)\n\n        for k, p in enumerate(p_grid):\n            try:\n                state.update(p=float(p), s=s_inlet)\n                T_k = state.T().m\n                rho_k = state.rho().m\n                a_k = state.speed_sound().m\n                h_k = state.h().m\n                # (d rho / d p)_T = rho * kappa_T, read analytically at the same\n                # isentrope state, avoiding extra equation-of-state evaluations.\n                kappa_t = state.isothermal_compressibility()\n                kappa_t = kappa_t.m if hasattr(kappa_t, \"m\") else kappa_t\n            except (ValueError, RuntimeError) as err:\n                raise RuntimeError(\n                    f\"Could not build the real-gas isentrope table at p={p:.1f} Pa. \"\n                    f\"The inlet isentrope may cross a phase boundary within the seal \"\n                    f\"pressure range, which the tabulated real-gas model does not \"\n                    f\"support. ({err})\"\n                )\n            if not (np.isfinite(rho_k) and rho_k > 0 and np.isfinite(a_k)):\n                raise RuntimeError(\n                    f\"Invalid real-gas state at p={p:.1f} Pa (two-phase or \"\n                    f\"non-converged); the isentrope leaves the single-phase region.\"\n                )\n            T_grid[k] = T_k\n            rho_grid[k] = rho_k\n            a_grid[k] = a_k\n            h_grid[k] = h_k\n            drhodp_grid[k] = rho_k * kappa_t\n\n        self.p_grid = p_grid\n        self.T_grid = T_grid\n        self.rho_grid = rho_grid\n        self.a_grid = a_grid\n        self.h_grid = h_grid\n        self.drhodp_grid = drhodp_grid\n        self.p_min = p_grid[0]"}, {"label": "RealGas — throttle_mass_flux, critical_pr, cg0 & cg2", "start": 1677, "focus": [1679, 1680, 1702, 1703, 1711, 1721, 1730], "folds": [{"start": 1686, "end": 1696, "label": "critical_pr() docstring"}, {"start": 1724, "end": 1729, "label": "cg2() non-ideal p·κ_T explanation"}], "code": "    def throttle_mass_flux(self, alphav, Cr, p_prev, pr, rho_prev, T_prev, w_prev, vnu):\n        p_t = pr * p_prev\n        head = vnu * w_prev * w_prev + 2 * (self._h(p_prev) - self._h(p_t))\n        return alphav * Cr * self._rho(p_t) * max(head, 0.0) ** 0.5\n\n    def throat_velocity(self, mdot, alphav, Cr, p_prev, pr, T_prev):\n        return mdot / (alphav * Cr * self._rho(pr * p_prev))\n\n    def critical_pr(self, p_prev, w_prev, vnu, T_prev):\n        \"\"\"Return the real-gas critical pressure ratio.\n\n        Locates, by bisection on the table, the throat pressure ``p_t`` at which the\n        isentropic throat velocity ``sqrt(vnu w_prev**2 + 2 (h(p_prev) - h(p_t)))``\n        equals the local sound speed ``a(p_t)``, then returns ``p_t / p_prev``.\n\n        The critical ratio is nearly pressure-independent, so when ``p_prev`` lies\n        outside the table it is evaluated at the inlet reference instead.\n        \"\"\"\n        if not (self.p_min < p_prev <= self.p_grid[-1]):\n            p_prev = self.p_grid[-1]\n        h_prev = self._h(p_prev)\n\n        def excess(p_t):\n            head = vnu * w_prev * w_prev + 2 * (h_prev - self._h(p_t))\n            return max(head, 0.0) ** 0.5 - self._a(p_t)\n\n        p_high = p_prev\n        p_low = max(self.p_min, 1.0)\n        if excess(p_low) <= 0:\n            return p_low / p_prev\n        if excess(p_high) >= 0:\n            return p_high / p_prev\n        for _ in range(60):\n            p_mid = 0.5 * (p_low + p_high)\n            if excess(p_mid) >= 0:\n                p_low = p_mid\n            else:\n                p_high = p_mid\n        return (0.5 * (p_low + p_high)) / p_prev\n\n    def sound_speed(self, p, T):\n        return self._a(p)\n\n    def cg0(self, area, p, T):\n        return area * np.interp(p, self.p_grid, self.drhodp_grid)\n\n    def cg2(self, area, shaft_radius, p, T, rho):\n        \"\"\"Return the swirl-velocity coefficient ``rho * area / shaft_radius``.\n\n        Parameters and return value as in :meth:`IdealGas.cg2`. The perfect-gas\n        form ``(p / shaft_radius) * cg0`` is not used: with the real ``cg0`` it\n        carries the factor ``p * kappa_T``, which is 1 only for a perfect gas.\n        \"\"\"\n        return rho * area / shaft_radius"}], "lineLinks": {"sym-pout": [1609], "sym-pin": [1610, 1613], "sym-sent": [1614, 1624], "sym-henth": [1628, 1679, 1702], "sym-kappat": [1631, 1647], "sym-rhop": [1647, 1721], "sym-rhoi": [1626, 1680, 1730], "sym-a": [1627, 1703], "sym-rcriti": [1715], "sym-cg0": [1721], "sym-cg2": [1730], "sym-pkappat": [1730], "sym-acav": [1721, 1730], "sym-r": [1730]}, "lineNotes": {"1609": ["sym-pout", "0.5 · p_out lower margin for choked throats"], "1614": ["sym-sent", "fixed inlet entropy s = s_in"], "1647": ["sym-rhop", "(∂ρ/∂p)_T = ρ · κ_T stored on isentrope"], "1679": ["sym-henth", "head = γ_co w² + 2 (h(p_{i−1}) − h(p_t))"], "1703": ["sym-a", "sonic root: √head = a(p_t)"], "1721": ["sym-cg0", "isothermal storage A · (∂ρ/∂p)_T"], "1730": ["sym-cg2", "exact ρ A / R avoids p·κ_T ≠ 1 bias"]}},
    "pressure-march": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:292-469", "shortBadge": "_march & bisection", "symbol": "_throttle_pressure_ratio / _march / _solve_pressure_distribution", "eqLabel": "Sec. 3.1 · Compressible March & Choking", "eqAnchor": "#eq-pressure-march", "summary": "Solves each tooth's pressure ratio r_i in [r_crit,i, 1) by brentq and bisects outer mass flux mdot until p[N_t] matches p_out or the last throttle chokes.", "hunks": [{"label": "_throttle_pressure_ratio, _critical_pr & _march", "start": 292, "focus": [315, 321, 333, 357, 360, 361, 362], "folds": [{"start": 293, "end": 299, "label": "_throttle_pressure_ratio docstring"}, {"start": 327, "end": 331, "label": "_critical_pr docstring"}, {"start": 342, "end": 354, "label": "_march docstring"}], "code": "    def _throttle_pressure_ratio(self, station, critical_pr):\n        \"\"\"Solve the pressure ratio across one tooth for the current mass flux.\n\n        The pressure ratio is the root of the throttle mass-flux balance,\n        bracketed between the critical (choked) ratio and 1. Returns None when\n        the required mass flux exceeds the choked flux, meaning the current\n        ``mdot`` cannot pass through this tooth.\n        \"\"\"\n        i = station\n        pr_high = 0.9999999\n\n        def residual(pressure_ratio):\n            flux = self.gas.throttle_mass_flux(\n                self.discharge_coefficient,\n                self.radial_clearance,\n                self.p[i - 1],\n                pressure_ratio,\n                self.rho[i - 1],\n                self.t[i - 1],\n                self.w[i - 1],\n                self.carryover_factor,\n            )\n            return self.mdot - flux\n\n        if residual(critical_pr) >= 0:\n            return None\n        if residual(pr_high) <= 0:\n            warn(f\"Pressure Convergence Error at Station {i}\")\n            return pr_high\n        pressure_ratio = brentq(residual, critical_pr, pr_high, xtol=1e-14)\n        if abs(residual(pressure_ratio)) > 1e-4:\n            warn(f\"Pressure Convergence Error at Station {i}\")\n        return pressure_ratio\n\n    def _critical_pr(self, station):\n        \"\"\"Return the critical pressure ratio of the throttle at ``station``.\n\n        It is evaluated from the state upstream of the throttle, so during the\n        march it belongs to the current mass flux.\n        \"\"\"\n        i = station\n        return self.gas.critical_pr(\n            self.p[i - 1], self.w[i - 1], self.carryover_factor, self.t[i - 1]\n        )\n\n    def _outlet_critical_pr(self):\n        \"\"\"Return the critical pressure ratio at the last throttle.\"\"\"\n        return self._critical_pr(self.n_teeth)\n\n    def _march(self):\n        \"\"\"March through the teeth at the current mass flux ``mdot``.\n\n        Solves the pressure ratio that passes ``mdot`` across each tooth,\n        bracketed by the tooth's own critical ratio, and updates the\n        isentropic state (pressure, throat velocity, density, temperature)\n        cavity by cavity. The march depends on ``mdot`` alone.\n\n        Returns\n        -------\n        int or None\n            The station of the first throttle that cannot pass ``mdot`` at its\n            critical pressure ratio, or None if every throttle passes it.\n        \"\"\"\n        for i in range(1, self.n_teeth + 1):\n            pressure_ratio = self._throttle_pressure_ratio(i, self._critical_pr(i))\n            if pressure_ratio is None:\n                return i\n            self.pr[i - 1] = pressure_ratio\n            self.p[i] = pressure_ratio * self.p[i - 1]\n            self.w[i] = self.gas.throat_velocity(\n                self.mdot,\n                self.discharge_coefficient,\n                self.radial_clearance,\n                self.p[i - 1],\n                pressure_ratio,\n                self.t[i - 1],\n            )\n            self.rho[i] = self.gas.density_isentropic(\n                self.p[i - 1], pressure_ratio, self.rho[i - 1]\n            )\n            self.t[i] = self.gas.temperature_isentropic(\n                self.p[i - 1], pressure_ratio, self.t[i - 1]\n            )\n        return None"}, {"label": "_solve_pressure_distribution — bisection & choke onset", "start": 395, "focus": [402, 408, 411, 415, 420, 424, 429, 439, 440], "folds": [{"start": 444, "end": 458, "label": "bracket restart & RuntimeError guard"}], "code": "        \"\"\"\n        tol_outlet_pressure = 1e-5\n        tol_choked = 0.005\n\n        self.w[0] = 0.0\n        self.p[0] = self.inlet_pressure\n        self.rho[0] = self.gas.inlet_density(self.p[0], self.t[0])\n\n        mdot_low, mdot_high = 0.0, self.mdot * 5\n        last_throttle_chokes_at_high = False\n        choke_onset = False\n        error_outlet_pressure = 0.0\n\n        for _ in range(MAX_LEAKAGE_ITERATIONS):\n            choked_station = self._march()\n            if choked_station is None:\n                outlet_critical_pr = self._outlet_critical_pr()\n                error_outlet_pressure = (\n                    self.p[self.n_teeth] - self.outlet_pressure\n                ) / self.outlet_pressure\n                near_choked = (\n                    abs(self.pr[self.n_teeth - 1] - outlet_critical_pr)\n                    / outlet_critical_pr\n                    <= tol_choked\n                )\n                if abs(error_outlet_pressure) < tol_outlet_pressure or (\n                    near_choked and error_outlet_pressure > 0\n                ):\n                    break\n\n            mdot_old = self.mdot\n            if choked_station is not None or error_outlet_pressure < 0:\n                self.mdot = (mdot_low + self.mdot) / 2\n                mdot_high = mdot_old\n                last_throttle_chokes_at_high = choked_station == self.n_teeth\n            else:\n                self.mdot = (mdot_high + self.mdot) / 2\n                mdot_low = mdot_old\n            if self.mdot == mdot_old:\n                if last_throttle_chokes_at_high and mdot_low > 0:\n                    # The real-gas critical ratio can lie below the maximum of\n                    # the interpolated throttle flux. The last pressure ratio\n                    # then stays outside tol_choked up to the choke onset.\n                    self.mdot = mdot_low\n                    self._march()\n                    choke_onset = True\n                    break\n                # The bracket closed without meeting a test. Restart it from\n                # the current flux, which widens it when the leakage lies\n                # above its upper bound.\n                if self.print_results:\n                    print(\"Reset iteration\")\n                mdot_low, mdot_high = 0.0, self.mdot * 5\n                last_throttle_chokes_at_high = False\n        else:\n            raise RuntimeError(\n                \"The labyrinth leakage iteration did not converge in \"\n                f\"{MAX_LEAKAGE_ITERATIONS} bisection steps (last leakage \"\n                f\"{self._circumferential_leakage(self.mdot):.6e} kg/s): the \"\n                \"outlet pressure was not matched within a relative \"\n                f\"{tol_outlet_pressure:g}, and the last throttle did not choke.\"\n            )\n\n        if choke_onset or (\n            abs(self.pr[self.n_teeth - 1] - self._outlet_critical_pr())\n            / self._outlet_critical_pr()\n            <= tol_choked\n        ):\n            warn(\"Flow choked in the last throttle.\")\n        if self.pr[self.n_teeth - 1] > 1:\n            raise ValueError(\"Error in Leakage Calculation\")\n\n        if self.print_results:\n            leakage = self._circumferential_leakage(self.mdot)\n            print(f\"{'   Leakage':<40} {leakage:>15.8f} kg/s \\n\")"}], "lineLinks": {"sym-mdot": [313, 363, 402, 428, 432], "sym-rcriti": [315, 321, 333, 356, 410, 416], "sym-ri": [321, 356, 360, 416], "sym-pi": [361, 399, 412], "sym-wi": [362, 398], "sym-rhoi": [370, 400], "sym-ti": [373], "sym-pout": [412, 413], "sym-pin": [399], "sym-nt": [355, 412, 416], "term-throttle-carry": [303, 312], "term-rcrit-mom": [333, 334]}, "lineNotes": {"315": ["sym-rcriti", "choked: required ṁ exceeds sonic flux"], "321": ["sym-ri", "per-tooth pressure ratio r_i via brentq(xtol=1e-14)"], "356": ["sym-rcriti", "tooth i bracketed by its own momentum-augmented r_crit,i"], "416": ["sym-rcriti", "near-choked test: within 0.5% of r_crit,N_t"], "439": ["sym-mdot", "real-gas choke-onset termination at mdot_low"]}},
    "swirl-wall-shear": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:486-569", "shortBadge": "swirl & Blasius", "symbol": "_solve_swirl_velocities (swirl balance)", "eqLabel": "Sec. 1 & 3.2 · Wall Shear & Swirl Balance", "eqAnchor": "#eq-swirl-balance", "summary": "Computes wetted area ratios (a_r, a_s), cavity hydraulic diameter D_h, two-point Sutherland viscosity, Blasius wall shear, brentq swirl equilibrium V_i, and Jenny-Kanki jet-vortex mixing.", "hunks": [{"label": "_solve_swirl_velocities — geometry, Sutherland, Blasius & V_i", "start": 486, "focus": [488, 493, 496, 499, 502, 503, 518, 521, 529, 540, 547, 563, 565], "folds": [{"start": 508, "end": 515, "label": "inlet swirl v[0] & kout[0] init"}, {"start": 550, "end": 559, "label": "secant fallback & convergence warning"}], "code": "        if self.use_jenny_kanki:\n            momentum_factor = JENNY_KANKI_MOMENTUM_FACTOR[self.seal_type]\n        else:\n            momentum_factor = 1.0\n\n        if self.seal_type == \"inter\":\n            area_ratio_rotor = (self.tooth_height + self.pitch) / self.pitch\n            area_ratio_stator = area_ratio_rotor\n        elif self.seal_type == \"rotor\":\n            area_ratio_rotor = (2 * self.tooth_height + self.pitch) / self.pitch\n            area_ratio_stator = 1.0\n        else:\n            area_ratio_stator = (2 * self.tooth_height + self.pitch) / self.pitch\n            area_ratio_rotor = 1.0\n\n        cavity_height = self.radial_clearance + self.tooth_height\n        hydraulic_diameter = (\n            2 * cavity_height * self.pitch / (cavity_height + self.pitch)\n        )\n        area = cavity_height * self.pitch\n\n        surface_velocity = self.shaft_radius * self.speed\n\n        self.v[0] = self.inlet_swirl_velocity\n        self.vin[0] = self.inlet_swirl_velocity\n        self.vout[0] = self.inlet_swirl_velocity\n        # In the Jenny-Kanki model the first cavity has no upstream momentum\n        # recovery, so its upstream factor is zero; the classic model uses 1.\n        self.kout[0] = 0.0 if self.use_jenny_kanki else 1.0\n\n        phi1 = self.reference_temperatures[0] ** 1.5 / self.reference_viscosities[0]\n        phi2 = self.reference_temperatures[1] ** 1.5 / self.reference_viscosities[1]\n        sutherland_b = (\n            self.reference_temperatures[1] - self.reference_temperatures[0]\n        ) / (phi2 - phi1)\n        sutherland_s = (sutherland_b * phi1) - self.reference_temperatures[0]\n\n        for i in range(1, self.n_teeth):\n            self.vin[i] = self.vout[i - 1]\n            mu = sutherland_b * self.t[i] ** 0.5 / (1 + sutherland_s / self.t[i])\n            nu = mu / self.rho[i]\n\n            def wall_shear(velocity):\n                return (\n                    0.5\n                    * self.rho[i]\n                    * velocity\n                    * velocity\n                    * BLASIUS_FRICTION_COEFFICIENT\n                    * (abs(velocity) * hydraulic_diameter / nu)\n                    ** BLASIUS_FRICTION_EXPONENT\n                    * np.copysign(1.0, velocity)\n                )\n\n            def momentum_residual(v_guess):\n                return (self.mdot * (v_guess - self.vin[i])) - self.pitch * (\n                    wall_shear(surface_velocity - v_guess) * area_ratio_rotor\n                    - wall_shear(v_guess) * area_ratio_stator\n                )\n\n            sound_speed = self.gas.sound_speed(self.p[i], self.t[i])\n            try:\n                v_swirl = brentq(\n                    momentum_residual, -sound_speed, sound_speed, xtol=1e-12\n                )\n            except ValueError:\n                v_swirl = root_scalar(\n                    momentum_residual,\n                    x0=-sound_speed,\n                    x1=sound_speed,\n                    method=\"secant\",\n                ).root\n            if abs(momentum_residual(v_swirl)) > 0.001:\n                warn(f\"Velocity Convergence Error at station {i}\")\n\n            v_relative = surface_velocity - v_swirl\n            self.v[i] = v_swirl\n            self.vout[i] = (\n                self.vin[i] * (1 - momentum_factor) + v_swirl * momentum_factor\n            )\n            self.kout[i] = self.vout[i] / self.v[i] if self.use_jenny_kanki else 1.0\n            self.taur[i] = wall_shear(v_relative)\n            self.taus[i] = wall_shear(v_swirl)\n"}], "lineLinks": {"sym-mf": [488, 490, 564], "sym-ar": [493, 496, 500, 541], "sym-as": [494, 497, 499, 542], "sym-b": [493, 496, 499, 502], "sym-li": [493, 496, 499, 504, 506, 540], "sym-hcav": [502, 504, 506], "sym-dh": [503, 535], "sym-acav": [506], "sym-suthb": [518, 521, 525], "sym-suths": [521, 525], "sym-mu": [525, 526], "sym-nu": [526, 535], "sym-blasc": [534], "sym-blasm": [536], "sym-tau": [528, 530], "sym-taur": [541, 566], "sym-taus": [542, 567], "sym-vi": [540, 547, 562], "sym-vin": [524, 540, 564], "sym-vout": [563, 565], "sym-kout": [515, 565], "sym-ur": [541, 561], "sym-us": [542, 567], "term-blasius-tau": [530, 531, 532, 533, 534, 535, 536, 537], "term-suth-mu": [525], "term-d3-suth-fit": [516, 517, 518, 519, 520, 521], "term-swirl-conv": [540], "term-swirl-torque": [540, 541, 542], "term-jk-mix": [563, 564]}, "lineNotes": {"499": ["sym-as", "stator wetted ratio (2B + L_i) / L_i"], "503": ["sym-dh", "D_h = 2 H_c L_i / (H_c + L_i)"], "518": ["term-d3-suth-fit", "two-point Sutherland fit for (b, S)"], "525": ["term-suth-mu", "μ(T_i) = b T_i^(1/2) / (1 + S / T_i)"], "534": ["term-blasius-tau", "Blasius shear τ(u) = ½ ρ u|u| n_B Re^{m_B}"], "540": ["term-swirl-conv", "ṁ(V_i − V_in,i) = L_i (τ_r a_r − τ_s a_s)"], "563": ["term-jk-mix", "Jenny–Kanki jet mixing V_out = (1−m_f)V_in + m_f V"]}},
    "gradient-tables": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:570-625", "shortBadge": "cg / cx tables", "symbol": "_solve_swirl_velocities (cg[0..8] & cx[0..7])", "eqLabel": "Sec. 4 · Linearized Gradient Tables", "eqAnchor": "#eq-perturbation", "summary": "Populates the speed-only continuity Jacobian table cg[0..8, i] and tangential momentum Jacobian table cx[0..7, i] from Neumann leakage derivatives and Blasius shear sensitivities.", "hunks": [{"label": "cg[0..8, i] (continuity) & cx[0..7, i] (momentum)", "start": 570, "focus": [570, 572, 575, 583, 588, 591, 593, 608, 611, 613, 623], "folds": [], "code": "            self.cg[0, i] = self.gas.cg0(area, self.p[i], self.t[i])\n            self.cg[1, i] = (self.v[i] / self.shaft_radius) * self.cg[0, i]\n            self.cg[2, i] = self.gas.cg2(\n                area, self.shaft_radius, self.p[i], self.t[i], self.rho[i]\n            )\n            self.cg[3, i] = (\n                self.mdot\n                * self.p[i]\n                * (\n                    1 / (self.p[i] ** 2 - self.p[i + 1] ** 2)\n                    + 1 / (self.p[i - 1] ** 2 - self.p[i] ** 2)\n                )\n            )\n            self.cg[4, i] = (\n                -self.mdot * self.p[i + 1] / (self.p[i] ** 2 - self.p[i + 1] ** 2)\n            )\n            self.cg[5, i] = -self.rho[i] * self.pitch\n            self.cg[6, i] = (self.v[i] / self.shaft_radius) * self.cg[5, i]\n            self.cg[7, i] = (\n                -self.mdot * self.p[i - 1] / (self.p[i - 1] ** 2 - self.p[i] ** 2)\n            )\n            self.cg[8, i] = -self.cg[7, i] * momentum_factor * (self.v[i] - self.vin[i])\n\n            self.cx[0, i] = area / self.shaft_radius\n            self.cx[1, i] = self.rho[i] * area\n            self.cx[2, i] = (self.v[i] / self.shaft_radius) * self.cx[1, i]\n            shear_gradient_stator = (\n                (2 + BLASIUS_FRICTION_EXPONENT)\n                * self.taus[i]\n                * area_ratio_stator\n                * self.pitch\n            ) / self.v[i]\n            shear_gradient_rotor = (\n                (2 + BLASIUS_FRICTION_EXPONENT)\n                * self.taur[i]\n                * area_ratio_rotor\n                * self.pitch\n            ) / v_relative\n            self.cx[3, i] = (\n                self.mdot * self.kout[i] + shear_gradient_stator + shear_gradient_rotor\n            )\n            self.cx[4, i] = -self.mdot * self.kout[i - 1]\n            self.cx[5, i] = 0\n            self.cx[6, i] = -self.mdot * momentum_factor * (\n                self.v[i] - self.vin[i]\n            ) * self.p[i] / (self.p[i - 1] ** 2 - self.p[i] ** 2) + (\n                (self.taus[i] * area_ratio_stator - self.taur[i] * area_ratio_rotor)\n                * (self.pitch / self.p[i])\n            )\n            shear_clearance_gradient = (\n                -BLASIUS_FRICTION_EXPONENT * self.taus[i] * area_ratio_stator\n                + BLASIUS_FRICTION_EXPONENT * self.taur[i] * area_ratio_rotor\n            ) * (self.pitch * hydraulic_diameter / (2 * cavity_height**2))\n            self.cx[7, i] = (self.mdot / self.radial_clearance) * momentum_factor * (\n                self.vin[i] - self.v[i]\n            ) + shear_clearance_gradient"}], "lineLinks": {"sym-cg0": [570, 571], "sym-cg2": [572], "sym-cg": [571, 575, 583, 586, 587, 588, 591], "sym-cx": [593, 594, 595, 608, 611, 612, 613, 623], "sym-blasm": [597, 603, 620, 621], "sym-kout": [609, 611], "sym-mf": [591, 613, 623], "term-d4-neumann": [575, 576, 577, 578, 579, 580, 581, 583, 584, 588, 589], "term-s4-cont-leak": [575, 583, 588], "term-s4-mom-damp": [608, 609, 611], "term-s4-mom-pflux": [591, 613], "term-s4-mom-rhs": [623]}, "lineNotes": {"570": ["sym-cg0", "cg₀ = A (∂ρ/∂p)_T cavity pressure storage"], "572": ["sym-cg2", "cg₂ = ρ A / R circumferential swirl coupling"], "575": ["term-d4-neumann", "Neumann pressure-squared leakage derivative"], "591": ["sym-cg", "upstream pressure-to-momentum flux coupling cg₈"], "608": ["term-s4-mom-damp", "through-flow + Blasius shear swirl damping cx₃"], "613": ["term-s4-mom-pflux", "pressure sensitivity of momentum & shear cx₆"], "623": ["term-s4-mom-rhs", "clearance forcing cx₇ on momentum RHS"]}},
    "perturbation-system": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:642-789", "shortBadge": "8×8 blocks & LU", "symbol": "_assemble_perturbation_system & _solve_perturbation_system", "eqLabel": "Sec. 4 · Block-Tridiagonal System & LU", "eqAnchor": "#eq-force-model", "summary": "Assembles the 8 N_cav × 8 N_cav block-tridiagonal harmonic system (cf1..cf9), checks cond(A), solves 2 RHS via scipy.linalg.lu_solve, and integrates kxx, kxy, cxx, cxy.", "hunks": [{"label": "_assemble_perturbation_system — neighbor blocks, cf1..cf9 & RHS", "start": 642, "focus": [650, 659, 663, 666, 669, 671, 704, 710, 718], "folds": [{"start": 673, "end": 702, "label": "28 diagonal_entries tuples (8×8 block pattern)"}], "code": "        rhs = np.zeros((self.ndof, 2))\n\n        for i in range(self.n_cavities):\n            row0 = PERTURBATION_DOFS * i\n            station = i + 1\n\n            if i > 0:\n                upstream0 = PERTURBATION_DOFS * (i - 1)\n                for r, c in zip(MOMENTUM_ROWS, SWAPPED_VELOCITY_COLS, strict=True):\n                    A[row0 + r, upstream0 + c] = self.cx[4, station]\n                for r, c in zip(MOMENTUM_ROWS, SWAPPED_PRESSURE_COLS, strict=True):\n                    A[row0 + r, upstream0 + c] = self.cg[8, station]\n                for r, c in zip(CONTINUITY_ROWS, SWAPPED_PRESSURE_COLS, strict=True):\n                    A[row0 + r, upstream0 + c] = self.cg[7, station]\n            if i < self.n_cavities - 1:\n                downstream0 = PERTURBATION_DOFS * (i + 1)\n                for r, c in zip(CONTINUITY_ROWS, SWAPPED_PRESSURE_COLS, strict=True):\n                    A[row0 + r, downstream0 + c] = self.cg[4, station]\n                for r, c in zip(MOMENTUM_ROWS, SWAPPED_PRESSURE_COLS, strict=True):\n                    A[row0 + r, downstream0 + c] = self.cx[5, station]\n\n            cf1 = self.whirl_frequency * self.cg[0, station] + self.cg[1, station]\n            cf2 = self.cg[3, station]\n            cf3 = self.cg[2, station]\n            cf4 = -self.whirl_frequency * self.cg[0, station] + self.cg[1, station]\n            cf5 = self.cx[0, station]\n            cf6 = self.cx[6, station]\n            cf7 = self.whirl_frequency * self.cx[1, station] + self.cx[2, station]\n            cf8 = self.cx[3, station]\n            cf9 = -self.whirl_frequency * self.cx[1, station] + self.cx[2, station]\n\n            diagonal_entries = (\n                (0, 0, cf1),\n                (0, 1, cf2),\n                (0, 4, cf3),\n                (1, 0, cf2),\n                (1, 1, -cf1),\n                (1, 5, -cf3),\n                (2, 2, cf4),\n                (2, 3, cf2),\n                (2, 6, cf3),\n                (3, 2, cf2),\n                (3, 3, -cf4),\n                (3, 7, -cf3),\n                (4, 0, cf5),\n                (4, 1, cf6),\n                (4, 4, cf7),\n                (4, 5, cf8),\n                (5, 0, cf6),\n                (5, 1, -cf5),\n                (5, 4, cf8),\n                (5, 5, -cf7),\n                (6, 2, cf5),\n                (6, 3, cf6),\n                (6, 6, cf9),\n                (6, 7, cf8),\n                (7, 2, cf6),\n                (7, 3, -cf5),\n                (7, 6, cf8),\n                (7, 7, -cf9),\n            )\n            for r, c, value in diagonal_entries:\n                A[row0 + r, row0 + c] = value\n\n            forcing_direct = (\n                0.5\n                * (self.whirl_frequency * self.cg[5, station] + self.cg[6, station]),\n                0.5\n                * (-self.whirl_frequency * self.cg[5, station] + self.cg[6, station]),\n                -0.5 * self.cx[7, station],\n                -0.5 * self.cx[7, station],\n            )\n            forcing_cross = (\n                -forcing_direct[0],\n                forcing_direct[1],\n                -forcing_direct[3],\n                forcing_direct[2],\n            )\n            for r, direct, cross in zip(\n                RHS_ROWS, forcing_direct, forcing_cross, strict=True\n            ):\n                rhs[row0 + r, 0] = (\n                    self.pert_amplitude_direct / self.perturbation_eccentricity * direct\n                )\n                rhs[row0 + r, 1] = (\n                    self.pert_amplitude_cross / self.perturbation_eccentricity * cross\n                )\n\n        return A, rhs"}, {"label": "_solve_perturbation_system — cond(A), LU & force extraction", "start": 732, "focus": [741, 746, 753, 756, 757, 761, 762, 763, 764, 779, 780, 783, 784], "folds": [{"start": 733, "end": 739, "label": "_solve_perturbation_system docstring"}], "code": "    def _solve_perturbation_system(self):\n        \"\"\"Solve the perturbation system and extract the dynamic coefficients.\n\n        The perturbation pressures are integrated around the circumference and\n        along the seal to produce the direct and cross-coupled stiffness and\n        damping coefficients; the damping is the whirl-frequency-proportional\n        part of the perturbation force.\n        \"\"\"\n        A, rhs = self._assemble_perturbation_system()\n\n        cnd = cond(A)\n        rcond = 1 / cnd\n        self.pert_condition_number = cnd\n        self.pert_rcond = rcond\n\n        if rcond <= 1 / 3.0e8:\n            raise ValueError(\n                \"The perturbation system is almost singular \"\n                f\"(condition number {cnd:.3e}); no prediction is possible for \"\n                \"the dynamic coefficients at this operating condition.\"\n            )\n        if rcond <= 1 / 1.0e6:\n            warn(f\"Array condition number is high \\n array condition number e:{cnd}\")\n\n        lu, piv = lu_factor(A)\n        solution = lu_solve((lu, piv), rhs)\n        solution_direct = solution[:, 0].reshape(self.n_cavities, PERTURBATION_DOFS)\n        solution_cross = solution[:, 1].reshape(self.n_cavities, PERTURBATION_DOFS)\n\n        kxx = np.sum(solution_direct[:, 1] + solution_direct[:, 3])\n        kxy = np.sum(solution_cross[:, 0] - solution_cross[:, 2])\n        cxx = np.sum(solution_direct[:, 0] - solution_direct[:, 2])\n        cxy = np.sum(solution_cross[:, 1] + solution_cross[:, 3])\n\n        scale_direct = (\n            np.pi\n            * self.shaft_radius\n            * self.pitch\n            * (self.perturbation_eccentricity / self.pert_amplitude_direct)\n        )\n        scale_cross = (\n            np.pi\n            * self.shaft_radius\n            * self.pitch\n            * (self.perturbation_eccentricity / self.pert_amplitude_cross)\n        )\n\n        self.kxx = scale_direct * kxx\n        self.kxy = scale_cross * kxy\n        self.kyx = -self.kxy\n        if self.whirl_frequency != 0:\n            self.cxx = -scale_direct / self.whirl_frequency * cxx\n            self.cxy = scale_cross / self.whirl_frequency * cxy\n            self.cyx = -self.cxy\n        else:\n            self.cxx = 0\n            self.cxy = 0\n            self.cyx = 0"}], "lineLinks": {"sym-amat": [642, 705, 741, 756], "sym-rhs": [643, 722, 725, 757], "sym-cf": [663, 664, 665, 666, 667, 668, 669, 670, 671], "sym-omega": [663, 666, 669, 671, 708, 710, 783, 784], "sym-cond": [741, 746, 753], "sym-kxx": [761, 779], "sym-kxy": [762, 780], "sym-cxx": [763, 783], "sym-cxy": [764, 784], "sym-r": [768, 774], "sym-li": [769, 775], "term-d4-harm": [663, 666, 669, 671], "term-d4-extract": [761, 762, 763, 764, 779, 780, 783, 784], "term-force-mat": [779, 780, 781, 783, 784, 785]}, "lineNotes": {"663": ["term-d4-harm", "cf₁ = ω cg₀ + cg₁ (forward whirl)"], "666": ["term-d4-harm", "cf₄ = −ω cg₀ + cg₁ (backward whirl)"], "669": ["term-d4-harm", "cf₇ = ω cx₁ + cx₂ (forward swirl inertia)"], "746": ["sym-cond", "singular guard: cond(A) ≥ 3e8 raises ValueError"], "756": ["sym-amat", "single LU factorization reused for both RHS"], "761": ["term-d4-extract", "k_xx = π R L_i Σ(p₁ᴰ + p₃ᴰ)"], "783": ["term-d4-extract", "c_xx = −(π R L_i / ω) Σ(p₀ᴰ − p₂ᴰ)"]}},
    "element-assembly": {"file": "ross/seals/labyrinth_seal.py", "badge": "labyrinth_seal.py:1065-1115", "shortBadge": "LabyrinthSeal table", "symbol": "LabyrinthSeal.__init__ (1-D / 2-D table)", "eqLabel": "Sec. 5 · Element Assembly & Parallel Pool", "eqAnchor": "#lab-freq-svg", "summary": "Runs LabyrinthSolver across speeds (parallelized above 4 speeds) or a 2-D (speed, frequency) grid via solve_grid() and packs coefficients into SealElement.", "hunks": [{"label": "LabyrinthSeal.__init__ — solve_frequencies / solve_grid & SealElement", "start": 1065, "focus": [1068, 1070, 1074, 1085, 1094, 1106], "folds": [], "code": "            use_jenny_kanki=use_jenny_kanki,\n            print_results=print_results,\n        )\n\n        coefficients_dict = {}\n        if kwargs.get(\"kxx\") is None:\n            speed = np.atleast_1d(np.asarray(speed, dtype=float))\n            if frequency is None:\n                results = solve_frequencies(\n                    self.solver.solve, speed, parallel_threshold=4\n                )\n                rows = [[r] for r in results]\n            else:\n                frequency = np.atleast_1d(np.asarray(frequency, dtype=float))\n                rows = self.solver.solve_grid(speed, frequency, parallel_threshold=4)\n\n            not_coefficients = (\n                \"pressure\",\n                \"seal_leakage\",\n                \"pert_rcond\",\n                \"pert_condition_number\",\n            )\n            coefficient_names = [c for c in rows[0][0] if c not in not_coefficients]\n\n            if frequency is None:\n                coefficients_dict = {\n                    c: [row[0][c] for row in rows] for c in coefficient_names\n                }\n                self.pert_rcond = [row[0][\"pert_rcond\"] for row in rows]\n                self.pert_condition_number = [\n                    row[0][\"pert_condition_number\"] for row in rows\n                ]\n            else:\n                coefficients_dict = {\n                    c: [[r[c] for r in row] for row in rows] for c in coefficient_names\n                }\n                self.pert_rcond = [[r[\"pert_rcond\"] for r in row] for row in rows]\n                self.pert_condition_number = [\n                    [r[\"pert_condition_number\"] for r in row] for row in rows\n                ]\n\n            self.p = [row[0][\"pressure\"] for row in rows]\n            coefficients_dict[\"seal_leakage\"] = [row[0][\"seal_leakage\"] for row in rows]\n\n        super().__init__(\n            self.n,\n            speed=speed,\n            frequency=frequency,\n            **coefficients_dict,\n            **kwargs,\n        )"}], "lineLinks": {"sym-bigomega": [1067, 1070, 1074], "sym-omega": [1068, 1073, 1074], "sym-mxx": [1106]}, "lineNotes": {"1070": ["sym-bigomega", "1-D synchronous table (parallel above 4 speeds)"], "1074": ["sym-omega", "2-D (speed, frequency) grid via solve_grid()"], "1106": ["sym-mxx", "stores K(ω), C(ω) in SealElement (m_xx = 0)"]}}
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports.CODE_DB = CODE_DB;
    module.exports.SYMBOL_DB = SYMBOL_DB;
    module.exports.TERM_DB = TERM_DB;
  }

  function initAll() {
    initSealAnatomy();
    initClosuresExplorer();
    initRealGasDiagram();
    initControlVolumeExplorer();
    initPressureExplorer();
    initSwirlExplorer();
    initPerturbationExplorer();
    initFrequencyExplorer();
    if (window.RossCodeInspector && document.getElementById("lab-cv-svg")) {
      window.RossCodeInspector.initWalkthroughUI({
        prefix: "lab",
        codeDb: CODE_DB,
        symbolDb: SYMBOL_DB,
        termDb: TERM_DB,
        symbolDrawer: {
          ariaLabel: "LabyrinthSeal symbol and variable reference",
          noteBannerHtml:
            "<strong>Key conventions:</strong> <code>Ω</code> is rotor speed (base flow only) and <code>ω</code> is whirl frequency (perturbation only); <code>γ</code> is specific-heat ratio while <code>γ_co</code> is Vermes carry-over; <code>wᵢ</code> is axial throat velocity while <code>Vᵢ</code> is circumferential swirl; through-flow is isentropic while cavity storage <code>cg₀</code> is isothermal <code>A(∂ρ/∂p)_T</code>.",
          searchPlaceholder:
            "Filter symbol, meaning, or Python variable (e.g. cg0, vnu, r_crit, kxy)…",
          categories: [
            "All",
            "Geometry",
            "Flow & Closures",
            "Gas Model",
            "Perturbation",
            "Coefficients",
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
