/* Interactive SVG figures, animations & live bulk-flow / perturbation solvers for
   docs/theory_and_code/holepattern_seal.md */

(function () {
  // ---------- Shared constants (mirrors ross/seals/holepattern_seal.py) ----------
  const R_AIR = 8314.0 / 28.97;
  const GAMMA_AIR = 1.4;
  const CP_AIR = (GAMMA_AIR / (GAMMA_AIR - 1.0)) * R_AIR;
  const SUTH_B = 1.458e-6;
  const SUTH_S = 110.4;

  const MOODY_COEFF = 1.375e-3;
  const MOODY_ROUGH_SCALE = 1.0e4;
  const MOODY_VISC_SCALE = 5.0e5;
  const DEFAULT_ROTOR_BLASIUS = [0.0586, -0.217];
  const DEFAULT_STATOR_BLASIUS = [0.0785, -0.1101];
  const CHOKED_MZ2_LIMIT = 0.98;

  const BLASIUS_LITERATURE_DATA = [
    {
      label: "Childs & Wade (2004)",
      short: "CW04 (0.20mm)",
      surface: "hole_pattern",
      d: 3.18e-3,
      hd: 3.30e-3,
      gamma: 0.684,
      cr: 0.20e-3,
      ns: 0.0785,
      ms: -0.1101,
    },
    {
      label: "Vannarsdall & Childs (2012)",
      short: "VC12 (large holes)",
      surface: "hole_pattern",
      d: 12.15e-3,
      hd: 1.90e-3,
      gamma: 0.75,
      cr: 0.254e-3,
      ns: 0.0301,
      ms: -0.124,
    },
    {
      label: "Childs & Kim (1985)",
      short: "CK85 (low γ)",
      surface: "hole_pattern",
      d: 2.79e-3,
      hd: 1.00e-3,
      gamma: 0.193,
      cr: 0.527e-3,
      ns: 0.015,
      ms: 0.019,
    },
    {
      label: "D'Souza & Childs (2002) T4",
      short: "DC02 HC (0.25mm)",
      surface: "honeycomb",
      d: 1.57e-3,
      hd: 2.29e-3,
      gamma: 0.84,
      cr: 0.25e-3,
      ns: 0.0776,
      ms: -0.1465,
    },
    {
      label: "D'Souza & Childs (2002) T5",
      short: "DC02 HC (0.38mm)",
      surface: "honeycomb",
      d: 1.57e-3,
      hd: 2.29e-3,
      gamma: 0.84,
      cr: 0.38e-3,
      ns: 0.0973,
      ms: -0.1277,
    },
  ];

  // Measured data points read from Childs & Wade (2004), Figs. 4 & 6
  const CW_MEASURED = {
    fig4: {
      leakage: 0.409,
      crossoverHz: 95,
      kxx: [
        [32.0, 6.20],
        [89.3, 12.33],
        [145.7, 19.19],
        [210.4, 27.13],
        [286.1, 36.18],
      ],
      kxy: [
        [27.9, 21.17],
        [92.9, 16.89],
        [145.0, 13.47],
        [209.7, 10.05],
        [284.0, 8.10],
      ],
      cxx: [
        [28.6, 32.80],
        [91.8, 27.31],
        [145.0, 21.45],
        [210.8, 16.84],
        [285.4, 12.17],
      ],
    },
    fig6: {
      leakage: 0.175,
      crossoverHz: null,
      kxx: [
        [31.9, 13.55],
        [89.5, 24.82],
        [145.0, 32.93],
        [211.4, 39.38],
        [275.8, 43.97],
      ],
      kxy: [],
      cxx: [
        [144.1, 18.64],
        [210.9, 11.36],
        [274.6, 6.94],
      ],
    },
  };

  // Precomputed HEOS methane data for Figure 3 (TabulatedGas sheared table)
  const METHANE_DATA = {
    pCrit: 4.599,
    tCrit: 190.56,
    pSat: [1.0, 1.189, 1.378, 1.568, 1.757, 1.946, 2.135, 2.324, 2.514, 2.703, 2.892, 3.081, 3.27, 3.459, 3.649, 3.838, 4.027, 4.216, 4.405, 4.595],
    tSat: [149.14, 153.02, 156.48, 159.61, 162.49, 165.15, 167.63, 169.95, 172.14, 174.22, 176.19, 178.07, 179.86, 181.58, 183.22, 184.81, 186.32, 187.78, 189.19, 190.53],
    pIso: [1.0, 1.792, 2.583, 3.375, 4.167, 4.958, 5.75, 6.542, 7.333, 8.125, 8.917, 9.708, 10.5, 11.292, 12.083, 12.875, 13.667, 14.458, 15.25, 16.042, 16.833, 17.625, 18.417, 19.208, 20.0],
    tIso: [149.14, 162.99, 175.33, 189.06, 200.58, 210.51, 219.25, 227.06, 234.11, 240.54, 246.45, 251.91, 256.99, 261.74, 266.2, 270.39, 274.35, 278.11, 281.68, 285.08, 288.32, 291.42, 294.4, 297.25, 300.0],
    raised: {
      p: [2.919, 3.632, 4.344, 5.057, 5.769, 6.482, 7.194, 7.907, 8.619, 9.332, 10.044, 10.757, 11.47, 12.182, 12.895, 13.607, 14.32, 15.032, 15.745, 16.457, 17.17, 17.882, 18.595, 19.307, 20.02],
      lo: [176.48, 188.0, 197.92, 206.66, 214.45, 221.49, 227.92, 233.82, 239.29, 244.37, 249.11, 253.57, 257.77, 261.73, 265.49, 269.06, 272.47, 275.71, 278.82, 281.8, 284.66, 287.4, 290.05, 292.6, 295.07],
      hi: [325.0, 336.52, 346.45, 355.18, 362.97, 370.02, 376.44, 382.34, 387.81, 392.89, 397.63, 402.09, 406.29, 410.25, 414.01, 417.58, 420.99, 424.23, 427.34, 430.32, 433.18, 435.92, 438.57, 441.12, 443.59],
      pOut: 1.0,
      pFloor: 2.919,
    },
    safe: {
      p: [9.0, 10.002, 11.004, 12.005, 13.007, 14.009, 15.011, 16.013, 17.015, 18.016, 19.018, 20.02],
      lo: [242.04, 248.84, 255.05, 260.77, 266.07, 271.0, 275.62, 279.95, 284.04, 287.91, 291.58, 295.07],
      hi: [325.0, 331.8, 338.01, 343.73, 349.02, 353.96, 358.57, 362.91, 367.0, 370.87, 374.53, 378.02],
      pOut: 10.0,
      pFloor: 9.0,
    },
  };

  const prefersReducedMotion =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- 1. Literature Blasius estimator (exact mirror of estimate_hole_pattern_blasius) ----------
  function estimateHolePatternBlasius(d, hd, gamma, cr) {
    if (hd <= 0 || gamma <= 0) {
      return {
        ns: DEFAULT_ROTOR_BLASIUS[0],
        ms: DEFAULT_ROTOR_BLASIUS[1],
        status: "Smooth stator (Yamada default)",
        clamped: false,
        exact: false,
      };
    }

    const tableCoords = BLASIUS_LITERATURE_DATA.map((e) => [
      e.gamma,
      Math.log(e.hd / e.d),
      Math.log(e.cr / e.d),
    ]);
    const mins = [0, 1, 2].map((j) => Math.min(...tableCoords.map((r) => r[j])));
    const maxs = [0, 1, 2].map((j) => Math.max(...tableCoords.map((r) => r[j])));
    const spans = [0, 1, 2].map((j) => maxs[j] - mins[j]);

    const query = [gamma, Math.log(hd / d), Math.log(cr / d)];
    const clamped = query.map((v, j) => Math.min(maxs[j], Math.max(mins[j], v)));
    const outFlags = [];
    if (gamma < mins[0] || gamma > maxs[0]) outFlags.push("γ");
    if (query[1] < mins[1] || query[1] > maxs[1]) outFlags.push("h_d/d");
    if (query[2] < mins[2] || query[2] > maxs[2]) outFlags.push("H/d");

    const normTable = tableCoords.map((row) =>
      row.map((v, j) => (v - mins[j]) / spans[j])
    );
    const normQuery = clamped.map((v, j) => (v - mins[j]) / spans[j]);

    const dists = normTable.map((row) =>
      Math.hypot(row[0] - normQuery[0], row[1] - normQuery[1], row[2] - normQuery[2])
    );
    let minIdx = 0;
    for (let i = 1; i < dists.length; i++) {
      if (dists[i] < dists[minIdx]) minIdx = i;
    }

    if (dists[minIdx] <= 1e-12) {
      const e = BLASIUS_LITERATURE_DATA[minIdx];
      return {
        ns: e.ns,
        ms: e.ms,
        status: `Exact match: ${e.short}`,
        clamped: false,
        exact: true,
      };
    }

    const invD2 = dists.map((dist) => 1.0 / (dist * dist));
    const sumW = invD2.reduce((a, b) => a + b, 0);
    const weights = invD2.map((w) => w / sumW);

    const logRe1 = Math.log(1e4);
    const logRe2 = Math.log(1e5);
    let logF1 = 0;
    let logF2 = 0;
    for (let i = 0; i < BLASIUS_LITERATURE_DATA.length; i++) {
      const e = BLASIUS_LITERATURE_DATA[i];
      logF1 += weights[i] * (Math.log(e.ns) + e.ms * logRe1);
      logF2 += weights[i] * (Math.log(e.ns) + e.ms * logRe2);
    }
    const ms = (logF2 - logF1) / (logRe2 - logRe1);
    const ns = Math.exp(logF1 - ms * logRe1);

    return {
      ns,
      ms,
      status:
        outFlags.length > 0
          ? `Clamped (${outFlags.join(", ")}) · UserWarning`
          : "Interpolated (log-f IDW²)",
      clamped: outFlags.length > 0,
      exact: false,
    };
  }

  // ---------- 2. Ideal-gas SutherlandGas + HolePatternFlow (base flow + Heun perturbation) ----------
  function gasPoint(p, T) {
    const rho = p / (R_AIR * T);
    const rho_p = 1.0 / (R_AIR * T);
    const rho_T = -rho / T;
    const h = CP_AIR * T;
    const a2 = GAMMA_AIR * R_AIR * T;
    const mu = (SUTH_B * Math.pow(T, 1.5)) / (SUTH_S + T);
    const mu_T = mu * (1.5 / T - 1.0 / (SUTH_S + T));
    return {
      rho,
      rho_p,
      rho_T,
      h,
      cp: CP_AIR,
      h_p: 0.0,
      a2,
      a: Math.sqrt(a2),
      rho_p_s: 1.0 / a2,
      kappa_s: 1.0 / (rho * a2),
      p_rho: R_AIR * T,
      p_t: rho * R_AIR,
      h_rho: 0.0,
      h_t: CP_AIR,
      mu,
      mu_rho: 0.0,
      mu_t: mu_T,
    };
  }

  function wallShear(params, clearance, rho, mu, u, w, surfaceSpeed) {
    const us = Math.hypot(u, w);
    const wRel = w - surfaceSpeed;
    const ur = Math.hypot(u, wRel);
    let stator = 0.0;
    let rotor = 0.0;

    if (params.frictionModel === "blasius") {
      const [ns, ms] = params.statorBlasius;
      const [nr, mr] = params.rotorBlasius;
      const reScale = (2.0 * rho * clearance) / mu;
      if (us > 0.0) {
        const fs = ns * Math.pow(reScale * us, ms) * params.statorFrictionScale;
        stator = 0.5 * rho * us * fs;
      }
      if (ur > 0.0) {
        const fr = nr * Math.pow(reScale * ur, mr);
        rotor = 0.5 * rho * ur * fr;
      }
    } else {
      const viscous = (MOODY_VISC_SCALE * mu) / (rho * clearance);
      if (us > 0.0) {
        const fs =
          MOODY_COEFF *
          (1.0 + Math.cbrt(MOODY_ROUGH_SCALE * params.statorRelativeRoughness + viscous / us));
        stator = 0.5 * rho * us * fs * params.statorFrictionScale;
      }
      if (ur > 0.0) {
        const fr =
          MOODY_COEFF *
          (1.0 + Math.cbrt(MOODY_ROUGH_SCALE * params.relativeRoughness + viscous / ur));
        rotor = 0.5 * rho * ur * fr;
      }
    }
    return [u * (stator + rotor), w * stator + wRel * rotor, wRel * rotor];
  }

  function brentq(f, a, b, xtol = 1e-12, maxIter = 120) {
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

  // Exact ideal-gas subsonic static state on isentrope carrying massFlux
  function idealIsentropicFluxPressure(massFlux, p0, T0) {
    const g = GAMMA_AIR;
    const gm1 = g - 1.0;
    const prCrit = Math.pow(2.0 / (g + 1.0), g / gm1);
    const pCrit = p0 * prCrit;
    const fluxAt = (p) => {
      const pr = p / p0;
      if (pr >= 1.0 || pr <= 0.0) return 0.0;
      const T = T0 * Math.pow(pr, gm1 / g);
      const rho = p / (R_AIR * T);
      const head = CP_AIR * (T0 - T);
      return head > 0 ? rho * Math.sqrt(2.0 * head) : 0.0;
    };
    const sonicFlux = fluxAt(pCrit);
    if (massFlux > sonicFlux * (1.0 + 1e-12)) return null;
    if (massFlux >= sonicFlux * (1.0 - 1e-12)) {
      const T = T0 * Math.pow(prCrit, gm1 / g);
      return [pCrit, T, Math.sqrt(g * R_AIR * T)];
    }
    const pSol = brentq((p) => fluxAt(p) - massFlux, pCrit, p0, 1e-13 * p0, 100);
    const TSol = T0 * Math.pow(pSol / p0, gm1 / g);
    const uSol = Math.sqrt(Math.max(0.0, 2.0 * CP_AIR * (T0 - TSol)));
    return [pSol, TSol, uSol];
  }

  function solveHolePatternBase(rawParams) {
    const p = Object.assign(
      {
        shaftDiameter: 114.721e-3,
        radialClearance: 0.21085e-3,
        axialLength: 85.7e-3,
        cellDepth: 3.30e-3 * 0.684,
        inletPressure: 70e5,
        outletPressure: 0.49 * 70e5,
        inletTemperature: 292.21,
        rpm: 20200,
        preswirl: 0.598,
        xiIn: 0.1,
        xiEx: 0.5,
        nz: 40,
        frictionModel: "blasius",
        statorBlasius: [0.0784219, -0.110149],
        rotorBlasius: DEFAULT_ROTOR_BLASIUS,
        relativeRoughness: 0.0,
        statorRelativeRoughness: 0.0,
        statorFrictionScale: 1.0,
      },
      rawParams
    );

    const R = 0.5 * p.shaftDiameter;
    const H = p.radialClearance;
    const L = p.axialLength;
    const nz = p.nz;
    const dz = L / nz;
    const half = 0.5 * dz;
    const omegaRot = (p.rpm * 2.0 * Math.PI) / 60.0;
    const surfSpeed = R * omegaRot;
    const area = 2.0 * Math.PI * R * H;
    const pIn = p.inletPressure;
    const pOut = p.outletPressure;
    const tIn = p.inletTemperature;
    const g = GAMMA_AIR;
    const gm1 = g - 1.0;

    function entrance(p2) {
      if (p2 <= 0 || p2 >= pIn) return null;
      const T2 = tIn * Math.pow(p2 / pIn, gm1 / g);
      const rho2 = p2 / (R_AIR * T2);
      const head = CP_AIR * (tIn - T2);
      if (head <= 0) return null;
      const u2 = Math.sqrt(2.0 * head);
      const G = rho2 * u2;
      const p30 = pIn - p.xiIn * 0.5 * rho2 * u2 * u2;
      if (p30 <= 0) return null;
      const found = idealIsentropicFluxPressure(G, p30, tIn);
      if (!found) return null;
      const [p3, T3, u3] = found;
      const w3 = p.preswirl * surfSpeed * (u3 / u2);
      return { G, start: [p3, T3, w3], u3 };
    }

    function exitStagnation(p4, T4, u4) {
      const rho4 = p4 / (R_AIR * T4);
      const T40 = T4 + (0.5 * u4 * u4) / CP_AIR;
      const p40 = p4 * Math.pow(T40 / T4, g / gm1);
      const p50 = p40 - p.xiEx * 0.5 * rho4 * u4 * u4;
      if (p50 <= 0) return null;
      return { rho4, T40, p40, p50 };
    }

    function exitPressure(p4, T4, u4) {
      const st = exitStagnation(p4, T4, u4);
      if (!st) return null;
      const found = idealIsentropicFluxPressure(st.rho4 * u4, st.p50, st.T40);
      return found ? found[0] : null;
    }

    function exitFluxRatio(p4, T4, u4) {
      const st = exitStagnation(p4, T4, u4);
      if (!st) return 10.0;
      const prCrit = Math.pow(2.0 / (g + 1.0), g / gm1);
      const pCrit = st.p50 * prCrit;
      const TCrit = st.T40 * Math.pow(prCrit, gm1 / g);
      const rhoCrit = pCrit / (R_AIR * TCrit);
      const uCrit = Math.sqrt(g * R_AIR * TCrit);
      return (st.rho4 * u4) / (rhoCrit * uCrit);
    }

    function baseRhs(G, pr, Tr, wr) {
      if (!(pr > 0 && Tr > 0)) return null;
      const pt = gasPoint(pr, Tr);
      const u = G / pt.rho;
      const [tx, tt, trt] = wallShear(p, H, pt.rho, pt.mu, u, wr, surfSpeed);
      const u2 = u * u;
      const mach2 = u2 * pt.rho_p_s;
      const dw = -tt / (H * G);
      const heat = (-surfSpeed * trt) / (H * G);
      const a11 = 1.0 - u2 * pt.rho_p;
      const a12 = -u2 * pt.rho_T;
      const a21 = -u2 * pt.rho_p / pt.rho;
      const a22 = pt.cp - u2 * pt.rho_T / pt.rho;
      const b1 = -tx / H;
      const b2 = heat - wr * dw;
      const det = a11 * a22 - a12 * a21;
      const dp = (b1 * a22 - a12 * b2) / det;
      const dT = (a11 * b2 - a21 * b1) / det;
      return [dp, dT, dw, mach2];
    }

    function trial(p2) {
      const ent = entrance(p2);
      if (!ent) return { status: "choked", where: "entrance" };
      const G = ent.G;
      let [pr, Tr, wr] = ent.start;
      const pArr = new Float64Array(nz + 1);
      const tArr = new Float64Array(nz + 1);
      const wArr = new Float64Array(nz + 1);
      pArr[0] = pr;
      tArr[0] = Tr;
      wArr[0] = wr;
      let k1 = baseRhs(G, pr, Tr, wr);
      if (!k1 || k1[3] > CHOKED_MZ2_LIMIT) return { status: "choked", where: "land" };
      for (let iz = 1; iz <= nz; iz++) {
        const k2 = baseRhs(G, pr + half * k1[0], Tr + half * k1[1], wr + half * k1[2]);
        if (!k2 || k2[3] > CHOKED_MZ2_LIMIT) return { status: "choked", where: "land" };
        const k3 = baseRhs(G, pr + half * k2[0], Tr + half * k2[1], wr + half * k2[2]);
        if (!k3 || k3[3] > CHOKED_MZ2_LIMIT) return { status: "choked", where: "land" };
        const k4 = baseRhs(G, pr + dz * k3[0], Tr + dz * k3[1], wr + dz * k3[2]);
        if (!k4 || k4[3] > CHOKED_MZ2_LIMIT) return { status: "choked", where: "land" };
        pr += (dz * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])) / 6.0;
        Tr += (dz * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])) / 6.0;
        wr += (dz * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])) / 6.0;
        k1 = baseRhs(G, pr, Tr, wr);
        if (!k1 || k1[3] > CHOKED_MZ2_LIMIT) return { status: "choked", where: "land" };
        pArr[iz] = pr;
        tArr[iz] = Tr;
        wArr[iz] = wr;
      }
      const rho4 = pArr[nz] / (R_AIR * tArr[nz]);
      const u4 = G / rho4;
      const p5 = exitPressure(pArr[nz], tArr[nz], u4);
      if (p5 === null) return { status: "choked", where: "exit" };
      return {
        status: "ok",
        p2,
        p5,
        G,
        pArr,
        tArr,
        wArr,
        residual: p5 - pOut,
      };
    }

    // Outlet-pressure search (mirrors _HolePatternFlow.base_state)
    let frac = 0.01;
    let high = null;
    let low = null;
    let lowP2 = null;
    let limiting = "choked";
    let trials = 0;

    while (trials < 120) {
      trials++;
      const cand = trial(pIn * (1.0 - frac));
      if (cand.status === "ok" && cand.residual > 0) {
        high = cand;
        break;
      }
      if (cand.status === "ok") {
        low = cand;
        lowP2 = null;
      } else {
        low = null;
        lowP2 = pIn * (1.0 - frac);
        limiting = cand.where || "choked";
      }
      frac /= 10.0;
      if (frac < 1e-8) break;
    }

    if (high && low === null && lowP2 === null) {
      while (low === null && trials < 120) {
        trials++;
        frac = Math.min(frac * 2.0, 0.999);
        const cand = trial(pIn * (1.0 - frac));
        if (cand.status !== "ok") {
          lowP2 = pIn * (1.0 - frac);
          limiting = cand.where || "choked";
          break;
        }
        if (cand.residual > 0) {
          high = cand;
          if (frac >= 0.999) break;
        } else {
          low = cand;
        }
      }
    }

    let choked = false;
    let sol = null;
    while (high && low === null && lowP2 !== null && trials < 160) {
      const mid = 0.5 * (high.p2 + lowP2);
      if (high.p2 - lowP2 <= 1e-12 * pIn || !(lowP2 < mid && mid < high.p2)) {
        choked = true;
        sol = high;
        break;
      }
      trials++;
      const cand = trial(mid);
      if (cand.status !== "ok") {
        lowP2 = mid;
        limiting = cand.where || "choked";
      } else if (cand.residual > 0) {
        high = cand;
      } else {
        low = cand;
      }
    }

    if (!sol && high && low) {
      let lastSol = high;
      brentq(
        (p2v) => {
          trials++;
          const c = trial(p2v);
          if (c.status === "ok") {
            lastSol = c;
            return c.residual;
          }
          return -1e9;
        },
        low.p2,
        high.p2,
        1e-11 * pIn,
        80
      );
      sol = lastSol;
    }
    if (!sol) sol = high || trial(pIn * 0.99);

    const z = new Float64Array(nz + 1);
    const rho = new Float64Array(nz + 1);
    const u = new Float64Array(nz + 1);
    const mach = new Float64Array(nz + 1);
    for (let i = 0; i <= nz; i++) {
      z[i] = i * dz;
      const pt = gasPoint(sol.pArr[i], sol.tArr[i]);
      rho[i] = pt.rho;
      u[i] = sol.G / pt.rho;
      mach[i] = u[i] / pt.a;
    }

    return {
      params: p,
      R,
      H,
      L,
      dz,
      nz,
      omegaRot,
      surfSpeed,
      massFlux: sol.G,
      leakage: sol.G * area,
      z,
      p: sol.pArr,
      T: sol.tArr,
      w: sol.wArr,
      rho,
      u,
      mach,
      p2: sol.p2,
      p5: sol.p5,
      choked,
      chokeLocation: choked ? limiting : null,
      trials,
      entrance,
      exitPressure,
      exitFluxRatio,
    };
  }

  // ---------- 3. Linear 4x4 solver (Gaussian elimination with partial pivoting) ----------
  function solve4x4(A, b) {
    const M = [
      [A[0][0], A[0][1], A[0][2], A[0][3], b[0]],
      [A[1][0], A[1][1], A[1][2], A[1][3], b[1]],
      [A[2][0], A[2][1], A[2][2], A[2][3], b[2]],
      [A[3][0], A[3][1], A[3][2], A[3][3], b[3]],
    ];
    for (let col = 0; col < 4; col++) {
      let piv = col;
      let maxV = Math.abs(M[col][col]);
      for (let r = col + 1; r < 4; r++) {
        const av = Math.abs(M[r][col]);
        if (av > maxV) {
          maxV = av;
          piv = r;
        }
      }
      if (maxV < 1e-30) return [NaN, NaN, NaN, NaN];
      if (piv !== col) {
        const tmp = M[col];
        M[col] = M[piv];
        M[piv] = tmp;
      }
      const diag = M[col][col];
      for (let r = col + 1; r < 4; r++) {
        const fac = M[r][col] / diag;
        for (let c = col; c < 5; c++) M[r][c] -= fac * M[col][c];
      }
    }
    const x = [0, 0, 0, 0];
    for (let r = 3; r >= 0; r--) {
      let s = M[r][4];
      for (let c = r + 1; c < 4; c++) s -= M[r][c] * x[c];
      x[r] = s / M[r][r];
    }
    return x;
  }

  // Invert a 4x4 matrix once per station so all frequencies & marches only do mat-vec!
  function invert4x4(A) {
    const inv = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (let col = 0; col < 4; col++) {
      const e = [0, 0, 0, 0];
      e[col] = 1;
      const sol = solve4x4(A, e);
      for (let r = 0; r < 4; r++) inv[r][col] = sol[r];
    }
    return inv;
  }

  // ---------- 4. First-order Heun perturbation solver (mirrors _HolePatternFlow.forces) ----------
  function solveHolePatternCoefficients(base, freqHzList) {
    const p = base.params;
    const nz = base.nz;
    const dz = base.dz;
    const h0 = base.H;
    const rad = base.R;
    const depth = p.cellDepth;
    const surfSpeed = base.surfSpeed;
    const piRad = Math.PI * rad;

    const i_t = [1, 0, 3, 2];
    const i_th = [2, 3, 0, 1];
    const sgn_t = [-1, 1, -1, 1];
    const sgn_th = [-1, -1, 1, 1];

    // Precompute station tables, shear derivatives, and inverse cof[i]
    const pts = new Array(nz + 1);
    const total0 = new Float64Array(nz + 1);
    const cell = new Float64Array(nz + 1);
    const dH = new Array(nz + 1);
    const dRho = new Array(nz + 1);
    const dMu = new Array(nz + 1);
    const dU = new Array(nz + 1);
    const dW = new Array(nz + 1);
    const cofInv = new Array(nz + 1);

    for (let i = 0; i <= nz; i++) {
      const pt = gasPoint(base.p[i], base.T[i]);
      pts[i] = pt;
      const u = base.u[i];
      const w = base.w[i];
      const rho = base.rho[i];
      total0[i] = pt.h + 0.5 * (u * u + w * w);
      cell[i] = depth * pt.kappa_s;

      const args = [h0, rho, pt.mu, u, w];
      const derivArr = [];
      for (let k = 0; k < 5; k++) {
        const scale = k === 4 ? Math.max(Math.abs(w), Math.abs(u), Math.abs(surfSpeed)) : Math.abs(args[k]);
        const step = 1e-6 * scale;
        const ap = args.slice();
        const am = args.slice();
        ap[k] += step;
        am[k] -= step;
        const sp = wallShear(p, ap[0], ap[1], ap[2], ap[3], ap[4], surfSpeed);
        const sm = wallShear(p, am[0], am[1], am[2], am[3], am[4], surfSpeed);
        derivArr.push([(sp[0] - sm[0]) / (2 * step), (sp[1] - sm[1]) / (2 * step), (sp[2] - sm[2]) / (2 * step)]);
      }
      dH[i] = derivArr[0];
      dRho[i] = derivArr[1];
      dMu[i] = derivArr[2];
      dU[i] = derivArr[3];
      dW[i] = derivArr[4];

      const cof = [
        [u * h0, 0, rho * h0, 0],
        [0, h0 * rho * u * pt.h_t, h0 * rho * u * u, h0 * rho * u * w],
        [h0 * pt.p_rho, h0 * pt.p_t, h0 * rho * u, 0],
        [0, 0, 0, h0 * rho * u],
      ];
      cofInv[i] = invert4x4(cof);
    }

    // Linearised boundary relations (mirrors _boundary_relations)
    const stepEnt = 1e-5 * (p.inletPressure - base.p2);
    const ea = base.entrance(base.p2 + stepEnt);
    const eb = base.entrance(base.p2 - stepEnt);
    const rhoA = ea.start[0] / (R_AIR * ea.start[1]);
    const rhoB = eb.start[0] / (R_AIR * eb.start[1]);
    const duEnt = ea.u3 - eb.u3;
    const entVec = [
      (rhoA - rhoB) / duEnt,
      (ea.start[1] - eb.start[1]) / duEnt,
      1.0,
      (ea.start[2] - eb.start[2]) / duEnt,
    ];

    const p4 = base.p[nz];
    const T4 = base.T[nz];
    const u4 = base.u[nz];
    const pt4 = pts[nz];
    const dp4 = 1e-6 * p4;
    const dT4 = 1e-6 * T4;
    const du4 = 1e-6 * u4;

    function buildExitRow(measure) {
      const vals = [
        measure(p4 + dp4, T4, u4),
        measure(p4 - dp4, T4, u4),
        measure(p4, T4 + dT4, u4),
        measure(p4, T4 - dT4, u4),
        measure(p4, T4, u4 + du4),
        measure(p4, T4, u4 - du4),
      ];
      if (vals.some((v) => v === null || !Number.isFinite(v))) return null;
      const mp = (vals[0] - vals[1]) / (2 * dp4);
      const mt = (vals[2] - vals[3]) / (2 * dT4);
      const mu = (vals[4] - vals[5]) / (2 * du4);
      return [mp * pt4.p_rho, mp * pt4.p_t + mt, mu];
    }

    let exitRow;
    if (base.choked && base.chokeLocation !== "exit") {
      exitRow = buildExitRow((pv, Tv, uv) => uv / Math.sqrt(GAMMA_AIR * R_AIR * Tv));
    } else {
      exitRow = base.choked ? null : buildExitRow((pv, Tv, uv) => base.exitPressure(pv, Tv, uv));
      if (!exitRow) {
        exitRow = buildExitRow((pv, Tv, uv) => base.exitFluxRatio(pv, Tv, uv));
      }
    }

    // Precompute axial station differences
    const grads = new Array(nz);
    for (let iz = 1; iz <= nz; iz++) {
      const o = iz - 1;
      const n = iz;
      grads[o] = {
        up: (base.u[n] - base.u[o]) / dz,
        wp: (base.w[n] - base.w[o]) / dz,
        rhop: (base.rho[n] - base.rho[o]) / dz,
        pp: (base.p[n] - base.p[o]) / dz,
        dp_rho: (pts[n].p_rho - pts[o].p_rho) / dz,
        dp_t: (pts[n].p_t - pts[o].p_t) / dz,
        dflux: (base.rho[n] * base.u[n] - base.rho[o] * base.u[o]) / dz,
        htp: (total0[n] - total0[o]) / dz,
      };
    }

    function marchOne(omegaWhirl, hc, startState) {
      // state: 4 vars x 4 components = Float64Array(16) -> var*4 + comp
      const st = Float64Array.from(startState);
      const sOld = new Float64Array(16);
      const sPred = new Float64Array(16);
      const sNew = new Float64Array(16);
      const force = [0, 0, 0, 0];

      function integrand(i, s, mult) {
        const pt = pts[i];
        const dh = dH[i][2], dr = dRho[i][2], dm = dMu[i][2], du = dU[i][2], dw = dW[i][2];
        const tr0 = dm * pt.mu_t * s[4] + dr * s[0] + du * s[8] + dw * s[12] + dh * hc[0];
        const tr1 = dm * pt.mu_t * s[5] + dr * s[1] + du * s[9] + dw * s[13] + dh * hc[1];
        const tr2 = dm * pt.mu_t * s[6] + dr * s[2] + du * s[10] + dw * s[14] + dh * hc[2];
        const tr3 = dm * pt.mu_t * s[7] + dr * s[3] + du * s[11] + dw * s[15] + dh * hc[3];
        const p10 = pt.p_rho * s[0] + pt.p_t * s[4];
        const p11 = pt.p_rho * s[1] + pt.p_t * s[5];
        const p12 = pt.p_rho * s[2] + pt.p_t * s[6];
        const p13 = pt.p_rho * s[3] + pt.p_t * s[7];
        const sc = piRad * mult;
        force[0] += sc * (-tr0 - p12);
        force[1] += sc * (-tr1 - p13);
        force[2] += sc * (tr2 - p10);
        force[3] += sc * (tr3 - p11);
      }

      function deriv(i, s, gr, out) {
        const pt = pts[i];
        const rho = base.rho[i];
        const u = base.u[i];
        const w = base.w[i];
        const inv = cofInv[i];
        const cCell = cell[i];

        const p1 = [
          pt.p_rho * s[0] + pt.p_t * s[4],
          pt.p_rho * s[1] + pt.p_t * s[5],
          pt.p_rho * s[2] + pt.p_t * s[6],
          pt.p_rho * s[3] + pt.p_t * s[7],
        ];
        const htTime = [
          hc[0] + cCell * p1[0],
          hc[1] + cCell * p1[1],
          hc[2] + cCell * p1[2],
          hc[3] + cCell * p1[3],
        ];
        const tot1 = [
          pt.h_t * s[4] + u * s[8] + w * s[12],
          pt.h_t * s[5] + u * s[9] + w * s[13],
          pt.h_t * s[6] + u * s[10] + w * s[14],
          pt.h_t * s[7] + u * s[11] + w * s[15],
        ];

        for (let c = 0; c < 4; c++) {
          const ct = i_t[c];
          const cth = i_th[c];
          const stS = sgn_t[c];
          const sthS = sgn_th[c];
          const r1c = s[c];
          const t1c = s[4 + c];
          const u1c = s[8 + c];
          const w1c = s[12 + c];
          const hcc = hc[c];
          const mu1c = pt.mu_t * t1c;

          const trc =
            dMu[i][2] * mu1c + dRho[i][2] * r1c + dU[i][2] * u1c + dW[i][2] * w1c + dH[i][2] * hcc;
          const fxFric =
            dMu[i][0] * mu1c + dRho[i][0] * r1c + dU[i][0] * u1c + dW[i][0] * w1c + dH[i][0] * hcc;
          const ftFric =
            dMu[i][1] * mu1c + dRho[i][1] * r1c + dU[i][1] * u1c + dW[i][1] * w1c + dH[i][1] * hcc;

          const rhs0 = -(
            stS * omegaWhirl * (rho * htTime[ct] + h0 * s[ct]) +
            sthS * ((w * h0 / rad) * s[cth] + (rho * h0 / rad) * s[12 + cth] + (rho * w / rad) * hc[cth]) +
            gr.up * h0 * r1c +
            gr.rhop * h0 * u1c +
            gr.dflux * hcc
          );

          const rhs1 = -(
            h0 * rho * u * (gr.up * u1c + gr.wp * w1c) +
            rho * h0 * (stS * omegaWhirl * tot1[ct] + sthS * (w / rad) * tot1[cth]) +
            gr.htp * (h0 * u * r1c + rho * h0 * u1c + rho * u * hcc) -
            h0 * stS * omegaWhirl * p1[ct] +
            surfSpeed * trc
          );

          const rhs2 =
            -(
              stS * omegaWhirl * rho * h0 * s[8 + ct] +
              sthS * (rho * w * h0 / rad) * s[8 + cth] +
              h0 * u * gr.up * r1c +
              h0 * rho * gr.up * u1c +
              rho * u * gr.up * hcc
            ) -
            h0 * gr.dp_rho * r1c -
            h0 * gr.dp_t * t1c -
            gr.pp * hcc -
            fxFric;

          const rhs3 =
            -(
              stS * omegaWhirl * rho * h0 * s[12 + ct] +
              sthS * (rho * w * h0 / rad) * s[12 + cth] +
              h0 * u * gr.wp * r1c +
              h0 * rho * gr.wp * u1c +
              rho * u * gr.wp * hcc
            ) -
            (h0 / rad) * sthS * p1[cth] -
            ftFric;

          out[c] = inv[0][0] * rhs0 + inv[0][1] * rhs1 + inv[0][2] * rhs2 + inv[0][3] * rhs3;
          out[4 + c] = inv[1][0] * rhs0 + inv[1][1] * rhs1 + inv[1][2] * rhs2 + inv[1][3] * rhs3;
          out[8 + c] = inv[2][0] * rhs0 + inv[2][1] * rhs1 + inv[2][2] * rhs2 + inv[2][3] * rhs3;
          out[12 + c] = inv[3][0] * rhs0 + inv[3][1] * rhs1 + inv[3][2] * rhs2 + inv[3][3] * rhs3;
        }
      }

      integrand(0, st, 0.5);
      for (let iz = 1; iz <= nz; iz++) {
        const o = iz - 1;
        const gr = grads[o];
        deriv(o, st, gr, sOld);
        for (let k = 0; k < 16; k++) sPred[k] = st[k] + dz * sOld[k];
        deriv(iz, sPred, gr, sNew);
        for (let k = 0; k < 16; k++) st[k] += 0.5 * dz * (sOld[k] + sNew[k]);
        integrand(iz, st, iz === nz ? 0.5 : 1.0);
      }
      for (let k = 0; k < 4; k++) force[k] *= dz;
      return { force, final: st };
    }

    const kxx = [];
    const kxy = [];
    const cxx = [];
    const cxy = [];
    const ceff = [];
    const hcForced = [0, 0, 0, -1];
    const hcFree = [0, 0, 0, 0];
    const zeroStart = new Float64Array(16);

    for (let fi = 0; fi < freqHzList.length; fi++) {
      const fHz = freqHzList[fi];
      const omegaW = Math.max(1e-6, 2.0 * Math.PI * fHz);
      const forced = marchOne(omegaW, hcForced, zeroStart);
      const m0 = [0, 0, 0, 0];
      for (let c = 0; c < 4; c++) {
        m0[c] = exitRow[0] * forced.final[c] + exitRow[1] * forced.final[4 + c] + exitRow[2] * forced.final[8 + c];
      }

      const mFreeT = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ];
      const fFree = [];
      for (let comp = 0; comp < 4; comp++) {
        const st0 = new Float64Array(16);
        st0[comp] = entVec[0];
        st0[4 + comp] = entVec[1];
        st0[8 + comp] = entVec[2];
        st0[12 + comp] = entVec[3];
        const freeRes = marchOne(omegaW, hcFree, st0);
        fFree.push(freeRes.force);
        for (let c = 0; c < 4; c++) {
          mFreeT[c][comp] =
            exitRow[0] * freeRes.final[c] + exitRow[1] * freeRes.final[4 + c] + exitRow[2] * freeRes.final[8 + c];
        }
      }

      const amp = solve4x4(mFreeT, [-m0[0], -m0[1], -m0[2], -m0[3]]);
      const fTot = [forced.force[0], forced.force[1], forced.force[2], forced.force[3]];
      for (let comp = 0; comp < 4; comp++) {
        for (let j = 0; j < 4; j++) fTot[j] += amp[comp] * fFree[comp][j];
      }

      const kd = -fTot[1];
      const kc = fTot[3];
      const cd = fTot[0] / omegaW;
      const cc = -fTot[2] / omegaW;
      kxx.push(kd);
      kxy.push(kc);
      cxx.push(cd);
      cxy.push(cc);
      ceff.push(cd - kc / omegaW);
    }

    return { freqHz: freqHzList, kxx, kxy, cxx, cxy, ceff };
  }

  // Expose solver for optional Node verification when loaded outside browser
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      estimateHolePatternBlasius,
      solveHolePatternBase,
      solveHolePatternCoefficients,
    };
    return;
  }

  // =========================================================================
  // Figure 1 · Interactive Hole-Pattern Seal Anatomy & Cell-Breathing Animation
  // =========================================================================
  function initAnatomy() {
    const svg = document.getElementById("hp-anatomy-svg");
    if (!svg) return;

    const modeBtns = document.querySelectorAll(".seg-btn[data-hp-mode]");
    const playBtn = document.getElementById("hp-anat-play");
    const sDepth = document.getElementById("hp-anat-hd");
    const sGamma = document.getElementById("hp-anat-gamma");
    const sCr = document.getElementById("hp-anat-cr");

    let mode = "whirl";
    let playing = !prefersReducedMotion;
    let phase = 0;
    let lastTs = null;
    let rafId = null;

    function updatePlayBtn() {
      if (!playBtn) return;
      playBtn.textContent = playing ? "⏸ Pause" : "▶ Animate";
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    }

    function render(tPhase) {
      const hdMm = parseFloat(sDepth.value);
      const gamma = parseFloat(sGamma.value);
      const crMm = parseFloat(sCr.value);
      const dMm = 3.18;

      document.getElementById("hp-anat-hd-val").textContent = hdMm.toFixed(2) + " mm";
      document.getElementById("hp-anat-gamma-val").textContent = gamma.toFixed(2);
      document.getElementById("hp-anat-cr-val").textContent = crMm.toFixed(2) + " mm";

      const cellDepthMm = hdMm * gamma;
      const areaMm2 = Math.PI * 114.721 * crMm;
      const est = estimateHolePatternBlasius(dMm * 1e-3, hdMm * 1e-3, gamma, crMm * 1e-3);

      document.getElementById("hp-anat-cd").textContent = cellDepthMm.toFixed(2) + " mm";
      document.getElementById("hp-anat-area").textContent = areaMm2.toFixed(1) + " mm²";
      document.getElementById("hp-anat-nsms").textContent = `(${est.ns.toFixed(4)}, ${est.ms.toFixed(4)})`;
      document.getElementById("hp-anat-role").textContent =
        mode === "steady" ? "High friction fₛ (no net flux)" : "Acoustic storage H_d·κₛ·∂ₜp₁";

      // Geometry layout
      const clearPx = 22 + ((crMm - 0.1) / 0.3) * 18;
      const holeDepthPx = Math.max(4, (hdMm / 4.5) * 56);
      const holeWidthPx = 22 + gamma * 28;
      const yStatorFace = 128;
      const yRotorBase = yStatorFace + clearPx;
      const whirlShift = mode === "whirl" ? Math.sin(tPhase) * (clearPx * 0.34) : 0;
      const yRotor = yRotorBase + whirlShift;

      // Pressure perturbation lags minimum clearance slightly due to cell storage
      const pWave = mode === "whirl" ? -Math.sin(tPhase - 0.55) : 0;
      const breathRate = mode === "whirl" ? -Math.cos(tPhase - 0.55) : 0;

      const holeCenters = [150, 232, 314, 396, 478];

      let html = `
        <defs>
          <marker id="hp-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" />
          </marker>
          <marker id="hp-arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-orange)" />
          </marker>
          <marker id="hp-arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-cyan)" />
          </marker>
          <marker id="hp-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-red)" />
          </marker>
          <marker id="hp-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-muted)" />
          </marker>
        </defs>`;

      // Left section title
      html += `<text x="96" y="20" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">AXIAL SECTION · CONTROL VOLUME (CLEARANCE H) + BLIND STATOR HOLES</text>`;

      // Stator outer casing block (top y=36 .. yStatorFace)
      html += `<rect x="96" y="36" width="436" height="${yStatorFace - 36}" rx="3" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.5" />`;
      html += `<text x="108" y="54" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">HOLE-PATTERN STATOR (stationary, fₛ = nₛ Reₛᵐˢ)</text>`;

      // Blind stator holes carved upward from yStatorFace
      holeCenters.forEach((hx, idx) => {
        const hw = holeWidthPx;
        const x0 = hx - hw / 2;
        const yTop = yStatorFace - holeDepthPx;

        // Pressure fill inside cell during whirl
        let fillAttr = `fill="var(--surface-card)"`;
        if (mode === "whirl" && hdMm > 0.05) {
          const localP = pWave * (0.7 + 0.3 * Math.cos((idx - 2) * 0.55));
          const alpha = Math.min(0.45, Math.abs(localP) * 0.42).toFixed(2);
          fillAttr =
            localP >= 0
              ? `fill="var(--plot-orange)" fill-opacity="${alpha}"`
              : `fill="var(--plot-cyan)" fill-opacity="${alpha}"`;
        }
        html += `<rect x="${x0.toFixed(1)}" y="${yTop.toFixed(1)}" width="${hw.toFixed(1)}" height="${(holeDepthPx + 1).toFixed(1)}" ${fillAttr} stroke="var(--border-strong)" stroke-width="1.4" />`;
        // Open mouth erasing bottom border of hole
        html += `<line x1="${(x0 + 1).toFixed(1)}" y1="${yStatorFace}" x2="${(x0 + hw - 1).toFixed(1)}" y2="${yStatorFace}" stroke="var(--surface-card)" stroke-width="2.4" />`;

        if (hdMm > 0.35 && gamma > 0.1) {
          if (mode === "steady") {
            // Trapped vortex inside hole
            const vr = Math.min(holeDepthPx * 0.32, hw * 0.28, 13);
            const vy = yStatorFace - holeDepthPx * 0.48;
            const rotDeg = ((tPhase * 55) % 360).toFixed(1);
            html += `<g transform="rotate(${rotDeg} ${hx.toFixed(1)} ${vy.toFixed(1)})">
              <path d="M ${(hx - vr).toFixed(1)} ${vy.toFixed(1)} A ${vr.toFixed(1)} ${vr.toFixed(1)} 0 1 1 ${(hx - vr * 0.4).toFixed(1)} ${(vy + vr * 0.85).toFixed(1)}" fill="none" stroke="var(--plot-cyan)" stroke-width="1.3" stroke-dasharray="3 2" />
            </g>`;
          } else {
            // Acoustic breathing arrows in/out of blind hole
            const localBreath = breathRate * (0.75 + 0.25 * Math.cos((idx - 2) * 0.5));
            const arrowLen = Math.min(holeDepthPx * 0.65, 22) * Math.abs(localBreath);
            if (arrowLen > 3.5) {
              const yA = localBreath > 0 ? yStatorFace + 2 : yStatorFace - arrowLen - 4;
              const yB = localBreath > 0 ? yStatorFace - arrowLen - 2 : yStatorFace + 4;
              const col = localBreath > 0 ? "var(--plot-orange)" : "var(--plot-cyan)";
              const mk = localBreath > 0 ? "url(#hp-arr-orange)" : "url(#hp-arr-cyan)";
              html += `<line x1="${hx.toFixed(1)}" y1="${yA.toFixed(1)}" x2="${hx.toFixed(1)}" y2="${yB.toFixed(1)}" stroke="${col}" stroke-width="2" marker-end="${mk}" />`;
            }
          }
        }
      });

      // Annular clearance channel fill (tinted by local perturbation pressure in whirl mode)
      const clearH = Math.max(8, yRotor - yStatorFace);
      if (mode === "whirl") {
        const cAlpha = Math.min(0.28, Math.abs(pWave) * 0.25).toFixed(2);
        const cFill = pWave >= 0 ? "var(--plot-orange)" : "var(--plot-cyan)";
        html += `<rect x="96" y="${yStatorFace}" width="436" height="${clearH.toFixed(1)}" fill="${cFill}" fill-opacity="${cAlpha}" />`;
      } else {
        html += `<rect x="96" y="${yStatorFace}" width="436" height="${clearH.toFixed(1)}" fill="var(--plot-blue)" fill-opacity="0.06" />`;
      }

      // Animated axial through-flow streamlines
      const yMid = yStatorFace + 0.5 * clearH;
      const dashOff = (-(tPhase * 24) % 28).toFixed(1);
      html += `<line x1="90" y1="${yMid.toFixed(1)}" x2="554" y2="${yMid.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="2.2" stroke-dasharray="10 6" stroke-dashoffset="${dashOff}" marker-end="url(#hp-arr-orange)" />`;

      // Smooth spinning rotor shaft
      html += `<rect x="96" y="${yRotor.toFixed(1)}" width="436" height="44" rx="3" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.6" />`;
      html += `<text x="112" y="${(yRotor + 26).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11" font-weight="600">SMOOTH SPINNING ROTOR (R, ω, Yamada fᵣ)</text>`;

      // Whirl displacement arrow on rotor
      if (mode === "whirl") {
        const yRef = yRotorBase + 22;
        html += `<line x1="518" y1="${yRef.toFixed(1)}" x2="518" y2="${(yRotor + 22).toFixed(1)}" stroke="var(--plot-red)" stroke-width="2.2" />`;
        html += `<circle cx="518" cy="${(yRotor + 22).toFixed(1)}" r="3.5" fill="var(--plot-red)" />`;
        html += `<text x="540" y="${(yRotor + 25).toFixed(1)}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">h₁(t)</text>`;
      }

      // Dimension callouts: H, h_d
      html += `<line x1="82" y1="${yStatorFace}" x2="82" y2="${yRotor.toFixed(1)}" stroke="var(--plot-red)" stroke-width="1.5" />`;
      html += `<text x="74" y="${(yMid + 4).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">H</text>`;

      if (hdMm > 0.3) {
        const hx0 = holeCenters[0];
        const xDim = hx0 - holeWidthPx / 2 - 8;
        html += `<line x1="${xDim.toFixed(1)}" y1="${(yStatorFace - holeDepthPx).toFixed(1)}" x2="${xDim.toFixed(1)}" y2="${yStatorFace}" stroke="var(--text-muted)" stroke-width="1.1" />`;
        html += `<text x="${(xDim - 4).toFixed(1)}" y="${(yStatorFace - holeDepthPx * 0.45).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">h_d</text>`;
      }

      // Inlet labels (cleanly positioned above the clearance line with zero overlap)
      html += `<text x="8" y="84" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">INLET</text>`;
      html += `<text x="8" y="98" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">p_in → p₂ → p₃</text>`;
      html += `<text x="8" y="111" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9">loss ξᵢ, w₃</text>`;

      // Right mini-panel: Unfolded Stator Hole Pattern (shows hole_area_ratio gamma)
      const px = 582, py = 36, pw = 162, ph = 186;
      html += `<defs><clipPath id="hp-pat-clip"><rect x="${px + 1}" y="${py + 1}" width="${pw - 2}" height="${ph - 2}" rx="3" /></clipPath></defs>`;
      html += `<text x="${px}" y="20" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10" font-weight="600">STATOR PATTERN (γ = ${gamma.toFixed(2)})</text>`;
      html += `<rect x="${px}" y="${py}" width="${pw}" height="${ph}" rx="4" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.4" />`;

      // Hexagonal staggered array of holes scaled to match visual area ratio gamma
      const cols = 4;
      const rows = 5;
      const cellW = pw / cols;
      const cellH = ph / rows;
      const rMax = Math.min(cellW, cellH) * 0.44;
      const rHole = Math.min(rMax, Math.sqrt((gamma * cellW * cellH) / Math.PI));

      html += `<g clip-path="url(#hp-pat-clip)">`;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const cx = px + (c + 0.5) * cellW + (r % 2 === 1 ? 0.16 * cellW : -0.16 * cellW);
          const cy = py + (r + 0.5) * cellH;
          if (rHole > 1.2) {
            const pFill =
              mode === "whirl" && hdMm > 0.05
                ? pWave >= 0
                  ? `fill="var(--plot-orange)" fill-opacity="${Math.min(0.45, Math.abs(pWave) * 0.4).toFixed(2)}"`
                  : `fill="var(--plot-cyan)" fill-opacity="${Math.min(0.45, Math.abs(pWave) * 0.4).toFixed(2)}"`
                : `fill="var(--surface-card)"`;
            html += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rHole.toFixed(1)}" ${pFill} stroke="var(--border-strong)" stroke-width="1.2" />`;
          }
        }
      }
      html += `</g>`;
      html += `<text x="${(px + pw / 2).toFixed(1)}" y="${py + ph + 16}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">H_d = γ · h_d = ${cellDepthMm.toFixed(2)} mm</text>`;

      // Bottom station sequence strip
      html += `<text x="314" y="254" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">Station indexing: p_in → p₂ (isentropic accel.) → p₃=p[0] … p[nz]=p₄ (RK4 land) → p₅ (exit loss ξₑ)</text>`;

      svg.innerHTML = html;
    }

    function tick(ts) {
      if (!playing) {
        rafId = null;
        return;
      }
      if (lastTs !== null) {
        const dt = Math.min(0.05, (ts - lastTs) / 1000);
        phase = (phase + dt * 2.4) % (2 * Math.PI);
      }
      lastTs = ts;
      render(phase);
      rafId = window.requestAnimationFrame(tick);
    }

    function startLoop() {
      if (playing && !rafId) {
        lastTs = null;
        rafId = window.requestAnimationFrame(tick);
      }
    }

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        modeBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        mode = btn.dataset.hpMode;
        render(phase);
      });
    });

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        playing = !playing;
        updatePlayBtn();
        if (playing) startLoop();
        else render(phase);
      });
    }

    [sDepth, sGamma, sCr].forEach((el) => el.addEventListener("input", () => render(phase)));
    updatePlayBtn();
    render(phase);
    startLoop();
  }

  // =========================================================================
  // Figure 2 · Wall Friction Law (Blasius vs Moody) & Literature Lookup Explorer
  // =========================================================================
  function initFrictionExplorer() {
    const svg = document.getElementById("hp-fric-svg");
    if (!svg) return;

    const sD = document.getElementById("hp-f-d");
    const sHd = document.getElementById("hp-f-hd");
    const sGam = document.getElementById("hp-f-gamma");
    const sCr = document.getElementById("hp-f-cr");
    const sScale = document.getElementById("hp-f-scale");
    const sMoodyR = document.getElementById("hp-f-er");
    const presetBtns = document.querySelectorAll(".preset-btn[data-fpreset]");

    const presets = {
      cw020: { d: 3.18, hd: 3.30, gamma: 0.684, cr: 0.20, scale: 1.0, er: 0.0 },
      cw010: { d: 3.18, hd: 3.30, gamma: 0.684, cr: 0.10, scale: 1.0, er: 0.0 },
      vc12: { d: 12.15, hd: 1.90, gamma: 0.75, cr: 0.254, scale: 1.0, er: 0.0 },
      hc025: { d: 1.57, hd: 2.29, gamma: 0.84, cr: 0.25, scale: 1.0, er: 0.0 },
      smooth: { d: 3.18, hd: 0.0, gamma: 0.0, cr: 0.20, scale: 1.0, er: 0.0 },
    };

    function render() {
      const d = parseFloat(sD.value);
      const hd = parseFloat(sHd.value);
      const gamma = parseFloat(sGam.value);
      const cr = parseFloat(sCr.value);
      const alphaS = parseFloat(sScale.value);
      const esOverH = parseFloat(sMoodyR.value);

      document.getElementById("hp-f-d-val").textContent = d.toFixed(2) + " mm";
      document.getElementById("hp-f-hd-val").textContent = hd.toFixed(2) + " mm";
      document.getElementById("hp-f-gamma-val").textContent = gamma.toFixed(3);
      document.getElementById("hp-f-cr-val").textContent = cr.toFixed(3) + " mm";
      document.getElementById("hp-f-scale-val").textContent = alphaS.toFixed(2) + "×";
      document.getElementById("hp-f-er-val").textContent = esOverH.toFixed(3);

      const est = estimateHolePatternBlasius(d * 1e-3, hd * 1e-3, gamma, cr * 1e-3);
      const nsEff = est.ns * alphaS;
      const ms = est.ms;
      const f1e4 = nsEff * Math.pow(1e4, ms);
      const f1e5 = nsEff * Math.pow(1e5, ms);

      document.getElementById("hp-f-ns").textContent = nsEff.toFixed(4);
      document.getElementById("hp-f-ms").textContent = ms.toFixed(4);
      document.getElementById("hp-f-f45").textContent = `${f1e4.toFixed(4)} → ${f1e5.toFixed(4)}`;
      document.getElementById("hp-f-status").textContent = est.status;

      // Log-log plot: Re in [4e3, 4e5], f in [0.002, 0.06]
      const W = 760, H = 268;
      const pad = { l: 64, r: 175, t: 26, b: 40 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const logReMin = Math.log10(4e3), logReMax = Math.log10(4e5);
      const logFMin = Math.log10(0.002), logFMax = Math.log10(0.06);
      const sx = (re) => pad.l + ((Math.log10(re) - logReMin) / (logReMax - logReMin)) * pw;
      const sy = (f) => {
        const lf = Math.max(logFMin, Math.min(logFMax, Math.log10(Math.max(1e-5, f))));
        return pad.t + ((logFMax - lf) / (logFMax - logFMin)) * ph;
      };

      let html = "";
      // Grid lines Y
      [0.002, 0.005, 0.01, 0.02, 0.05].forEach((fv) => {
        const y = sy(fv);
        html += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="var(--grid-line)" stroke-width="1" />`;
        html += `<text x="${pad.l - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${fv}</text>`;
      });
      // Grid lines X
      [5e3, 1e4, 2e4, 5e4, 1e5, 2e5].forEach((rv) => {
        const x = sx(rv);
        const isAnchor = rv === 1e4 || rv === 1e5;
        html += `<line x1="${x.toFixed(1)}" y1="${pad.t}" x2="${x.toFixed(1)}" y2="${H - pad.b}" stroke="${isAnchor ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" ${isAnchor ? 'stroke-dasharray="4 3"' : ""} />`;
        const lbl = rv >= 1e5 ? `${rv / 1e5}×10⁵` : rv >= 1e4 ? `${rv / 1e4}×10⁴` : `${rv / 1e3}×10³`;
        html += `<text x="${x.toFixed(1)}" y="${H - 20}" text-anchor="middle" fill="${isAnchor ? "var(--text-strong)" : "var(--text-subtle)"}" font-family="var(--font-mono)" font-size="9.5" font-weight="${isAnchor ? 600 : 400}">${lbl}</text>`;
      });

      // Axes frame
      html += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="none" stroke="var(--border-strong)" stroke-width="1" />`;
      html += `<text x="${pad.l}" y="15" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">FANNING FRICTION FACTOR f(Re) · LOG-LOG INTERPOLATION AT Re = 10⁴ &amp; 10⁵</text>`;
      html += `<text x="${(pad.l + pw / 2).toFixed(1)}" y="${H - 4}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10">Local Reynolds Number Re = 2 ρ V H / μ</text>`;

      const rePts = [];
      for (let i = 0; i <= 40; i++) {
        rePts.push(Math.pow(10, logReMin + (i / 40) * (logReMax - logReMin)));
      }

      // 5 ASME Literature curves (subtle)
      const litColors = ["var(--plot-purple)", "var(--plot-cyan)", "var(--plot-brown)", "var(--plot-pink)", "var(--plot-olive)"];
      BLASIUS_LITERATURE_DATA.forEach((e, idx) => {
        let dPath = "";
        rePts.forEach((re, i) => {
          const fv = e.ns * Math.pow(re, e.ms);
          dPath += `${i === 0 ? "M" : "L"}${sx(re).toFixed(1)},${sy(fv).toFixed(1)} `;
        });
        html += `<path d="${dPath}" fill="none" stroke="${litColors[idx]}" stroke-width="1.35" stroke-opacity="0.55" stroke-dasharray="4 3" />`;
        // Legend entry on right
        const ly = pad.t + 14 + idx * 18;
        html += `<line x1="${W - pad.r + 12}" y1="${ly}" x2="${W - pad.r + 30}" y2="${ly}" stroke="${litColors[idx]}" stroke-width="1.6" stroke-dasharray="4 2" />`;
        html += `<text x="${W - pad.r + 35}" y="${ly + 3.5}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">${e.short}</text>`;
      });

      // Yamada smooth rotor Blasius curve
      let dYam = "";
      rePts.forEach((re, i) => {
        const fv = DEFAULT_ROTOR_BLASIUS[0] * Math.pow(re, DEFAULT_ROTOR_BLASIUS[1]);
        dYam += `${i === 0 ? "M" : "L"}${sx(re).toFixed(1)},${sy(fv).toFixed(1)} `;
      });
      html += `<path d="${dYam}" fill="none" stroke="var(--plot-green)" stroke-width="2" />`;

      // Moody stator curve (Fanning: 0.001375 * (1 + (1e4 * es/H + 1e6 / Re)^(1/3)) * alphaS)
      let dMoody = "";
      rePts.forEach((re, i) => {
        // Since viscous/Us = 5e5*mu/(rho*H*Us) = 1e6 / Re_s where Re_s = 2*rho*H*Us/mu
        const fv = MOODY_COEFF * (1.0 + Math.cbrt(MOODY_ROUGH_SCALE * esOverH + 1.0e6 / re)) * alphaS;
        dMoody += `${i === 0 ? "M" : "L"}${sx(re).toFixed(1)},${sy(fv).toFixed(1)} `;
      });
      html += `<path d="${dMoody}" fill="none" stroke="var(--plot-orange)" stroke-width="2" stroke-dasharray="6 3" />`;

      // Active interpolated stator Blasius curve
      let dStator = "";
      rePts.forEach((re, i) => {
        const fv = nsEff * Math.pow(re, ms);
        dStator += `${i === 0 ? "M" : "L"}${sx(re).toFixed(1)},${sy(fv).toFixed(1)} `;
      });
      html += `<path d="${dStator}" fill="none" stroke="var(--plot-blue)" stroke-width="3" />`;

      // Highlight interpolation anchor points at Re = 1e4 and 1e5
      [
        [1e4, f1e4],
        [1e5, f1e5],
      ].forEach(([re, fv]) => {
        html += `<circle cx="${sx(re).toFixed(1)}" cy="${sy(fv).toFixed(1)}" r="4.8" fill="var(--plot-blue)" stroke="var(--surface-card)" stroke-width="1.6" />`;
      });

      // Primary curves legend on right
      const yLeg = pad.t + 118;
      html += `<line x1="${W - pad.r + 10}" y1="${yLeg - 10}" x2="${W - 8}" y2="${yLeg - 10}" stroke="var(--border-subtle)" stroke-width="1" />`;
      const mainLeg = [
        ["var(--plot-blue)", "3", "", "Stator Blasius fₛ"],
        ["var(--plot-orange)", "2", "6 3", "Stator Moody fₛ"],
        ["var(--plot-green)", "2", "", "Rotor Yamada fᵣ"],
      ];
      mainLeg.forEach(([col, sw, dash, text], idx) => {
        const ly = yLeg + 6 + idx * 20;
        html += `<line x1="${W - pad.r + 12}" y1="${ly}" x2="${W - pad.r + 30}" y2="${ly}" stroke="${col}" stroke-width="${sw}" ${dash ? `stroke-dasharray="${dash}"` : ""} />`;
        html += `<text x="${W - pad.r + 35}" y="${ly + 3.5}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">${text}</text>`;
      });

      if (est.clamped) {
        html += `<rect x="${W - pad.r + 10}" y="${yLeg + 68}" width="154" height="34" rx="4" fill="var(--warning-100)" stroke="var(--plot-orange)" stroke-width="1" />`;
        html += `<text x="${W - pad.r + 18}" y="${yLeg + 82}" fill="var(--warning-700)" font-family="var(--font-mono)" font-size="8.5" font-weight="600">Clamped to table bounds</text>`;
        html += `<text x="${W - pad.r + 18}" y="${yLeg + 95}" fill="var(--warning-700)" font-family="var(--font-mono)" font-size="8.5">Use from_leakage() if needed</text>`;
      }

      svg.innerHTML = html;
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const pr = presets[btn.dataset.fpreset];
        if (!pr) return;
        sD.value = pr.d;
        sHd.value = pr.hd;
        sGam.value = pr.gamma;
        sCr.value = pr.cr;
        sScale.value = pr.scale;
        sMoodyR.value = pr.er;
        render();
      });
    });

    [sD, sHd, sGam, sCr, sScale, sMoodyR].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // =========================================================================
  // Figure 3 · Real-Gas Sheared Table & Phase-Boundary Guard (TabulatedGas)
  // =========================================================================
  function initRealGasDiagram() {
    const svg = document.getElementById("hp-gas-svg");
    if (!svg) return;
    const btns = document.querySelectorAll(".seg-btn[data-gascase]");
    let mode = "raised";

    function render() {
      const W = 760, H = 260;
      const pad = { l: 58, r: 170, t: 24, b: 38 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const tMin = 135, tMax = 455;
      const pMin = 0, pMax = 21.5;
      const sx = (T) => pad.l + ((T - tMin) / (tMax - tMin)) * pw;
      const sy = (P) => pad.t + ((pMax - P) / (pMax - pMin)) * ph;

      let html = "";
      // Grid
      [0, 5, 10, 15, 20].forEach((pv) => {
        const y = sy(pv);
        html += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="${pv === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${pad.l - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${pv} MPa</text>`;
      });
      [150, 200, 250, 300, 350, 400, 450].forEach((tv) => {
        const x = sx(tv);
        html += `<line x1="${x.toFixed(1)}" y1="${pad.t}" x2="${x.toFixed(1)}" y2="${H - pad.b}" stroke="var(--grid-line)" stroke-width="1" />`;
        html += `<text x="${x.toFixed(1)}" y="${H - 18}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${tv} K</text>`;
      });

      // Two-phase dome region under saturation curve
      let satPath = "";
      let satArea = `M${sx(tMin).toFixed(1)},${sy(METHANE_DATA.pSat[0]).toFixed(1)} `;
      METHANE_DATA.pSat.forEach((pv, i) => {
        const x = sx(METHANE_DATA.tSat[i]);
        const y = sy(pv);
        satPath += `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)} `;
        satArea += `L${x.toFixed(1)},${y.toFixed(1)} `;
      });
      satArea += `L${sx(tMin).toFixed(1)},${sy(METHANE_DATA.pCrit).toFixed(1)} Z`;
      html += `<path d="${satArea}" fill="var(--plot-red)" fill-opacity="0.10" />`;
      html += `<path d="${satPath}" fill="none" stroke="var(--plot-red)" stroke-width="2.2" />`;
      html += `<circle cx="${sx(METHANE_DATA.tCrit).toFixed(1)}" cy="${sy(METHANE_DATA.pCrit).toFixed(1)}" r="4" fill="var(--plot-red)" />`;
      html += `<text x="${(sx(METHANE_DATA.tCrit) - 8).toFixed(1)}" y="${(sy(METHANE_DATA.pCrit) - 7).toFixed(1)}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9" font-weight="600">Critical pt</text>`;

      // Table band polygon
      if (mode === "rect") {
        // Naive rectangular box spanning T=[144, 325], p=[0.9, 20.02] — crosses saturation!
        const x1 = sx(144.14), x2 = sx(325.0), y1 = sy(20.02), y2 = sy(0.9);
        html += `<rect x="${x1.toFixed(1)}" y="${y1.toFixed(1)}" width="${(x2 - x1).toFixed(1)}" height="${(y2 - y1).toFixed(1)}" fill="var(--plot-red)" fill-opacity="0.12" stroke="var(--plot-red)" stroke-width="1.8" stroke-dasharray="5 3" />`;
        html += `<text x="${sx(200).toFixed(1)}" y="${sy(3.1).toFixed(1)}" fill="var(--danger-700)" font-family="var(--font-mono)" font-size="10" font-weight="600">Crosses 2-phase boundary!</text>`;
      } else {
        const d = mode === "raised" ? METHANE_DATA.raised : METHANE_DATA.safe;
        let poly = "";
        for (let i = 0; i < d.p.length; i++) {
          poly += `${i === 0 ? "M" : "L"}${sx(d.lo[i]).toFixed(1)},${sy(d.p[i]).toFixed(1)} `;
        }
        for (let i = d.p.length - 1; i >= 0; i--) {
          poly += `L${sx(d.hi[i]).toFixed(1)},${sy(d.p[i]).toFixed(1)} `;
        }
        poly += "Z";
        html += `<path d="${poly}" fill="var(--plot-blue)" fill-opacity="0.16" stroke="var(--plot-blue)" stroke-width="1.6" />`;

        // Draw subtle sheared 41x41 sample grid lines (subset of 6x6 for clarity)
        for (let gi = 1; gi < 5; gi++) {
          const frac = gi / 5;
          let gLine = "";
          for (let i = 0; i < d.p.length; i++) {
            const tVal = d.lo[i] + frac * (d.hi[i] - d.lo[i]);
            gLine += `${i === 0 ? "M" : "L"}${sx(tVal).toFixed(1)},${sy(d.p[i]).toFixed(1)} `;
          }
          html += `<path d="${gLine}" fill="none" stroke="var(--plot-blue)" stroke-opacity="0.24" stroke-width="0.9" />`;
        }

        // Raised floor line
        const yFloor = sy(d.pFloor);
        html += `<line x1="${pad.l}" y1="${yFloor.toFixed(1)}" x2="${W - pad.r}" y2="${yFloor.toFixed(1)}" stroke="var(--plot-green)" stroke-width="1.5" stroke-dasharray="4 3" />`;
        html += `<text x="${W - pad.r - 6}" y="${(yFloor - 5).toFixed(1)}" text-anchor="end" fill="var(--success-700)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">${mode === "raised" ? "Floor raised: 2.92 MPa" : "Table floor: 9.00 MPa (0.9 p_out)"}</text>`;
      }

      // Inlet isentrope curve
      let isoPath = "";
      METHANE_DATA.pIso.forEach((pv, i) => {
        isoPath += `${i === 0 ? "M" : "L"}${sx(METHANE_DATA.tIso[i]).toFixed(1)},${sy(pv).toFixed(1)} `;
      });
      html += `<path d="${isoPath}" fill="none" stroke="var(--plot-orange)" stroke-width="2.2" />`;
      // Inlet dot
      html += `<circle cx="${sx(300).toFixed(1)}" cy="${sy(20).toFixed(1)}" r="4.5" fill="var(--plot-orange)" stroke="var(--surface-card)" stroke-width="1.4" />`;
      html += `<text x="${(sx(300) + 8).toFixed(1)}" y="${(sy(20) + 4).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Inlet (20 MPa, 300 K)</text>`;

      // Frame & title
      html += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="none" stroke="var(--border-strong)" stroke-width="1" />`;
      html += `<text x="${pad.l}" y="15" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">METHANE (HEOS) · 41×41 SHEARED SPLINE TABLE IN (T, p) SPACE</text>`;

      // Right legend
      const lx = W - pad.r + 12;
      const items = [
        ["var(--plot-blue)", "Sheared 41×41 table"],
        ["var(--plot-orange)", "Inlet isentrope"],
        ["var(--plot-red)", "Saturation curve"],
        ["var(--plot-green)", "Table pressure floor"],
      ];
      items.forEach(([col, lbl], idx) => {
        const ly = pad.t + 20 + idx * 22;
        html += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${col}" stroke-width="2.4" />`;
        html += `<text x="${lx + 24}" y="${ly + 3.5}" fill="var(--text-body)" font-family="var(--font-mono)" font-size="9.5">${lbl}</text>`;
      });

      svg.innerHTML = html;

      // Update stats
      const stFloor = document.getElementById("hp-gas-floor");
      const stPmin = document.getElementById("hp-gas-pmin");
      const stEdge = document.getElementById("hp-gas-edge");
      const stGuard = document.getElementById("hp-gas-guard");
      if (mode === "raised") {
        stFloor.textContent = "True (raised)";
        stPmin.textContent = "2.919 MPa";
        stEdge.textContent = "Isentrope − 5 K";
        stGuard.textContent = "Single-phase OK";
      } else if (mode === "safe") {
        stFloor.textContent = "False (0.9 p_out)";
        stPmin.textContent = "9.000 MPa";
        stEdge.textContent = "Isentrope − 5 K";
        stGuard.textContent = "Single-phase OK";
      } else {
        stFloor.textContent = "N/A (rectangular)";
        stPmin.textContent = "0.900 MPa";
        stEdge.textContent = "Constant T = 144 K";
        stGuard.textContent = "FAILS (2-phase cells)";
      }
    }

    btns.forEach((b) => {
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        mode = b.dataset.gascase;
        render();
      });
    });
    render();
  }

  // =========================================================================
  // Figure 4 · Base-Flow RK4 March, Entrance/Exit Losses & Choking Explorer
  // =========================================================================
  function initBaseFlowExplorer() {
    const svg = document.getElementById("hp-base-svg");
    if (!svg) return;

    const fricBtns = document.querySelectorAll(".seg-btn[data-bf-fric]");
    const sPr = document.getElementById("hp-bf-pr");
    const sCr = document.getElementById("hp-bf-cr");
    const sPre = document.getElementById("hp-bf-pre");
    const sScale = document.getElementById("hp-bf-scale");

    let fricMode = "blasius";

    function render() {
      const prRatio = parseFloat(sPr.value);
      const crMm = parseFloat(sCr.value);
      const preswirl = parseFloat(sPre.value);
      const alphaS = parseFloat(sScale.value);

      document.getElementById("hp-bf-pr-val").textContent = prRatio.toFixed(2);
      document.getElementById("hp-bf-cr-val").textContent = crMm.toFixed(2) + " mm";
      document.getElementById("hp-bf-pre-val").textContent = preswirl.toFixed(2);
      document.getElementById("hp-bf-scale-val").textContent = alphaS.toFixed(2) + "×";

      const pIn = 70e5;
      const pOut = pIn * prRatio;
      const est = estimateHolePatternBlasius(3.18e-3, 3.30e-3, 0.684, crMm * 1e-3);

      const base = solveHolePatternBase({
        radialClearance: crMm * 1e-3,
        inletPressure: pIn,
        outletPressure: pOut,
        inletTemperature: 292.21,
        preswirl,
        rpm: 20200,
        nz: 40,
        frictionModel: fricMode,
        statorBlasius: [est.ns, est.ms],
        rotorBlasius: DEFAULT_ROTOR_BLASIUS,
        statorFrictionScale: alphaS,
      });

      const exitMach = base.mach[base.nz];
      const exitSwirl = base.w[base.nz] / Math.max(1e-6, base.surfSpeed);
      const dT = base.T[base.nz] - base.T[0];

      document.getElementById("hp-bf-leak").textContent = base.leakage.toFixed(4) + " kg/s";
      document.getElementById("hp-bf-regime").textContent = base.choked
        ? `CHOKED (${base.chokeLocation})`
        : "Unchoked";
      document.getElementById("hp-bf-mach").textContent = `${exitMach.toFixed(3)} (ΔT ${dT >= 0 ? "+" : ""}${dT.toFixed(1)} K)`;
      document.getElementById("hp-bf-p25").textContent = `${(base.p2 / 1e5).toFixed(1)} / ${(base.p5 / 1e5).toFixed(1)} bar`;

      // Dual-panel SVG: Left = pressure [p_in, p2, p(z), p5]; Right = Mach & Swirl ratio
      const W = 760, H = 262;
      let html = "";

      // ---- Left Panel (x: 54 .. 365) ----
      const lL = 54, lR = 362, pT = 30, pB = 208;
      const lW = lR - lL, pH = pB - pT;
      const sxL = (frac) => lL + frac * lW;
      const syP = (bar) => pT + (1.0 - bar / 72.0) * pH;

      html += `<text x="${lL}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">AXIAL PRESSURE p(z) · [p_in, p₂, p₀…pₙ, p₅]</text>`;
      [0, 20, 40, 60, 70].forEach((bv) => {
        const y = syP(bv);
        html += `<line x1="${lL}" y1="${y.toFixed(1)}" x2="${lR}" y2="${y.toFixed(1)}" stroke="${bv === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="1" />`;
        html += `<text x="${lL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${bv}</text>`;
      });

      // Target p_out line
      const yOut = syP(pOut / 1e5);
      html += `<line x1="${lL}" y1="${yOut.toFixed(1)}" x2="${lR}" y2="${yOut.toFixed(1)}" stroke="var(--plot-orange)" stroke-width="1.3" stroke-dasharray="5 3" />`;
      html += `<text x="${lR - 3}" y="${(yOut - 4).toFixed(1)}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="9">p_out = ${(pOut / 1e5).toFixed(1)} bar</text>`;

      // Entrance region [-0.08..0], land [0..1], exit [1..1.05] mapped to [0..1]
      const xEnt = (u) => sxL((u + 0.08) / 1.13);
      let pPath = `M${xEnt(-0.08).toFixed(1)},${syP(pIn / 1e5).toFixed(1)} `;
      pPath += `L${xEnt(-0.03).toFixed(1)},${syP(base.p2 / 1e5).toFixed(1)} `;
      let pArea = `M${xEnt(-0.08).toFixed(1)},${syP(0).toFixed(1)} L${xEnt(-0.08).toFixed(1)},${syP(pIn / 1e5).toFixed(1)} L${xEnt(-0.03).toFixed(1)},${syP(base.p2 / 1e5).toFixed(1)} `;
      for (let i = 0; i <= base.nz; i++) {
        const x = xEnt(i / base.nz);
        const y = syP(base.p[i] / 1e5);
        pPath += `L${x.toFixed(1)},${y.toFixed(1)} `;
        pArea += `L${x.toFixed(1)},${y.toFixed(1)} `;
      }
      pPath += `L${xEnt(1.05).toFixed(1)},${syP(base.p5 / 1e5).toFixed(1)}`;
      pArea += `L${xEnt(1.05).toFixed(1)},${syP(base.p5 / 1e5).toFixed(1)} L${xEnt(1.05).toFixed(1)},${syP(0).toFixed(1)} Z`;

      html += `<path d="${pArea}" fill="var(--plot-blue)" fill-opacity="0.12" />`;
      html += `<path d="${pPath}" fill="none" stroke="var(--plot-blue)" stroke-width="2.4" />`;

      // Highlight p_in, p2, p3, p4, p5 dots
      html += `<circle cx="${xEnt(-0.08).toFixed(1)}" cy="${syP(pIn / 1e5).toFixed(1)}" r="3.4" fill="var(--plot-blue)" />`;
      html += `<circle cx="${xEnt(-0.03).toFixed(1)}" cy="${syP(base.p2 / 1e5).toFixed(1)}" r="3.4" fill="var(--plot-cyan)" />`;
      html += `<circle cx="${xEnt(1.0).toFixed(1)}" cy="${syP(base.p[base.nz] / 1e5).toFixed(1)}" r="${base.choked ? 4.8 : 3.4}" fill="${base.choked ? "var(--plot-red)" : "var(--plot-blue)"}" />`;
      html += `<circle cx="${xEnt(1.05).toFixed(1)}" cy="${syP(base.p5 / 1e5).toFixed(1)}" r="${base.choked ? 4.8 : 3.4}" fill="${base.choked ? "var(--plot-red)" : "var(--plot-green)"}" />`;

      [
        [0, "z=0"],
        [0.5, "z=L/2"],
        [1.0, "z=L"],
      ].forEach(([u, lbl]) => {
        html += `<text x="${xEnt(u).toFixed(1)}" y="${pB + 16}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${lbl}</text>`;
      });
      html += `<text x="${lL - 36}" y="${(pT + pH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 ${lL - 36} ${(pT + pH / 2).toFixed(1)})" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">bar</text>`;

      // ---- Right Panel (x: 422 .. 742): Axial Mach u/a & Swirl Ratio w/(R*omega) ----
      const rL = 422, rR = 742;
      const rW = rR - rL;
      const sxR = (frac) => rL + frac * rW;
      const yMinR = -0.2, yMaxR = 1.1;
      const syR = (v) => pT + ((yMaxR - v) / (yMaxR - yMinR)) * pH;

      html += `<text x="${rL}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">AXIAL MACH (u/a) &amp; SWIRL RATIO w/(Rω)</text>`;
      [-0.2, 0.0, 0.25, 0.5, 0.75, 1.0].forEach((gv) => {
        const y = syR(gv);
        const isSonic = gv === 1.0;
        const isAsym = gv === 0.5;
        html += `<line x1="${rL}" y1="${y.toFixed(1)}" x2="${rR}" y2="${y.toFixed(1)}" stroke="${isSonic ? "var(--plot-red)" : isAsym ? "var(--plot-orange)" : gv === 0 ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="${isSonic || isAsym ? 1.2 : 1}" ${isSonic || isAsym ? 'stroke-dasharray="4 3"' : ""} />`;
        html += `<text x="${rL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">${gv.toFixed(2)}</text>`;
      });

      let mPath = "";
      let swPath = "";
      for (let i = 0; i <= base.nz; i++) {
        const x = sxR(i / base.nz);
        const ym = syR(Math.min(1.08, base.mach[i]));
        const yw = syR(Math.max(-0.2, Math.min(1.08, base.w[i] / base.surfSpeed)));
        mPath += `${i === 0 ? "M" : "L"}${x.toFixed(1)},${ym.toFixed(1)} `;
        swPath += `${i === 0 ? "M" : "L"}${x.toFixed(1)},${yw.toFixed(1)} `;
      }
      html += `<path d="${mPath}" fill="none" stroke="var(--plot-red)" stroke-width="2.2" />`;
      html += `<path d="${swPath}" fill="none" stroke="var(--plot-purple)" stroke-width="2.2" />`;

      // Legend tags inside right panel (clean separation below x-axis ticks)
      html += `<line x1="${rL + 4}" y1="${pB + 36}" x2="${rL + 20}" y2="${pB + 36}" stroke="var(--plot-red)" stroke-width="2.2" />`;
      html += `<text x="${rL + 24}" y="${pB + 39.5}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">Mach u/a (exit ${exitMach.toFixed(2)})</text>`;
      html += `<line x1="${rL + 174}" y1="${pB + 36}" x2="${rL + 190}" y2="${pB + 36}" stroke="var(--plot-purple)" stroke-width="2.2" />`;
      html += `<text x="${rL + 194}" y="${pB + 39.5}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">Swirl w/(Rω) (exit ${exitSwirl.toFixed(2)})</text>`;

      [0, 0.5, 1.0].forEach((u) => {
        html += `<text x="${sxR(u).toFixed(1)}" y="${pB + 14}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="9.5">z/L=${u.toFixed(1)}</text>`;
      });

      svg.innerHTML = html;
    }

    fricBtns.forEach((b) => {
      b.addEventListener("click", () => {
        fricBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        fricMode = b.dataset.bfFric;
        render();
      });
    });
    [sPr, sCr, sPre, sScale].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // =========================================================================
  // Figure 5 · Interactive 4x4 Linearized Station Matrix (cof) & Superposition
  // =========================================================================
  function initPerturbationMatrix() {
    const grid = document.getElementById("hp-cof-grid");
    if (!grid) return;
    const inspector = document.getElementById("hp-cof-inspector");

    const rowNames = ["Cont.", "Energ.", "Ax.M.", "Ci.M."];
    const colNames = ["∂ρ₁/∂z", "∂T₁/∂z", "∂u₁/∂z", "∂w₁/∂z"];

    const entries = {
      "0,0": [
        "u₀ H",
        "nz-xz",
        "Axial mass-flux density gradient: u₀ H ∂ρ₁/∂z.",
        "holepattern_seal.py:1516",
      ],
      "0,2": [
        "ρ₀ H",
        "nz-xz",
        "Axial mass-flux velocity gradient: ρ₀ H ∂u₁/∂z. Note that cell storage H_d κₛ ∂ₜp₁ enters the RHS (line 1512, 1519).",
        "holepattern_seal.py:1517",
      ],
      "1,0": [
        "G H h_ρ",
        "nz-tor",
        "Real-gas enthalpy density term: H ρ₀ u₀ h_ρ ∂ρ₁/∂z (vanishes for an ideal gas where h_ρ = 0).",
        "holepattern_seal.py:1531",
      ],
      "1,1": [
        "G H h_T",
        "nz-tor",
        "Thermal enthalpy convection: H ρ₀ u₀ h_T ∂T₁/∂z (equals H ρ₀ u₀ c_p for an ideal gas).",
        "holepattern_seal.py:1532",
      ],
      "1,2": [
        "G H u₀",
        "nz-tor",
        "Axial kinetic-energy convection: H ρ₀ u₀² ∂u₁/∂z.",
        "holepattern_seal.py:1533",
      ],
      "1,3": [
        "G H w₀",
        "nz-tor",
        "Swirl kinetic-energy convection: H ρ₀ u₀ w₀ ∂w₁/∂z (full linearized total enthalpy E₁).",
        "holepattern_seal.py:1534",
      ],
      "2,0": [
        "H p_ρ",
        "nz-yz",
        "Pressure gradient from density perturbation: H (∂p/∂ρ)_T ∂ρ₁/∂z.",
        "holepattern_seal.py:1546",
      ],
      "2,1": [
        "H p_T",
        "nz-yz",
        "Pressure gradient from temperature perturbation: H (∂p/∂T)_ρ ∂T₁/∂z.",
        "holepattern_seal.py:1547",
      ],
      "2,2": [
        "G H",
        "nz-yz",
        "Axial momentum inertia: H ρ₀ u₀ ∂u₁/∂z.",
        "holepattern_seal.py:1548",
      ],
      "3,3": [
        "G H",
        "nz-gyro",
        "Circumferential momentum inertia: H ρ₀ u₀ ∂w₁/∂z. Tangential pressure gradient (H/R) ∂_θ p₁ and shear τ_θ,₁ sit on the RHS.",
        "holepattern_seal.py:1571",
      ],
    };

    grid.style.gridTemplateColumns = "56px repeat(4, 64px)";
    grid.innerHTML = "";
    const corner = document.createElement("div");
    corner.className = "mat-hdr";
    corner.textContent = "cof";
    grid.appendChild(corner);

    colNames.forEach((cn) => {
      const h = document.createElement("div");
      h.className = "mat-hdr";
      h.textContent = cn;
      grid.appendChild(h);
    });

    for (let r = 0; r < 4; r++) {
      const rh = document.createElement("div");
      rh.className = "mat-hdr";
      rh.textContent = rowNames[r];
      grid.appendChild(rh);

      for (let c = 0; c < 4; c++) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "mat-cell";
        btn.style.width = "64px";
        btn.style.height = "34px";
        const info = entries[`${r},${c}`];
        if (info) {
          btn.classList.add(info[1]);
          btn.textContent = info[0];
        } else {
          btn.textContent = "0";
        }
        btn.addEventListener("click", () => {
          grid.querySelectorAll(".mat-cell.selected").forEach((el) => el.classList.remove("selected"));
          btn.classList.add("selected");
          if (info) {
            inspector.innerHTML = `
              <h4>cof[${r}, ${c}] · ${rowNames[r]} × ${colNames[c]}</h4>
              <p><strong>Term:</strong> <code>${info[0]}</code></p>
              <p>${info[2]}</p>
              <p><strong>Source:</strong> <code>${info[3]}</code></p>`;
          } else {
            inspector.innerHTML = `
              <h4>cof[${r}, ${c}] = 0</h4>
              <p>No axial derivative <code>${colNames[c]}</code> enters the <strong>${rowNames[r]}</strong> equation directly; coupling occurs algebraically through <code>rhs</code>.</p>`;
          }
        });
        grid.appendChild(btn);
      }
    }
  }

  // =========================================================================
  // Figure 6 · Frequency-Dependent K(Ω), k(Ω), C(Ω), Ceff(Ω) + Animated Orbit
  // =========================================================================
  function initFrequencyExplorer() {
    const svgOrbit = document.getElementById("hp-orbit-svg");
    const svgPlots = document.getElementById("hp-freq-svg");
    if (!svgOrbit || !svgPlots) return;

    const presetBtns = document.querySelectorAll(".preset-btn[data-freq-preset]");
    const sHd = document.getElementById("hp-fq-hd");
    const sPre = document.getElementById("hp-fq-pre");
    const sHz = document.getElementById("hp-fq-hz");
    const playBtn = document.getElementById("hp-fq-play");

    let activePreset = "fig4_blasius";
    let fricModel = "blasius";
    let crMm = 0.21085;
    let pOutRatio = 0.49;
    let tIn = 292.21;
    let measKey = "fig4";

    let playing = !prefersReducedMotion;
    let orbitAngle = 0.6;
    let lastTs = null;
    let rafId = null;

    const freqGrid = [];
    for (let f = 15; f <= 300; f += 15) freqGrid.push(f);

    let cachedSol = null;
    let cachedBase = null;

    function updatePlayBtn() {
      if (!playBtn) return;
      playBtn.textContent = playing ? "⏸ Pause Orbit" : "▶ Animate Orbit";
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    }

    function recomputePhysics() {
      const hdMm = parseFloat(sHd.value);
      const preswirl = parseFloat(sPre.value);
      document.getElementById("hp-fq-hd-val").textContent = hdMm.toFixed(2) + " mm";
      document.getElementById("hp-fq-pre-val").textContent = preswirl.toFixed(3);

      const est = estimateHolePatternBlasius(3.18e-3, 3.30e-3, 0.684, crMm * 1e-3);
      const base = solveHolePatternBase({
        radialClearance: crMm * 1e-3,
        inletPressure: 70e5,
        outletPressure: pOutRatio * 70e5,
        inletTemperature: tIn,
        preswirl,
        rpm: 20200,
        cellDepth: hdMm * 1e-3,
        nz: 36,
        frictionModel: fricModel,
        statorBlasius: [est.ns, est.ms],
        rotorBlasius: DEFAULT_ROTOR_BLASIUS,
      });
      cachedBase = base;
      cachedSol = solveHolePatternCoefficients(base, freqGrid);
      renderPlots();
      renderOrbit();
    }

    function interpAt(hz, arr) {
      if (hz <= freqGrid[0]) return arr[0];
      const n = freqGrid.length;
      if (hz >= freqGrid[n - 1]) return arr[n - 1];
      for (let i = 0; i < n - 1; i++) {
        if (hz >= freqGrid[i] && hz <= freqGrid[i + 1]) {
          const t = (hz - freqGrid[i]) / (freqGrid[i + 1] - freqGrid[i]);
          return arr[i] + t * (arr[i + 1] - arr[i]);
        }
      }
      return arr[0];
    }

    function findCrossoverHz(sol) {
      for (let i = 0; i < sol.freqHz.length - 1; i++) {
        const a = sol.ceff[i];
        const b = sol.ceff[i + 1];
        if (a <= 0 && b >= 0) {
          const t = -a / (b - a);
          return sol.freqHz[i] + t * (sol.freqHz[i + 1] - sol.freqHz[i]);
        }
      }
      return null;
    }

    function renderPlots() {
      if (!cachedSol || !cachedBase) return;
      const selHz = parseFloat(sHz.value);
      document.getElementById("hp-fq-hz-val").textContent = selHz.toFixed(0) + " Hz";

      const kVal = interpAt(selHz, cachedSol.kxx) / 1e6;
      const kcVal = interpAt(selHz, cachedSol.kxy) / 1e6;
      const cVal = interpAt(selHz, cachedSol.cxx) / 1e3;
      const ceffVal = interpAt(selHz, cachedSol.ceff) / 1e3;
      const xHz = findCrossoverHz(cachedSol);

      const meas = measKey ? CW_MEASURED[measKey] : null;
      document.getElementById("hp-fq-leak").textContent = meas
        ? `${cachedBase.leakage.toFixed(3)} vs ${meas.leakage.toFixed(3)} kg/s`
        : `${cachedBase.leakage.toFixed(3)} kg/s`;
      document.getElementById("hp-fq-kc").textContent = `${kVal.toFixed(1)} MN/m · ${cVal.toFixed(1)} kN·s/m`;
      document.getElementById("hp-fq-ceff").textContent = `${ceffVal >= 0 ? "+" : ""}${ceffVal.toFixed(1)} kN·s/m`;
      document.getElementById("hp-fq-cross").textContent = xHz ? `${xHz.toFixed(0)} Hz` : "None in 15–300 Hz";

      // 3-panel SVG: K(Ω), k(Ω), and C(Ω) + Ceff(Ω)
      const W = 760, H = 228;
      const panels = [
        {
          title: "Direct Stiffness K (MN/m)",
          x0: 46,
          x1: 256,
          yMin: -5,
          yMax: 48,
          series: [{ data: cachedSol.kxx.map((v) => v / 1e6), col: "var(--plot-blue)", lbl: "K" }],
          meas: meas ? meas.kxx : [],
          ticks: [0, 15, 30, 45],
        },
        {
          title: "Cross-Coupled k (MN/m)",
          x0: 298,
          x1: 504,
          yMin: 0,
          yMax: 45,
          series: [{ data: cachedSol.kxy.map((v) => v / 1e6), col: "var(--plot-red)", lbl: "k" }],
          meas: meas ? meas.kxy : [],
          ticks: [0, 15, 30, 45],
        },
        {
          title: "Damping C & C_eff (kN·s/m)",
          x0: 546,
          x1: 748,
          yMin: -55,
          yMax: 82,
          series: [
            { data: cachedSol.cxx.map((v) => v / 1e3), col: "var(--plot-green)", lbl: "C" },
            { data: cachedSol.ceff.map((v) => v / 1e3), col: "var(--plot-orange)", lbl: "C_eff", dash: "5 3" },
          ],
          meas: meas ? meas.cxx : [],
          ticks: [-50, 0, 25, 50, 75],
          zeroHighlight: true,
        },
      ];

      const pT = 26, pB = 192;
      const pH = pB - pT;
      let html = "";

      panels.forEach((pn) => {
        const pw = pn.x1 - pn.x0;
        const sx = (hz) => pn.x0 + ((hz - 0) / 305) * pw;
        const sy = (v) => {
          const vc = Math.max(pn.yMin, Math.min(pn.yMax, v));
          return pT + ((pn.yMax - vc) / (pn.yMax - pn.yMin)) * pH;
        };

        html += `<text x="${pn.x0}" y="15" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10" font-weight="600">${pn.title}</text>`;
        pn.ticks.forEach((tv) => {
          const y = sy(tv);
          const isZ = tv === 0 && pn.zeroHighlight;
          html += `<line x1="${pn.x0}" y1="${y.toFixed(1)}" x2="${pn.x1}" y2="${y.toFixed(1)}" stroke="${isZ ? "var(--border-strong)" : "var(--grid-line)"}" stroke-width="${isZ ? 1.4 : 1}" />`;
          html += `<text x="${pn.x0 - 5}" y="${(y + 3.2).toFixed(1)}" text-anchor="end" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="8.8">${tv}</text>`;
        });

        html += `<rect x="${pn.x0}" y="${pT}" width="${pw}" height="${pH}" fill="none" stroke="var(--border-default)" stroke-width="1" />`;

        // Vertical cursor for selected whirl frequency
        const xCur = sx(selHz);
        html += `<line x1="${xCur.toFixed(1)}" y1="${pT}" x2="${xCur.toFixed(1)}" y2="${pB}" stroke="var(--plot-purple)" stroke-width="1.3" stroke-dasharray="3 3" />`;

        // Crossover dot on panel 3
        if (pn.zeroHighlight && xHz !== null) {
          const xx = sx(xHz);
          const y0 = sy(0);
          html += `<circle cx="${xx.toFixed(1)}" cy="${y0.toFixed(1)}" r="4.2" fill="var(--plot-orange)" stroke="var(--surface-card)" stroke-width="1.3" />`;
          html += `<text x="${(xx + 5).toFixed(1)}" y="${(y0 - 6).toFixed(1)}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="8.5" font-weight="600">f_x=${xHz.toFixed(0)}Hz</text>`;
        }

        // Model curves
        pn.series.forEach((s) => {
          let dPath = "";
          cachedSol.freqHz.forEach((hz, i) => {
            dPath += `${i === 0 ? "M" : "L"}${sx(hz).toFixed(1)},${sy(s.data[i]).toFixed(1)} `;
          });
          html += `<path d="${dPath}" fill="none" stroke="${s.col}" stroke-width="2.2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} />`;
          const valNow = interpAt(selHz, s.data);
          html += `<circle cx="${xCur.toFixed(1)}" cy="${sy(valNow).toFixed(1)}" r="3.6" fill="${s.col}" />`;
        });

        // Measured Childs & Wade (2004) markers
        if (pn.meas && pn.meas.length > 0) {
          pn.meas.forEach(([mhz, mval]) => {
            html += `<circle cx="${sx(mhz).toFixed(1)}" cy="${sy(mval).toFixed(1)}" r="3.8" fill="var(--surface-card)" stroke="${pn.series[0].col}" stroke-width="1.8" />`;
          });
        }

        [50, 150, 250].forEach((hz) => {
          html += `<text x="${sx(hz).toFixed(1)}" y="${pB + 14}" text-anchor="middle" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="8.8">${hz} Hz</text>`;
        });
      });

      html += `<text x="${W / 2}" y="${H - 5}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9.5">Solid lines = ROSS bulk-flow model · Open circles = Childs &amp; Wade (2004) measurements · Dashed orange = C_eff = C − k/Ω</text>`;

      svgPlots.innerHTML = html;
    }

    function renderOrbit() {
      if (!cachedSol) return;
      const selHz = parseFloat(sHz.value);
      const omegaW = 2.0 * Math.PI * selHz;
      const kVal = interpAt(selHz, cachedSol.kxx);
      const kcVal = interpAt(selHz, cachedSol.kxy);
      const cVal = interpAt(selHz, cachedSol.cxx);
      const ceffVal = interpAt(selHz, cachedSol.ceff);

      const W = 760, H = 195;
      const cx = 155, cy = 102;
      const rOrbit = 30;
      const rStator = 78;
      const rRotor = 34;

      const ex = Math.cos(orbitAngle);
      const ey = -Math.sin(orbitAngle); // screen y down -> CCW whirl
      const rx = cx + rOrbit * ex;
      const ry = cy + rOrbit * ey;

      // Unit tangential forward-whirl vector (CCW): (-sin, -cos) in screen coords
      const tx = -Math.sin(orbitAngle);
      const ty = -Math.cos(orbitAngle);

      // Normalize force arrows visually against max of |K|, |k|, |C*Omega|
      const fK = kVal;
      const fFollow = kcVal;
      const fDamp = cVal * omegaW;
      const fNetT = -ceffVal * omegaW; // positive = destabilizing forward push
      const fRef = Math.max(Math.abs(fK), Math.abs(fFollow), Math.abs(fDamp), 1e6);
      const scaleLen = (f) => Math.max(-54, Math.min(54, (f / fRef) * 52));

      const lenK = scaleLen(fK);
      const lenFollow = scaleLen(fFollow);
      const lenDamp = scaleLen(fDamp);
      const lenNet = scaleLen(fNetT);
      const isStable = ceffVal > 0;

      let html = `
        <defs>
          <marker id="ob-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" />
          </marker>
          <marker id="ob-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-red)" />
          </marker>
          <marker id="ob-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-green)" />
          </marker>
        </defs>`;

      // Left: Animated whirling rotor & force balance
      html += `<text x="16" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10" font-weight="600">ANIMATED WHIRL ORBIT AT Ω = ${selHz.toFixed(0)} Hz</text>`;
      html += `<circle cx="${cx}" cy="${cy}" r="${rStator}" fill="var(--surface-sunken)" stroke="var(--border-strong)" stroke-width="1.6" stroke-dasharray="5 3" />`;
      html += `<circle cx="${cx}" cy="${cy}" r="${rOrbit}" fill="none" stroke="var(--text-subtle)" stroke-width="1" stroke-dasharray="3 3" />`;
      html += `<circle cx="${cx}" cy="${cy}" r="2.5" fill="var(--text-muted)" />`;

      // Rotor body
      html += `<circle cx="${rx.toFixed(1)}" cy="${ry.toFixed(1)}" r="${rRotor}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.8" />`;
      html += `<circle cx="${rx.toFixed(1)}" cy="${ry.toFixed(1)}" r="3.5" fill="var(--plot-blue)" />`;

      // Radial restoring force -K*e (pointing inward toward center)
      if (Math.abs(lenK) > 4) {
        const kx2 = rx - ex * lenK;
        const ky2 = ry - ey * lenK;
        html += `<line x1="${rx.toFixed(1)}" y1="${ry.toFixed(1)}" x2="${kx2.toFixed(1)}" y2="${ky2.toFixed(1)}" stroke="var(--plot-blue)" stroke-width="2.4" marker-end="url(#ob-arr-blue)" />`;
      }
      // Tangential cross-coupled follower force +k*e (forward whirl)
      if (Math.abs(lenFollow) > 4) {
        const fx2 = rx + tx * lenFollow;
        const fy2 = ry + ty * lenFollow;
        html += `<line x1="${rx.toFixed(1)}" y1="${ry.toFixed(1)}" x2="${fx2.toFixed(1)}" y2="${fy2.toFixed(1)}" stroke="var(--plot-red)" stroke-width="2.2" marker-end="url(#ob-arr-red)" />`;
      }
      // Tangential direct damping -C*Omega*e (opposing forward whirl)
      if (Math.abs(lenDamp) > 4) {
        const dx2 = rx - tx * lenDamp;
        const dy2 = ry - ty * lenDamp;
        html += `<line x1="${rx.toFixed(1)}" y1="${ry.toFixed(1)}" x2="${dx2.toFixed(1)}" y2="${dy2.toFixed(1)}" stroke="var(--plot-green)" stroke-width="2.2" marker-end="url(#ob-arr-green)" />`;
      }

      // Right: Live force decomposition bar chart & stability verdict
      const bx = 310;
      html += `<text x="${bx}" y="16" fill="var(--text-subtle)" font-family="var(--font-mono)" font-size="10" font-weight="600">FORCE BALANCE PER UNIT ECCENTRICITY AT ${selHz.toFixed(0)} Hz</text>`;

      const bars = [
        { lbl: "Radial restoring  −K(Ω)·e", val: fK / 1e6, unit: "MN/m", col: "var(--plot-blue)", max: 45 },
        { lbl: "Destabilizing     +k(Ω)·e", val: fFollow / 1e6, unit: "MN/m", col: "var(--plot-red)", max: 45 },
        { lbl: "Direct damping  −C(Ω)Ω·e", val: fDamp / 1e6, unit: "MN/m", col: "var(--plot-green)", max: 45 },
        {
          lbl: "Net effective  C_eff·Ω·e",
          val: (ceffVal * omegaW) / 1e6,
          unit: "MN/m",
          col: isStable ? "var(--plot-green)" : "var(--plot-red)",
          max: 45,
        },
      ];

      bars.forEach((b, idx) => {
        const y = 42 + idx * 34;
        const barX0 = bx + 195;
        const barMaxW = 145;
        const w = Math.min(barMaxW, (Math.abs(b.val) / b.max) * barMaxW);
        html += `<text x="${bx}" y="${y + 11}" fill="var(--text-body)" font-family="var(--font-mono)" font-size="10">${b.lbl}</text>`;
        html += `<rect x="${barX0}" y="${y}" width="${barMaxW}" height="15" rx="3" fill="var(--surface-sunken)" stroke="var(--border-subtle)" stroke-width="1" />`;
        html += `<rect x="${barX0}" y="${y}" width="${Math.max(2, w).toFixed(1)}" height="15" rx="3" fill="${b.col}" fill-opacity="0.82" />`;
        html += `<text x="${barX0 + barMaxW + 8}" y="${y + 11}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="600">${b.val >= 0 ? "+" : ""}${b.val.toFixed(1)} ${b.unit}</text>`;
      });

      // Stability status pill
      const pillBg = isStable ? "var(--success-100)" : "var(--danger-100)";
      const pillBorder = isStable ? "var(--plot-green)" : "var(--plot-red)";
      const pillTxt = isStable ? "var(--success-700)" : "var(--danger-700)";
      const verdict = isStable
        ? "STABILIZING (C_eff > 0 · damping overcomes cross-coupled swirl)"
        : "DESTABILIZING (C_eff < 0 · cross-coupled k/Ω exceeds direct damping C)";
      html += `<rect x="${bx}" y="168" width="430" height="22" rx="4" fill="${pillBg}" stroke="${pillBorder}" stroke-width="1" />`;
      html += `<text x="${bx + 10}" y="182.5" fill="${pillTxt}" font-family="var(--font-mono)" font-size="9.5" font-weight="600">${verdict}</text>`;

      svgOrbit.innerHTML = html;
    }

    function tick(ts) {
      if (!playing) {
        rafId = null;
        return;
      }
      if (lastTs !== null) {
        const dt = Math.min(0.05, (ts - lastTs) / 1000);
        const selHz = parseFloat(sHz.value);
        // Visually readable angular velocity scaled smoothly with whirl frequency
        const visOmega = 1.2 + (selHz / 300) * 3.8;
        orbitAngle = (orbitAngle + dt * visOmega) % (2 * Math.PI);
      }
      lastTs = ts;
      renderOrbit();
      rafId = window.requestAnimationFrame(tick);
    }

    function startLoop() {
      if (playing && !rafId) {
        lastTs = null;
        rafId = window.requestAnimationFrame(tick);
      }
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activePreset = btn.dataset.freqPreset;
        if (activePreset === "fig4_blasius") {
          fricModel = "blasius";
          crMm = 0.21085;
          pOutRatio = 0.49;
          tIn = 292.21;
          sHd.value = (3.30 * 0.684).toFixed(2);
          sPre.value = 0.598;
          measKey = "fig4";
        } else if (activePreset === "fig6_blasius") {
          fricModel = "blasius";
          crMm = 0.10925;
          pOutRatio = 0.47;
          tIn = 285.02;
          sHd.value = (3.30 * 0.684).toFixed(2);
          sPre.value = 0.303;
          measKey = "fig6";
        } else if (activePreset === "fig4_moody") {
          fricModel = "moody";
          crMm = 0.21085;
          pOutRatio = 0.49;
          tIn = 292.21;
          sHd.value = (3.30 * 0.684).toFixed(2);
          sPre.value = 0.598;
          measKey = "fig4";
        } else if (activePreset === "smooth") {
          fricModel = "moody";
          crMm = 0.21085;
          pOutRatio = 0.49;
          tIn = 292.21;
          sHd.value = 0.0;
          sPre.value = 0.598;
          measKey = null;
        }
        recomputePhysics();
      });
    });

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        playing = !playing;
        updatePlayBtn();
        if (playing) startLoop();
        else renderOrbit();
      });
    }

    [sHd, sPre].forEach((el) => el.addEventListener("input", recomputePhysics));
    sHz.addEventListener("input", () => {
      renderPlots();
      renderOrbit();
    });

    updatePlayBtn();
    recomputePhysics();
    startLoop();
  }

  function initAll() {
    initAnatomy();
    initFrictionExplorer();
    initRealGasDiagram();
    initBaseFlowExplorer();
    initPerturbationMatrix();
    initFrequencyExplorer();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
