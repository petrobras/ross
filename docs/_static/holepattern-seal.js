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
    Object.assign(module.exports, {
      estimateHolePatternBlasius,
      solveHolePatternBase,
      solveHolePatternCoefficients,
    });
  }

  // =========================================================================
  // Lazy Three.js ESM loader (jsDelivr +esm shares one Three.js module instance
  // without colliding with Sphinx Book Theme's RequireJS AMD loader)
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
  // Three.js 3D Hole-Pattern & Honeycomb Seal Cutaway Builder
  // Adapted from ross/interface/frontend/components/rotor3d_shapes.js & rotor3d.js
  // =========================================================================
  function createSeal3DViewer(stageEl, statusEl) {
    if (!stageEl) return null;

    // Exact cutaway angles & constants from ross/interface/frontend/components/rotor3d_shapes.js
    const CUT = { from: Math.PI, to: 2.5 * Math.PI }; // leaves x < 0, y > 0 open so z runs left-to-right
    const SEAL_FLANGE = 1.2;
    const SEAL_HEX = 0x77aca2; // ROSS SealElement default color
    const SHAFT_HEX = 0x9aa7b4;
    const STEEL_HEX = 0xb4bcc4; // STEEL in rotor3d_solids.js

    let lib = null;
    let renderer = null;
    let scene = null;
    let camera = null;
    let controls = null;
    let rootGroup = null;
    let statorGroup = null;
    let rotorGroup = null;
    let whirlRingGroup = null;
    let flowGroup = null;
    let outlineMat = null;

    let cellInstMeshes = []; // [{ mesh, meta: [{ a, z }] }]
    let flowArrows = [];
    let disposables = [];

    let surfaceType = "hole_pattern";
    let rotorMode = "cut"; // "cut" | "full" | "ghost" | "none"
    let currentGeomKey = "";
    let currentClearDrawn = 0.065;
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
      cellInstMeshes = [];
      flowArrows = [];
      if (statorGroup) statorGroup.clear();
      if (rotorGroup) rotorGroup.clear();
      if (whirlRingGroup) whirlRingGroup.clear();
      if (flowGroup) flowGroup.clear();
    }

    function themeToken(name, fallback) {
      const v = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    }

    // Solid of revolution around z-axis with sharp corner normals (from rotor3d_solids.js)
    function revolveProfile(THREE, profile, segments) {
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

    // Analytical 3D annular sector (rIn..rOut, a0..a1, z0..z1) — exact normals, zero Earcut chord artifacts
    function sectorSolid(THREE, rIn, rOut, a0, a1, z0, z1) {
      const segA = 64;
      const triCount = segA * 8 + 4;
      const pos = new Float32Array(triCount * 9);
      const norm = new Float32Array(triCount * 9);
      let k = 0;
      const put = (x, y, z, nx, ny, nz) => {
        pos[k] = x;
        pos[k + 1] = y;
        pos[k + 2] = z;
        norm[k] = nx;
        norm[k + 1] = ny;
        norm[k + 2] = nz;
        k += 3;
      };
      const tri = (a, b, c, na, nb, nc) => {
        put(a[0], a[1], a[2], na[0], na[1], na[2]);
        put(b[0], b[1], b[2], nb[0], nb[1], nb[2]);
        put(c[0], c[1], c[2], nc[0], nc[1], nc[2]);
      };

      for (let i = 0; i < segA; i++) {
        const t0 = a0 + (i / segA) * (a1 - a0);
        const t1 = a0 + ((i + 1) / segA) * (a1 - a0);
        const c0 = Math.cos(t0), s0 = Math.sin(t0);
        const c1 = Math.cos(t1), s1 = Math.sin(t1);

        const P00 = [rOut * c0, rOut * s0, z0];
        const P01 = [rOut * c0, rOut * s0, z1];
        const P10 = [rOut * c1, rOut * s1, z0];
        const P11 = [rOut * c1, rOut * s1, z1];

        const Q00 = [rIn * c0, rIn * s0, z0];
        const Q01 = [rIn * c0, rIn * s0, z1];
        const Q10 = [rIn * c1, rIn * s1, z0];
        const Q11 = [rIn * c1, rIn * s1, z1];

        const nOut0 = [c0, s0, 0], nOut1 = [c1, s1, 0];
        const nIn0 = [-c0, -s0, 0], nIn1 = [-c1, -s1, 0];
        const nFront = [0, 0, -1], nBack = [0, 0, 1];

        // Outer cylinder
        tri(P00, P10, P11, nOut0, nOut1, nOut1);
        tri(P00, P11, P01, nOut0, nOut1, nOut0);
        // Inner cylinder
        tri(Q00, Q11, Q10, nIn0, nIn1, nIn1);
        tri(Q00, Q01, Q11, nIn0, nIn0, nIn1);
        // Front face (z0)
        tri(Q00, Q10, P10, nFront, nFront, nFront);
        tri(Q00, P10, P00, nFront, nFront, nFront);
        // Back face (z1)
        tri(Q01, P11, Q11, nBack, nBack, nBack);
        tri(Q01, P01, P11, nBack, nBack, nBack);
      }

      // Cut plane at a0 (outward normal into open cutaway: [sin a0, -cos a0, 0])
      const ca0 = Math.cos(a0), sa0 = Math.sin(a0);
      const nCut0 = [sa0, -ca0, 0];
      const A0 = [rIn * ca0, rIn * sa0, z0], A1 = [rOut * ca0, rOut * sa0, z0];
      const A2 = [rOut * ca0, rOut * sa0, z1], A3 = [rIn * ca0, rIn * sa0, z1];
      tri(A0, A1, A2, nCut0, nCut0, nCut0);
      tri(A0, A2, A3, nCut0, nCut0, nCut0);

      // Cut plane at a1 (outward normal into open cutaway: [-sin a1, cos a1, 0])
      const ca1 = Math.cos(a1), sa1 = Math.sin(a1);
      const nCut1 = [-sa1, ca1, 0];
      const B0 = [rIn * ca1, rIn * sa1, z0], B1 = [rOut * ca1, rOut * sa1, z0];
      const B2 = [rOut * ca1, rOut * sa1, z1], B3 = [rIn * ca1, rIn * sa1, z1];
      tri(B0, B2, B1, nCut1, nCut1, nCut1);
      tri(B0, B3, B2, nCut1, nCut1, nCut1);

      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
      return track(g);
    }

    function sectorCap(THREE, rIn, rOut, a0, a1, z, normalZ) {
      const segA = 64;
      const pos = new Float32Array(segA * 2 * 9);
      const norm = new Float32Array(segA * 2 * 9);
      const nz = normalZ >= 0 ? 1 : -1;
      let k = 0;
      const put = (x, y) => {
        pos[k] = x;
        pos[k + 1] = y;
        pos[k + 2] = z;
        norm[k] = 0;
        norm[k + 1] = 0;
        norm[k + 2] = nz;
        k += 3;
      };
      for (let i = 0; i < segA; i++) {
        const t0 = a0 + (i / segA) * (a1 - a0);
        const t1 = a0 + ((i + 1) / segA) * (a1 - a0);
        const c0 = Math.cos(t0), s0 = Math.sin(t0);
        const c1 = Math.cos(t1), s1 = Math.sin(t1);
        if (nz < 0) {
          put(rIn * c0, rIn * s0); put(rIn * c1, rIn * s1); put(rOut * c1, rOut * s1);
          put(rIn * c0, rIn * s0); put(rOut * c1, rOut * s1); put(rOut * c0, rOut * s0);
        } else {
          put(rIn * c0, rIn * s0); put(rOut * c1, rOut * s1); put(rIn * c1, rIn * s1);
          put(rIn * c0, rIn * s0); put(rOut * c0, rOut * s0); put(rOut * c1, rOut * s1);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
      return track(g);
    }

    // Concave cylindrical bore patch with exact (u, v) mapping for alphaMap hole punching
    function arcSurface(THREE, radius, a0, a1, z0, z1, segA, segZ) {
      const quads = segA * segZ;
      const pos = new Float32Array(quads * 18);
      const norm = new Float32Array(quads * 18);
      const uv = new Float32Array(quads * 12);
      let kp = 0;
      let ku = 0;
      const pushV = (ia, iz) => {
        const u = ia / segA;
        const v = iz / segZ;
        const a = a0 + u * (a1 - a0);
        const z = z0 + v * (z1 - z0);
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        pos[kp] = radius * ca;
        pos[kp + 1] = radius * sa;
        pos[kp + 2] = z;
        norm[kp] = -ca;
        norm[kp + 1] = -sa;
        norm[kp + 2] = 0;
        kp += 3;
        uv[ku] = u;
        uv[ku + 1] = v;
        ku += 2;
      };
      for (let ia = 0; ia < segA; ia++) {
        for (let iz = 0; iz < segZ; iz++) {
          pushV(ia, iz);
          pushV(ia, iz + 1);
          pushV(ia + 1, iz + 1);
          pushV(ia, iz);
          pushV(ia + 1, iz + 1);
          pushV(ia + 1, iz);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      return track(g);
    }

    // Notched cutaway section plate on CUT.from = π (-r, 0, z; normal +y) or CUT.to = 2.5π (0, +r, z; normal -x)
    function notchedCutPlate(THREE, rBore, rNotchDepth, rPlateOuter, z0, z1, zRows, halfNotch, which) {
      const shape = new THREE.Shape();
      shape.moveTo(rPlateOuter, z0);
      shape.lineTo(rBore, z0);
      const sorted = zRows.slice().sort((a, b) => a - b);
      for (const zr of sorted) {
        const za = Math.max(z0 + 0.004, zr - halfNotch);
        const zb = Math.min(z1 - 0.004, zr + halfNotch);
        if (zb > za + 0.002) {
          shape.lineTo(rBore, za);
          shape.lineTo(rNotchDepth, za);
          shape.lineTo(rNotchDepth, zb);
          shape.lineTo(rBore, zb);
        }
      }
      shape.lineTo(rBore, z1);
      shape.lineTo(rPlateOuter, z1);
      shape.closePath();

      const raw = new THREE.ShapeGeometry(shape);
      const g = raw.index ? raw.toNonIndexed() : raw;
      if (g !== raw) raw.dispose();
      const p = g.attributes.position.array;
      for (let i = 0; i < p.length; i += 3) {
        const r = p[i];
        const z = p[i + 1];
        if (which === "a0") {
          // CUT.from = π: (-r, 0, z), (-1,0,0)x(0,0,1) = (0, +1, 0)
          p[i] = -r;
          p[i + 1] = 0;
          p[i + 2] = z;
        } else {
          // CUT.to = 2.5π: (0, +r, z), reversed winding gives (-1, 0, 0)
          p[i] = 0;
          p[i + 1] = r;
          p[i + 2] = z;
        }
      }
      if (which === "a1") {
        for (let i = 0; i < p.length; i += 9) {
          for (let c = 0; c < 3; c++) {
            const tmp = p[i + 3 + c];
            p[i + 3 + c] = p[i + 6 + c];
            p[i + 6 + c] = tmp;
          }
        }
      }
      g.computeVertexNormals();
      return track(g);
    }

    // Saddle-projected mouth height y(x) so every cup rim vertex sits watertight on cylinder r = rBoreSurf
    function saddleMouthY(x, rBoreSurf, rMid) {
      return Math.sqrt(Math.max(0.01, rBoreSurf * rBoreSurf - x * x)) - rMid;
    }

    // Inward-facing open cup with saddle-curved mouth (seals flush to curved bore r = rBoreSurf with zero gap)
    // Includes radial ambient-occlusion vertex colors so recessed pockets have true depth shading
    function inwardCupGeometry(THREE, radius, rBoreSurf, rMid, depth, segs, thetaStart, thetaLength) {
      const y1 = 0.5 * depth;
      const aoMouth = 1.0;
      const aoWallBot = 0.46;
      const aoFloor = 0.38;
      const triCount = segs * 3;
      const pos = new Float32Array(triCount * 9);
      const norm = new Float32Array(triCount * 9);
      const col = new Float32Array(triCount * 9);
      let k = 0;
      const put = (x, y, z, nx, ny, nz, ao) => {
        pos[k] = x;
        pos[k + 1] = y;
        pos[k + 2] = z;
        norm[k] = nx;
        norm[k + 1] = ny;
        norm[k + 2] = nz;
        col[k] = ao;
        col[k + 1] = ao;
        col[k + 2] = ao;
        k += 3;
      };
      for (let s = 0; s < segs; s++) {
        const t0 = thetaStart + (s / segs) * thetaLength;
        const t1 = thetaStart + ((s + 1) / segs) * thetaLength;
        const s0 = Math.sin(t0), c0 = Math.cos(t0);
        const s1 = Math.sin(t1), c1 = Math.cos(t1);
        const x0 = radius * s0, z0 = radius * c0;
        const x1 = radius * s1, z1 = radius * c1;
        const y0a = saddleMouthY(x0, rBoreSurf, rMid);
        const y0b = saddleMouthY(x1, rBoreSurf, rMid);

        const sm = segs <= 8 ? Math.sin(0.5 * (t0 + t1)) : null;
        const cm = segs <= 8 ? Math.cos(0.5 * (t0 + t1)) : null;
        const nx0 = sm !== null ? -sm : -s0;
        const nz0 = cm !== null ? -cm : -c0;
        const nx1 = sm !== null ? -sm : -s1;
        const nz1 = cm !== null ? -cm : -c1;

        // Inward side wall: (A, D, C) and (A, C, B) give U x T = (-sin t, 0, -cos t) inward
        put(x0, y0a, z0, nx0, 0, nz0, aoMouth);
        put(x0, y1, z0, nx0, 0, nz0, aoWallBot);
        put(x1, y1, z1, nx1, 0, nz1, aoWallBot);

        put(x0, y0a, z0, nx0, 0, nz0, aoMouth);
        put(x1, y1, z1, nx1, 0, nz1, aoWallBot);
        put(x1, y0b, z1, nx1, 0, nz1, aoMouth);

        // Blind floor at y1 facing -y (toward shaft bore)
        put(0, y1, 0, 0, -1, 0, aoFloor);
        put(x1, y1, z1, 0, -1, 0, aoWallBot);
        put(x0, y1, z0, 0, -1, 0, aoWallBot);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
      g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      return track(g);
    }

    // Opaque outward-facing metallic wrapper around each cup so neighboring hole walls can never show through
    function outerCupShellGeometry(THREE, radius, rBoreSurf, rMid, depth, segs, thetaStart, thetaLength) {
      const y1 = 0.5 * depth + 0.0008;
      const triCount = segs * 3;
      const pos = new Float32Array(triCount * 9);
      const norm = new Float32Array(triCount * 9);
      let k = 0;
      const put = (x, y, z, nx, ny, nz) => {
        pos[k] = x;
        pos[k + 1] = y;
        pos[k + 2] = z;
        norm[k] = nx;
        norm[k + 1] = ny;
        norm[k + 2] = nz;
        k += 3;
      };
      for (let s = 0; s < segs; s++) {
        const t0 = thetaStart + (s / segs) * thetaLength;
        const t1 = thetaStart + ((s + 1) / segs) * thetaLength;
        const s0 = Math.sin(t0), c0 = Math.cos(t0);
        const s1 = Math.sin(t1), c1 = Math.cos(t1);
        const x0 = radius * s0, z0 = radius * c0;
        const x1 = radius * s1, z1 = radius * c1;
        const y0a = saddleMouthY(x0, rBoreSurf, rMid);
        const y0b = saddleMouthY(x1, rBoreSurf, rMid);

        // Outward side wall: (A, B, C) and (A, C, D) give T x U = (+sin t, 0, +cos t) outward
        put(x0, y0a, z0, s0, 0, c0);
        put(x1, y0b, z1, s1, 0, c1);
        put(x1, y1, z1, s1, 0, c1);

        put(x0, y0a, z0, s0, 0, c0);
        put(x1, y1, z1, s1, 0, c1);
        put(x0, y1, z0, s0, 0, c0);

        // Outer bottom cap facing +y
        put(0, y1, 0, 0, 1, 0);
        put(x0, y1, z0, 0, 1, 0);
        put(x1, y1, z1, 0, 1, 0);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
      return track(g);
    }

    // Hollow 6-sided metallic foil prism for honeycomb cell walls (saddle-projected onto cylindrical bore)
    function hollowHexPrismGeometry(THREE, rIn, rOut, rBoreSurf, rMid, depth) {
      const y1 = 0.5 * depth;
      const segs = 6;
      const pos = new Float32Array(segs * 6 * 9);
      const norm = new Float32Array(segs * 6 * 9);
      let k = 0;
      const put = (x, y, z, nx, ny, nz) => {
        pos[k] = x;
        pos[k + 1] = y;
        pos[k + 2] = z;
        norm[k] = nx;
        norm[k + 1] = ny;
        norm[k + 2] = nz;
        k += 3;
      };
      for (let s = 0; s < segs; s++) {
        const t0 = (s / segs) * Math.PI * 2;
        const t1 = ((s + 1) / segs) * Math.PI * 2;
        const tm = 0.5 * (t0 + t1);
        const s0 = Math.sin(t0), c0 = Math.cos(t0);
        const s1 = Math.sin(t1), c1 = Math.cos(t1);
        const sm = Math.sin(tm), cm = Math.cos(tm);

        const ox0 = rOut * s0, oz0 = rOut * c0;
        const ox1 = rOut * s1, oz1 = rOut * c1;
        const ix0 = rIn * s0, iz0 = rIn * c0;
        const ix1 = rIn * s1, iz1 = rIn * c1;

        const oy0 = saddleMouthY(ox0, rBoreSurf, rMid);
        const oy1 = saddleMouthY(ox1, rBoreSurf, rMid);
        const iy0 = saddleMouthY(ix0, rBoreSurf, rMid);
        const iy1 = saddleMouthY(ix1, rBoreSurf, rMid);

        // Outer wall: (A, B, C) and (A, C, D) -> T x U outward
        put(ox0, oy0, oz0, sm, 0, cm);
        put(ox1, oy1, oz1, sm, 0, cm);
        put(ox1, y1, oz1, sm, 0, cm);
        put(ox0, oy0, oz0, sm, 0, cm);
        put(ox1, y1, oz1, sm, 0, cm);
        put(ox0, y1, oz0, sm, 0, cm);

        // Inner wall: (A, D, C) and (A, C, B) -> U x T inward
        put(ix0, iy0, iz0, -sm, 0, -cm);
        put(ix0, y1, iz0, -sm, 0, -cm);
        put(ix1, y1, iz1, -sm, 0, -cm);
        put(ix0, iy0, iz0, -sm, 0, -cm);
        put(ix1, y1, iz1, -sm, 0, -cm);
        put(ix1, iy1, iz1, -sm, 0, -cm);

        // Top foil rim facing bore (-y)
        put(ix0, iy0, iz0, 0, -1, 0);
        put(ox1, oy1, oz1, 0, -1, 0);
        put(ox0, oy0, oz0, 0, -1, 0);
        put(ix0, iy0, iz0, 0, -1, 0);
        put(ix1, iy1, iz1, 0, -1, 0);
        put(ox1, oy1, oz1, 0, -1, 0);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
      return track(g);
    }

    function addOutline(THREE, parent, geom) {
      if (!outlineMat) return;
      const edges = track(new THREE.EdgesGeometry(geom, 28));
      const lines = new THREE.LineSegments(edges, outlineMat);
      parent.add(lines);
    }

    function buildPerforatedAlphaTexture(THREE, rBore, a0, a1, z0, z1, centres, zRows, rHole) {
      const W = 2048;
      const H = 768;
      const canvas = document.createElement("canvas");
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#000000";

      const spanA = a1 - a0;
      const arcLen = rBore * spanA;
      const axLen = z1 - z0;
      const rx = (rHole / arcLen) * W;
      const ry = (rHole / axLen) * H;

      const punch = (a, z) => {
        const cx = ((a - a0) / spanA) * W;
        const cy = (1.0 - (z - z0) / axLen) * H;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
      };
      for (const [a, z] of centres) punch(a, z);
      for (const zr of zRows) {
        punch(a0, zr);
        punch(a1, zr);
      }
      const tex = new THREE.CanvasTexture(canvas);
      tex.needsUpdate = true;
      return track(tex);
    }

    // Staggered 60° triangular grid of cells on the cutaway bore
    function computeCellGrid(a0, a1, z0, z1, radius, pitch, marginFactor) {
      const zStart = z0 + 0.65 * pitch;
      const zEnd = z1 - 0.65 * pitch;
      const spacingZ = (Math.sqrt(3) / 2) * pitch;
      const rows = Math.max(1, Math.floor((zEnd - zStart) / spacingZ) + 1);
      const firstZ = 0.5 * (zStart + zEnd) - 0.5 * (rows - 1) * spacingZ;
      const stepA = pitch / radius;
      const marginA = marginFactor * stepA;
      const centres = [];
      const zRows = [];
      for (let r = 0; r < rows; r++) {
        const z = firstZ + r * spacingZ;
        zRows.push(z);
        const offset = r % 2 === 1 ? 0.5 * stepA : 0.0;
        for (let a = a0 + marginA + offset; a <= a1 - marginA + 1e-6; a += stepA) {
          centres.push([a, z]);
        }
      }
      return { centres, zRows };
    }

    function rebuildGeometry(hdMm, gamma, crMm) {
      if (!isReady || !lib) return;
      const { THREE } = lib;
      const key = `${surfaceType}|${rotorMode}|${hdMm.toFixed(2)}|${gamma.toFixed(2)}|${crMm.toFixed(2)}`;
      if (key === currentGeomKey) return;
      currentGeomKey = key;

      clearModelDisposables();

      const rShaft = 1.0;
      const w = 1.50;
      const z0 = -0.5 * w;
      const z1 = 0.5 * w;
      const zFlange = z0 + 0.80 * w; // textured bore spans z0 .. zFlange (length 1.20)

      // Exaggerate tiny physical radial clearance (~0.0035 R) so gap & whirl orbit read clearly
      const clearDrawn = 0.044 + ((crMm - 0.10) / 0.30) * 0.068;
      currentClearDrawn = clearDrawn;
      const rBore = rShaft + clearDrawn;
      const hasCells = hdMm > 0.04 && gamma > 0.02;
      const depthDrawn = hasCells ? Math.max(0.018, (hdMm / 4.5) * 0.19) : 0.0;
      const rBack = rBore + depthDrawn;
      // Keep backing inner cylinder just outside flat cup floor corners sqrt(rBack^2 + rCell^2)
      const rBackingIn = hasCells ? Math.hypot(rBack, 0.095) + 0.003 : rBore;
      // Match SYMBOL.seal (radius: 1.25 * r) & SEAL_FLANGE (1.2 * R) from rotor3d_layout.js
      const rOuter = Math.max(1.25 * rShaft, rBackingIn + 0.11);
      const rFlange = SEAL_FLANGE * rOuter;
      const rFlangeIn = rShaft + 0.52 * clearDrawn; // stepped flange collar (1.02 * r vs 1.04 * r in cutAwayStator)

      // Match FINISHES.metal ({ metalness: 0.78, roughness: 0.3 }) from rotor3d_parts.js
      const statorMat = track(
        new THREE.MeshStandardMaterial({
          color: SEAL_HEX,
          metalness: 0.78,
          roughness: 0.30,
        })
      );
      const statorDoubleMat = track(
        new THREE.MeshStandardMaterial({
          color: SEAL_HEX,
          metalness: 0.78,
          roughness: 0.30,
          side: THREE.DoubleSide,
        })
      );
      const steelMat = track(
        new THREE.MeshStandardMaterial({
          color: STEEL_HEX,
          metalness: 0.78,
          roughness: 0.30,
        })
      );
      const cellCupMat = track(
        new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          metalness: 0.25,
          roughness: 0.62,
        })
      );

      // 1. Outer cutaway stator housing + bolted flange (matches cutAwayStator in rotor3d_shapes.js:487-500)
      const backingGeom = sectorSolid(THREE, rBackingIn, rOuter, CUT.from, CUT.to, z0, zFlange);
      const backingMesh = new THREE.Mesh(backingGeom, statorMat);
      backingMesh.castShadow = true;
      backingMesh.receiveShadow = true;
      statorGroup.add(backingMesh);
      addOutline(THREE, statorGroup, backingGeom);

      const flangeGeom = sectorSolid(THREE, rFlangeIn, rFlange, CUT.from, CUT.to, zFlange, z1);
      const flangeMesh = new THREE.Mesh(flangeGeom, statorMat);
      flangeMesh.castShadow = true;
      flangeMesh.receiveShadow = true;
      statorGroup.add(flangeMesh);
      addOutline(THREE, statorGroup, flangeGeom);

      // 6 steel hex bolts on outer flange face (exact formula from cutAwayStator in rotor3d_shapes.js:494-499)
      const nBolts = 6;
      const rBoltCircle = 0.5 * (1 + SEAL_FLANGE) * rOuter;
      const boltRadius = 0.06 * rOuter;
      const boltHeight = 0.05 * rOuter;
      for (let i = 0; i < nBolts; i++) {
        const a = CUT.from + ((i + 0.5) / nBolts) * (CUT.to - CUT.from);
        const boltG = track(new THREE.CylinderGeometry(boltRadius, boltRadius, boltHeight, 6));
        boltG.rotateX(Math.PI / 2);
        boltG.translate(rBoltCircle * Math.cos(a), rBoltCircle * Math.sin(a), z1 + 0.5 * boltHeight);
        const flatBolt = boltG.index ? track(boltG.toNonIndexed()) : boltG;
        flatBolt.computeVertexNormals();
        const bm = new THREE.Mesh(flatBolt, steelMat);
        statorGroup.add(bm);
        addOutline(THREE, statorGroup, flatBolt);
      }

      // 2. Textured bore liner (Hole-Pattern vs. Honeycomb)
      const dummy = new THREE.Object3D();
      const zAxis = new THREE.Vector3(0, 0, 1);

      if (hasCells && surfaceType === "hole_pattern") {
        // Match pitch = 0.14 * r and margin = 0.6 * step from cellCentres in rotor3d_shapes.js:507-531
        const pitch = 0.14 * rBore;
        const cellArea = (Math.sqrt(3) / 2) * pitch * pitch;
        const rHole = Math.min(0.455 * pitch, Math.max(0.014, Math.sqrt((gamma * cellArea) / Math.PI)));
        const { centres, zRows } = computeCellGrid(CUT.from, CUT.to, z0, zFlange, rBore, pitch, 0.82);

        // Perforated inner bore cylinder shell
        const alphaTex = buildPerforatedAlphaTexture(THREE, rBore, CUT.from, CUT.to, z0, zFlange, centres, zRows, rHole);
        const boreMat = track(
          new THREE.MeshStandardMaterial({
            color: SEAL_HEX,
            metalness: 0.78,
            roughness: 0.30,
            alphaMap: alphaTex,
            alphaTest: 0.5,
            side: THREE.DoubleSide,
          })
        );
        const boreGeom = arcSurface(THREE, rBore, CUT.from, CUT.to, z0, zFlange, 120, 40);
        statorGroup.add(new THREE.Mesh(boreGeom, boreMat));

        // Watertight front inlet cap & rear shoulder between rBore and rBackingIn
        const frontCap = sectorCap(THREE, rBore, rBackingIn, CUT.from, CUT.to, z0, -1);
        const backCap = sectorCap(THREE, rBore, rBackingIn, CUT.from, CUT.to, zFlange, 1);
        statorGroup.add(new THREE.Mesh(frontCap, statorDoubleMat));
        statorGroup.add(new THREE.Mesh(backCap, statorDoubleMat));
        addOutline(THREE, statorGroup, frontCap);

        // Double-sided notched cutaway section faces on CUT.from and CUT.to
        const cutPlate0 = notchedCutPlate(THREE, rBore, rBack, rBackingIn, z0, zFlange, zRows, rHole, "a0");
        const cutPlate1 = notchedCutPlate(THREE, rBore, rBack, rBackingIn, z0, zFlange, zRows, rHole, "a1");
        statorGroup.add(new THREE.Mesh(cutPlate0, statorDoubleMat));
        statorGroup.add(new THREE.Mesh(cutPlate1, statorDoubleMat));
        addOutline(THREE, statorGroup, cutPlate0);
        addOutline(THREE, statorGroup, cutPlate1);

        // Full 3D recessed blind hole cups across bore (saddle-curved mouth + opaque outer stator shell)
        const rMid = rBore + 0.5 * depthDrawn;
        const rCup = rHole * 1.028;
        const rBoreSeal = rBore + 0.0005;
        if (centres.length > 0) {
          const cupGeo = inwardCupGeometry(THREE, rCup, rBoreSeal, rMid, depthDrawn, 20, 0, Math.PI * 2);
          const shellGeo = outerCupShellGeometry(THREE, rCup * 1.008, rBoreSeal + 0.0006, rMid, depthDrawn, 20, 0, Math.PI * 2);
          const inst = new THREE.InstancedMesh(cupGeo, cellCupMat, centres.length);
          const shellInst = new THREE.InstancedMesh(shellGeo, statorMat, centres.length);
          const meta = [];
          centres.forEach(([a, z], idx) => {
            dummy.position.set(rMid * Math.cos(a), rMid * Math.sin(a), z);
            dummy.quaternion.setFromAxisAngle(zAxis, a - 0.5 * Math.PI);
            dummy.updateMatrix();
            inst.setMatrixAt(idx, dummy.matrix);
            shellInst.setMatrixAt(idx, dummy.matrix);
            inst.setColorAt(idx, new THREE.Color(0x16191c));
            meta.push({ a, z });
          });
          inst.instanceMatrix.needsUpdate = true;
          shellInst.instanceMatrix.needsUpdate = true;
          if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
          statorGroup.add(inst, shellInst);
          cellInstMeshes.push({ mesh: inst, meta });
        }

        // Half-cylinder recessed pockets along CUT.from = π and CUT.to = 2.5π (saddle-sealed + outer stator shell)
        if (zRows.length > 0) {
          const halfGeo0 = inwardCupGeometry(THREE, rCup, rBoreSeal, rMid, depthDrawn, 14, Math.PI, Math.PI);
          const halfShell0 = outerCupShellGeometry(THREE, rCup * 1.008, rBoreSeal + 0.0006, rMid, depthDrawn, 14, Math.PI, Math.PI);
          const halfInst0 = new THREE.InstancedMesh(halfGeo0, cellCupMat, zRows.length);
          const halfShellInst0 = new THREE.InstancedMesh(halfShell0, statorMat, zRows.length);
          const meta0 = [];
          zRows.forEach((zr, idx) => {
            dummy.position.set(rMid * Math.cos(CUT.from), rMid * Math.sin(CUT.from), zr);
            dummy.quaternion.setFromAxisAngle(zAxis, CUT.from - 0.5 * Math.PI);
            dummy.updateMatrix();
            halfInst0.setMatrixAt(idx, dummy.matrix);
            halfShellInst0.setMatrixAt(idx, dummy.matrix);
            halfInst0.setColorAt(idx, new THREE.Color(0x16191c));
            meta0.push({ a: CUT.from, z: zr });
          });
          halfInst0.instanceMatrix.needsUpdate = true;
          halfShellInst0.instanceMatrix.needsUpdate = true;
          statorGroup.add(halfInst0, halfShellInst0);
          cellInstMeshes.push({ mesh: halfInst0, meta: meta0 });

          const halfGeo1 = inwardCupGeometry(THREE, rCup, rBoreSeal, rMid, depthDrawn, 14, 0, Math.PI);
          const halfShell1 = outerCupShellGeometry(THREE, rCup * 1.008, rBoreSeal + 0.0006, rMid, depthDrawn, 14, 0, Math.PI);
          const halfInst1 = new THREE.InstancedMesh(halfGeo1, cellCupMat, zRows.length);
          const halfShellInst1 = new THREE.InstancedMesh(halfShell1, statorMat, zRows.length);
          const meta1 = [];
          zRows.forEach((zr, idx) => {
            dummy.position.set(rMid * Math.cos(CUT.to), rMid * Math.sin(CUT.to), zr);
            dummy.quaternion.setFromAxisAngle(zAxis, CUT.to - 0.5 * Math.PI);
            dummy.updateMatrix();
            halfInst1.setMatrixAt(idx, dummy.matrix);
            halfShellInst1.setMatrixAt(idx, dummy.matrix);
            halfInst1.setColorAt(idx, new THREE.Color(0x16191c));
            meta1.push({ a: CUT.to, z: zr });
          });
          halfInst1.instanceMatrix.needsUpdate = true;
          halfShellInst1.instanceMatrix.needsUpdate = true;
          statorGroup.add(halfInst1, halfShellInst1);
          cellInstMeshes.push({ mesh: halfInst1, meta: meta1 });
        }
      } else if (hasCells && surfaceType === "honeycomb") {
        // Brazed hexagonal honeycomb foil cells (matches honeycombSeal in rotor3d_shapes.js:547-579)
        const size = 0.075 * rShaft;
        const pitch = Math.sqrt(3) * size;
        const rMid = rBore + 0.5 * depthDrawn;
        const rHexNom = size;
        const rHexOut = rHexNom * 1.015;
        const effGamma = Math.min(0.90, Math.max(0.10, gamma));
        const rHexIn = Math.sqrt(effGamma) * rHexNom;

        const { centres } = computeCellGrid(CUT.from, CUT.to, z0, zFlange, rMid, pitch, 0.45);
        if (centres.length > 0) {
          const foilGeo = hollowHexPrismGeometry(THREE, rHexIn, rHexOut, rBore, rMid, depthDrawn);
          const foilInst = new THREE.InstancedMesh(foilGeo, steelMat, centres.length);

          const cupGeo = inwardCupGeometry(THREE, rHexIn * 0.994, rBore + 0.0005, rMid, depthDrawn * 0.99, 6, 0, Math.PI * 2);
          const cupInst = new THREE.InstancedMesh(cupGeo, cellCupMat, centres.length);
          const meta = [];

          centres.forEach(([a, z], idx) => {
            dummy.position.set(rMid * Math.cos(a), rMid * Math.sin(a), z);
            dummy.quaternion.setFromAxisAngle(zAxis, a - 0.5 * Math.PI);
            dummy.updateMatrix();
            foilInst.setMatrixAt(idx, dummy.matrix);
            cupInst.setMatrixAt(idx, dummy.matrix);
            cupInst.setColorAt(idx, new THREE.Color(0x16191c));
            meta.push({ a, z });
          });
          foilInst.instanceMatrix.needsUpdate = true;
          cupInst.instanceMatrix.needsUpdate = true;
          if (cupInst.instanceColor) cupInst.instanceColor.needsUpdate = true;
          statorGroup.add(foilInst, cupInst);
          cellInstMeshes.push({ mesh: cupInst, meta });
        }
      }

      // 3. Spinning & Whirling Rotor Shaft ("cut" | "full" | "ghost" | "none")
      if (rotorMode !== "none") {
        const zS0 = rotorMode === "cut" ? -0.06 * w : -0.66 * w;
        const zS1 = 0.66 * w;
        const ch = 0.045;
        const shaftProfile = [
          [0, zS0],
          [rShaft - ch, zS0],
          [rShaft, zS0 + ch],
          [rShaft, zS1 - ch],
          [rShaft - ch, zS1],
          [0, zS1],
          [0, zS0],
        ];
        const shaftGeo = revolveProfile(THREE, shaftProfile, 64);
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

        // Axial spin-reference flutes / keyway bars on shaft surface so rotation ω is visible
        if (!isGhost) {
          const barMat = track(
            new THREE.MeshStandardMaterial({
              color: 0x3b556e,
              metalness: 0.65,
              roughness: 0.38,
            })
          );
          const barLen = (zS1 - zS0) - 2.4 * ch;
          const zBarMid = 0.5 * (zS0 + zS1);
          for (let b = 0; b < 6; b++) {
            const ba = (b / 6) * Math.PI * 2;
            const barG = track(new THREE.BoxGeometry(0.028, 0.010, barLen));
            barG.translate(0, rShaft + 0.001, zBarMid);
            barG.rotateZ(ba - 0.5 * Math.PI);
            rotorGroup.add(new THREE.Mesh(barG, barMat));
          }
        }
      }

      // 4. Circular whirl-orbit guide ring & instantaneous displacement vector h₁(t) on front shaft face
      const zOrbitPlane = (rotorMode === "cut" ? -0.06 * w : -0.66 * w) - 0.012;
      const rVis = 0.38 * clearDrawn * 3.6;
      const orbitPts = [];
      for (let i = 0; i <= 64; i++) {
        const a = (i / 64) * Math.PI * 2;
        orbitPts.push(new THREE.Vector3(rVis * Math.cos(a), rVis * Math.sin(a), zOrbitPlane));
      }
      const orbitGeo = track(new THREE.BufferGeometry().setFromPoints(orbitPts));
      const orbitMat = track(new THREE.LineBasicMaterial({ color: 0xd62728, transparent: true, opacity: 0.75 }));
      const orbitLoop = new THREE.Line(orbitGeo, orbitMat);
      orbitLoop.name = "orbit-ring";
      whirlRingGroup.add(orbitLoop);

      const vecGeo = track(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, 0, zOrbitPlane),
          new THREE.Vector3(rVis, 0, zOrbitPlane),
        ])
      );
      const vecLine = new THREE.Line(
        vecGeo,
        track(new THREE.LineBasicMaterial({ color: 0xd62728 }))
      );
      vecLine.name = "orbit-vec";
      whirlRingGroup.add(vecLine);

      const tipGeo = track(new THREE.SphereGeometry(0.022, 14, 10));
      const tipMesh = new THREE.Mesh(tipGeo, track(new THREE.MeshBasicMaterial({ color: 0xd62728 })));
      tipMesh.name = "orbit-tip";
      tipMesh.userData.zPlane = zOrbitPlane;
      whirlRingGroup.add(tipMesh);

      // 5. Animated helical bulk-flow streamlines gliding through the annular clearance
      const coneGeo = track(new THREE.ConeGeometry(0.019, 0.068, 10));
      const nStream = 14;
      for (let s = 0; s < nStream; s++) {
        const arrowMat = track(
          new THREE.MeshBasicMaterial({
            color: 0xff7f0e,
            transparent: true,
            opacity: 0.85,
          })
        );
        const cone = new THREE.Mesh(coneGeo, arrowMat);
        flowGroup.add(cone);
        flowArrows.push({
          mesh: cone,
          seedU: s / nStream,
          baseTheta: 1.12 * Math.PI + (s % 5) * 0.30 * Math.PI,
        });
      }
    }

    function updateFrame(tPhase, mode, hdMm, gamma, crMm) {
      if (!isReady || !lib || !renderer) return;
      rebuildGeometry(hdMm, gamma, crMm);

      const { THREE } = lib;
      const w = 1.50;
      const z0 = -0.5 * w;
      const zFlange = z0 + 0.80 * w;

      // Advance rotor spin smoothly when phase advances
      let dPhase = tPhase - lastSpinPhase;
      if (dPhase < -Math.PI) dPhase += 2 * Math.PI;
      if (Math.abs(dPhase) < 1.0) spinAngle = (spinAngle + dPhase * 1.8) % (2 * Math.PI);
      lastSpinPhase = tPhase;

      // Eccentric forward whirl displacement of rotor center
      const eWhirl = mode === "whirl" ? 0.38 * currentClearDrawn : 0.0;
      const ex = eWhirl * Math.cos(tPhase);
      const ey = eWhirl * Math.sin(tPhase);
      rotorGroup.position.set(ex, ey, 0);
      rotorGroup.rotation.z = spinAngle;

      // Update front whirl indicator vector (hidden in Bore Only mode)
      const showWhirlHud = mode === "whirl" && rotorMode !== "none";
      whirlRingGroup.visible = showWhirlHud;
      flowGroup.visible = rotorMode !== "none";
      if (showWhirlHud) {
        const rVis = 0.38 * currentClearDrawn * 3.6;
        const vx = rVis * Math.cos(tPhase);
        const vy = rVis * Math.sin(tPhase);
        const vecLine = whirlRingGroup.getObjectByName("orbit-vec");
        const tipMesh = whirlRingGroup.getObjectByName("orbit-tip");
        if (vecLine) {
          const arr = vecLine.geometry.attributes.position.array;
          arr[3] = vx;
          arr[4] = vy;
          vecLine.geometry.attributes.position.needsUpdate = true;
        }
        if (tipMesh) tipMesh.position.set(vx, vy, tipMesh.userData.zPlane || -0.1);
      }

      // Color every 3D blind hole / honeycomb cell interior by live physics
      const cBase = new THREE.Color(0x1b2a38);
      const cComp = new THREE.Color(0xff7f0e); // +p1 compression into cell
      const cExp = new THREE.Color(0x17becf);  // -p1 expansion out of cell
      const cLowP = new THREE.Color(0x1f77b4); // steady exit low p0
      const tmp = new THREE.Color();

      for (const { mesh, meta } of cellInstMeshes) {
        for (let i = 0; i < meta.length; i++) {
          const { a, z } = meta[i];
          const zNorm = Math.min(1, Math.max(0, (z - z0) / (zFlange - z0)));
          if (mode === "whirl") {
            // Minimum film thickness sits along (cos tPhase, sin tPhase); acoustic cell storage lags slightly
            const p1 = Math.cos(a - (tPhase - 0.52)) * (0.55 + 0.45 * Math.sin(Math.PI * (0.15 + 0.75 * zNorm)));
            if (p1 >= 0) {
              tmp.copy(cBase).lerp(cComp, Math.min(0.92, p1 * 0.92));
            } else {
              tmp.copy(cBase).lerp(cExp, Math.min(0.92, -p1 * 0.92));
            }
          } else {
            // Steady axial Fanno-like pressure drop p0(z) from inlet to outlet
            const p0Frac = Math.pow(1.0 - 0.82 * zNorm, 0.62);
            tmp.copy(cLowP).lerp(cComp, p0Frac).lerp(cBase, 0.32);
          }
          mesh.setColorAt(i, tmp);
        }
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      }

      // Animate helical through-flow arrows in annular clearance
      const rFlow = 1.0 + 0.52 * currentClearDrawn;
      const upVec = new THREE.Vector3(0, 1, 0);
      const tang = new THREE.Vector3();
      const flowProg = (tPhase / (2 * Math.PI)) % 1.0;
      for (const fa of flowArrows) {
        const s = (fa.seedU + flowProg) % 1.0;
        const z = -0.82 + s * 1.64;
        const theta = fa.baseTheta + 0.62 * (z + 0.82); // preswirl + rotor drag swirl
        // Keep streamline arrows inside the cutaway stator sector so they frame the bore cleanly
        const x = rFlow * Math.cos(theta) + 0.35 * ex;
        const y = rFlow * Math.sin(theta) + 0.35 * ey;
        fa.mesh.position.set(x, y, z);
        tang.set(-rFlow * 0.62 * Math.sin(theta), rFlow * 0.62 * Math.cos(theta), 1.0).normalize();
        fa.mesh.quaternion.setFromUnitVectors(upVec, tang);
        if (mode === "whirl") {
          const p1 = Math.cos(theta - (tPhase - 0.52));
          fa.mesh.material.color.copy(p1 >= 0 ? cComp : cExp);
        } else {
          fa.mesh.material.color.copy(cLowP).lerp(cComp, 1.0 - s);
        }
      }

      if (isVisible) renderer.render(scene, camera);
    }

    function setCameraPreset(preset) {
      if (!camera || !controls) return;
      // Camera directions use x < 0, y > 0, z < 0 (matching DIRECTIONS.iso in rotor3d_views.js)
      // so axial z runs left-to-right just like ROSS's 2D figures and ross-interface 3D view.
      if (preset === "bore") {
        camera.position.set(-1.18, 0.88, -1.02);
        controls.target.set(0.42, -0.42, -0.14);
      } else if (preset === "axial") {
        camera.position.set(-0.06, 0.06, -4.55);
        controls.target.set(0, -0.04, 0);
      } else {
        camera.position.set(-3.55, 2.18, -3.70);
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

        // Camera-mounted fill light + key directional light & soft floor shadow (from rotor3d.js)
        const fill = new THREE.DirectionalLight(0xffffff, 0.65);
        fill.position.set(0.6, 0.9, 0.4);
        camera.add(fill);

        const sun = new THREE.DirectionalLight(0xffffff, 1.35);
        sun.position.set(-2.2, 4.2, -1.8);
        sun.castShadow = true;
        sun.shadow.mapSize.set(1024, 1024);
        sun.shadow.camera.near = 0.5;
        sun.shadow.camera.far = 12;
        const sh = 2.2;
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
        floor.position.y = -1.62;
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
        whirlRingGroup = new THREE.Group();
        flowGroup = new THREE.Group();
        rootGroup.add(statorGroup, rotorGroup, whirlRingGroup, flowGroup);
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
          statusEl.textContent = "3D WebGL view unavailable (" + (err && err.message ? err.message : "check connection") + ")";
        }
      });

    return {
      ready: initPromise,
      onChange(fn) {
        initPromise.then(() => {
          if (controls) controls.addEventListener("change", fn);
        });
      },
      setSurface(next) {
        surfaceType = next;
        currentGeomKey = "";
      },
      getSurface() {
        return surfaceType;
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
  // Figure 1 · Interactive 3D & 2D Hole-Pattern / Honeycomb Seal Anatomy
  // =========================================================================
  function initAnatomy() {
    const svg = document.getElementById("hp-anatomy-svg");
    if (!svg) return;

    const panel3d = document.getElementById("hp-3d-panel");
    const panel2d = document.getElementById("hp-2d-panel");
    const stage3d = document.getElementById("hp-3d-stage");
    const status3d = document.getElementById("hp-3d-status");
    const legend3d = document.getElementById("hp-3d-legend");

    const viewBtns = document.querySelectorAll(".seg-btn[data-hp-view]");
    const modeBtns = document.querySelectorAll(".seg-btn[data-hp-mode]");
    const surfBtns = document.querySelectorAll(".seg-btn[data-hp3d-surf]");
    const rotorBtns = document.querySelectorAll(".seg-btn[data-hp3d-rotor]");
    const camBtns = document.querySelectorAll("[data-hp3d-cam]");

    const playBtn = document.getElementById("hp-anat-play");
    const sDepth = document.getElementById("hp-anat-hd");
    const sGamma = document.getElementById("hp-anat-gamma");
    const sCr = document.getElementById("hp-anat-cr");

    let viewMode = "3d"; // "3d" | "2d" | "both"
    let mode = "whirl";
    let playing = !prefersReducedMotion;
    let phase = 0;
    let lastTs = null;
    let rafId = null;

    const viewer3d = createSeal3DViewer(stage3d, status3d);
    if (viewer3d) {
      viewer3d.ready.then(() => render(phase));
      viewer3d.onChange(() => {
        if (!playing) render(phase);
      });
    }

    function updateLegendHud() {
      if (!legend3d) return;
      const surfLabel =
        viewer3d && viewer3d.getSurface() === "honeycomb"
          ? `<span class="seal3d-chip"><span class="seal3d-dot" style="background:#d0d8e0;"></span>Honeycomb foil</span>`
          : `<span class="seal3d-chip"><span class="seal3d-dot" style="background:#77ACA2;"></span>Stator (#77ACA2)</span>`;
      if (mode === "whirl") {
        legend3d.innerHTML =
          surfLabel +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>+p₁ compression</span>` +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-cyan);"></span>−p₁ expansion</span>`;
      } else {
        legend3d.innerHTML =
          surfLabel +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-orange);"></span>Inlet high p₀</span>` +
          `<span class="seal3d-chip"><span class="seal3d-dot" style="background:var(--plot-blue);"></span>Exit low p₀</span>`;
      }
    }

    function applyViewVisibility() {
      if (panel3d) panel3d.style.display = viewMode === "2d" ? "none" : "";
      if (panel2d) panel2d.style.display = viewMode === "3d" ? "none" : "";
      if (viewer3d && viewMode !== "2d") {
        viewer3d.resize();
      }
    }

    function updatePlayBtn() {
      if (!playBtn) return;
      playBtn.textContent = playing ? "⏸ Pause" : "▶ Animate";
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    }

    function render(tPhase) {
      const hdMm = parseFloat(sDepth.value);
      const gamma = parseFloat(sGamma.value);
      const crMm = parseFloat(sCr.value);
      const isHoney = viewer3d && viewer3d.getSurface() === "honeycomb";
      const dMm = isHoney ? 1.57 : 3.18;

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

      if (viewer3d && viewMode !== "2d") {
        viewer3d.updateFrame(tPhase, mode, hdMm, gamma, crMm);
      }
      if (viewMode === "3d") return;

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

    viewBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        viewBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        viewMode = btn.dataset.hpView;
        applyViewVisibility();
        render(phase);
      });
    });

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        modeBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        mode = btn.dataset.hpMode;
        updateLegendHud();
        render(phase);
      });
    });

    surfBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        surfBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const nextSurf = btn.dataset.hp3dSurf;
        if (viewer3d) viewer3d.setSurface(nextSurf);
        if (nextSurf === "honeycomb") {
          sDepth.value = "2.30";
          sGamma.value = "0.84";
          sCr.value = "0.24";
        } else {
          sDepth.value = "3.30";
          sGamma.value = "0.68";
          sCr.value = "0.20";
        }
        updateLegendHud();
        render(phase);
      });
    });

    rotorBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        rotorBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        if (viewer3d) viewer3d.setRotorMode(btn.dataset.hp3dRotor);
        render(phase);
      });
    });

    camBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        if (viewer3d) viewer3d.setCameraPreset(btn.dataset.hp3dCam);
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
    applyViewVisibility();
    updateLegendHud();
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
        "holepattern_seal.py:1619",
      ],
      "0,2": [
        "ρ₀ H",
        "nz-xz",
        "Axial mass-flux velocity gradient: ρ₀ H ∂u₁/∂z. Note that cell storage H_d κₛ ∂ₜp₁ enters the RHS (lines 1615, 1622).",
        "holepattern_seal.py:1620",
      ],
      "1,0": [
        "G H h_ρ",
        "nz-tor",
        "Real-gas enthalpy density term: H ρ₀ u₀ h_ρ ∂ρ₁/∂z (vanishes for an ideal gas where h_ρ = 0).",
        "holepattern_seal.py:1634",
      ],
      "1,1": [
        "G H h_T",
        "nz-tor",
        "Thermal enthalpy convection: H ρ₀ u₀ h_T ∂T₁/∂z (equals H ρ₀ u₀ c_p for an ideal gas).",
        "holepattern_seal.py:1635",
      ],
      "1,2": [
        "G H u₀",
        "nz-tor",
        "Axial kinetic-energy convection: H ρ₀ u₀² ∂u₁/∂z.",
        "holepattern_seal.py:1636",
      ],
      "1,3": [
        "G H w₀",
        "nz-tor",
        "Swirl kinetic-energy convection: H ρ₀ u₀ w₀ ∂w₁/∂z (full linearized total enthalpy E₁).",
        "holepattern_seal.py:1637",
      ],
      "2,0": [
        "H p_ρ",
        "nz-yz",
        "Pressure gradient from density perturbation: H (∂p/∂ρ)_T ∂ρ₁/∂z.",
        "holepattern_seal.py:1649",
      ],
      "2,1": [
        "H p_T",
        "nz-yz",
        "Pressure gradient from temperature perturbation: H (∂p/∂T)_ρ ∂T₁/∂z.",
        "holepattern_seal.py:1650",
      ],
      "2,2": [
        "G H",
        "nz-yz",
        "Axial momentum inertia: H ρ₀ u₀ ∂u₁/∂z.",
        "holepattern_seal.py:1651",
      ],
      "3,3": [
        "G H",
        "nz-gyro",
        "Circumferential momentum inertia: H ρ₀ u₀ ∂w₁/∂z. Tangential pressure gradient (H/R) ∂_θ p₁ and shear τ_θ,₁ sit on the RHS.",
        "holepattern_seal.py:1674",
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
            const lnMatch = info[3].match(/:(\d+)/);
            const firstLn = lnMatch ? parseInt(lnMatch[1], 10) : 1616;
            inspector.innerHTML = `
              <h4>cof[${r}, ${c}] · ${rowNames[r]} × ${colNames[c]}</h4>
              <p><strong>Term:</strong> <code>${info[0]}</code></p>
              <p>${info[2]}</p>
              <p><strong>Source:</strong> <button type="button" class="inline-code-ref" data-code-id="perturbation-march" data-code-line="${firstLn}">${info[3]}</button></p>`;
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

  // =========================================================================
  // Symbol & Equation-Term Dictionary (Hover Tooltips + Floating Glossary)
  // =========================================================================
  const SYMBOL_DB = {
    // Geometry & Kinematics
    "sym-z": {
      sym: "z, dz",
      cat: "Geometry",
      unit: "m",
      desc: "Axial coordinate along the rotor spin axis from seal land entrance (z = 0) to exit (z = L). Prime (·)' denotes d/dz.",
      ideal: "dz = L / nz",
      code: "solver.dz (holepattern_seal.py:607)",
    },
    "sym-theta": {
      sym: "θ, dθ",
      cat: "Geometry",
      unit: "rad",
      desc: "Circumferential angle around the shaft in the direction of rotor rotation; arc length of a slice is R·dθ.",
      ideal: "0 … 2π",
      code: "i_th, sgn_th (holepattern_seal.py:617)",
    },
    "sym-r": {
      sym: "R",
      cat: "Geometry",
      unit: "m",
      desc: "Rotor shaft outer radius (half of shaft_diameter).",
      ideal: "R = D / 2",
      code: "solver._shaft_radius",
    },
    "sym-h": {
      sym: "H",
      cat: "Geometry",
      unit: "m",
      desc: "Centered steady radial clearance between the smooth rotor and the textured stator land.",
      ideal: "Constant along z",
      code: "solver.radial_clearance",
    },
    "sym-hfilm": {
      sym: "h(θ, t)",
      cat: "Geometry",
      unit: "m",
      desc: "Instantaneous local radial film thickness h = H + h₁(θ, t) when the rotor whirls off-center.",
      ideal: "h = H − e_x cos θ − e_y sin θ",
      code: "h0 + hc",
    },
    "sym-h1": {
      sym: "h₁(θ, t)",
      cat: "Perturbation",
      unit: "m",
      desc: "First-order radial clearance perturbation caused by small lateral rotor whirl (e_x, e_y) at frequency Ω.",
      ideal: "−e_x cos θ − e_y sin θ",
      code: "hc (_march, line 1452)",
    },
    "sym-hdepth": {
      sym: "h_d",
      cat: "Geometry",
      unit: "m",
      desc: "Physical machined depth of each blind stator hole or brazed honeycomb cell.",
      ideal: "0 for smooth stator",
      code: "hole_depth",
    },
    "sym-gamma": {
      sym: "γ (area ratio)",
      cat: "Geometry",
      unit: "—",
      desc: "Fraction of stator bore surface area occupied by open hole or honeycomb cell mouths (0 < γ < 1).",
      ideal: "≈ 0.68 hole-pattern, ≈ 0.84 honeycomb",
      code: "hole_area_ratio",
    },
    "sym-hd": {
      sym: "H_d = γ·h_d",
      cat: "Geometry",
      unit: "m",
      desc: "Volume-equivalent blind-cell storage depth: cell gas volume per unit stator bore area.",
      ideal: "H_d = hole_area_ratio · hole_depth",
      code: "solver.cell_depth (line 1467)",
    },
    "sym-d": {
      sym: "d",
      cat: "Geometry",
      unit: "m",
      desc: "Machined blind-hole diameter (or honeycomb cell flat-to-flat diameter); forms h_d/d and H/d in the Blasius literature lookup.",
      ideal: "1.5–12.7 mm across ASME datasets",
      code: "hole_diameter",
    },
    "sym-l": {
      sym: "L",
      cat: "Geometry",
      unit: "m",
      desc: "Total axial land length of the textured seal from station 0 (z = 0) to station nz (z = L).",
      ideal: "L = nz · dz",
      code: "axial_length",
    },
    "sym-er": {
      sym: "e_r",
      cat: "Geometry",
      unit: "m",
      desc: "Equivalent sand-grain surface roughness on the smooth rotor wall used by the Moody friction formula.",
      ideal: "e_r / H = relative_roughness",
      code: "relative_roughness * H (line 746)",
    },
    "sym-es": {
      sym: "e_s",
      cat: "Geometry",
      unit: "m",
      desc: "Equivalent sand-grain surface roughness on the stator wall used by the Moody friction formula.",
      ideal: "e_s / H = stator_relative_roughness",
      code: "stator_relative_roughness * H (line 749)",
    },
    "sym-omega": {
      sym: "ω",
      cat: "Geometry",
      unit: "rad/s",
      desc: "Rotor spin angular speed; rotor surface tangential velocity is R·ω.",
      ideal: "2π · RPM / 60",
      code: "surface_speed = R * omega",
    },
    "sym-bigomega": {
      sym: "Ω",
      cat: "Perturbation",
      unit: "rad/s",
      desc: "Rotor lateral whirl angular frequency at which K(Ω) and C(Ω) are evaluated.",
      ideal: "2π · f_whirl",
      code: "omega (_march, line 1450)",
    },
    "sym-ex": {
      sym: "e_x",
      cat: "Perturbation",
      unit: "m",
      desc: "Small horizontal rotor whirl displacement perturbation.",
      ideal: "Linearized unit amplitude",
      code: "forces() (line 1685)",
    },
    "sym-ey": {
      sym: "e_y",
      cat: "Perturbation",
      unit: "m",
      desc: "Small vertical rotor whirl displacement perturbation.",
      ideal: "Linearized unit amplitude",
      code: "forces() (line 1685)",
    },

    // Flow & Shear
    "sym-rho": {
      sym: "ρ",
      cat: "Flow & Shear",
      unit: "kg/m³",
      desc: "Local bulk gas density in the annular clearance film at state (p, T).",
      ideal: "Ideal gas: p / (R_gas · T)",
      code: "point.rho (gas_model.py:172)",
    },
    "sym-p": {
      sym: "p",
      cat: "Flow & Shear",
      unit: "Pa",
      desc: "Local static gas pressure in the annular clearance film (and inside the blind cells directly above it).",
      ideal: "p = ρ · R_gas · T",
      code: "p (base_rhs, line 815)",
    },
    "sym-temp": {
      sym: "T",
      cat: "Flow & Shear",
      unit: "K",
      desc: "Local static bulk gas temperature.",
      ideal: "h_enth = c_p · T (perfect gas)",
      code: "T (base_rhs, line 815)",
    },
    "sym-u": {
      sym: "u",
      cat: "Flow & Shear",
      unit: "m/s",
      desc: "Bulk axial gas velocity along z through the clearance H.",
      ideal: "u = G / ρ (steady flow)",
      code: "u = mass_flux / rho (line 824)",
    },
    "sym-w": {
      sym: "w",
      cat: "Flow & Shear",
      unit: "m/s",
      desc: "Bulk circumferential swirl velocity around θ; drives destabilizing cross-coupled stiffness k_xy.",
      ideal: "w(0) = preswirl · R·ω·(u₃/u₂)",
      code: "w (base_rhs, line 815)",
    },
    "sym-g": {
      sym: "G = ρ₀u₀",
      cat: "Flow & Shear",
      unit: "kg/(m²·s)",
      desc: "Steady axial mass flux per unit clearance cross-sectional area; total seal leakage is ṁ = G · (2π R H).",
      ideal: "Constant along z in steady flow",
      code: "mass_flux (base_rhs, line 815)",
    },
    "sym-qm": {
      sym: "q_m = ρ u H₀(z)",
      cat: "Flow & Shear",
      unit: "kg/(m·s)",
      desc: "Steady axial mass flow per unit circumference; conserved along the seal even when radial clearance H₀(z) tapers linearly (total leakage ṁ = 2πR·q_m).",
      ideal: "Uniform clearance: q_m = H · G",
      code: "unit_mass_flow (holepattern_seal.py:904)",
    },
    "sym-hprime": {
      sym: "H₀' = dH₀/dz",
      cat: "Geometry",
      unit: "—",
      desc: "Linear axial clearance taper slope (H_out − H_in) / L; negative for a convergent seal (which raises static Lomakin direct stiffness K(0)).",
      ideal: "Uniform clearance: H₀' = 0",
      code: "solver.taper_slope (holepattern_seal.py:608, 913)",
    },
    "sym-henth": {
      sym: "h_enth",
      cat: "Flow & Shear",
      unit: "J/kg",
      desc: "Specific static enthalpy of the gas at (p, T), written h_enth here to distinguish it from film thickness h.",
      ideal: "c_p · T (perfect gas)",
      code: "point.h (gas_model.py:178)",
    },
    "sym-etot": {
      sym: "E",
      cat: "Flow & Shear",
      unit: "J/kg",
      desc: "Specific total (stagnation) enthalpy including both axial and swirl kinetic energy: E = h_enth + ½(u² + w²).",
      ideal: "c_p·T + ½(u² + w²)",
      code: "total0 (_march, line 1482)",
    },
    "sym-taux": {
      sym: "τ_x",
      cat: "Flow & Shear",
      unit: "Pa",
      desc: "Combined stator + rotor axial wall shear stress opposing axial flow u: ½ρu(αₛ Uₛ fₛ + Uᵣ fᵣ).",
      ideal: "Always > 0 when u > 0",
      code: "tau_x (shear, line 759)",
    },
    "sym-taut": {
      sym: "τ_θ",
      cat: "Flow & Shear",
      unit: "Pa",
      desc: "Net stator + rotor circumferential wall shear stress: ½ρ[αₛ w Uₛ fₛ + (w − Rω) Uᵣ fᵣ].",
      ideal: "Stator brakes swirl; rotor drags swirl",
      code: "tau_t (shear, line 760)",
    },
    "sym-taurt": {
      sym: "τ_rθ",
      cat: "Flow & Shear",
      unit: "Pa",
      desc: "Circumferential shear on the rotor wall alone: ½ρ(w − Rω)Uᵣ fᵣ. Negative when w < Rω, so −Rω·τ_rθ > 0 heats the gas.",
      ideal: "∝ (w − Rω)",
      code: "tau_rt (shear, line 761)",
    },
    "sym-mdot": {
      sym: "ṁ = G · 2πRH",
      cat: "Flow & Shear",
      unit: "kg/s",
      desc: "Total steady mass leakage flow rate through the annular seal clearance.",
      ideal: "Constant from inlet to exit",
      code: "base.leakage / seal.seal_leakage",
    },
    "sym-tau": {
      sym: "τ",
      cat: "Flow & Shear",
      unit: "Pa",
      desc: "Wall Fanning shear-stress vector ½ρ f U U acting tangential to the rotor or stator surface opposing wall-relative velocity U.",
      ideal: "f = f_Darcy / 4",
      code: "HolePatternSolver.shear (line 694)",
    },
    "sym-ubulk": {
      sym: "U, U",
      cat: "Flow & Shear",
      unit: "m/s",
      desc: "Bulk fluid velocity vector relative to a wall and its magnitude U = |U| (U_s relative to stator, U_r relative to spinning rotor).",
      ideal: "U_s = √(u² + w²), U_r = √(u² + (w − Rω)²)",
      code: "us, ur (shear, lines 796–798)",
    },
    "sym-us": {
      sym: "U_s = √(u² + w²)",
      cat: "Flow & Shear",
      unit: "m/s",
      desc: "Bulk gas speed relative to the stationary textured stator wall.",
      ideal: "Equals u when swirl w = 0",
      code: "us (shear, line 715)",
    },
    "sym-ur": {
      sym: "U_r = √(u² + (w − Rω)²)",
      cat: "Flow & Shear",
      unit: "m/s",
      desc: "Bulk gas speed relative to the spinning rotor surface moving tangentially at Rω.",
      ideal: "√(u² + R²ω²) when w = 0",
      code: "ur (shear, line 716)",
    },
    "sym-mu": {
      sym: "μ",
      cat: "Flow & Shear",
      unit: "Pa·s",
      desc: "Local dynamic viscosity of the gas at (p, T), governing wall Reynolds numbers Re_s and Re_r.",
      ideal: "Sutherland: b·T^(3/2)/(S + T)",
      code: "point.mu (gas_model.py:185)",
    },
    "sym-res": {
      sym: "Re_s = 2ρ U_s H / μ",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Local stator-wall Reynolds number based on annular hydraulic diameter D_h = 2H and stator-relative speed U_s.",
      ideal: "Typically 10⁴–10⁶ in gas seals",
      code: "re_s (shear, line 729)",
    },
    "sym-rer": {
      sym: "Re_r = 2ρ U_r H / μ",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Local rotor-wall Reynolds number based on annular hydraulic diameter D_h = 2H and rotor-relative speed U_r.",
      ideal: "Typically 10⁴–10⁶ in gas seals",
      code: "re_r (shear, line 733)",
    },
    "sym-re12": {
      sym: "Re₁ = 10⁴, Re₂ = 10⁵",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Two reference Reynolds numbers at which log(f_s) is evaluated across the five ASME datasets during IDW² friction lookup.",
      ideal: "Avoids (n_s, m_s) correlation overshoot",
      code: "BLASIUS_REFERENCE_REYNOLDS (holepattern_seal.py:340)",
    },
    "sym-f": {
      sym: "f",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Fanning wall friction factor τ / (½ρ U²), equal to one quarter of the Darcy–Weisbach pipe friction factor.",
      ideal: "Blasius n·Re^m or Moody formula",
      code: "fs, fr (shear, lines 806–843)",
    },
    "sym-fs": {
      sym: "f_s",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Stator-wall Fanning friction factor; hole-pattern or honeycomb cavities raise f_s to ~3–4× a smooth stator.",
      ideal: "Blasius: n_s · Re_s^(m_s)",
      code: "fs (shear, lines 806, 820)",
    },
    "sym-fr": {
      sym: "f_r",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Smooth rotor-wall Fanning friction factor.",
      ideal: "Yamada default: 0.0586 · Re_r^(−0.217)",
      code: "fr (shear, lines 811, 835)",
    },
    "sym-alphas": {
      sym: "α_s",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Dimensionless multiplier applied to stator friction f_s (default 1.0; adjusted when calibrating or testing sensitivity).",
      ideal: "1.0 (unscaled)",
      code: "stator_friction_scale (line 756)",
    },
    "sym-ns": {
      sym: "n_s",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Stator Blasius coefficient in f_s = n_s · Re_s^(m_s); estimated from hole geometry or calibrated by from_leakage().",
      ideal: "Childs & Wade 0.20 mm: 0.0684",
      code: "stator_blasius[0]",
    },
    "sym-ms": {
      sym: "m_s",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Stator Blasius Reynolds exponent in f_s = n_s · Re_s^(m_s) (often slightly positive or near zero on deep hole patterns).",
      ideal: "Childs & Wade 0.20 mm: −0.0146",
      code: "stator_blasius[1]",
    },
    "sym-nr": {
      sym: "n_r",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Rotor Blasius coefficient in f_r = n_r · Re_r^(m_r); defaults to Yamada's smooth-annulus value 0.0586.",
      ideal: "0.0586 (Yamada 1962)",
      code: "rotor_blasius[0]",
    },
    "sym-mr": {
      sym: "m_r",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Rotor Blasius Reynolds exponent in f_r = n_r · Re_r^(m_r); defaults to Yamada's smooth-annulus value −0.217.",
      ideal: "−0.217 (Yamada 1962)",
      code: "rotor_blasius[1]",
    },
    "sym-mz": {
      sym: "M_z = u / a",
      cat: "Flow & Shear",
      unit: "—",
      desc: "Local axial Mach number; the steady 2×2 ODE determinant c_p(1 − M_z²) vanishes at M_z = 1 (Fanno choking).",
      ideal: "Choked guard: M_z² > 0.98",
      code: "mach2 = u*u / a2 (line 877)",
    },
    "sym-det": {
      sym: "det",
      cat: "Flow & Shear",
      unit: "J/(kg·K)",
      desc: "Determinant a₁₁a₂₂ − a₁₂a₂₁ of the 2×2 steady (p', T') system in base_rhs(); equals c_p(1 − u²/a²).",
      ideal: "Positive for subsonic axial flow (u < a)",
      code: "det (base_rhs, line 838)",
    },

    // Gas Slopes: (p, T) basis in Sec. 3 & (ρ, T) basis in Sec. 4
    "sym-rhop": {
      sym: "ρ_p = (∂ρ/∂p)_T",
      cat: "Gas Slopes",
      unit: "s²/m²",
      desc: "Isothermal density slope with pressure at fixed T (used in Sec. 3 where p and T are the state variables).",
      ideal: "Ideal gas: 1 / (R_gas · T)",
      code: "point.rho_p (gas_model.py:175)",
    },
    "sym-rhot": {
      sym: "ρ_T = (∂ρ/∂T)_p",
      cat: "Gas Slopes",
      unit: "kg/(m³·K)",
      desc: "Isobaric thermal-expansion slope of density with temperature at fixed p (negative because heating expands gas).",
      ideal: "Ideal gas: −ρ / T",
      code: "point.rho_T (gas_model.py:177)",
    },
    "sym-hp": {
      sym: "h_p = (∂h/∂p)_T",
      cat: "Gas Slopes",
      unit: "m³/kg",
      desc: "Isothermal enthalpy slope with pressure (Joule–Thomson real-gas departure; identically zero for an ideal gas).",
      ideal: "Ideal gas: 0",
      code: "point.h_p (gas_model.py:183)",
    },
    "sym-cp": {
      sym: "c_p = (∂h/∂T)_p",
      cat: "Gas Slopes",
      unit: "J/(kg·K)",
      desc: "Isobaric specific heat capacity of the gas.",
      ideal: "γ_gas · R_gas / (γ_gas − 1)",
      code: "point.cp (gas_model.py:181)",
    },
    "sym-a": {
      sym: "a",
      cat: "Gas Slopes",
      unit: "m/s",
      desc: "Local isentropic speed of sound, computed from (∂ρ/∂p)_s = a⁻² = ρ_p − T·ρ_T²/(ρ²·c_p).",
      ideal: "Ideal gas: √(γ_gas · R_gas · T)",
      code: "point.sound_speed (gas_model.py:243)",
    },
    "sym-kappas": {
      sym: "κ_s = 1/(ρ a²)",
      cat: "Gas Slopes",
      unit: "1/Pa",
      desc: "Isentropic gas compressibility governing how much gas mass H_d·ρ₀·κ_s·p₁ compresses into the blind holes per pascal of p₁.",
      ideal: "Ideal gas: 1 / (γ_gas · p)",
      code: "point.kappa_s (gas_model.py:248)",
    },
    "sym-prho": {
      sym: "p_ρ = (∂p/∂ρ)_T",
      cat: "Gas Slopes",
      unit: "m²/s²",
      desc: "Isothermal pressure slope with density (= 1/ρ_p), used in Sec. 4 because perturbation state X uses ρ₁ instead of p₁.",
      ideal: "Ideal gas: R_gas · T",
      code: "point.p_rho (gas_model.py:253)",
    },
    "sym-pt": {
      sym: "p_T = (∂p/∂T)_ρ",
      cat: "Gas Slopes",
      unit: "Pa/K",
      desc: "Isochoric pressure slope with temperature at fixed density (= −ρ_T / ρ_p), used in p₁ = p_ρ·ρ₁ + p_T·T₁.",
      ideal: "Ideal gas: ρ · R_gas",
      code: "point.p_t (gas_model.py:258)",
    },
    "sym-hrho": {
      sym: "h_ρ = (∂h/∂ρ)_T",
      cat: "Gas Slopes",
      unit: "J·m³/kg²",
      desc: "Isothermal enthalpy slope with density (= h_p / ρ_p), used to expand E₁ in the (ρ₁, T₁) basis.",
      ideal: "Ideal gas: 0",
      code: "point.h_rho (gas_model.py:263)",
    },
    "sym-ht": {
      sym: "h_T = (∂h/∂T)_ρ",
      cat: "Gas Slopes",
      unit: "J/(kg·K)",
      desc: "Isochoric enthalpy slope with temperature at fixed density (= c_p − h_p·ρ_T/ρ_p).",
      ideal: "Ideal gas: c_p",
      code: "point.h_t (gas_model.py:268)",
    },
    "sym-murho": {
      sym: "μ_ρ = (∂μ/∂ρ)_T",
      cat: "Gas Slopes",
      unit: "Pa·s·m³/kg",
      desc: "Dense-gas viscosity sensitivity to density at fixed T (= μ_p / ρ_p; non-zero for real supercritical gases).",
      ideal: "Sutherland ideal gas: 0",
      code: "point.mu_rho (gas_model.py:273)",
    },
    "sym-mut": {
      sym: "μ_T = (∂μ/∂T)_ρ",
      cat: "Gas Slopes",
      unit: "Pa·s/K",
      desc: "Isochoric viscosity sensitivity to temperature at fixed density (= (∂μ/∂T)_p − μ_p·ρ_T/ρ_p), used in Sec. 4.",
      ideal: "Sutherland dμ/dT",
      code: "point.mu_t (gas_model.py:278)",
    },
    "sym-mup": {
      sym: "μ_p = (∂μ/∂p)_T",
      cat: "Gas Slopes",
      unit: "s",
      desc: "Isothermal viscosity slope with pressure at fixed T (stored in GasPoint; zero for SutherlandGas, nonzero for dense real gases).",
      ideal: "Sutherland ideal gas: 0",
      code: "point.mu_p (gas_model.py:187)",
    },
    "sym-mutp": {
      sym: "μ_T = (∂μ/∂T)_p",
      cat: "Gas Slopes",
      unit: "Pa·s/K",
      desc: "Isobaric viscosity slope with temperature at fixed pressure stored on GasPoint.mu_T (converted to fixed-ρ point.mu_t for Sec. 4).",
      ideal: "Sutherland dμ/dT",
      code: "point.mu_T (gas_model.py:189)",
    },
    "sym-s": {
      sym: "s",
      cat: "Gas Slopes",
      unit: "J/(kg·K)",
      desc: "Specific entropy of the gas; held constant across isentropic entrance/exit steps and along the TabulatedGas cold edge.",
      ideal: "ds = c_p dT/T − R_gas dp/p",
      code: "gas.entropy(p, T) (gas_model.py:114)",
    },
    "sym-rhops": {
      sym: "ρ_{p,s} = (∂ρ/∂p)_s",
      cat: "Gas Slopes",
      unit: "s²/m²",
      desc: "Isentropic density-pressure derivative, equal to inverse squared sound speed 1/a² = ρ_p − T·ρ_T²/(ρ²·c_p).",
      ideal: "Ideal gas: 1 / (γ_gas · R_gas · T)",
      code: "point.rho_p_s (gas_model.py:238)",
    },
    "sym-rgas": {
      sym: "R (gas constant)",
      cat: "Gas Slopes",
      unit: "J/(kg·K)",
      desc: "Specific gas constant 8314.46 / M in perfect-gas closures (distinct from rotor shaft radius R in Geometry).",
      ideal: "Air: ≈ 287.0 J/(kg·K)",
      code: "gas.r_gas (gas_model.py:310)",
    },
    "sym-gammagas": {
      sym: "γ = c_p / c_v",
      cat: "Gas Slopes",
      unit: "—",
      desc: "Thermodynamic ratio of specific heats c_p / c_v in gas closures (distinct from stator hole area ratio γ in Sec. 1).",
      ideal: "Air: 1.40",
      code: "gamma (SutherlandGas, gas_model.py:303)",
    },
    "sym-molarmass": {
      sym: "M (molar mass)",
      cat: "Gas Slopes",
      unit: "kg/kmol",
      desc: "Gas molecular weight (g/mol or kg/kmol) setting R_gas = 8314.46 / M in SutherlandGas.",
      ideal: "Air: 28.97, CH₄: 16.04",
      code: "molar_mass",
    },
    "sym-suthb": {
      sym: "b (Sutherland)",
      cat: "Gas Slopes",
      unit: "Pa·s/K^(1/2)",
      desc: "Sutherland viscosity numerator constant in μ(T) = b · T^(3/2) / (S + T).",
      ideal: "Air: 1.458 × 10⁻⁶",
      code: "sutherland_b",
    },
    "sym-suths": {
      sym: "S (Sutherland)",
      cat: "Gas Slopes",
      unit: "K",
      desc: "Sutherland effective temperature constant in μ(T) = b · T^(3/2) / (S + T); dense-gas fits can yield S < 0.",
      ideal: "Air: 110.4 K",
      code: "sutherland_s",
    },
    "sym-tlo": {
      sym: "T_lo(p)",
      cat: "Gas Slopes",
      unit: "K",
      desc: "Cold lower edge of the sheared 41×41 real-gas spline table, tracking 5 K below the inlet isentrope T(p, s_in).",
      ideal: "Keeps grid out of two-phase dome",
      code: "t_lo (TabulatedGas, gas_model.py)",
    },
    "sym-dtband": {
      sym: "ΔT, ΔT_j",
      cat: "Gas Slopes",
      unit: "K",
      desc: "Temperature span above the cold edge T_lo(p_i) across the 41 spline nodes j = 0 … 40 of TabulatedGas.",
      ideal: "Clears max(T_in, T_isenth) + 25 K",
      code: "dt (TabulatedGas, gas_model.py)",
    },
    "sym-zcomp": {
      sym: "Z = p / (ρ R_gas T)",
      cat: "Gas Slopes",
      unit: "—",
      desc: "Real-gas compressibility factor; Z < 1 in high-pressure methane increases gas density, leakage, and direct stiffness.",
      ideal: "Perfect gas: Z = 1",
      code: "Captured via ccp / HEOS TabulatedGas",
    },

    // Perturbation variables & operators (Sec. 4)
    "sym-xvec": {
      sym: "X = (ρ₁, T₁, u₁, w₁)",
      cat: "Perturbation",
      unit: "SI vector",
      desc: "4-component first-order perturbation state vector marched axially across the seal land by Heun's method.",
      ideal: "Shape (4, nb, 4) across 4 cos/sin harmonics",
      code: "state (_march, line 1455)",
    },
    "sym-rho1": {
      sym: "ρ₁",
      cat: "Perturbation",
      unit: "kg/m³",
      desc: "First-order gas density perturbation around base profile ρ₀(z).",
      ideal: "X[0]",
      code: "r1 (_march, line 1510)",
    },
    "sym-t1": {
      sym: "T₁",
      cat: "Perturbation",
      unit: "K",
      desc: "First-order gas temperature perturbation around base profile T₀(z).",
      ideal: "X[1]",
      code: "t1 (_march, line 1510)",
    },
    "sym-u1": {
      sym: "u₁",
      cat: "Perturbation",
      unit: "m/s",
      desc: "First-order axial velocity perturbation around base profile u₀(z).",
      ideal: "X[2]",
      code: "u1 (_march, line 1510)",
    },
    "sym-w1": {
      sym: "w₁",
      cat: "Perturbation",
      unit: "m/s",
      desc: "First-order circumferential swirl velocity perturbation around base profile w₀(z).",
      ideal: "X[3]",
      code: "w1 (_march, line 1510)",
    },
    "sym-p1": {
      sym: "p₁ = p_ρ ρ₁ + p_T T₁",
      cat: "Perturbation",
      unit: "Pa",
      desc: "First-order pressure perturbation; integrated around the rotor circumference to obtain direct and cross-coupled seal forces.",
      ideal: "R_gas(T₀ ρ₁ + ρ₀ T₁)",
      code: "p1 (_march, line 1511)",
    },
    "sym-e0": {
      sym: "E₀(z)",
      cat: "Perturbation",
      unit: "J/kg",
      desc: "Zeroth-order base-flow specific total enthalpy h₀ + ½(u₀² + w₀²); E₀' is its axial gradient dE₀/dz.",
      ideal: "c_p T₀ + ½(u₀² + w₀²)",
      code: "total0, htp (_march, lines 1584, 1708)",
    },
    "sym-e1": {
      sym: "E₁",
      cat: "Perturbation",
      unit: "J/kg",
      desc: "First-order specific total enthalpy perturbation: h_ρ ρ₁ + h_T T₁ + u₀ u₁ + w₀ w₁.",
      ideal: "c_p T₁ + u₀ u₁ + w₀ w₁",
      code: "total1 (_march, line 1535)",
    },
    "sym-mu1": {
      sym: "μ₁",
      cat: "Perturbation",
      unit: "Pa·s",
      desc: "First-order dynamic viscosity perturbation μ_ρ ρ₁ + μ_T T₁ feeding into the linearized wall shear stresses.",
      ideal: "(dμ/dT) T₁",
      code: "mu1 (_march, line 1549)",
    },
    "sym-dt": {
      sym: "D_t ≡ ∂_t + (w₀/R)∂_θ",
      cat: "Perturbation",
      unit: "1/s",
      desc: "Circumferential swirl-advection derivative following the mean swirl velocity w₀ around the shaft (becomes ±Ω ± w₀/R in harmonics).",
      ideal: "Zero when Ω = 0 and w₀ = 0",
      code: "sgn_t*w_om + sgn_th*(w/rad)",
    },
    "sym-taux1": {
      sym: "τ_x,1",
      cat: "Perturbation",
      unit: "Pa",
      desc: "Linearized perturbation of combined axial wall shear stress wrt (h₁, ρ₁, μ₁, u₁, w₁).",
      ideal: "5-variable chain rule",
      code: "friction_axial (lines 1653–1659)",
    },
    "sym-taut1": {
      sym: "τ_θ,1",
      cat: "Perturbation",
      unit: "Pa",
      desc: "Linearized perturbation of combined circumferential wall shear stress wrt (h₁, ρ₁, μ₁, u₁, w₁).",
      ideal: "5-variable chain rule",
      code: "friction_tangential (lines 1675–1681)",
    },
    "sym-taurt1": {
      sym: "τ_rθ,1",
      cat: "Perturbation",
      unit: "Pa",
      desc: "Linearized perturbation of rotor circumferential shear; enters both windage energy and tangential force on the rotor.",
      ideal: "5-variable chain rule",
      code: "rotor_shear() (lines 1586–1594)",
    },
    "sym-cof": {
      sym: "C_of (cof)",
      cat: "Perturbation",
      unit: "4×4 matrix",
      desc: "4×4 station matrix multiplying dX/dz = d(ρ₁, T₁, u₁, w₁)/dz; depends only on base flow, independent of Ω.",
      ideal: "Inverted once per station step",
      code: "cof (_march, lines 1616–1692)",
    },
    "sym-tau1": {
      sym: "τ₁",
      cat: "Perturbation",
      unit: "Pa",
      desc: "First-order perturbation of any wall shear component (τ_x, τ_θ, or τ_rθ) expanded in (h₁, ρ₁, μ₁, u₁, w₁).",
      ideal: "Central-difference Jacobian per station",
      code: "_shear_derivatives (lines 1514–1537)",
    },
    "sym-rhs": {
      sym: "r(z, Ω)",
      cat: "Perturbation",
      unit: "SI 4-vector",
      desc: "Right-hand side vector of C_of · dX/dz = r(z, Ω) holding unsteady Ω terms, cell storage H_d·κ_s·∂ₜp₁, swirl advection, and wall friction.",
      ideal: "Vectorized over all whirl frequencies",
      code: "rhs[:, 0..3, :] (_march, lines 1621–1691)",
    },
    "sym-m0": {
      sym: "m₀",
      cat: "Perturbation",
      unit: "4-vector",
      desc: "Exit boundary-condition residual across the 4 cos/sin harmonics from the 1 forced march (h₁ ≠ 0, X(0) = 0).",
      ideal: "Cancelled by free marches: M_free^T a = −m₀",
      code: "m0 (forces, line 1707)",
    },
    "sym-mfree": {
      sym: "M_free",
      cat: "Perturbation",
      unit: "4×4 matrix",
      desc: "4×4 exit boundary residual matrix produced by the 4 homogeneous free marches (h₁ = 0, unit harmonic entrance modes).",
      ideal: "Solved at z = L for weights a",
      code: "m_free (forces, line 1715)",
    },
    "sym-avec": {
      sym: "a",
      cat: "Perturbation",
      unit: "4-vector",
      desc: "Entrance-mode superposition weights solving M_free^T · a = −m₀ so the combined perturbation satisfies the exit boundary law.",
      ideal: "4 weights per whirl frequency Ω",
      code: "amp (forces, line 1721)",
    },
    "sym-f0": {
      sym: "f₀",
      cat: "Perturbation",
      unit: "N/m (4-vector)",
      desc: "Integrated rotor force vector (f_{x,sin}, f_{x,cos}, f_{y,sin}, f_{y,cos}) from the forced march before exit correction.",
      ideal: "Combined with a · f_{1..4}",
      code: "f0 (forces, line 1706)",
    },
    "sym-ffree": {
      sym: "f_{1..4}",
      cat: "Perturbation",
      unit: "N/m (4×4)",
      desc: "Integrated rotor force vectors contributed by each of the 4 homogeneous entrance perturbation marches.",
      ideal: "Weighted by superposition vector a",
      code: "f_free (forces, line 1714)",
    },
    "sym-fvec": {
      sym: "f = f₀ + a·f_{1..4}",
      cat: "Perturbation",
      unit: "N/m (4-vector)",
      desc: "Total linearized seal reaction force harmonics (f_{x,sin}, f_{x,cos}, f_{y,sin}, f_{y,cos}) per unit whirl amplitude.",
      ideal: "Converted to k_ij, c_ij in coefficients()",
      code: "force (forces, line 1726)",
    },
    "sym-gstar": {
      sym: "G*",
      cat: "Perturbation",
      unit: "kg/(m²·s)",
      desc: "Sonic critical mass flux at the exit plane; exit-choked perturbation enforces constant flux ratio δ(ρ₄u₄ / G*) = 0.",
      ideal: "Sonic throat flux at exit total entropy",
      code: "exit_flux_ratio (line 1099)",
    },

    // Stations & Entrance/Exit Losses (Sec. 3.2)
    "sym-pin": {
      sym: "p_in, T_in",
      cat: "Stations",
      unit: "Pa, K",
      desc: "Upstream stagnation reservoir pressure and temperature entering the seal.",
      ideal: "Known boundary condition",
      code: "inlet_pressure, inlet_temperature",
    },
    "sym-p2": {
      sym: "p₂",
      cat: "Stations",
      unit: "Pa",
      desc: "Trial static pressure after isentropic acceleration into the entrance vena contracta (fixes trial mass flux G = ρ₂u₂); adjusted by Brent/bisection until p₅ = p_out.",
      ideal: "Shooting unknown in base_state()",
      code: "p2 (entrance, line 1011)",
    },
    "sym-p3": {
      sym: "p₃ = p[0]",
      cat: "Stations",
      unit: "Pa",
      desc: "Static pressure at station 0 (start of the textured land z = 0) right after applying entrance total-pressure loss ξᵢ·½ρ₂u₂².",
      ideal: "Start of RK4 march",
      code: "p3 / profile[0] (line 1038)",
    },
    "sym-p4": {
      sym: "p₄ = p[nz]",
      cat: "Stations",
      unit: "Pa",
      desc: "Static pressure at station nz (end of the textured land z = L) at the end of the RK4 march, before exit loss.",
      ideal: "End of RK4 march",
      code: "p4 / profile[-1] (line 1047)",
    },
    "sym-p5": {
      sym: "p₅",
      cat: "Stations",
      unit: "Pa",
      desc: "Exit plane static pressure after losing ξₑ·½ρ₄u₄² of axial total pressure; equals p_out when unchoked, or > p_out when choked.",
      ideal: "Matched to p_out by brentq",
      code: "p5 (exit_pressure, line 1047)",
    },
    "sym-pout": {
      sym: "p_out",
      cat: "Stations",
      unit: "Pa",
      desc: "Downstream discharge plenum pressure.",
      ideal: "Known boundary condition",
      code: "outlet_pressure",
    },
    "sym-xii": {
      sym: "ξᵢ",
      cat: "Stations",
      unit: "—",
      desc: "Entrance sudden-contraction total-pressure loss coefficient (default 0.1 in HolePatternSeal).",
      ideal: "Δp₀,in = ξᵢ · ½ρ₂u₂²",
      code: "inlet_loss_coeff (xi_in)",
    },
    "sym-xie": {
      sym: "ξₑ",
      cat: "Stations",
      unit: "—",
      desc: "Exit sudden-expansion loss coefficient (default 0.5; ξₑ = 1 means zero exit dynamic-head recovery, ξₑ = 0 full axial recovery).",
      ideal: "Δp₀,ex = ξₑ · ½ρ₄u₄²",
      code: "exit_recovery_coeff (xi_ex)",
    },
    "sym-h0stag": {
      sym: "h₀ (inlet stagnation)",
      cat: "Stations",
      unit: "J/kg",
      desc: "Specific stagnation enthalpy entering the entrance throat so axial mass flux satisfies ρ√(2(h₀ − h)) = G.",
      ideal: "h_in = h(p_in, T_in)",
      code: "h0 (_isentropic_flux_pressure, line 889)",
    },
    "sym-h40": {
      sym: "h₄₀ = h₄ + ½u₄²",
      cat: "Stations",
      unit: "J/kg",
      desc: "Axial stagnation enthalpy at land exit (station nz), recovering axial kinetic energy ½u₄² before applying exit loss ξₑ.",
      ideal: "Swirl ½w₄² is not recovered at exit",
      code: "h40 (exit_pressure, line 1063)",
    },
    "sym-preswirl": {
      sym: "preswirl",
      cat: "Stations",
      unit: "—",
      desc: "Dimensionless inlet swirl velocity ratio w / (Rω) entering the seal throat; primary driver of cross-coupled stiffness k_xy.",
      ideal: "0 = axial inflow, 0.5–0.7 typical unshunted",
      code: "preswirl (entrance, line 1041)",
    },
    "sym-delta0": {
      sym: "Δ₀",
      cat: "Stations",
      unit: "—",
      desc: "Initial fractional pressure drop p₂ = (1 − Δ₀)p_in used to start bracketing the shooting search for p₅ = p_out.",
      ideal: "Default 10⁻³",
      code: "first_step_size (line 1221)",
    },

    // Rotordynamic Coefficients & Stability (Sec. 4)
    "sym-fxcos": {
      sym: "f_{x,cos}(Ω)",
      cat: "Coefficients",
      unit: "N/m",
      desc: "In-phase radial reaction force per unit x-displacement (cos Ωt component); k_xx = −f_{x,cos}(Ω).",
      ideal: "Negative for centering restoring force",
      code: "force[1] (coefficients, line 1749)",
    },
    "sym-fxsin": {
      sym: "f_{x,sin}(Ω)",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Quadrature x-reaction force per unit x-orbit (sin Ωt component); direct damping is c_xx = f_{x,sin}(Ω) / Ω.",
      ideal: "Proportional to Ω at low whirl frequency",
      code: "force[0] (coefficients, line 1751)",
    },
    "sym-fycos": {
      sym: "f_{y,cos}(Ω)",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Tangential y-reaction force in phase with x-displacement; cross-coupled stiffness is k_xy = +f_{y,cos}(Ω).",
      ideal: "Driven by positive circumferential swirl w",
      code: "force[3] (coefficients, line 1750)",
    },
    "sym-fysin": {
      sym: "f_{y,sin}(Ω)",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Quadrature y-reaction force per unit x-orbit; cross-coupled damping is c_xy = −f_{y,sin}(Ω) / Ω.",
      ideal: "Usually much smaller than c_xx",
      code: "force[2] (coefficients, line 1752)",
    },
    "sym-kxx": {
      sym: "k_xx = k_yy = K(Ω)",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Direct radial stiffness of the centered seal at whirl frequency Ω; rises steeply with Ω due to blind-cell acoustic storage.",
      ideal: "k_xx = −f_{x,cos}(Ω)",
      code: "seal.kxx / out['kxx'] (line 1755)",
    },
    "sym-kxy": {
      sym: "k_xy = −k_yx = k(Ω)",
      cat: "Coefficients",
      unit: "N/m",
      desc: "Skew-symmetric cross-coupled stiffness pushing tangential to the displacement; destabilizes forward whirl when k(Ω) > Ω·C(Ω).",
      ideal: "k_xy = f_{y,cos}(Ω)",
      code: "seal.kxy / out['kxy'] (line 1757)",
    },
    "sym-cxx": {
      sym: "c_xx = c_yy = C(Ω)",
      cat: "Coefficients",
      unit: "N·s/m",
      desc: "Direct whirl damping opposing lateral orbit velocity; strongly boosted in the mid-frequency band by hole-pattern cell breathing.",
      ideal: "c_xx = f_{x,sin}(Ω) / Ω",
      code: "seal.cxx / out['cxx'] (line 1759)",
    },
    "sym-cxy": {
      sym: "c_xy = −c_yx",
      cat: "Coefficients",
      unit: "N·s/m",
      desc: "Skew-symmetric cross-coupled damping coefficient.",
      ideal: "c_xy = −f_{y,sin}(Ω) / Ω",
      code: "seal.cxy / out['cxy'] (line 1761)",
    },
    "sym-ceff": {
      sym: "C_eff(Ω) = C(Ω) − k(Ω)/Ω",
      cat: "Coefficients",
      unit: "N·s/m",
      desc: "Net tangential effective damping for circular forward whirl at Ω: positive stabilizes the mode, negative adds whirl energy.",
      ideal: "> 0 above crossover frequency f_x",
      code: "cxx - kxy / omega",
    },
    "sym-fcross": {
      sym: "f_x (crossover freq.)",
      cat: "Coefficients",
      unit: "Hz",
      desc: "Whirl frequency in Hz at which C_eff(2π f_x) = 0; rotor natural frequencies above f_x receive net positive seal damping.",
      ideal: "Childs & Wade 0.20 mm: ~92 Hz",
      code: "Zero crossing of C_eff(Ω)",
    },
    "sym-mvirt": {
      sym: "M (apparent virtual mass)",
      cat: "Coefficients",
      unit: "kg",
      desc: "Apparent quadratic mass fit in K(Ω) ≈ K(0) − M·Ω² (negative for hole-pattern seals); ROSS stores K(Ω) directly with mxx = 0.",
      ideal: "Stored mxx = myy = 0.0 in ROSS",
      code: "mxx = 0.0 (coefficients, line 1763)",
    },
    "sym-lambda": {
      sym: "λ",
      cat: "Coefficients",
      unit: "1/s (complex)",
      desc: "Complex rotor eigenvalue σ ± iω_d in modal analysis (M·λ² + C·λ + K)q = 0, illustrating why negative M creates spurious roots.",
      ideal: "Im(λ) = damped natural frequency",
      code: "Rotor.run_modal()",
    },
    "sym-rexc": {
      sym: "r_e (excitation_ratio)",
      cat: "Coefficients",
      unit: "—",
      desc: "Ratio Ω / ω used when building a 1-D speed-only table without explicit frequency= array (default r_e = 1.0 synchronous).",
      ideal: "1.0 = synchronous 1X whirl",
      code: "excitation_ratio",
    },
  };

  const TERM_DB = {
    // Section 1 wall shear & Moody friction terms
    "term-shear-tx-stat": {
      sym: "Stator axial friction factor term",
      unit: "m/s",
      desc: "Textured-stator contribution α_s·U_s·f_s to axial wall drag τ_x; typically 3–4× larger than the smooth rotor contribution.",
      code: "stator_friction_scale * us * fs (line 759)",
    },
    "term-shear-tx-rot": {
      sym: "Rotor axial friction factor term",
      unit: "m/s",
      desc: "Smooth spinning rotor contribution U_r·f_r to axial wall drag τ_x; high spin speed Rω raises U_r and increases axial resistance.",
      code: "ur * fr (line 759)",
    },
    "term-shear-tt-stat": {
      sym: "Stator swirl-braking shear term",
      unit: "m²/s²",
      desc: "Stationary stator drag α_s·w·U_s·f_s opposing circumferential gas swirl w (reduces k_xy).",
      code: "stator_friction_scale * w * us * fs (line 760)",
    },
    "term-shear-tt-rot": {
      sym: "Rotor swirl-driving shear term",
      unit: "m²/s²",
      desc: "Spinning rotor drag (w − Rω)·U_r·f_r pulling gas swirl w toward shaft surface speed Rω (negative when w < Rω).",
      code: "(w - surface_speed) * ur * fr (line 760)",
    },
    "term-shear-trt": {
      sym: "Rotor-only circumferential shear stress",
      unit: "Pa",
      desc: "Tangential stress ½ρ(w − Rω)U_r f_r acting at the moving rotor surface; drives shaft windage heating −Rω·τ_rθ in the energy balance.",
      code: "tau_rt (shear, line 761)",
    },
    "term-moody-rough-r": {
      sym: "Rotor relative-roughness term",
      unit: "—",
      desc: "High-Reynolds roughness plateau 10⁴·(e_r/H) inside the Fanning Moody friction factor on the rotor.",
      code: "1e4 * relative_roughness (line 746)",
    },
    "term-moody-visc-r": {
      sym: "Rotor viscous Reynolds term",
      unit: "—",
      desc: "Low-Reynolds viscous contribution 5×10⁵·μ/(ρ H U_r) = 10⁶ / Re_r inside the rotor Moody friction factor.",
      code: "1e6 / re_r (line 747)",
    },
    "term-moody-rough-s": {
      sym: "Stator relative-roughness term",
      unit: "—",
      desc: "High-Reynolds roughness plateau 10⁴·(e_s/H) inside the Fanning Moody friction factor on the stator.",
      code: "1e4 * stator_relative_roughness (line 749)",
    },
    "term-moody-visc-s": {
      sym: "Stator viscous Reynolds term",
      unit: "—",
      desc: "Low-Reynolds viscous contribution 5×10⁵·μ/(ρ H U_s) = 10⁶ / Re_s inside the stator Moody friction factor.",
      code: "1e6 / re_s (line 750)",
    },

    // Section 3 & 4 derivation and coefficient equation terms
    "term-d3-swirl": {
      sym: "Steady circumferential momentum ODE",
      unit: "Pa/m",
      desc: "Steady axisymmetric swirl balance G·w' = −τ_θ / H obtained when ∂_t = ∂_θ = 0 and h = H.",
      code: "dw = -tau_t / (H * G) (line 830)",
    },
    "term-d3-axial": {
      sym: "Steady axial momentum balance",
      unit: "Pa/m",
      desc: "Steady axial convective acceleration G·u' plus pressure gradient p' balancing axial wall shear −τ_x / H.",
      code: "G*u' + p' = -tau_x / H",
    },
    "term-d3-energy": {
      sym: "Steady adiabatic energy balance",
      unit: "W/m³",
      desc: "Axial gain in total enthalpy G·(h_enth' + u u' + w w') driven by rotor windage work −Rω·τ_rθ / H.",
      code: "G * E' = -R * omega * tau_rt / H",
    },
    "term-d3-gu": {
      sym: "Eliminated axial inertia G·u'",
      unit: "Pa/m",
      desc: "Chain-rule substitution of u = G/ρ(p, T) turning G·u' into −u²ρ_p p' − u²ρ_T T'.",
      code: "Produces (1 - u²ρ_p)p' - u²ρ_T T'",
    },
    "term-d3-uu": {
      sym: "Eliminated axial kinetic-energy slope u·u'",
      unit: "J/(kg·m)",
      desc: "Chain-rule substitution turning u·u' into −(u²ρ_p/ρ)p' − (u²ρ_T/ρ)T' inside the energy equation.",
      code: "Lines 834–835",
    },
    "term-d3-sonic": {
      sym: "Subsonic Mach determinant factor",
      unit: "J/(kg·K)",
      desc: "Thermodynamic simplification det = c_p(1 − u²/a²) showing why steady Fanno flow becomes singular at sonic speed u = a.",
      code: "CHOKED_MZ2_LIMIT = 0.98",
    },
    "term-d4-rhoh": {
      sym: "Linearized film mass per unit area",
      unit: "kg/m²",
      desc: "First-order product rule on ρ·h around centered base state (ρ₀, H).",
      code: "H * r1 + rho0 * h1",
    },
    "term-d4-rhohu": {
      sym: "Linearized axial mass flux",
      unit: "kg/(m·s)",
      desc: "First-order product rule on ρ·h·u; multiplies base gradients E₀', u₀', w₀' across all three transport equations.",
      code: "H*u0*r1 + H*rho0*u1 + G*h1",
    },
    "term-d4-rhohw": {
      sym: "Linearized circumferential mass flux",
      unit: "kg/(m·s)",
      desc: "First-order product rule on ρ·h·w entering circumferential continuity.",
      code: "w0*H*r1 + rho0*H*w1 + rho0*w0*h1",
    },
    "term-d4-tauchain": {
      sym: "5-variable wall-shear sensitivity expansion",
      unit: "Pa",
      desc: "Station-local central-difference Jacobian of shear τ(H, ρ, μ, u, w) multiplied by local perturbations.",
      code: "_shear_derivatives (lines 1514–1537)",
    },
    "term-coef-kxx": {
      sym: "Isotropic direct stiffness definition",
      unit: "N/m",
      desc: "Radial restoring stiffness per unit displacement at whirl frequency Ω (absorbs any ω²/Ω² acoustic stiffness directly, with mxx = 0).",
      code: "kxx = kyy = -fx_cos (line 1749)",
    },
    "term-coef-kxy": {
      sym: "Skew-symmetric cross-coupled stiffness",
      unit: "N/m",
      desc: "Swirl-induced tangential stiffness perpendicular to rotor displacement; positive k_xy drives forward whirl.",
      code: "kxy = -kyx = fy_cos (line 1750)",
    },
    "term-coef-cxx": {
      sym: "Isotropic direct damping definition",
      unit: "N·s/m",
      desc: "Quadrature radial/tangential damping force divided by whirl frequency Ω.",
      code: "cxx = cyy = fx_sin / omega (line 1751)",
    },
    "term-coef-cxy": {
      sym: "Skew-symmetric cross-coupled damping",
      unit: "N·s/m",
      desc: "Quadrature cross-axis force divided by whirl frequency Ω.",
      code: "cxy = -cyx = -fy_sin / omega (line 1752)",
    },

    // Parent control-volume equations
    "term-cv-mass-stor": {
      sym: "Film + blind-cell mass storage",
      unit: "kg/(m²·s)",
      desc: "Time rate of gas mass stored per unit bore area inside the clearance film ∂ₜ(ρh) plus isentropic gas compression into the blind holes H_d·ρ·κ_s·∂ₜp.",
      code: "Drops out in Sec. 3; drives K(Ω), C(Ω) in Sec. 4",
    },
    "term-cv-mass-circ": {
      sym: "Circumferential mass flux gradient",
      unit: "kg/(m²·s)",
      desc: "Net swirl mass flow leaving the R·dθ faces per unit area (carries 1/R because arc length is R·dθ).",
      code: "(1/R)·∂_θ(ρ h w)",
    },
    "term-cv-mass-ax": {
      sym: "Axial mass flux gradient",
      unit: "kg/(m²·s)",
      desc: "Net leakage through-flow leaving the dz faces per unit area; integrates to ρ₀u₀ = G = const in steady centered flow.",
      code: "∂_z(ρ h u)",
    },
    "term-cv-ax-acc": {
      sym: "Fluid axial convective acceleration",
      unit: "Pa",
      desc: "Mass per unit area ρh times axial acceleration Du/Dt along the swirling streamline.",
      code: "ρ h (∂ₜu + (w/R)∂_θu + u ∂_z u)",
    },
    "term-cv-ax-pres": {
      sym: "Axial pressure force per unit area",
      unit: "Pa",
      desc: "Net axial pressure push across dz across local film height h (drives leakage from p_in toward p_out).",
      code: "h · ∂_z p",
    },
    "term-cv-ax-shear": {
      sym: "Combined stator + rotor axial drag",
      unit: "Pa",
      desc: "Wall friction resisting axial leakage; hole-pattern roughness boosts stator f_s by 3–4× over a smooth wall.",
      code: "HolePatternSolver.shear()[0]",
    },
    "term-cv-circ-acc": {
      sym: "Fluid swirl convective acceleration",
      unit: "Pa",
      desc: "Mass per unit area ρh times circumferential acceleration Dw/Dt as gas travels through the seal.",
      code: "ρ h (∂ₜw + (w/R)∂_θw + u ∂_z w)",
    },
    "term-cv-circ-pres": {
      sym: "Circumferential pressure push",
      unit: "Pa",
      desc: "Pressure difference around θ across arc R·dθ; vanishes in axisymmetric base flow, drives asymmetric whirl forces in Sec. 4.",
      code: "(h / R) · ∂_θ p",
    },
    "term-cv-circ-shear": {
      sym: "Net circumferential wall shear",
      unit: "Pa",
      desc: "Competition between stationary textured stator braking swirl w and spinning rotor dragging gas toward Rω.",
      code: "HolePatternSolver.shear()[1]",
    },
    "term-cv-en-conv": {
      sym: "Total-enthalpy transport",
      unit: "W/m²",
      desc: "Convective rate of change of total enthalpy E = h_enth + ½(u² + w²) along the flow.",
      code: "ρ h · DE/Dt",
    },
    "term-cv-en-pwork": {
      sym: "Unsteady pressure compression work",
      unit: "W/m²",
      desc: "Thermodynamic p–V compression power ∂ₜp inside film height h (nonzero only during unsteady whirl).",
      code: "h · ∂ₜp",
    },
    "term-cv-en-wind": {
      sym: "Rotor windage shaft work",
      unit: "W/m²",
      desc: "Mechanical power transferred from the spinning shaft (speed Rω) into the gas via rotor shear τ_rθ.",
      code: "surface_speed * tau_rt",
    },

    // Section 3 steady RK4 equations
    "term-s3-swirl-lhs": {
      sym: "Axial swirl rate dw/dz",
      unit: "1/s",
      desc: "Spatial rate at which circumferential swirl w develops or decays along the seal land.",
      code: "dw (base_rhs, line 830)",
    },
    "term-s3-swirl-rhs": {
      sym: "Torque-to-mass-flux ratio",
      unit: "1/s",
      desc: "High textured-stator friction makes τ_θ > 0 even at moderate preswirl, pulling dw/dz < 0 and stabilizing the seal!",
      code: "-tau_t / (clearance * mass_flux)",
    },
    "term-s3-ax-lhs": {
      sym: "Compressible pressure–inertia coupling",
      unit: "Pa/m",
      desc: "Obtained by substituting G·u' = −u²(ρ_p p' + ρ_T T') into p' + G·u'; couples p' and T' as gas expands and accelerates.",
      code: "a11*dp + a12*dT (lines 914–915)",
    },
    "term-s3-ax-rhs": {
      sym: "Axial friction pressure gradient",
      unit: "Pa/m",
      desc: "Axial wall drag per unit clearance height forcing pressure to drop along the land.",
      code: "b1 = -tau_x / clearance (line 836)",
    },
    "term-s3-en-lhs": {
      sym: "Enthalpy + axial kinetic-energy gradient",
      unit: "J/(kg·m)",
      desc: "Obtained from h_enth' + u·u' using h_enth' = h_p p' + c_p T'; combined 2×2 determinant vanishes at Mach 1 (u = a).",
      code: "a21*dp + a22*dT (lines 916–917)",
    },
    "term-s3-en-rhs": {
      sym: "Rotor windage heating minus swirl KE change",
      unit: "J/(kg·m)",
      desc: "Specific shaft windage heat input −Rω·τ_rθ/(HG) minus axial gain in swirl kinetic energy w·w'.",
      code: "b2 = heat - w * dw (line 837)",
    },

    // Section 4 linearized perturbation PDEs
    "term-s4-mass-stor": {
      sym: "Unsteady squeeze + blind-hole acoustic breathing",
      unit: "kg/(m²·s)",
      desc: "THE signature hole-pattern term: H_d·κ_s·∂ₜp₁ stores/releases gas in the blind holes with a phase lag, making K(Ω) and C(Ω) strongly frequency dependent!",
      code: "sgn_t * w_om * (rho * ht_time + h0 * r1) (line 1519)",
    },
    "term-s4-mass-circ": {
      sym: "Linearized circumferential mass flux",
      unit: "kg/(m²·s)",
      desc: "First-order perturbation of (1/R)∂_θ(ρ h w); couples swirl w₀ to circumferential pressure waves.",
      code: "lines 1623–1628",
    },
    "term-s4-mass-ax": {
      sym: "Linearized axial mass flux",
      unit: "kg/(m²·s)",
      desc: "First-order perturbation of ∂_z(ρ h u); its ρ₁' and u₁' derivatives populate row 0 of station matrix cof.",
      code: "cof[0,0]=u*h0, cof[0,2]=rho*h0 (lines 1619–1631)",
    },
    "term-s4-en-conv": {
      sym: "Linearized total-enthalpy advection",
      unit: "W/m²",
      desc: "Swirl advection ρ₀H·D_t E₁ plus axial transport ρ₀u₀H·∂_z E₁ (which populates row 1 of cof).",
      code: "cof[1,:] & lines 1634–1643",
    },
    "term-s4-en-base": {
      sym: "Mass-flux perturbation × base enthalpy gradient",
      unit: "W/m²",
      desc: "Perturbed axial mass flow (ρhu)₁ carrying the base-flow axial total-enthalpy slope E₀'.",
      code: "htp * (h0*u*r1 + rho*h0*u1 + rho*u*hc) (line 1541)",
    },
    "term-s4-en-pwork": {
      sym: "Linearized unsteady pressure work",
      unit: "W/m²",
      desc: "First-order −H·∂ₜp₁ compression work term in the energy equation.",
      code: "-h0 * sgn_t * w_om * p1 (line 1542)",
    },
    "term-s4-en-wind": {
      sym: "Perturbed rotor windage power",
      unit: "W/m²",
      desc: "Perturbation in mechanical heating from the spinning rotor wall Rω·τ_rθ,1.",
      code: "surface_speed * rotor_shear() (line 1543)",
    },
    "term-s4-ax-conv": {
      sym: "Linearized axial inertia",
      unit: "Pa",
      desc: "Unsteady/swirl acceleration ρ₀H·D_t u₁ + axial acceleration ρ₀u₀H·u₁' (in cof[2,2]) + base-gradient terms u₀'·(ρhu)₁.",
      code: "cof[2,2] & lines 1651 & 1662–1667",
    },
    "term-s4-ax-pres": {
      sym: "Linearized axial pressure push",
      unit: "Pa",
      desc: "H·p₁' (putting H·p_ρ and H·p_T into cof[2,0..1]) plus clearance modulation of base pressure gradient p₀'·h₁.",
      code: "cof[2,0..1] & lines 1649–1650, 1668–1670",
    },
    "term-s4-ax-shear": {
      sym: "Linearized axial wall friction",
      unit: "Pa",
      desc: "Sensitivity of axial wall drag τ_x to (h₁, ρ₁, μ₁, u₁, w₁).",
      code: "friction_axial (lines 1653–1659)",
    },
    "term-s4-circ-conv": {
      sym: "Linearized swirl inertia",
      unit: "Pa",
      desc: "Unsteady/swirl acceleration ρ₀H·D_t w₁ + axial transport ρ₀u₀H·w₁' (in cof[3,3]) + base-swirl gradient terms w₀'·(ρhu)₁.",
      code: "cof[3,3] & lines 1674 & 1684–1688",
    },
    "term-s4-circ-pres": {
      sym: "Circumferential pressure gradient",
      unit: "Pa",
      desc: "(H/R)·∂_θ p₁ driving circumferential flow from the high-pressure side of the eccentric shaft to the low-pressure side.",
      code: "-(h0 / rad) * sgn_th * p1 (line 1587)",
    },
    "term-s4-circ-shear": {
      sym: "Linearized circumferential wall friction",
      unit: "Pa",
      desc: "Sensitivity of circumferential wall shear τ_θ to (h₁, ρ₁, μ₁, u₁, w₁).",
      code: "friction_tangential (lines 1675–1681)",
    },
  };

  // =========================================================================
  // Figure 4 · Interactive Differential Control-Volume (dz × R dθ) Explorer
  // =========================================================================
  function initControlVolumeExplorer() {
    const svg = document.getElementById("hp-cv-svg");
    const breakdown = document.getElementById("hp-cv-breakdown");
    if (!svg || !breakdown) return;

    const lawBtns = document.querySelectorAll(".seg-btn[data-cv-law]");
    let activeLaw = "mass";

    const LAW_COPY = {
      mass: {
        color: "var(--plot-blue)",
        title: "1. Mass Conservation (Continuity)",
        cvEq: "∂ₜ(ρh) + H_d·ρ·κₛ·∂ₜp + (1/R)∂_θ(ρhw) + ∂_z(ρhu) = 0",
        cvNote: "Net mass leaving through the axial (dz) and circumferential (R dθ) faces balances film squeeze ∂ₜ(ρh) plus vertical acoustic gas breathing into the blind stator holes.",
        s3Eq: "∂ₜ = ∂_θ = 0, h = H  ⇒  d(ρ₀ u₀)/dz = 0  ⇒  ρ₀ u₀ = G",
        s3Note: "In steady centered flow, ∂ₜp = 0 so blind cells store zero net mass flux; axial mass flux G is constant along the entire seal.",
        s4Eq: "∂ₜ[ρ₀(h₁ + H_d κₛ p₁) + Hρ₁] + (1/R)∂_θ(ρhw)₁ + ∂_z(ρhu)₁ = 0",
        s4Note: "Row 0 of cof·dX/dz = rhs (lines 1619–1632). Phase-lagged cell breathing H_d·κₛ·∂ₜp₁ makes stiffness K(Ω) rise strongly with whirl frequency!",
      },
      axial: {
        color: "var(--plot-cyan)",
        title: "2. Axial Momentum (z-direction)",
        cvEq: "ρh(∂ₜu + (w/R)∂_θu + u·∂_z u) + h·∂_z p + τ_x = 0",
        cvNote: "Fluid axial acceleration across dz equals the net axial pressure push −h·∂_z p minus combined stator + rotor axial wall shear drag τ_x.",
        s3Eq: "G·u' + p' = −τ_x / H  ⇒  (1 − u²ρ_p)p' − u²ρ_T T' = −τ_x / H",
        s3Note: "Substituting u = G/ρ(p, T) via chain rule eliminates u' in favor of (p', T') in base_rhs() (lines 914–920).",
        s4Eq: "ρ₀H(D_t u₁ + u₀u₁') + u₀'(ρhu)₁ + H p₁' + p₀'h₁ + τ_x,1 = 0",
        s4Note: "Row 2 of cof·dX/dz = rhs (lines 1649–1672), coupling axial velocity perturbation u₁' with pressure gradient p₁' = p_ρ ρ₁' + p_T T₁'.",
      },
      circumf: {
        color: "var(--plot-red)",
        title: "3. Circumferential Momentum (θ-direction)",
        cvEq: "ρh(∂ₜw + (w/R)∂_θw + u·∂_z w) + (h/R)∂_θp + τ_θ = 0",
        cvNote: "Fluid swirl acceleration balances circumferential pressure gradient −(h/R)∂_θp (note 1/R from arc length R·dθ) and stator/rotor tangential wall shear τ_θ.",
        s3Eq: "H·G·w' + τ_θ = 0  ⇒  w' = −τ_θ / (H·G)",
        s3Note: "Axisymmetric base flow has ∂_θp₀ = 0; high textured-stator roughness f_s brakes swirl w(z) along the land (line 830), lowering k_xy.",
        s4Eq: "ρ₀H(D_t w₁ + u₀w₁') + w₀'(ρhu)₁ + (H/R)∂_θp₁ + τ_θ,1 = 0",
        s4Note: "Row 3 of cof·dX/dz = rhs (lines 1674–1691). Asymmetric pressure (H/R)∂_θp₁ drives circumferential flow around the whirling shaft.",
      },
      energy: {
        color: "var(--plot-orange)",
        title: "4. Total Energy (First Law, Adiabatic Walls)",
        cvEq: "ρh(∂ₜE + (w/R)∂_θE + u·∂_z E) − h·∂ₜp + Rω·τ_rθ = 0",
        cvNote: "With insulated walls (q_wall = 0), total enthalpy E = h_enth + ½(u² + w²) changes only via unsteady pressure work +h·∂ₜp and rotor shaft windage work −Rω·τ_rθ.",
        s3Eq: "G·E' = −Rω·τ_rθ / H  ⇒  (h_p − u²ρ_p/ρ)p' + (c_p − u²ρ_T/ρ)T' = −Rω·τ_rθ/(HG) − w·w'",
        s3Note: "Expanding E' = h_p p' + c_p T' + u u' + w w' yields the second row of the 2×2 (p', T') system in base_rhs() (lines 916–922).",
        s4Eq: "ρ₀H·D_t E₁ + ρ₀u₀H·∂_z E₁ + E₀'(ρhu)₁ − H·∂ₜp₁ + Rω·τ_rθ,1 = 0",
        s4Note: "Row 1 of cof·dX/dz = rhs (lines 1634–1647), capturing full linearized energy & temperature feedback instead of frozen total enthalpy.",
      },
    };

    function renderCV() {
      // Isometric projection helper: (uz in [0,1], ut in [0,1], dy in px)
      const ox = 194, oy = 188;
      const vzx = 152, vzy = 34;   // +z (axial, down-right)
      const vtx = 122, vty = -52;  // +θ (circumferential, up-right)
      const hFilm = 64;
      const hCell = 46;

      const pt = (uz, ut, upPx) => [
        ox + uz * vzx + ut * vtx,
        oy + uz * vzy + ut * vty - upPx,
      ];
      const poly = (pts) => pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");

      // Rotor top slab (-0.08..1.08 in z, -0.06..1.06 in θ, thickness 18px)
      const R00 = pt(-0.08, -0.06, 0), R10 = pt(1.08, -0.06, 0), R11 = pt(1.08, 1.06, 0), R01 = pt(-0.08, 1.06, 0);
      const RB00 = pt(-0.08, -0.06, -18), RB10 = pt(1.08, -0.06, -18), RB11 = pt(1.08, 1.06, -18);

      // Clearance film prism (0..1 in z, 0..1 in θ, 0..hFilm)
      const B00 = pt(0, 0, 0), B10 = pt(1, 0, 0), B11 = pt(1, 1, 0), B01 = pt(0, 1, 0);
      const T00 = pt(0, 0, hFilm), T10 = pt(1, 0, hFilm), T11 = pt(1, 1, hFilm), T01 = pt(0, 1, hFilm);

      // Blind stator cell pocket sitting above film roof (0.24..0.76 in z & θ, hFilm .. hFilm + hCell)
      const C00 = pt(0.24, 0.24, hFilm), C10 = pt(0.76, 0.24, hFilm), C11 = pt(0.76, 0.76, hFilm), C01 = pt(0.24, 0.76, hFilm);
      const CT00 = pt(0.24, 0.24, hFilm + hCell), CT10 = pt(0.76, 0.24, hFilm + hCell), CT11 = pt(0.76, 0.76, hFilm + hCell), CT01 = pt(0.24, 0.76, hFilm + hCell);

      const isM = activeLaw === "mass";
      const isA = activeLaw === "axial";
      const isC = activeLaw === "circumf";
      const isE = activeLaw === "energy";

      let s = `
        <defs>
          <marker id="cv-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-blue)" /></marker>
          <marker id="cv-arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-cyan)" /></marker>
          <marker id="cv-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-red)" /></marker>
          <marker id="cv-arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--plot-orange)" /></marker>
          <marker id="cv-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-muted)" /></marker>
        </defs>`;

      // Coordinate triad (bottom-left)
      s += `
        <g transform="translate(26, 236)">
          <line x1="0" y1="0" x2="40" y2="9" stroke="var(--text-muted)" stroke-width="1.5" marker-end="url(#cv-arr-muted)" />
          <text x="45" y="13" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="600">z (axial)</text>
          <line x1="0" y1="0" x2="31" y2="-13" stroke="var(--text-muted)" stroke-width="1.5" marker-end="url(#cv-arr-muted)" />
          <text x="36" y="-11" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="600">R·dθ</text>
          <line x1="0" y1="0" x2="0" y2="-34" stroke="var(--text-muted)" stroke-width="1.5" marker-end="url(#cv-arr-muted)" />
          <text x="-4" y="-39" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="600">r</text>
        </g>`;

      // 1. Spinning Rotor Slab below film
      s += `
        <polygon points="${poly([R00, R10, R11, R01])}" fill="var(--surface-tint)" stroke="var(--plot-blue)" stroke-width="1.3" />
        <polygon points="${poly([R00, R10, RB10, RB00])}" fill="var(--surface-sunken)" stroke="var(--plot-blue)" stroke-width="1.2" />
        <polygon points="${poly([R10, R11, RB11, RB10])}" fill="var(--surface-sunken)" stroke="var(--plot-blue)" stroke-width="1.2" />`;

      // Rotor spin velocity vector Rω along +θ on right face of rotor slab
      const rwA = pt(1.02, 0.16, -9), rwB = pt(1.02, 0.84, -9);
      s += `<line x1="${rwA[0].toFixed(1)}" y1="${rwA[1].toFixed(1)}" x2="${rwB[0].toFixed(1)}" y2="${rwB[1].toFixed(1)}" stroke="${isE || isC ? "var(--plot-orange)" : "var(--plot-blue)"}" stroke-width="${isE || isC ? "2.4" : "1.6"}" marker-end="url(#${isE || isC ? "cv-arr-orange" : "cv-arr-blue"})" />`;
      s += `<text x="${(rwA[0] + 22).toFixed(1)}" y="${(rwA[1] + 22).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="600">Rotor wall speed Rω</text>`;

      // 2. Back edges of clearance film control volume
      s += `
        <line x1="${B01[0]}" y1="${B01[1]}" x2="${T01[0]}" y2="${T01[1]}" stroke="var(--border-strong)" stroke-width="1.1" stroke-dasharray="3 3" />
        <line x1="${B00[0]}" y1="${B00[1]}" x2="${B01[0]}" y2="${B01[1]}" stroke="var(--border-strong)" stroke-width="1.1" stroke-dasharray="3 3" />
        <line x1="${B01[0]}" y1="${B01[1]}" x2="${B11[0]}" y2="${B11[1]}" stroke="var(--border-strong)" stroke-width="1.1" stroke-dasharray="3 3" />`;

      // Translucent faces of clearance film (dz × R dθ × h)
      s += `
        <polygon points="${poly([B00, B10, T10, T00])}" fill="var(--plot-blue)" fill-opacity="0.08" stroke="var(--text-muted)" stroke-width="1.4" />
        <polygon points="${poly([B10, B11, T11, T10])}" fill="var(--plot-blue)" fill-opacity="0.12" stroke="var(--text-muted)" stroke-width="1.4" />
        <polygon points="${poly([T00, T10, T11, T01])}" fill="var(--surface-sunken)" fill-opacity="0.55" stroke="var(--text-strong)" stroke-width="1.5" />`;

      // 3. Blind Stator Cell Volume H_d = γ·h_d perched on stator bore roof
      s += `
        <polygon points="${poly([C00, C10, C11, C01])}" fill="${isM ? "var(--plot-orange)" : "var(--surface-card)"}" fill-opacity="${isM ? "0.22" : "0.7"}" stroke="var(--plot-blue)" stroke-width="1.3" stroke-dasharray="3 2" />
        <polygon points="${poly([C00, C10, CT10, CT00])}" fill="var(--surface-sunken)" fill-opacity="0.78" stroke="var(--border-strong)" stroke-width="1.4" />
        <polygon points="${poly([C10, C11, CT11, CT10])}" fill="var(--surface-sunken)" fill-opacity="0.88" stroke="var(--border-strong)" stroke-width="1.4" />
        <polygon points="${poly([CT00, CT10, CT11, CT01])}" fill="var(--surface-sunken)" stroke="var(--text-muted)" stroke-width="1.5" />`;
      s += `<text x="${(CT01[0] - 28).toFixed(1)}" y="${(CT01[1] - 8).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">Blind Stator Cell (H_d = γ·h_d)</text>`;

      // Dimension callouts: dz, R dθ, h = H + h₁
      const dZ0 = pt(0, -0.14, -22), dZ1 = pt(1, -0.14, -22);
      s += `<line x1="${dZ0[0]}" y1="${dZ0[1]}" x2="${dZ1[0]}" y2="${dZ1[1]}" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#cv-arr-muted)" marker-end="url(#cv-arr-muted)" />`;
      s += `<text x="${(0.5 * (dZ0[0] + dZ1[0]) - 6).toFixed(1)}" y="${(0.5 * (dZ0[1] + dZ1[1]) + 14).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11" font-weight="600">dz</text>`;

      const dT0 = pt(1.16, 0, -18), dT1 = pt(1.16, 1, -18);
      s += `<line x1="${dT0[0]}" y1="${dT0[1]}" x2="${dT1[0]}" y2="${dT1[1]}" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#cv-arr-muted)" marker-end="url(#cv-arr-muted)" />`;
      s += `<text x="${(0.5 * (dT0[0] + dT1[0]) + 12).toFixed(1)}" y="${(0.5 * (dT0[1] + dT1[1]) + 4).toFixed(1)}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="11" font-weight="600">R·dθ</text>`;

      s += `<line x1="${B00[0] - 12}" y1="${B00[1]}" x2="${T00[0] - 12}" y2="${T00[1]}" stroke="var(--text-muted)" stroke-width="1.2" marker-start="url(#cv-arr-muted)" marker-end="url(#cv-arr-muted)" />`;
      s += `<text x="${B00[0] - 18}" y="${(0.5 * (B00[1] + T00[1]) + 4).toFixed(1)}" text-anchor="end" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">h = H + h₁</text>`;

      // Clean Right-Side Callout Panel inside SVG (x = 532..748) so notes never collide with 3D arrows
      const bx = 530, by = 24, bw = 218, bh = 88;
      s += `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="5" fill="var(--surface-sunken)" stroke="var(--border-default)" stroke-width="1.2" />`;

      // 4. Law-specific active vectors on the control volume faces
      if (isM) {
        const mzInA = pt(-0.34, 0.48, 0.5 * hFilm), mzInB = pt(0.05, 0.48, 0.5 * hFilm);
        const mzOutA = pt(0.96, 0.48, 0.5 * hFilm), mzOutB = pt(1.36, 0.48, 0.5 * hFilm);
        s += `<line x1="${mzInA[0]}" y1="${mzInA[1]}" x2="${mzInB[0]}" y2="${mzInB[1]}" stroke="var(--plot-blue)" stroke-width="2.5" marker-end="url(#cv-arr-blue)" />`;
        s += `<text x="${mzInA[0] - 5}" y="${mzInA[1] - 5}" text-anchor="end" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">ρhu (in)</text>`;
        s += `<line x1="${mzOutA[0]}" y1="${mzOutA[1]}" x2="${mzOutB[0]}" y2="${mzOutB[1]}" stroke="var(--plot-blue)" stroke-width="2.5" marker-end="url(#cv-arr-blue)" />`;
        s += `<text x="${mzOutB[0] + 6}" y="${mzOutB[1] + 4}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">ρhu + ∂_z(ρhu)dz</text>`;

        const mtInA = pt(0.45, -0.34, 0.45 * hFilm), mtInB = pt(0.45, 0.05, 0.45 * hFilm);
        const mtOutA = pt(0.45, 0.96, 0.55 * hFilm), mtOutB = pt(0.45, 1.32, 0.55 * hFilm);
        s += `<line x1="${mtInA[0]}" y1="${mtInA[1]}" x2="${mtInB[0]}" y2="${mtInB[1]}" stroke="var(--plot-cyan)" stroke-width="2.2" marker-end="url(#cv-arr-cyan)" />`;
        s += `<text x="${mtInA[0] - 6}" y="${mtInA[1] + 11}" text-anchor="end" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">ρhw (in)</text>`;
        s += `<line x1="${mtOutA[0]}" y1="${mtOutA[1]}" x2="${mtOutB[0]}" y2="${mtOutB[1]}" stroke="var(--plot-cyan)" stroke-width="2.2" marker-end="url(#cv-arr-cyan)" />`;
        s += `<text x="${mtOutB[0] + 6}" y="${mtOutB[1] + 2}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">ρhw + ∂_θ(ρhw)dθ</text>`;

        const cbA = pt(0.5, 0.5, hFilm - 14), cbB = pt(0.5, 0.5, hFilm + 28);
        s += `<line x1="${cbA[0]}" y1="${cbA[1]}" x2="${cbB[0]}" y2="${cbB[1]}" stroke="var(--plot-orange)" stroke-width="2.6" marker-start="url(#cv-arr-orange)" marker-end="url(#cv-arr-orange)" />`;

        s += `<text x="${bx + 12}" y="${by + 22}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="700">STORAGE TERMS (÷ R dθ dz)</text>`;
        s += `<text x="${bx + 12}" y="${by + 42}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Film squeeze: ∂ₜ(ρh)</text>`;
        s += `<text x="${bx + 12}" y="${by + 60}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Cell breathing: H_d·ρ·κₛ·∂ₜp</text>`;
        s += `<text x="${bx + 12}" y="${by + 77}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">  (blind walls: zero z/θ flux)</text>`;
      } else if (isA) {
        const pInA = pt(-0.34, 0.5, 0.52 * hFilm), pInB = pt(0.02, 0.5, 0.52 * hFilm);
        const pOutA = pt(1.36, 0.5, 0.52 * hFilm), pOutB = pt(1.00, 0.5, 0.52 * hFilm);
        s += `<line x1="${pInA[0]}" y1="${pInA[1]}" x2="${pInB[0]}" y2="${pInB[1]}" stroke="var(--plot-cyan)" stroke-width="2.6" marker-end="url(#cv-arr-cyan)" />`;
        s += `<text x="${pInA[0] - 6}" y="${pInA[1] - 5}" text-anchor="end" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">+p·h</text>`;
        s += `<line x1="${pOutA[0]}" y1="${pOutA[1]}" x2="${pOutB[0]}" y2="${pOutB[1]}" stroke="var(--plot-cyan)" stroke-width="2.6" marker-end="url(#cv-arr-cyan)" />`;
        s += `<text x="${pOutA[0] + 6}" y="${pOutA[1] + 4}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">−(p + ∂_z p dz)h</text>`;

        const tsA = pt(0.76, 0.42, hFilm - 4), tsB = pt(0.24, 0.42, hFilm - 4);
        const trA = pt(0.76, 0.42, 7), trB = pt(0.24, 0.42, 7);
        s += `<line x1="${tsA[0]}" y1="${tsA[1]}" x2="${tsB[0]}" y2="${tsB[1]}" stroke="var(--plot-red)" stroke-width="2.3" marker-end="url(#cv-arr-red)" />`;
        s += `<line x1="${trA[0]}" y1="${trA[1]}" x2="${trB[0]}" y2="${trB[1]}" stroke="var(--plot-red)" stroke-width="2.1" marker-end="url(#cv-arr-red)" />`;

        const accA = pt(0.26, 0.52, 0.5 * hFilm), accB = pt(0.78, 0.52, 0.5 * hFilm);
        s += `<line x1="${accA[0]}" y1="${accA[1]}" x2="${accB[0]}" y2="${accB[1]}" stroke="var(--plot-blue)" stroke-width="2.3" marker-end="url(#cv-arr-blue)" />`;

        s += `<text x="${bx + 12}" y="${by + 22}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="700">AXIAL FORCES (÷ R dθ dz)</text>`;
        s += `<text x="${bx + 12}" y="${by + 42}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Inertia: ρh Du/Dt</text>`;
        s += `<text x="${bx + 12}" y="${by + 60}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Net pressure: −h·∂_z p</text>`;
        s += `<text x="${bx + 12}" y="${by + 77}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Wall drag: −τ_x = −(τ_sx + τ_rx)</text>`;
      } else if (isC) {
        const ptInA = pt(0.45, -0.34, 0.5 * hFilm), ptInB = pt(0.45, 0.02, 0.5 * hFilm);
        const ptOutA = pt(0.45, 1.26, 0.5 * hFilm), ptOutB = pt(0.45, 0.98, 0.5 * hFilm);
        s += `<line x1="${ptInA[0]}" y1="${ptInA[1]}" x2="${ptInB[0]}" y2="${ptInB[1]}" stroke="var(--plot-red)" stroke-width="2.5" marker-end="url(#cv-arr-red)" />`;
        s += `<text x="${ptInA[0] - 8}" y="${ptInA[1] + 10}" text-anchor="end" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">+p·h dz</text>`;
        s += `<line x1="${ptOutA[0]}" y1="${ptOutA[1]}" x2="${ptOutB[0]}" y2="${ptOutB[1]}" stroke="var(--plot-red)" stroke-width="2.5" marker-end="url(#cv-arr-red)" />`;
        s += `<text x="${ptOutA[0] - 4}" y="${ptOutA[1] - 9}" text-anchor="middle" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">−(p + ∂_θp dθ)h dz</text>`;

        const tsA = pt(0.50, 0.78, hFilm - 5), tsB = pt(0.50, 0.22, hFilm - 5);
        const trA = pt(0.52, 0.22, 8), trB = pt(0.52, 0.78, 8);
        s += `<line x1="${tsA[0]}" y1="${tsA[1]}" x2="${tsB[0]}" y2="${tsB[1]}" stroke="var(--plot-cyan)" stroke-width="2.3" marker-end="url(#cv-arr-cyan)" />`;
        s += `<line x1="${trA[0]}" y1="${trA[1]}" x2="${trB[0]}" y2="${trB[1]}" stroke="var(--plot-orange)" stroke-width="2.3" marker-end="url(#cv-arr-orange)" />`;

        s += `<text x="${bx + 12}" y="${by + 22}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="700">SWIRL FORCES (÷ R dθ dz)</text>`;
        s += `<text x="${bx + 12}" y="${by + 42}" fill="var(--plot-red)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Pressure: −(h/R)·∂_θp</text>`;
        s += `<text x="${bx + 12}" y="${by + 60}" fill="var(--plot-cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Stator brakes swirl: −τ_sθ</text>`;
        s += `<text x="${bx + 12}" y="${by + 77}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Rotor drags swirl: −τ_rθ</text>`;
      } else if (isE) {
        const eA = pt(0.20, 0.30, 0.52 * hFilm), eB = pt(0.84, 0.70, 0.52 * hFilm);
        s += `<line x1="${eA[0]}" y1="${eA[1]}" x2="${eB[0]}" y2="${eB[1]}" stroke="var(--plot-orange)" stroke-width="2.6" marker-end="url(#cv-arr-orange)" />`;
        s += `<text x="${B00[0] - 18}" y="${T00[1] - 6}" text-anchor="end" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">Transport: ρh DE/Dt</text>`;

        for (const uPos of [0.34, 0.64]) {
          const w0 = pt(uPos, 0.42, 2), w1 = pt(uPos, 0.42, 24);
          s += `<line x1="${w0[0]}" y1="${w0[1]}" x2="${w1[0]}" y2="${w1[1]}" stroke="var(--plot-orange)" stroke-width="2.1" marker-end="url(#cv-arr-orange)" />`;
        }

        s += `<text x="${bx + 12}" y="${by + 22}" fill="var(--text-strong)" font-family="var(--font-mono)" font-size="10" font-weight="700">ENERGY TERMS (÷ R dθ dz)</text>`;
        s += `<text x="${bx + 12}" y="${by + 42}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Adiabatic walls: q_wall = 0</text>`;
        s += `<text x="${bx + 12}" y="${by + 60}" fill="var(--plot-orange)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Windage: −Rω·τ_rθ &gt; 0</text>`;
        s += `<text x="${bx + 12}" y="${by + 77}" fill="var(--plot-blue)" font-family="var(--font-mono)" font-size="10" font-weight="600">• Unsteady p-work: +h·∂ₜp</text>`;
      }

      svg.innerHTML = s;

      const copy = LAW_COPY[activeLaw];
      breakdown.innerHTML = `
        <div class="cv-col" style="border-left: 3px solid ${copy.color};">
          <div class="cv-col-label">Control-Volume Balance (÷ R dθ dz)</div>
          <div class="cv-col-eq">${copy.cvEq}</div>
          <div class="cv-col-note">${copy.cvNote}</div>
        </div>
        <div class="cv-col">
          <div class="cv-col-label">→ Sec. 3 Steady Base Flow (∂ₜ = ∂_θ = 0)</div>
          <div class="cv-col-eq">${copy.s3Eq}</div>
          <div class="cv-col-note">${copy.s3Note}</div>
        </div>
        <div class="cv-col">
          <div class="cv-col-label">→ Sec. 4 Linearized Whirl (h = H + h₁)</div>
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
  // Verbatim Source Slices for Right-Side Code Inspector (CODE_DB)
  // =========================================================================
  const CODE_DB = {
    "blasius-lookup": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:298-361, 2305-2345", "shortBadge": "Blasius lookup", "symbol": "estimate_hole_pattern_blasius & friction selection", "eqLabel": "Sec. 1 · Literature Lookup & Auto-Model", "eqAnchor": "#eq-wall-shear", "summary": "Clamps dimensionless hole geometry (γ, h_d/d, H/d) to five ASME datasets, interpolates log(f_s) with inverse-distance-squared weights at Re = 10^4 and 10^5, and auto-selects friction_model='blasius'.", "hunks": [{"label": "estimate_hole_pattern_blasius — clamping & log(f_s) IDW²", "start": 298, "focus": [299, 302, 337, 340, 341, 357, 358, 359, 360], "folds": [{"start": 304, "end": 327, "label": "out-of-range geometry UserWarning"}], "code": "    query = np.array(\n        [hole_area_ratio, math.log(depth_ratio), math.log(clearance_ratio)],\n        dtype=float,\n    )\n    clamped = np.clip(query, mins, maxs)\n\n    out_of_range = []\n    if hole_area_ratio < mins[0] or hole_area_ratio > maxs[0]:\n        out_of_range.append(\n            f\"hole_area_ratio={hole_area_ratio:.4g} outside \"\n            f\"[{mins[0]:.4g}, {maxs[0]:.4g}]\"\n        )\n    if query[1] < mins[1] or query[1] > maxs[1]:\n        out_of_range.append(\n            f\"hole_depth/hole_diameter={depth_ratio:.4g} outside \"\n            f\"[{math.exp(mins[1]):.4g}, {math.exp(maxs[1]):.4g}]\"\n        )\n    if query[2] < mins[2] or query[2] > maxs[2]:\n        out_of_range.append(\n            f\"radial_clearance/hole_diameter={clearance_ratio:.4g} outside \"\n            f\"[{math.exp(mins[2]):.4g}, {math.exp(maxs[2]):.4g}]\"\n        )\n    if out_of_range:\n        warn(\n            \"Hole-pattern geometry lies outside the tabulated Blasius literature \"\n            f\"range ({'; '.join(out_of_range)}); clamping out-of-range ratios to \"\n            \"the tabulated boundary. Supply stator_blasius=(ns, ms) explicitly \"\n            \"or calibrate with HolePatternSeal.from_leakage() for this geometry.\",\n            UserWarning,\n        )\n\n    normalized_table = (table_coords - mins) / spans\n    normalized_query = (clamped - mins) / spans\n    distances = np.linalg.norm(normalized_table - normalized_query, axis=1)\n    nearest = int(np.argmin(distances))\n    if distances[nearest] <= 1.0e-12:\n        entry = BLASIUS_LITERATURE_DATA[nearest]\n        return (float(entry[\"ns\"]), float(entry[\"ms\"]))\n\n    weights = 1.0 / (distances**2)\n    weights /= np.sum(weights)\n\n    log_re1 = math.log(BLASIUS_REFERENCE_REYNOLDS[0])\n    log_re2 = math.log(BLASIUS_REFERENCE_REYNOLDS[1])\n    log_f1_table = np.array(\n        [\n            math.log(entry[\"ns\"]) + entry[\"ms\"] * log_re1\n            for entry in BLASIUS_LITERATURE_DATA\n        ],\n        dtype=float,\n    )\n    log_f2_table = np.array(\n        [\n            math.log(entry[\"ns\"]) + entry[\"ms\"] * log_re2\n            for entry in BLASIUS_LITERATURE_DATA\n        ],\n        dtype=float,\n    )\n\n    log_f1 = float(weights @ log_f1_table)\n    log_f2 = float(weights @ log_f2_table)\n    ms = (log_f2 - log_f1) / (log_re2 - log_re1)\n    ns = math.exp(log_f1 - ms * log_re1)\n    return (float(ns), float(ms))"}, {"label": "HolePatternSeal.__init__ — friction_model=None resolution", "start": 2305, "focus": [2311, 2312, 2337, 2340], "folds": [{"start": 2320, "end": 2335, "label": "moody/blasius mutual-exclusion guards"}], "code": "            stator_blasius is not None\n            or rotor_blasius is not None\n            or hole_diameter is not None\n            or hole_depth is not None\n            or hole_area_ratio is not None\n        )\n        if friction_model is None:\n            resolved_friction_model = \"blasius\" if has_blasius_inputs else \"moody\"\n        elif friction_model in (\"blasius\", \"moody\"):\n            resolved_friction_model = friction_model\n        else:\n            raise ValueError(\n                f\"Invalid friction_model {friction_model!r}; expected 'blasius' \"\n                \"or 'moody'.\"\n            )\n\n        if resolved_friction_model == \"moody\":\n            if stator_blasius is not None or rotor_blasius is not None:\n                raise ValueError(\n                    \"stator_blasius and rotor_blasius cannot be used with \"\n                    \"friction_model='moody'.\"\n                )\n            resolved_stator_blasius = None\n            resolved_rotor_blasius = None\n        else:\n            if stator_relative_roughness != 0.0:\n                raise ValueError(\n                    \"stator_relative_roughness is only used with \"\n                    \"friction_model='moody'.\"\n                )\n            if rotor_blasius is not None:\n                resolved_rotor_blasius = _validate_blasius_pair(\n                    rotor_blasius, \"rotor_blasius\"\n                )\n            else:\n                resolved_rotor_blasius = DEFAULT_ROTOR_BLASIUS\n\n            if stator_blasius is not None:\n                resolved_stator_blasius = _validate_blasius_pair(\n                    stator_blasius, \"stator_blasius\"\n                )"}], "lineLinks": {"sym-gamma": [299, 305], "sym-hdepth": [312], "sym-d": [312, 317], "sym-h": [317], "sym-re12": [340, 341], "sym-fs": [357, 358], "sym-ns": [360], "sym-ms": [359, 360]}, "lineNotes": {"299": ["sym-gamma", "normalized coords (γ, log(h_d/d), log(H/d))"], "302": ["sym-gamma", "clamps out-of-range ratios to dataset bounds"], "337": ["sym-fs", "inverse-distance-squared (IDW²) weights"], "340": ["sym-re12", "log(f_s) evaluated at Re₁ = 10⁴ and Re₂ = 10⁵"], "359": ["sym-ms", "recover m_s and n_s from interpolated log(f_s)"], "2312": ["sym-ns", "auto-selects 'blasius' when hole geometry is given"]}},
    "wall-shear": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:796-845", "shortBadge": "shear (Blasius/Moody)", "symbol": "HolePatternSolver.shear()", "eqLabel": "Sec. 1 · Fanning Wall Shear", "eqAnchor": "#eq-wall-shear", "summary": "Computes axial τ_x, total circumferential τ_θ, and rotor windage shear τ_rθ under either Blasius power laws (f = n Re^m) or Fanning Moody roughness at local clearance H_0(z).", "hunks": [{"label": "HolePatternSolver.shear — Blasius & Moody Fanning stress", "start": 796, "focus": [796, 798, 802, 806, 811, 819, 825, 838, 845], "folds": [], "code": "        us = math.sqrt(u * u + w * w)\n        w_rel = w - surface_speed\n        ur = math.sqrt(u * u + w_rel * w_rel)\n        if self.friction_model == \"blasius\":\n            ns, ms = self.stator_blasius\n            nr, mr = self.rotor_blasius\n            re_scale = 2.0 * rho * clearance / mu\n            if us == 0.0:\n                stator = 0.0\n            else:\n                fs = ns * ((re_scale * us) ** ms) * self.stator_friction_scale\n                stator = 0.5 * rho * us * fs\n            if ur == 0.0:\n                rotor = 0.0\n            else:\n                fr = nr * ((re_scale * ur) ** mr)\n                rotor = 0.5 * rho * ur * fr\n        else:\n            alpha = MOODY_FRICTION_COEFFICIENT\n            viscous = MOODY_VISCOSITY_SCALE * mu / (rho * clearance)\n            clearance_ratio = self.radial_clearance / clearance\n            if us == 0.0:\n                stator = 0.0\n            else:\n                fs = alpha * (\n                    1.0\n                    + (\n                        MOODY_ROUGHNESS_SCALE\n                        * self.stator_relative_roughness\n                        * clearance_ratio\n                        + viscous / us\n                    )\n                    ** (1.0 / 3.0)\n                )\n                stator = 0.5 * rho * us * fs * self.stator_friction_scale\n            if ur == 0.0:\n                rotor = 0.0\n            else:\n                fr = alpha * (\n                    1.0\n                    + (\n                        MOODY_ROUGHNESS_SCALE\n                        * self.relative_roughness\n                        * clearance_ratio\n                        + viscous / ur\n                    )\n                    ** (1.0 / 3.0)\n                )\n                rotor = 0.5 * rho * ur * fr\n        return u * (stator + rotor), w * stator + w_rel * rotor, w_rel * rotor"}], "lineLinks": {"sym-us": [796, 806, 807, 831], "sym-ur": [798, 811, 812, 843], "sym-u": [796, 798, 845], "sym-w": [796, 797, 845], "sym-rho": [802, 807, 812, 815, 831, 843], "sym-mu": [802, 815], "sym-h": [802, 815, 816], "sym-ns": [800, 806], "sym-ms": [800, 806], "sym-nr": [801, 811], "sym-mr": [801, 811], "sym-alphas": [806, 831], "sym-fs": [806, 820], "sym-fr": [811, 835], "sym-es": [825], "sym-er": [838], "sym-taux": [845], "sym-taut": [845], "sym-taurt": [845], "term-shear-tx-stat": [806, 807, 845], "term-shear-tx-rot": [811, 812, 845], "term-shear-tt-stat": [806, 807, 845], "term-shear-tt-rot": [811, 812, 845], "term-shear-trt": [811, 812, 845], "term-moody-rough-s": [824, 825, 826], "term-moody-visc-s": [815, 827], "term-moody-rough-r": [837, 838, 839], "term-moody-visc-r": [815, 840]}, "lineNotes": {"802": ["sym-res", "Re_s = (2 ρ H / μ) U_s"], "806": ["sym-fs", "f_s = n_s Re_s^{m_s} · α_s (stator Blasius)"], "811": ["sym-fr", "f_r = n_r Re_r^{m_r} (Yamada smooth rotor)"], "816": ["sym-h", "scales mean roughness e/H̄ to local H_0(z)"], "825": ["term-moody-rough-s", "Moody stator roughness 10⁴ e_s / H"], "845": ["sym-taux", "returns (τ_x, τ_θ, τ_rθ)"]}},
    "gas-point": {"file": "ross/seals/gas_model.py", "badge": "gas_model.py:229-280, 451-495", "shortBadge": "GasPoint / Ideal", "symbol": "GasPoint & SutherlandGas.point()", "eqLabel": "Sec. 2 · Thermodynamic Slopes & Ideal Gas", "eqAnchor": "#eq-base-rhs", "summary": "Derives isentropic compressibility κ_s and (ρ, T) perturbation slopes (p_ρ, p_T, h_ρ, h_T, μ_ρ, μ_T) from (p, T) derivatives, and evaluates closed-form SutherlandGas states.", "hunks": [{"label": "GasPoint — sound_speed, kappa_s & (ρ, T) slopes", "start": 229, "focus": [237, 245, 250, 255, 260, 265, 270, 275, 280], "folds": [{"start": 231, "end": 236, "label": "rho_p_s stability docstring"}], "code": "    @property\n    def rho_p_s(self):\n        \"\"\"``(d rho / d p)_s = rho_p - T rho_T^2 / (rho^2 cp) = 1 / a^2`` (s^2/m^2).\n\n        Raises ``ValueError`` naming the state when it is not thermodynamically\n        stable (``cp``, ``rho_p`` or this derivative not positive), which a\n        table can give near the critical point.\n        \"\"\"\n        value = self.rho_p - self.T * self.rho_T**2 / (self.rho**2 * self.cp)\n        if not (value > 0.0 and self.cp > 0.0 and self.rho_p > 0.0):\n            raise _unstable_state_error(self.p, self.T)\n        return value\n\n    @property\n    def sound_speed(self):\n        \"\"\"Speed of sound (m/s), from ``a^-2 = rho_p - T rho_T^2 / (rho^2 cp)``.\"\"\"\n        return 1.0 / math.sqrt(self.rho_p_s)\n\n    @property\n    def kappa_s(self):\n        \"\"\"Isentropic compressibility ``1 / (rho a^2)`` (1/Pa).\"\"\"\n        return self.rho_p_s / self.rho\n\n    @property\n    def p_rho(self):\n        \"\"\"``(d p / d rho)_T`` (``R T`` for a perfect gas).\"\"\"\n        return 1.0 / self.rho_p\n\n    @property\n    def p_t(self):\n        \"\"\"``(d p / d T)_rho`` (``rho R`` for a perfect gas).\"\"\"\n        return -self.rho_T / self.rho_p\n\n    @property\n    def h_rho(self):\n        \"\"\"``(d h / d rho)_T`` (0 for a perfect gas).\"\"\"\n        return self.h_p / self.rho_p\n\n    @property\n    def h_t(self):\n        \"\"\"``(d h / d T)_rho`` (``cp`` for a perfect gas).\"\"\"\n        return self.cp - self.h_p * self.rho_T / self.rho_p\n\n    @property\n    def mu_rho(self):\n        \"\"\"``(d mu / d rho)_T`` (0 for the Sutherland law).\"\"\"\n        return self.mu_p / self.rho_p\n\n    @property\n    def mu_t(self):\n        \"\"\"``(d mu / d T)_rho``.\"\"\"\n        return self.mu_T - self.mu_p * self.rho_T / self.rho_p"}, {"label": "SutherlandGas.point — perfect gas & Sutherland pole guard", "start": 451, "focus": [472, 479, 483, 484, 489, 491], "folds": [{"start": 452, "end": 468, "label": "SutherlandGas.point docstring"}], "code": "    def point(self, p, T):\n        \"\"\"Return the closed-form state functions at ``(p, T)``.\n\n        Parameters\n        ----------\n        p : float\n            Pressure (Pa).\n        T : float\n            Temperature (K).\n\n        Returns\n        -------\n        GasPoint\n            Values and partial derivatives at ``(p, T)``.\n\n        Raises\n        ------\n        GasRangeError\n            ``S + T <= 0``: the law has no positive viscosity there.\n        \"\"\"\n        R = self.gas_constant\n        b = self.sutherland_b\n        S = self.sutherland_s\n        if not S + T > 0.0:\n            raise GasRangeError(\n                f\"the Sutherland law of the perfect gas (S = {S:.6g} K) has no \"\n                f\"positive viscosity at T = {T:.6g} K\",\n                p,\n                T,\n                \"below\",\n            )\n        rho = p / (R * T)\n        return GasPoint(\n            p,\n            T,\n            rho,\n            1.0 / (R * T),\n            -rho / T,\n            self.cp * T,\n            self.cp,\n            0.0,\n            b * T**1.5 / (S + T),\n            0.0,\n            (b / 2.0) * math.sqrt(T) * (3.0 * S + T) / (S + T) ** 2,\n        )"}], "lineLinks": {"sym-rhops": [237], "sym-rhop": [237, 255, 260, 265, 270, 275, 280, 484], "sym-rhot": [237, 260, 270, 280, 485], "sym-cp": [237, 270, 487], "sym-hp": [265, 270, 488], "sym-a": [245], "sym-kappas": [250], "sym-prho": [255], "sym-pt": [260], "sym-hrho": [265], "sym-ht": [270], "sym-murho": [275], "sym-mut": [280], "sym-mup": [275, 280, 490], "sym-mutp": [280, 491], "sym-suthb": [489, 491], "sym-suths": [472, 489, 491], "sym-mu": [489], "sym-rgas": [469, 480, 484]}, "lineNotes": {"237": ["sym-rhops", "(∂ρ/∂p)_s = ρ_p − T ρ_T² / (ρ² c_p) = 1/a²"], "250": ["sym-kappas", "κ_s = 1/(ρ a²) drives blind-cell storage"], "255": ["sym-prho", "basis switch: p_ρ = 1/ρ_p, p_T = −ρ_T/ρ_p"], "270": ["sym-ht", "h_T = c_p − h_p ρ_T/ρ_p (Sec. 4 energy)"], "472": ["sym-suths", "pole guard when dense-gas fit gives S < 0"], "491": ["sym-mutp", "exact dμ/dT of Sutherland's law"]}},
    "tabulated-gas": {"file": "ross/seals/gas_model.py", "badge": "gas_model.py:1064-1129 · holepattern_seal.py:847-857", "shortBadge": "TabulatedGas", "symbol": "TabulatedGas.from_composition & _solve_base", "eqLabel": "Sec. 2.2 · Sheared Spline Table & Widening", "eqAnchor": "#hp-gas-svg", "summary": "Raises the pressure floor by 12 bisections whenever the 5 K colder inlet isentrope meets the two-phase dome, shears the 41×41 grid along T_lo(p), and retries up to 5 widenings in _solve_base.", "hunks": [{"label": "gas_model.py — floor raising & sheared isentrope grid", "start": 1064, "focus": [1071, 1073, 1081, 1088, 1091, 1114, 1126, 1127], "folds": [{"start": 1096, "end": 1112, "label": "isentrope continuation fallback"}], "code": "        def passes(p, p_from, T_from):\n            try:\n                T = _isentrope_at(state, s_in, p_from, T_from, p)\n            except (ValueError, RuntimeError):\n                return False, None\n            return single_phase(p, T - m[\"t_below\"]), T\n\n        p_low = m[\"p_low\"] * p_out\n        floor_raised = False\n        if not passes(p_low, p_in, T_in)[0]:\n            if not passes(p_in, p_in, T_in)[0]:\n                raise ValueError(\n                    \"no pressure between the outlet and the inlet pressure keeps the \"\n                    f\"inlet isentrope, {m['t_below']:g} K colder, a single-phase gas; \"\n                    \"the hole-pattern model needs a gas over the whole seal\"\n                )\n            low, high, T_high = p_low, p_in, T_in\n            for _ in range(_FLOOR_BISECTIONS):\n                middle = 0.5 * (low + high)\n                ok, T = passes(middle, high, T_high)\n                if ok:\n                    high, T_high = middle, T\n                else:\n                    low = middle\n            p_low = high\n            floor_raised = True\n\n        pressure = np.linspace(p_low, m[\"p_high\"] * p_in, int(n_pressure))\n        isentrope = np.empty(pressure.size)\n        p_from, isentrope_from, T = p_in, T_in, T_in\n        for i in range(pressure.size - 1, -1, -1):\n            p = float(pressure[i])\n            if i == 0 and floor_raised:\n                # the isentrope at the floor is known from the floor search\n                T = T_high\n            else:\n                try:\n                    T = _temperature_on(state, p, \"s\", s_in, T)\n                except (ValueError, RuntimeError):\n                    # continuation in substeps, as in the floor search; a single\n                    # Newton iteration can diverge near the critical point\n                    try:\n                        T = _isentrope_at(state, s_in, p_from, isentrope_from, p)\n                    except (ValueError, RuntimeError) as err:\n                        raise ValueError(\n                            f\"the equation of state failed at p = {p:.6g} Pa on the \"\n                            f\"inlet isentrope ({err}); the property table of the \"\n                            \"hole-pattern seal must lie in the single-phase gas region\"\n                        ) from err\n            isentrope[i] = T\n            p_from, isentrope_from = p, T\n        lower = isentrope - m[\"t_below\"]\n\n        try:\n            T_isenthalpic = _isenthalp_at(\n                state, float(p_low), h_in, lower[0] + m[\"t_below\"]\n            )\n        except (ValueError, RuntimeError) as err:\n            raise ValueError(\n                f\"the equation of state failed at p = {p_low:.6g} Pa on the inlet \"\n                f\"isenthalp ({err}); the property table of the hole-pattern seal \"\n                \"must lie in the single-phase gas region\"\n            ) from err\n        t_high = max(T_in, T_isenthalpic) + m[\"t_above\"]\n        offset = np.linspace(0.0, t_high - lower[0], int(n_temperature))\n"}, {"label": "holepattern_seal.py — _solve_base widening loop", "start": 847, "focus": [850, 853, 854, 857], "folds": [], "code": "    def _solve_base(self, speed):\n        \"\"\"Base state with property-table retries; returns ``(flow, base)``.\"\"\"\n        gas = self.gas\n        for attempt in range(_TABLE_ATTEMPTS):\n            try:\n                flow = _HolePatternFlow(self, gas)\n                return flow, flow.base_state(speed)\n            except GasRangeError as error:\n                if attempt == _TABLE_ATTEMPTS - 1:\n                    raise\n                gas = gas.widened(error)", "file": "ross/seals/holepattern_seal.py"}], "lineLinks": {"sym-pout": [1071], "sym-pin": [1074, 1091], "sym-tlo": [1114, 1127], "sym-dtband": [1126, 1127]}, "lineNotes": {"1071": ["sym-pout", "default lower table pressure 0.9 · p_out"], "1081": ["sym-tlo", "12 bisections raise floor away from 2-phase dome"], "1114": ["sym-tlo", "sheared cold edge: inlet isentrope − 5 K"], "1127": ["sym-dtband", "41 uniform ΔT offsets above T_lo(p)"], "857": ["sym-dtband", "widens table up to 5 times on GasRangeError"]}},
    "base-rhs": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:756-763, 896-923", "shortBadge": "base_rhs (RK4)", "symbol": "_HolePatternFlow.base_rhs & clearance_at", "eqLabel": "Sec. 3.1 · Steady (p', T', w') ODEs", "eqAnchor": "#eq-base-rhs", "summary": "Evaluates the steady 1-D bulk-flow derivatives (dp/dz, dT/dz, dw/dz) including linear axial clearance taper H_0'(z), adiabatic rotor windage heating, and the sonic determinant det = c_p (1 - M_z^2).", "hunks": [{"label": "_HolePatternFlow.base_rhs — 2×2 (p', T') system & det", "start": 896, "focus": [904, 905, 910, 911, 913, 914, 915, 916, 917, 918, 919, 920, 921, 922], "folds": [{"start": 897, "end": 901, "label": "base_rhs docstring"}], "code": "    def base_rhs(self, unit_mass_flow, surface_speed, p, T, w, clearance):\n        \"\"\"Axial derivatives ``(dp/dz, dT/dz, dw/dz)`` and ``(u / a)^2``.\n\n        Continuity ``rho u H_0(z) = q_m``, axial momentum, circumferential\n        momentum and energy with adiabatic walls and the work of the rotor.\n        \"\"\"\n        point = self.gas.point(p, T)\n        rho = point.rho\n        mass_flux = unit_mass_flow / clearance\n        u = mass_flux / rho\n        tau_x, tau_t, tau_rt = self.solver.shear(\n            clearance, rho, point.mu, u, w, surface_speed\n        )\n        u2 = u * u\n        mach2 = u2 * point.rho_p_s\n        dw = -tau_t / unit_mass_flow\n        heat = -surface_speed * tau_rt / unit_mass_flow\n        area_term = self.solver.taper_slope / clearance\n        a11 = 1.0 - u2 * point.rho_p\n        a12 = -u2 * point.rho_T\n        a21 = point.h_p - u2 * point.rho_p / rho\n        a22 = point.cp - u2 * point.rho_T / rho\n        b1 = -tau_x / clearance + rho * u2 * area_term\n        b2 = heat - w * dw + u2 * area_term\n        det = a11 * a22 - a12 * a21\n        dp = (b1 * a22 - a12 * b2) / det\n        dT = (a11 * b2 - a21 * b1) / det\n        return dp, dT, dw, mach2"}, {"label": "HolePatternSolver.clearance_at — linear taper H_0(z)", "start": 756, "focus": [762, 763], "folds": [], "code": "    def clearance_at(self, z):\n        \"\"\"Evaluate the linear axial clearance profile ``H_0(z)`` (m).\"\"\"\n        if self.inlet_clearance == self.outlet_clearance:\n            if np.ndim(z) == 0:\n                return self.inlet_clearance\n            return np.full_like(np.asarray(z, dtype=float), self.inlet_clearance)\n        xi = z / self.axial_length\n        return self.inlet_clearance * (1.0 - xi) + self.outlet_clearance * xi"}], "lineLinks": {"sym-qm": [904, 911, 912], "sym-g": [904, 905], "sym-h": [763, 904, 913, 918], "sym-hprime": [913, 918, 919], "sym-u": [905, 909], "sym-mz": [910], "sym-w": [911, 919], "sym-taut": [911], "sym-taurt": [912], "sym-taux": [918], "sym-rhop": [914, 916], "sym-rhot": [915, 917], "sym-hp": [916], "sym-cp": [917], "sym-det": [920, 921, 922], "term-s3-swirl-lhs": [911], "term-s3-swirl-rhs": [911], "term-s3-ax-lhs": [914, 915], "term-s3-ax-rhs": [918], "term-s3-en-lhs": [916, 917], "term-s3-en-rhs": [912, 919], "term-d3-sonic": [920]}, "lineNotes": {"904": ["sym-qm", "G(z) = q_m / H_0(z) with axial taper"], "911": ["term-s3-swirl-rhs", "w' = −τ_θ / q_m"], "913": ["sym-hprime", "area-change taper term H_0' / H_0"], "914": ["term-s3-ax-lhs", "a₁₁ = 1 − u² ρ_p, a₁₂ = −u² ρ_T"], "916": ["term-s3-en-lhs", "a₂₁ = h_p − u² ρ_p/ρ, a₂₂ = c_p − u² ρ_T/ρ"], "920": ["term-d3-sonic", "det = c_p (1 − u²/a²) → 0 at Mach 1"]}},
    "entrance-exit": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:1099-1185", "shortBadge": "entrance / exit", "symbol": "_HolePatternFlow.entrance & exit_pressure", "eqLabel": "Sec. 3.2 · Entrance & Exit Loss Stations", "eqAnchor": "#hp-base-svg", "summary": "Connects reservoir (p_in, T_in) -> throat p2 -> land start p3 across entrance loss ξ_i, and land end p4 -> exit plane p5 across axial-KE stagnation and exit loss ξ_e.", "hunks": [{"label": "entrance() — p_in → p2 → p3 (loss ξ_i & preswirl)", "start": 1099, "focus": [1114, 1119, 1120, 1121, 1126, 1132], "folds": [{"start": 1100, "end": 1111, "label": "entrance() docstring"}], "code": "    def entrance(self, p2, surface_speed):\n        \"\"\"State of station 0 for the trial entrance pressure ``p2``.\n\n        Isentropic acceleration from the inlet stagnation state to ``p2``,\n        a total-pressure loss of ``entrance_loss_coefficient`` dynamic heads,\n        and the static state that carries the same mass flux at the reduced\n        total pressure. The swirl is ``preswirl * R omega * u3 / u2``.\n\n        Returns\n        -------\n        entrance : tuple or None\n            ``(G, (p3, T3, w3), u3)``, or None when there is no subsonic state.\n        \"\"\"\n        solver, gas = self.solver, self.gas\n        p_in, t_in = solver.inlet_pressure, solver.inlet_temperature\n        T2 = gas.temperature_ps(p2, self.s_in, t_in)\n        point2 = gas.point(p2, T2)\n        head = self.h_in - point2.h\n        if head <= 0.0 or 2.0 * head >= point2.sound_speed**2:\n            return None\n        u2 = math.sqrt(2.0 * head)\n        mass_flux = point2.rho * u2\n        p30 = p_in - solver.entrance_loss_coefficient * 0.5 * point2.rho * u2 * u2\n        if p30 <= 0.0:\n            return None\n        T30 = gas.temperature_ph(p30, self.h_in, t_in)\n        s3 = gas.entropy(p30, T30)\n        found = self._isentropic_flux_pressure(\n            mass_flux, self.h_in, s3, p2 - (p_in - p30), T2, p30\n        )\n        if found is None:\n            return None\n        p3, T3, u3 = found\n        w3 = solver.preswirl * surface_speed * u3 / u2\n        return mass_flux, (p3, T3, w3), u3"}, {"label": "exit_pressure() & _exit_stagnation() — p4 → p5 (loss ξ_e)", "start": 1135, "focus": [1148, 1152, 1170, 1176, 1180], "folds": [{"start": 1136, "end": 1147, "label": "exit_pressure() docstring"}, {"start": 1158, "end": 1167, "label": "_exit_stagnation() docstring"}], "code": "    def exit_pressure(self, p4, T4, u4):\n        \"\"\"Pressure behind the exit for the state of the last station.\n\n        The axial velocity is brought to rest isentropically, the total\n        pressure loses ``exit_loss_coefficient`` dynamic heads, and the\n        static pressure that carries the mass flux ``rho4 u4`` at that total\n        pressure and the local total enthalpy ``h4 + u4^2 / 2`` is returned.\n\n        Returns\n        -------\n        p5 : float or None\n            None when there is no subsonic state.\n        \"\"\"\n        exit_state = self._exit_stagnation(p4, T4, u4)\n        if exit_state is None:\n            return None\n        rho4, h40, p40, p50, s5 = exit_state\n        found = self._isentropic_flux_pressure(\n            rho4 * u4, h40, s5, p4 - (p40 - p50), T4, p50\n        )\n        return None if found is None else found[0]\n\n    def _exit_stagnation(self, p4, T4, u4):\n        \"\"\"Stagnation and loss construction of the exit relation.\n\n        Returns\n        -------\n        exit_state : tuple or None\n            ``(rho4, h40, p40, p50, s5)``: density of the last station, local\n            total enthalpy, stagnation pressure before and after the exit\n            loss, and entropy behind the loss. None when the loss leaves no\n            positive pressure.\n        \"\"\"\n        gas = self.gas\n        point = gas.point(p4, T4)\n        h40 = point.h + 0.5 * u4 * u4\n        s4 = gas.entropy(p4, T4)\n        p40, T40 = p4 + 0.5 * point.rho * u4 * u4, T4\n        for _ in range(60):\n            T40 = gas.temperature_ps(p40, s4, T40)\n            stagnation = gas.point(p40, T40)\n            step = stagnation.rho * (h40 - stagnation.h)\n            p40 += step\n            if abs(step) < 1.0e-13 * p40:\n                break\n        p50 = p40 - self.solver.exit_loss_coefficient * 0.5 * point.rho * u4 * u4\n        if p50 <= 0.0:\n            return None\n        T50 = gas.temperature_ph(p50, h40, T40)\n        s5 = gas.entropy(p50, T50)\n        return point.rho, h40, p40, p50, s5"}], "lineLinks": {"sym-pin": [1113, 1121], "sym-p2": [1114, 1127], "sym-p3": [1131], "sym-p4": [1148, 1169], "sym-p5": [1155], "sym-xii": [1121], "sym-xie": [1180], "sym-preswirl": [1132], "sym-h0stag": [1116, 1124, 1127], "sym-h40": [1153, 1170, 1176, 1183], "sym-g": [1120]}, "lineNotes": {"1121": ["sym-xii", "p_30 = p_in − ξ_i · ½ ρ₂ u₂²"], "1132": ["sym-preswirl", "keeps flow angle: w₃ = preswirl · R ω · u₃/u₂"], "1170": ["sym-h40", "stagnates axial KE only: h_40 = h₄ + ½ u₄²"], "1180": ["sym-xie", "p_50 = p_40 − ξ_e · ½ ρ₄ u₄²"]}},
    "base-search": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:1382-1440", "shortBadge": "choke / brentq", "symbol": "_HolePatternFlow.base_state() search", "eqLabel": "Sec. 3.2 · Outlet Search & Deterministic Choking", "eqAnchor": "#hp-base-svg", "summary": "Bisects the choked entrance pressure p2 to 4e-16 p_in when trials choke before p5 reaches p_out, or converges the unchoked root p5(p2) = p_out via brentq.", "hunks": [{"label": "base_state() — choking bisection & unchoked brentq", "start": 1382, "focus": [1385, 1387, 1390, 1416, 1420, 1425, 1432], "folds": [{"start": 1403, "end": 1414, "label": "brentq residual wrapper & range guards"}], "code": "        choked = False\n        solution = None\n        while low is None:\n            middle = 0.5 * (high[\"p2\"] + low_p2)\n            if (\n                high[\"p2\"] - low_p2 <= _BISECTION_RESOLUTION * p_in\n                or not low_p2 < middle < high[\"p2\"]\n            ):\n                choked, solution = True, high\n                break\n            candidate = trial(middle)\n            if candidate[\"status\"] != \"ok\":\n                low_p2 = middle\n                limiting = candidate.get(\"where\", candidate[\"status\"])\n            elif candidate[\"residual\"] > 0.0:\n                high = candidate\n            else:\n                low = candidate\n        if solution is None:\n            seen = {low[\"p2\"]: low, high[\"p2\"]: high}\n\n            def residual(p2):\n                seen[p2] = trial(p2)\n                if seen[p2][\"status\"] == \"range\":\n                    raise self._table_limit(\n                        \"a trial inside the bracket of the outlet pressure leaves the \"\n                        \"range of the gas properties\"\n                    )\n                if seen[p2][\"status\"] != \"ok\":\n                    raise RuntimeError(\n                        \"a trial inside the bracket of the outlet pressure failed\"\n                    )\n                return seen[p2][\"residual\"]\n\n            root = brentq(\n                residual,\n                low[\"p2\"],\n                high[\"p2\"],\n                xtol=1.0e-15 * p_in,\n                rtol=8.9e-16,\n                maxiter=200,\n            )\n            solution = seen[root]\n            if abs(solution[\"residual\"]) > max(solver.tolerance * drop, 1.0e-9 * drop):\n                raise RuntimeError(\"the outlet-pressure iteration did not converge\")\n        if choked and limiting == \"range\":\n            raise self._table_limit(\n                \"the hole-pattern base flow is limited by the range of the gas properties \"\n                \"before it reaches the outlet pressure or the choke limit\"\n            )\n        return self._assemble(\n            solution[\"unit_mass_flow\"],\n            solution[\"profile\"],\n            choked,\n            solution[\"p2\"],\n            solution[\"p5\"],\n            count,\n            limiting if choked else None,\n        )"}], "lineLinks": {"sym-p2": [1385, 1387, 1418, 1419, 1436], "sym-p5": [1437], "sym-pin": [1387, 1420]}, "lineNotes": {"1387": ["sym-p2", "choke boundary pinned to 4e-16 · p_in"], "1416": ["sym-p2", "unchoked p₅(p₂) = p_out solved via brentq"], "1432": ["sym-p5", "packs HolePatternBaseState with choke_location"]}},
    "perturbation-march": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:1514-1537, 1609-1719", "shortBadge": "cof & Heun _march", "symbol": "_shear_derivatives & _march (4×4 cof + Heun)", "eqLabel": "Sec. 4 · Linearized 4×4 System & Heun March", "eqAnchor": "#eq-perturbation-pdes", "summary": "Computes station-local central-difference shear derivatives, builds the base-flow-only 4×4 station matrix cof, places cell storage H_d κ_s ∂_t p_1 and harmonic swaps in rhs, and integrates via Heun's method.", "hunks": [{"label": "_shear_derivatives — central differences in (h, ρ, μ, u, w)", "start": 1514, "focus": [1524, 1529, 1533, 1534, 1535, 1536], "folds": [{"start": 1515, "end": 1520, "label": "_shear_derivatives docstring"}], "code": "    def _shear_derivatives(self, clearance, rho, u, w, mu, surface_speed):\n        \"\"\"Central differences of the wall shear at one station.\n\n        Returns a dict of 3-vectors (axial, circumferential, rotor\n        circumferential) keyed by ``\"h\"`` (clearance), ``\"rho\"``, ``\"mu\"``,\n        ``\"u\"`` and ``\"w\"``.\n        \"\"\"\n        shear = self.solver.shear\n        args = [clearance, rho, mu, u, w]\n        out = {}\n        for index, name in enumerate((\"h\", \"rho\", \"mu\", \"u\", \"w\")):\n            if name == \"w\":\n                scale = max(abs(w), abs(u), abs(surface_speed))\n            else:\n                scale = abs(args[index])\n            step = 1.0e-6 * scale\n            plus, minus = list(args), list(args)\n            plus[index] += step\n            minus[index] -= step\n            out[name] = (\n                np.array(shear(*plus, surface_speed))\n                - np.array(shear(*minus, surface_speed))\n            ) / (2.0 * step)\n        return out"}, {"label": "_march() — 4×4 cof, rhs, cell storage & Heun loop", "start": 1609, "focus": [1614, 1615, 1619, 1620, 1622, 1634, 1635, 1636, 1637, 1649, 1650, 1651, 1674, 1692, 1713, 1714, 1715], "folds": [{"start": 1698, "end": 1711, "label": "per-interval finite-difference base gradients"}], "code": "        def derivative(i, current, gradients):\n            up, wp, rhop, pp, dp_rho, dp_t, dflux, dh_rho, dh_t, htp = gradients\n            h0 = h0_b[i]\n            rho, u, w = rho_b[i], u_b[i], w_b[i]\n            r1, t1, u1, w1 = current\n            p1 = p_rho[i] * r1 + p_t[i] * t1\n            ht_time = hc + cell[i] * p1\n            cof = np.zeros((4, 4))\n            rhs = np.empty((omega.size, 4, 4))\n\n            cof[0, 0] = u * h0\n            cof[0, 2] = rho * h0\n            rhs[:, 0, :] = -(\n                sgn_t * w_om * (rho * ht_time[:, i_t] + h0 * r1[:, i_t])\n                + sgn_th\n                * (\n                    (w * h0 / rad) * r1[:, i_th]\n                    + (rho * h0 / rad) * w1[:, i_th]\n                    + (rho * w / rad) * hc[:, i_th]\n                )\n                + (up * h0 + u * dh_dz) * r1\n                + (rhop * h0 + rho * dh_dz) * u1\n                + dflux * hc\n            )\n\n            cof[1, 0] = h0 * rho * u * h_rho[i]\n            cof[1, 1] = h0 * rho * u * h_t[i]\n            cof[1, 2] = h0 * rho * u * u\n            cof[1, 3] = h0 * rho * u * w\n            total1 = h_rho[i] * r1 + h_t[i] * t1 + u * u1 + w * w1\n            rhs[:, 1, :] = -(\n                h0 * rho * u * (dh_rho * r1 + dh_t * t1 + up * u1 + wp * w1)\n                + rho\n                * h0\n                * (sgn_t * w_om * total1[:, i_t] + sgn_th * (w / rad) * total1[:, i_th])\n                + htp * (h0 * u * r1 + rho * h0 * u1 + rho * u * hc)\n                - h0 * sgn_t * w_om * p1[:, i_t]\n                + surface_speed * rotor_shear(i, current)\n            )\n\n            cof[2, 0] = h0 * p_rho[i]\n            cof[2, 1] = h0 * p_t[i]\n            cof[2, 2] = h0 * rho * u\n            mu1 = mu_rho[i] * r1 + mu_t[i] * t1\n            friction_axial = (\n                d_mu[i, 0] * mu1\n                + d_rho[i, 0] * r1\n                + d_u[i, 0] * u1\n                + d_w[i, 0] * w1\n                + d_h[i, 0] * hc\n            )\n            rhs[:, 2, :] = (\n                -(\n                    sgn_t * w_om * rho * h0 * u1[:, i_t]\n                    + sgn_th * (rho * w * h0 / rad) * u1[:, i_th]\n                    + h0 * u * up * r1\n                    + h0 * rho * up * u1\n                    + rho * u * up * hc\n                )\n                - h0 * dp_rho * r1\n                - h0 * dp_t * t1\n                - pp * hc\n                - friction_axial\n            )\n\n            cof[3, 3] = h0 * rho * u\n            friction_tangential = (\n                d_mu[i, 1] * mu1\n                + d_rho[i, 1] * r1\n                + d_u[i, 1] * u1\n                + d_w[i, 1] * w1\n                + d_h[i, 1] * hc\n            )\n            rhs[:, 3, :] = (\n                -(\n                    sgn_t * w_om * rho * h0 * w1[:, i_t]\n                    + sgn_th * (rho * w * h0 / rad) * w1[:, i_th]\n                    + h0 * u * wp * r1\n                    + h0 * rho * wp * u1\n                    + rho * u * wp * hc\n                )\n                - (h0 / rad) * sgn_th * p1[:, i_th]\n                - friction_tangential\n            )\n            return np.moveaxis(np.linalg.solve(cof, rhs), 1, 0)\n\n        state = start.copy()\n        force = np.zeros((omega.size, 4))\n        force += 0.5 * integrand(0, state)\n        last = np.zeros((omega.size, 4))\n        for iz in range(1, nz + 1):\n            o, n = iz - 1, iz\n            gradients = (\n                (u_b[n] - u_b[o]) / dz,\n                (w_b[n] - w_b[o]) / dz,\n                (rho_b[n] - rho_b[o]) / dz,\n                (p_b[n] - p_b[o]) / dz,\n                (p_rho[n] - p_rho[o]) / dz,\n                (p_t[n] - p_t[o]) / dz,\n                (rho_b[n] * u_b[n] - rho_b[o] * u_b[o]) / dz,\n                (h_rho[n] - h_rho[o]) / dz,\n                (h_t[n] - h_t[o]) / dz,\n                (total0[n] - total0[o]) / dz,\n            )\n            slope_old = derivative(o, state, gradients)\n            slope_new = derivative(n, state + dz * slope_old, gradients)\n            state = state + dz * (slope_old + slope_new) / 2.0\n            last = integrand(n, state)\n            force += last\n        force = (force - 0.5 * last) * dz\n        return force, state"}], "lineLinks": {"sym-cof": [1616, 1619, 1620, 1634, 1635, 1636, 1637, 1649, 1650, 1651, 1674, 1692], "sym-rhs": [1617, 1621, 1639, 1660, 1682, 1692], "sym-p1": [1614, 1615, 1645, 1689], "sym-hd": [1615], "sym-kappas": [1615], "sym-h1": [1615, 1627, 1631, 1644, 1667, 1670, 1687], "sym-hprime": [1629, 1630], "sym-e1": [1638, 1643], "sym-mu1": [1652, 1654, 1676], "sym-taux1": [1653, 1671], "sym-taut1": [1675, 1690], "sym-taurt1": [1646], "sym-tau1": [1533, 1653, 1675], "term-d4-tauchain": [1533, 1534, 1535, 1536, 1653, 1654, 1655, 1656, 1657, 1658], "term-s4-mass-stor": [1615, 1622], "term-s4-mass-circ": [1623, 1624, 1625, 1626, 1627], "term-s4-mass-ax": [1619, 1620, 1629, 1630, 1631], "term-s4-en-conv": [1634, 1635, 1636, 1637, 1643], "term-s4-en-base": [1644], "term-s4-en-pwork": [1645], "term-s4-en-wind": [1646], "term-s4-ax-conv": [1651, 1662, 1663, 1664, 1665, 1666], "term-s4-ax-pres": [1649, 1650, 1668, 1669, 1670], "term-s4-ax-shear": [1653, 1671], "term-s4-circ-conv": [1674, 1684, 1685, 1686, 1687], "term-s4-circ-pres": [1689], "term-s4-circ-shear": [1675, 1690]}, "lineNotes": {"1529": ["term-d4-tauchain", "station-local central-diff step 1e-6 · scale"], "1615": ["term-s4-mass-stor", "blind-cell acoustic storage h₁ + H_d κ_s p₁"], "1619": ["term-s4-mass-ax", "Row 0 (Continuity): cof[0,0]=u H₀, cof[0,2]=ρ H₀"], "1634": ["term-s4-en-conv", "Row 1 (Energy): H₀ ρ u · (h_ρ, h_T, u, w)"], "1649": ["term-s4-ax-pres", "Row 2 (Axial Mom.): H₀ p_ρ, H₀ p_T, H₀ ρ u"], "1674": ["term-s4-circ-conv", "Row 3 (Circumf. Mom.): cof[3,3] = H₀ ρ u"], "1692": ["sym-cof", "one 4×4 solve across all frequencies & 5 marches"], "1715": ["sym-cof", "Heun predictor-corrector step"]}},
    "superposition-coefs": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:1778-1878", "shortBadge": "forces & K/C(Ω)", "symbol": "_boundary_relations / forces / coefficients", "eqLabel": "Sec. 4 · Superposition & K(Ω), C(Ω)", "eqAnchor": "#eq-hp-coefficients", "summary": "Runs 1 forced + 4 free marches in one vectorized batch, solves the 4×4 exit superposition M_free^T a = -m0, and stores exact K(Ω), C(Ω) with mxx = 0.", "hunks": [{"label": "_boundary_relations exit row & forces() superposition", "start": 1778, "focus": [1779, 1781, 1784, 1821, 1823, 1826, 1831, 1838, 1842], "folds": [{"start": 1789, "end": 1799, "label": "forces() docstring"}, {"start": 1804, "end": 1818, "label": "station shear-derivative table build"}], "code": "        if base.choked and base.choke_location != \"exit\":\n            exit_row = row(lambda p, T, u: u / gas.point(p, T).sound_speed)\n        else:\n            exit_row = None if base.choked else row(self.exit_pressure)\n            if exit_row is None:\n                exit_row = row(\n                    lambda p, T, u: self.exit_flux_ratio(p, T, u, guess=base.p5)\n                )\n        return entrance, exit_row\n\n    def forces(self, base, speed, omega):\n        \"\"\"Reaction-force components for a unit displacement at each whirl frequency.\n\n        One forced and four free solutions per frequency, combined so that\n        the linearised exit relation holds.\n\n        Returns\n        -------\n        force : ndarray, shape (n_f, 4)\n            ``(fx_sin, fx_cos, fy_sin, fy_cos)`` (N/m); NaN for a frequency\n            whose superposition system is singular.\n        \"\"\"\n        solver = self.solver\n        omega = np.atleast_1d(np.asarray(omega, dtype=float))\n        surface_speed = solver._shaft_radius * speed\n        tables = self._station_tables(base)\n        stations = [\n            self._shear_derivatives(\n                base.clearance[i],\n                base.rho[i],\n                base.u[i],\n                base.w[i],\n                tables[\"mu\"][i],\n                surface_speed,\n            )\n            for i in range(solver.nz + 1)\n        ]\n        derivs = {\n            name: np.array([station[name] for station in stations])\n            for name in (\"h\", \"rho\", \"mu\", \"u\", \"w\")\n        }\n        entrance, exit_row = self._boundary_relations(base, surface_speed)\n        n_f = omega.size\n        batch_omega = np.repeat(omega, 5)\n        clearance = np.zeros((5 * n_f, 4))\n        clearance[0::5] = solver.clearance_perturbation\n        start = np.zeros((4, 5 * n_f, 4))\n        for component in range(4):\n            start[:, 1 + component :: 5, component] = entrance[:, None]\n        force, final = self._march(\n            base, tables, derivs, surface_speed, batch_omega, clearance, start\n        )\n        measure = (\n            exit_row[0] * final[0] + exit_row[1] * final[1] + exit_row[2] * final[2]\n        )\n        out = np.empty((n_f, 4))\n        for k in range(n_f):\n            rows = slice(5 * k, 5 * k + 5)\n            m, f = measure[rows], force[rows]\n            try:\n                amplitude = np.linalg.solve(m[1:].T, -m[0])\n            except np.linalg.LinAlgError:\n                out[k] = np.nan\n                continue\n            out[k] = f[0] + amplitude @ f[1:]\n        return out"}, {"label": "coefficients() — K(Ω), C(Ω), zero-freq floor & mxx = 0", "start": 1845, "focus": [1859, 1860, 1862, 1863, 1864, 1874], "folds": [{"start": 1846, "end": 1857, "label": "coefficients() docstring"}], "code": "    def coefficients(self, base, speed, frequencies):\n        \"\"\"Stiffness and damping at the whirl ``frequencies`` (rad/s).\n\n        ``kxx = -fx_cos``, ``kxy = fy_cos``, ``cxx = fx_sin / Omega`` and\n        ``cxy = -fy_sin / Omega`` at each frequency; the mass terms are zero.\n        A frequency below ``_ZERO_FREQUENCY_STEP * max(|speed|, 1)`` is\n        replaced by that step, which gives the zero-frequency limit.\n\n        Returns\n        -------\n        coefficients : dict\n            Arrays keyed by ``COEFFICIENT_NAMES``.\n        \"\"\"\n        omega = np.atleast_1d(np.asarray(frequencies, dtype=float))\n        step = _ZERO_FREQUENCY_STEP * max(abs(speed), 1.0)\n        omega = np.where(np.abs(omega) < step, step, omega)\n        force = self.forces(base, speed, omega)\n        k_dir, k_cross = -force[:, 1], force[:, 3]\n        c_dir, c_cross = force[:, 0] / omega, -force[:, 2] / omega\n        zero = np.zeros(omega.size)\n        return {\n            \"kxx\": k_dir,\n            \"kyy\": k_dir.copy(),\n            \"kxy\": k_cross,\n            \"kyx\": -k_cross,\n            \"cxx\": c_dir,\n            \"cyy\": c_dir.copy(),\n            \"cxy\": c_cross,\n            \"cyx\": -c_cross,\n            \"mxx\": zero,\n            \"myy\": zero.copy(),\n            \"mxy\": zero.copy(),\n            \"myx\": zero.copy(),\n        }"}], "lineLinks": {"sym-m0": [1831, 1838], "sym-mfree": [1838], "sym-avec": [1838, 1842], "sym-f0": [1842], "sym-ffree": [1842], "sym-fvec": [1842], "sym-gstar": [1784], "sym-kxx": [1862, 1866], "sym-kxy": [1862, 1868], "sym-cxx": [1863, 1870], "sym-cxy": [1863, 1872], "sym-fxcos": [1862], "sym-fycos": [1862], "sym-fxsin": [1863], "sym-fysin": [1863], "sym-bigomega": [1858, 1860, 1863], "term-coef-kxx": [1862, 1866, 1867], "term-coef-kxy": [1862, 1868, 1869], "term-coef-cxx": [1863, 1870, 1871], "term-coef-cxy": [1863, 1872, 1873]}, "lineNotes": {"1779": ["sym-mz", "land-choked exit row: δ(u₄ / a₄) = 0"], "1784": ["sym-gstar", "exit-choked row: δ(ρ₄ u₄ / G*) = 0"], "1821": ["sym-ffree", "batches 1 forced + 4 free marches per frequency"], "1838": ["sym-avec", "solves 4×4 exit superposition M_freeᵀ a = −m₀"], "1842": ["sym-fvec", "combined force f = f₀ + a · f₁..₄"], "1860": ["sym-bigomega", "smooth zero-frequency floor 1e-9 max(|ω|, 1)"], "1862": ["term-coef-kxx", "k_xx = −f_x,cos, k_xy = f_y,cos"], "1863": ["term-coef-cxx", "c_xx = f_x,sin / Ω, c_xy = −f_y,sin / Ω"], "1874": ["sym-mvirt", "added-mass terms stored as 0.0 (no negative M)"]}},
    "from-leakage": {"file": "ross/seals/holepattern_seal.py", "badge": "holepattern_seal.py:2684-2733", "shortBadge": "from_leakage", "symbol": "HolePatternSeal.from_leakage()", "eqLabel": "Sec. 1 & 5 · Measured-Leakage Calibration", "eqAnchor": "#eq-wall-shear", "summary": "Expands a log-scale bracket on stator friction and runs brentq on steady base_state solves (reusing one gas table) to match target_leakage before constructing the calibrated seal.", "hunks": [{"label": "from_leakage() — log-scale bracketing & brentq calibration", "start": 2684, "focus": [2686, 2693, 2724, 2725, 2729, 2732, 2733], "folds": [{"start": 2702, "end": 2713, "label": "downward bracket expansion branch"}], "code": "        log_min, log_max = math.log(s_min), math.log(s_max)\n        log_start = min(max(0.0, log_min), log_max)\n        r_start = residual(log_start)\n        if abs(r_start) <= 1.0e-9 * target_leakage:\n            scale = math.exp(log_start)\n        else:\n            low, high = None, None\n            if r_start > 0.0:\n                low = log_start\n                step = math.log(2.0)\n                trial = low\n                while trial < log_max:\n                    trial = min(trial + step, log_max)\n                    r_trial = residual(trial)\n                    if r_trial <= 0.0:\n                        high = trial\n                        break\n                    low = trial\n            else:\n                high = log_start\n                step = math.log(2.0)\n                trial = high\n                while trial > log_min:\n                    trial = max(trial - step, log_min)\n                    r_trial = residual(trial)\n                    if r_trial >= 0.0:\n                        low = trial\n                        break\n                    high = trial\n\n            if low is None or high is None:\n                leak_min_f = leakage_at(s_min)\n                leak_max_f = leakage_at(s_max)\n                raise ValueError(\n                    f\"target_leakage={target_leakage:.6g} kg/s could not be \"\n                    f\"bracketed within scale_bounds={scale_bounds!r} \"\n                    f\"(achieved leakage range [{leak_max_f:.6g}, {leak_min_f:.6g}] \"\n                    \"kg/s). Adjust scale_bounds, clearance, or loss coefficients.\"\n                )\n\n            root = brentq(residual, low, high, xtol=1.0e-6, rtol=1.0e-6, maxiter=100)\n            scale = math.exp(root)\n\n        build_kwargs = dict(kwargs)\n        if friction_model == \"blasius\":\n            build_kwargs[\"stator_blasius\"] = (ns0 * scale, ms0)\n            build_kwargs[\"rotor_blasius\"] = template.rotor_blasius\n        else:\n            build_kwargs[\"stator_friction_scale\"] = base_scale * scale\n        return cls(friction_model=friction_model, **build_kwargs)"}], "lineLinks": {"sym-mdot": [2686], "sym-ns": [2729], "sym-ms": [2729], "sym-alphas": [2732]}, "lineNotes": {"2724": ["sym-mdot", "brentq on log-scale stator friction factor"], "2729": ["sym-ns", "scales stator n_s at fixed exponent m_s"], "2732": ["sym-alphas", "scales stator_friction_scale for Moody model"]}}
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports.CODE_DB = CODE_DB;
    module.exports.SYMBOL_DB = SYMBOL_DB;
    module.exports.TERM_DB = TERM_DB;
  }

  function initAll() {
    initAnatomy();
    initFrictionExplorer();
    initRealGasDiagram();
    initControlVolumeExplorer();
    initBaseFlowExplorer();
    initPerturbationMatrix();
    initFrequencyExplorer();
    if (window.RossCodeInspector && document.getElementById("hp-cv-svg")) {
      window.RossCodeInspector.initWalkthroughUI({
        prefix: "hp",
        codeDb: CODE_DB,
        symbolDb: SYMBOL_DB,
        termDb: TERM_DB,
        symbolDrawer: {
          ariaLabel: "HolePatternSeal symbol and variable reference",
          noteBannerHtml:
            "<strong>Why subscripts switch between Sec. 3 &amp; Sec. 4:</strong> Sec. 3 marches <code>(p, T, w)</code>, so <code>ρ_p, ρ_T, h_p, c_p</code> differentiate wrt <code>(p, T)</code>. Sec. 4 marches <code>(ρ₁, T₁, u₁, w₁)</code>, so <code>p_ρ, p_T, h_ρ, h_T, μ_ρ, μ_T</code> differentiate wrt <code>(ρ, T)</code>.",
          searchPlaceholder:
            "Filter symbol, meaning, or Python variable (e.g. rho_p, kappa, p3, Dt)…",
          categories: [
            "All",
            "Geometry",
            "Flow & Shear",
            "Gas Slopes",
            "Perturbation",
            "Stations",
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
