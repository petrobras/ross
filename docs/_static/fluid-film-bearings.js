/* Interactive 3D/2D figures, animations, live physics solvers (Lubricant,
   Turbulence/Safar-Szeri, 1-D Elrod-Adams Newton-Schur, Complex PadMatrices
   Condensation), equation hover tooltips & symbol drawer for
   docs/theory_and_code/fluid_film_bearings.md */

(function () {
  const prefersReducedMotion =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // =========================================================================
  // 1. Exact Benchmark Constants & Precomputed Data from ROSS
  // =========================================================================
  const API_K1 = 0.6278;
  const T15 = 288.15;
  const T40 = 313.15;
  const T100 = 373.15;
  const RHO_WATER_60F = 999.0;
  const WALTHER_SHIFT = 0.7;
  const REICHARDT_KAPPA = 0.4;
  const REICHARDT_DELTA = 10.7;

  // Exact lubricant table entries from ross/bearings/lubricants.py
  const LUBRICANT_PRESETS = {
    ISOVG32: {
      label: "ISOVG32 Table",
      mu1: 0.02796789348400815,
      t1: 313.15,
      mu2: 0.0046671370540758905,
      t2: 373.15,
      rho1: 873.99629,
      av: 0.0,
      cp: 1948.7995685758851,
      k: 0.13126,
      rho15: 874.0,
    },
    ISOVG46: {
      label: "ISOVG46 Table",
      mu1: 0.039693409866702544,
      t1: 313.15,
      mu2: 0.006074815578637517,
      t2: 373.15,
      rho1: 862.9,
      av: 0.0,
      cp: 1950.0,
      k: 0.15,
      rho15: 863.0,
    },
    ISOVG68: {
      label: "ISOVG68 Table",
      mu1: 0.0570722,
      t1: 313.15,
      mu2: 0.00766498,
      t2: 373.15,
      rho1: 867.0,
      av: 0.0,
      cp: 1951.0,
      k: 0.15,
      rho15: 867.0,
    },
    datasheet: {
      label: "Datasheet (32 / 5.4 cSt, 870)",
      fromDatasheet: true,
      nu40: 32.0,
      nu100: 5.4,
      rho15: 870.0,
    },
    SEAWATER: {
      label: "SEAWATER (20–100 °C)",
      mu1: 1.08e-3,
      t1: 293.15,
      mu2: 0.35e-3,
      t2: 373.15,
      rho1: 1025.0,
      av: 0.0,
      cp: 3850.0,
      k: 0.6,
      rho15: 1025.0,
    },
  };

  // Exact 5-pad tilting-pad benchmark PadMatrices at 3000 RPM (314.1592653589793 rad/s)
  const TPB_SPEED = (3000.0 * 2.0 * Math.PI) / 60.0;
  const TPB_PIVOT_DEG = [18, 90, 162, 234, 306];
  const TPB_PAD_MASS = 0.3031174364806558;
  const TPB_PAD_INERTIA = 0.00011466855306535096;

  const TPB_RIGID = {
    labels: ["x", "y", "tilt_k"],
    K: [
      [[22636053.597, 33172491.583, 1559178.304], [6107442.549, 13776567.037, 712151.885], [-75336.54, 181065.818, 12413.24]],
      [[1059727.696, 233749.969, -67292.709], [-12326442.336, 11401043.547, 782729.088], [-67292.709, -14843.123, 4273.087]],
      [[20395941.657, 10264128.877, -1020093.162], [-6364570.792, -1662312.042, 225279.79], [-15851.255, -101018.185, 6411.742]],
      [[6197406.736, 49666294.301, -1535386.055], [-911360.792, 75139338.627, -2851346.944], [352392.73, -253042.355, 27547.968]],
      [[89551837.115, -28389002.761, 3540907.381], [-106793199.046, 50187232.84, -3613035.547], [614520.657, 414790.232, 47051.292]],
    ],
    C: [
      [[151689.76812, 58234.10571, 540.3348], [58234.10571, 28306.59264, 566.79091], [540.3348, 566.79091, 23.62692]],
      [[2581.88, -3561.37197, -163.94938], [-3561.37197, 79289.40185, 226.14712], [-163.94938, 226.14712, 10.41079]],
      [[99094.46769, -25637.68496, -396.17569], [-25637.68496, 10044.77658, -103.54754], [-396.17569, -103.54754, 14.02744]],
      [[97987.65293, 144304.06723, -352.17901], [144304.06723, 244983.25329, -1730.57189], [-352.17901, -1730.57189, 46.50015]],
      [[235178.62012, -252942.10305, 2640.82927], [-252942.10305, 304735.38267, -1620.23401], [2640.82927, -1620.23401, 75.19201]],
    ],
    M: [0, 1, 2, 3, 4].map(() => [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, TPB_PAD_INERTIA],
    ]),
  };

  const TPB_FLEX = {
    labels: ["x", "y", "tilt_k", "pivot_k"],
    K: [
      [[20804304.5, 30631821.806, 1441685.591, -29251822.868], [5603994.712, 12715352.051, 657941.84, -9258975.562], [-69797.165, 166831.322, 11444.892, 14827.335], [-21517798.964, -33061853.608, -1574439.685, 530681317.551]],
      [[848259.658, 215438.994, -53864.488, -215438.994], [-10518215.396, 9113356.396, 667906.678, -9113356.396], [-53864.488, -13680.376, 3420.395, 13680.376], [10518215.396, -9113356.396, -667906.678, 509113356.396]],
      [[17240577.386, 9104701.551, -888156.539, 13583255.96], [-5407199.463, -1546751.272, 199514.74, -4664579.855], [-11752.524, -85246.187, 5378.81, 15165.206], [18067679.994, 9137058.168, -906340.509, 514359878.54]],
      [[6106263.852, 46891948.872, -1436517.623, 41525555.375], [-544562.684, 71029615.869, -2679110.793, 57144080.427], [334019.979, -242174.849, 26198.49, 408.449], [3148611.373, 85026562.34, -3011810.035, 570638641.237]],
      [[84050042.674, -27179351.799, 3303415.462, -71391933.04], [-100000338.727, 47851271.269, -3351257.072, 97491215.987], [585418.474, 389744.842, 44621.435, -28790.145], [-130305349.012, 54688113.813, -4652922.815, 620835175.909]],
    ],
    C: [
      [[140239.04266, 53795.11953, 496.94792, -149998.86151], [53795.11953, 26138.97301, 522.98819, -59239.58585], [496.94792, 522.98819, 21.83295, -634.2378], [-149998.86151, -59239.58585, -634.2378, 160963.43344]],
      [[2190.18237, -2830.91716, -139.07658, 2830.91716], [-2830.91716, 67568.45386, 179.76324, -67568.45386], [-139.07658, 179.76324, 8.83136, -179.76324], [2830.91716, -67568.45386, -179.76324, 67568.45386]],
      [[86162.82206, -22487.62838, -332.66195, 88894.77271], [-22487.62838, 8853.24844, -93.4009, -24122.80973], [-332.66195, -93.4009, 12.16836, -287.51785], [88894.77271, -24122.80973, -287.51785, 91998.31101]],
      [[91702.85311, 135390.4039, -342.34857, 163434.72228], [135390.4039, 230431.88154, -1645.36907, 266003.79093], [-342.34857, -1645.36907, 43.82502, -1532.35899], [163434.72228, 266003.79093, -1532.35899, 311266.1069]],
      [[220041.19344, -235780.16023, 2503.73921, -320087.12496], [-235780.16023, 282800.02331, -1557.30407, 367378.12584], [2503.73921, -1557.30407, 70.49816, -2731.54644], [-320087.12496, 367378.12584, -2731.54644, 485357.63867]],
    ],
    M: [0, 1, 2, 3, 4].map(() => [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, TPB_PAD_INERTIA, 0],
      [0, 0, 0, TPB_PAD_MASS],
    ]),
  };

  // Exact center-plane profiles from fluid_film_bearing_example() (40x20 mesh)
  const JOURNAL_2D = {
    flood: {
      title: "Two-Axial-Groove Plain Journal · Flooded (40×20 mesh)",
      rey: [
        { th: [2.0, 10.8, 19.6, 28.4, 37.2, 46.0, 54.8, 63.6, 72.4, 81.2, 90.0, 98.8, 107.6, 116.4, 125.2, 134.0, 142.8, 151.6, 160.4, 169.2, 178.0], p: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], h: [120.01, 131.35, 144.17, 158.18, 173.04, 188.42, 203.93, 219.23, 233.95, 247.74, 260.27, 271.26, 280.45, 287.61, 292.58, 295.24, 295.54, 293.45, 289.04, 282.41, 273.7], ff: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
        { th: [182.0, 190.8, 199.6, 208.4, 217.2, 226.0, 234.8, 243.6, 252.4, 261.2, 270.0, 278.8, 287.6, 296.4, 305.2, 314.0, 322.8, 331.6, 340.4, 349.2, 358.0], p: [0, 0.1989, 0.3929, 0.5915, 0.8036, 1.0365, 1.2949, 1.5789, 1.8808, 2.1809, 2.4421, 2.6081, 2.6095, 2.385, 1.9195, 1.281, 0.6255, 0.1472, 0, 0, 0], h: [269.12, 257.78, 244.96, 230.95, 216.08, 200.71, 185.19, 169.9, 155.18, 141.39, 128.86, 117.87, 108.68, 101.52, 96.55, 93.88, 93.59, 95.67, 100.09, 106.72, 115.43], ff: [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0] },
      ],
      mc: [
        { th: [2.0, 10.8, 19.6, 28.4, 37.2, 46.0, 54.8, 63.6, 72.4, 81.2, 90.0, 98.8, 107.6, 116.4, 125.2, 134.0, 142.8, 151.6, 160.4, 169.2, 178.0], p: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], h: [120.08, 131.42, 144.24, 158.25, 173.12, 188.49, 204.0, 219.29, 234.0, 247.78, 260.31, 271.29, 280.46, 287.61, 292.57, 295.22, 295.51, 293.41, 288.99, 282.35, 273.64], ff: [1.0, 0.9128, 0.8316, 0.7584, 0.6941, 0.6384, 0.5909, 0.5507, 0.5171, 0.4893, 0.4667, 0.4487, 0.4349, 0.425, 0.4186, 0.4157, 0.4161, 0.4199, 0.4272, 0.4382, 1.0] },
        { th: [182.0, 190.8, 199.6, 208.4, 217.2, 226.0, 234.8, 243.6, 252.4, 261.2, 270.0, 278.8, 287.6, 296.4, 305.2, 314.0, 322.8, 331.6, 340.4, 349.2, 358.0], p: [0, 0.1987, 0.3924, 0.591, 0.8031, 1.0359, 1.2943, 1.578, 1.8796, 2.1792, 2.4397, 2.605, 2.6059, 2.3814, 1.9166, 1.2794, 0.6254, 0.1481, 0, 0, 0], h: [269.05, 257.71, 244.89, 230.88, 216.01, 200.64, 185.13, 169.84, 155.13, 141.35, 128.82, 117.84, 108.67, 101.52, 96.56, 93.9, 93.62, 95.71, 100.13, 106.78, 115.49], ff: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9798, 0.9152, 1.0] },
      ],
      stats: {
        pMax: "2.630 MPa (vs 2.634 Rey)",
        thRange: "0.416 – 1.000 (Pad 1: h·θ ≈ const)",
        mb: "6 iters · 1.0e-15",
        zone: "Pad 2 ruptures at 336° (flooded)",
      },
    },
    starv: {
      title: "Two-Axial-Groove Plain Journal · Starved 12 L/min (λ = 0.8, 40×20)",
      rey: [
        { th: [2.0, 10.8, 19.6, 28.4, 37.2, 46.0, 54.8, 63.6, 72.4, 81.2, 90.0, 98.8, 107.6, 116.4, 125.2, 134.0, 142.8, 151.6, 160.4, 169.2, 178.0], p: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], h: [138.34, 154.87, 172.34, 190.33, 208.43, 226.19, 243.21, 259.09, 273.44, 285.94, 296.29, 304.24, 309.62, 312.28, 312.17, 309.29, 303.71, 295.56, 285.04, 272.38, 257.89], ff: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
        { th: [182.0, 190.8, 199.6, 208.4, 217.2, 226.0, 234.8, 243.6, 252.4, 261.2, 270.0, 278.8, 287.6, 296.4, 305.2, 314.0, 322.8, 331.6, 340.4, 349.2, 358.0], p: [0, 0, 0, 0, 0, 0, 0.8922, 1.7658, 2.5785, 3.2413, 3.6118, 3.529, 2.9106, 1.8789, 0.7944, 0.101, 0, 0, 0, 0, 0], h: [250.79, 234.26, 216.79, 198.79, 180.7, 162.94, 145.92, 130.04, 115.68, 103.18, 92.84, 84.88, 79.51, 76.85, 76.96, 79.84, 85.42, 93.57, 104.09, 116.75, 131.24], ff: [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0] },
      ],
      mc: [
        { th: [2.0, 10.8, 19.6, 28.4, 37.2, 46.0, 54.8, 63.6, 72.4, 81.2, 90.0, 98.8, 107.6, 116.4, 125.2, 134.0, 142.8, 151.6, 160.4, 169.2, 178.0], p: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], h: [135.93, 151.79, 168.66, 186.14, 203.82, 221.29, 238.12, 253.92, 268.33, 281.01, 291.64, 300.0, 305.87, 309.12, 309.67, 307.51, 302.69, 295.33, 285.6, 273.72, 259.98], ff: [0.7695, 0.6899, 0.6219, 0.5646, 0.5167, 0.477, 0.4443, 0.4176, 0.3961, 0.3791, 0.3661, 0.3567, 0.3506, 0.3477, 0.3479, 0.3511, 0.3574, 0.3672, 0.3805, 0.3979, 1.0] },
        { th: [182.0, 190.8, 199.6, 208.4, 217.2, 226.0, 234.8, 243.6, 252.4, 261.2, 270.0, 278.8, 287.6, 296.4, 305.2, 314.0, 322.8, 331.6, 340.4, 349.2, 358.0], p: [0, 0, 0, 0, 0, 0.4244, 1.1268, 1.8397, 2.5208, 3.0912, 3.4296, 3.3941, 2.8941, 1.9952, 0.9702, 0.2051, 0, 0, 0, 0, 0], h: [253.2, 237.34, 220.47, 202.98, 185.3, 167.84, 151.01, 135.2, 120.79, 108.12, 97.48, 89.13, 83.26, 80.01, 79.46, 81.62, 86.43, 93.8, 103.53, 115.41, 129.15], ff: [0.507, 0.5421, 0.5848, 0.6365, 0.7746, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9696, 0.8892, 0.8032, 0.7196, 1.0] },
      ],
      stats: {
        pMax: "3.467 MPa (vs 3.636 Rey)",
        thRange: "θ_in = [0.770, 0.507] · min 0.348",
        mb: "2.1e-16 · kyy +33%, kxx −14%",
        zone: "Pad 2 reforms ~222°, ruptures ~322°",
      },
    },
  };

  // =========================================================================
  // 2. Exact Browser Physics Solvers (verified against Python ROSS)
  // =========================================================================

  // --- 2A. Lubricant laws (exact port of ross/bearings/film/lubricant.py) ---
  function apiDensity(rho15, tempK) {
    const a15 = API_K1 / rho15;
    const dt = tempK - T15;
    return rho15 * Math.exp(-a15 * dt * (1.0 + 0.8 * a15 * dt));
  }

  function cragoeSpecificHeat(specificGravity, tempK) {
    const tC = tempK - 273.15;
    return (1684.0 + 3.39 * tC) / Math.sqrt(specificGravity);
  }

  function cragoeThermalConductivity(specificGravity, tempK) {
    const tC = tempK - 273.15;
    return (0.1172 * (1.0 - 0.00054 * tC)) / specificGravity;
  }

  function buildLubricantFromDatasheet(nu40cSt, nu100cSt, rho15) {
    const a15 = API_K1 / rho15;
    const av = a15 * (1.0 + 1.6 * a15 * (T40 - T15));
    const rho40 = apiDensity(rho15, T40);
    const rho100 = rho40 * (1.0 - av * (T100 - T40));
    const mu1 = nu40cSt * 1e-6 * rho40;
    const mu2 = nu100cSt * 1e-6 * rho100;
    const d = rho15 / RHO_WATER_60F;
    return {
      mu1,
      t1: T40,
      mu2,
      t2: T100,
      rho1: rho40,
      av,
      cp: cragoeSpecificHeat(d, T40),
      k: cragoeThermalConductivity(d, T40),
      rho15,
    };
  }

  function fitLubricantLaws(oil) {
    const { mu1, t1, mu2, t2, rho1, av } = oil;
    const betaExp = Math.log(mu2 / mu1) / (t2 - t1);
    const rhoAt = (T) => rho1 * (1.0 - av * (T - t1));
    const nu1 = (mu1 / rhoAt(t1)) * 1e6;
    const nu2 = (mu2 / rhoAt(t2)) * 1e6;
    const z1 = Math.log10(Math.log10(nu1 + WALTHER_SHIFT));
    const z2 = Math.log10(Math.log10(nu2 + WALTHER_SHIFT));
    const waltherB = (z1 - z2) / (Math.log10(t2) - Math.log10(t1));
    const waltherA = z1 + waltherB * Math.log10(t1);
    return {
      betaExp,
      waltherA,
      waltherB,
      rhoAt,
      muExp: (T) => mu1 * Math.exp(betaExp * (T - t1)),
      muWalther: (T) => {
        const nu = Math.pow(10.0, Math.pow(10.0, waltherA - waltherB * Math.log10(T))) - WALTHER_SHIFT;
        return nu * 1e-6 * rhoAt(T);
      },
    };
  }

  // --- 2B. Turbulence onset, Reichardt eddy viscosity & Safar-Szeri (Gamma, G) ---
  function computeTurbulenceAndCrossFilm({
    rpm,
    radius,
    cb,
    preload,
    ecc,
    rho,
    mu,
    rule,
  }) {
    const omega = (rpm * 2.0 * Math.PI) / 60.0;
    const U = omega * radius;
    const cp = cb / Math.max(0.05, 1.0 - preload);
    const reCb = (rho * U * cb) / mu;
    const reTaylor = 41.2 * Math.sqrt(radius / cb);
    const reLower = rule === "taylor" ? reTaylor : 500.0;
    const reUpper = rule === "taylor" ? 2.0 * reTaylor : 1000.0;

    // Sample unloaded maximum-clearance pad (-30° to +30°) where local Re_max peaks
    // in flow_regime_jit(): h(a) = C_p - (C_p - C_b) cos(a) + ecc*C_b*cos(a)
    const nTh = 41;
    const padArc = (60.0 * Math.PI) / 180.0;
    const thDeg = [];
    const hProfile = [];
    const reLocal = [];
    let reMax = 0;
    let hMin = Infinity;
    for (let i = 0; i < nTh; i++) {
      const f = i / (nTh - 1);
      const a = (f - 0.5) * padArc;
      const h =
        cp -
        (cp - cb) * Math.cos(a) +
        ecc * cb * Math.cos(a) +
        0.08 * cb * Math.sin(a);
      const hClamped = Math.max(0.08 * cb, h);
      const re = (rho * U * hClamped) / mu;
      thDeg.push(-30 + 60 * f);
      hProfile.push(hClamped);
      reLocal.push(re);
      if (re > reMax) reMax = re;
      if (hClamped < hMin) hMin = hClamped;
    }

    let regime = 0;
    let sTurb = 0.0;
    if (reMax < reLower) {
      regime = 0;
      sTurb = 0.0;
    } else if (reMax < reUpper) {
      regime = 1;
      sTurb = 1.0 - Math.pow((reUpper - reMax) / (reUpper - reLower), 1.0);
    } else {
      regime = 2;
      sTurb = 1.0;
    }

    // Representative film height at peak Re for cross-film Reichardt & (Gamma, G)
    const hRef = (reMax * mu) / Math.max(1e-9, rho * U);
    // Iterative wall shear consistent with Couette shear across Reichardt profile
    let tauW = (mu * U) / hRef;
    const ny = 49;
    const eta = new Float64Array(ny);
    const muEff = new Float64Array(ny);
    for (let j = 0; j < ny; j++) eta[j] = j / (ny - 1);

    for (let it = 0; it < 12; it++) {
      for (let j = 0; j < ny; j++) {
        const yWall = (j <= Math.floor(ny / 2) ? eta[j] : 1.0 - eta[j]) * hRef;
        const yPlus = (yWall * Math.sqrt(Math.max(1e-12, tauW * rho))) / mu;
        const eddy = sTurb * REICHARDT_KAPPA * (yPlus - REICHARDT_DELTA * Math.tanh(yPlus / REICHARDT_DELTA));
        muEff[j] = mu * (1.0 + Math.max(0.0, eddy));
      }
      // Integrate 1 / muEff over eta -> tauW = U / (hRef * xi1(1))
      let xi1 = 0.0;
      for (let j = 1; j < ny; j++) {
        xi1 += 0.5 * (eta[j] - eta[j - 1]) * (1.0 / muEff[j] + 1.0 / muEff[j - 1]);
      }
      const tauNext = U / (hRef * xi1);
      tauW = 0.5 * tauW + 0.5 * tauNext;
    }

    // Exact trapezoidal gamma_g_node_jit integration
    const f1 = new Float64Array(ny);
    const f2 = new Float64Array(ny);
    for (let j = 0; j < ny; j++) {
      f1[j] = 1.0 / muEff[j];
      f2[j] = eta[j] / muEff[j];
    }
    let xi1h = 0.0;
    let xi2h = 0.0;
    for (let j = 1; j < ny; j++) {
      const dh = eta[j] - eta[j - 1];
      xi1h += 0.5 * dh * (f1[j] + f1[j - 1]);
      xi2h += 0.5 * dh * (f2[j] + f2[j - 1]);
    }
    const uCouette = new Float64Array(ny);
    const intGamma = new Float64Array(ny);
    const intG = new Float64Array(ny);
    let cum1 = 0.0;
    let cum2 = 0.0;
    for (let j = 1; j < ny; j++) {
      const dh = eta[j] - eta[j - 1];
      cum1 += 0.5 * dh * (f1[j] + f1[j - 1]);
      cum2 += 0.5 * dh * (f2[j] + f2[j - 1]);
      uCouette[j] = cum1 / xi1h;
      intG[j] = cum1 / xi1h;
      intGamma[j] = cum2 - (xi2h / xi1h) * cum1;
    }
    let gamma = 0.0;
    let gVal = 0.0;
    for (let j = 1; j < ny; j++) {
      const dh = eta[j] - eta[j - 1];
      gamma += 0.5 * dh * (intGamma[j] + intGamma[j - 1]);
      gVal += 0.5 * dh * (intG[j] + intG[j - 1]);
    }

    return {
      U,
      cp,
      reCb,
      reMax,
      reTaylor,
      reLower,
      reUpper,
      regime,
      sTurb,
      thDeg,
      reLocal,
      eta,
      muEffRatio: Array.from(muEff, (v) => v / mu),
      uCouette: Array.from(uCouette),
      gamma,
      gVal,
      poiseuilleRatio: (-mu * gamma) / (1.0 / 12.0),
    };
  }

  // --- 2C. Linear solver (Gaussian elimination with partial pivoting) ---
  function solveLinear(A, b) {
    const n = b.length;
    const M = new Array(n);
    const x = new Float64Array(b);
    for (let i = 0; i < n; i++) M[i] = new Float64Array(A[i]);
    for (let k = 0; k < n; k++) {
      let piv = k;
      let maxVal = Math.abs(M[k][k]);
      for (let i = k + 1; i < n; i++) {
        const v = Math.abs(M[i][k]);
        if (v > maxVal) {
          maxVal = v;
          piv = i;
        }
      }
      if (maxVal < 1e-18) return null;
      if (piv !== k) {
        const tmp = M[k];
        M[k] = M[piv];
        M[piv] = tmp;
        const tb = x[k];
        x[k] = x[piv];
        x[piv] = tb;
      }
      const diag = M[k][k];
      for (let i = k + 1; i < n; i++) {
        const f = M[i][k] / diag;
        if (f === 0) continue;
        M[i][k] = 0;
        for (let j = k + 1; j < n; j++) M[i][j] -= f * M[k][j];
        x[i] -= f * x[k];
      }
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i];
      for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
      x[i] = s / M[i][i];
    }
    return x;
  }

  // --- 2D. Exact 1-D Elrod-Adams Fischer-Burmeister Newton-Schur solver ---
  // Mirrors ross/bearings/film/cavitation.py:solve_elrod_adams() on a 1-D grid
  function solveElrodAdams1D(eps, thetaIn, pCav, nNodes = 61) {
    const x = new Float64Array(nNodes);
    const h = new Float64Array(nNodes);
    const A = new Float64Array(nNodes);
    const ch = new Float64Array(nNodes);
    const couette = 0.5;
    for (let i = 0; i < nNodes; i++) {
      x[i] = i / (nNodes - 1);
      h[i] = 1.0 + eps * Math.cos(2.0 * Math.PI * x[i]);
      A[i] = (h[i] * h[i] * h[i]) / 12.0;
      ch[i] = couette * h[i];
    }
    const dx = x[1] - x[0];
    const nFree = nNodes - 2;

    // Face operators: nNodes - 1 faces
    const nFaces = nNodes - 1;
    const faceCond = new Float64Array(nFaces);
    const faceCou = new Float64Array(nFaces);
    for (let f = 0; f < nFaces; f++) {
      faceCond[f] = (0.5 * (A[f] + A[f + 1])) / dx;
      faceCou[f] = 0.5 * (ch[f] + ch[f + 1]);
    }

    // Build full dense Kp and Kt on all nNodes (small: 61x61)
    const Kp = Array.from({ length: nNodes }, () => new Float64Array(nNodes));
    const Kt = Array.from({ length: nNodes }, () => new Float64Array(nNodes));
    for (let f = 0; f < nFaces; f++) {
      const fl = f;
      const fr = f + 1;
      const k = faceCond[f];
      const b = faceCou[f];
      Kp[fl][fl] += k;
      Kp[fl][fr] -= k;
      Kp[fr][fl] -= k;
      Kp[fr][fr] += k;
      // Upwind node is fl (since b >= 0)
      Kt[fl][fl] += b;
      Kt[fr][fl] -= b;
    }

    let maxCh = 0;
    let maxA = 0;
    for (let i = 0; i < nNodes; i++) {
      if (Math.abs(ch[i]) > maxCh) maxCh = Math.abs(ch[i]);
      if (A[i] > maxA) maxA = A[i];
    }
    const pRef = Math.max(maxCh / maxA, Math.abs(0.0 - pCav), 1e-6);
    const qRef = maxCh + maxA * pRef;

    // Initial full-film pressure (theta = 1 on free, thetaIn on node 0)
    const p = new Float64Array(nNodes);
    const theta = new Float64Array(nNodes);
    p[0] = 0.0;
    p[nNodes - 1] = 0.0;
    theta[0] = thetaIn;
    theta[nNodes - 1] = 1.0;
    for (let i = 1; i < nNodes - 1; i++) theta[i] = 1.0;

    // Solve Kp_ff * p_f = -(Kp_f * p_bc + Kt_f * theta)
    const KpFF = Array.from({ length: nFree }, (_, r) => {
      const row = new Float64Array(nFree);
      for (let c = 0; c < nFree; c++) row[c] = Kp[r + 1][c + 1];
      return row;
    });
    const initRhs = new Float64Array(nFree);
    for (let r = 0; r < nFree; r++) {
      let s = 0;
      for (let c = 0; c < nNodes; c++) s += Kp[r + 1][c] * p[c] + Kt[r + 1][c] * theta[c];
      initRhs[r] = -s;
    }
    const pInit = solveLinear(KpFF, initRhs);
    for (let r = 0; r < nFree; r++) p[r + 1] = Math.max(pInit ? pInit[r] : pCav, pCav);

    // Also compute Reynolds (Swift-Stieber) pressure for comparison via projected SOR
    // (converges to the exact Reynolds free-boundary complementarity for flooded film)
    const pRey = new Float64Array(nNodes);
    pRey[0] = 0.0;
    pRey[nNodes - 1] = 0.0;
    const rhsRey = new Float64Array(nFree);
    for (let r = 0; r < nFree; r++) {
      let s = 0;
      for (let c = 0; c < nNodes; c++) s += Kt[r + 1][c] * 1.0;
      rhsRey[r] = -s;
    }
    for (let sweep = 0; sweep < 1500; sweep++) {
      let maxDiff = 0;
      for (let r = 0; r < nFree; r++) {
        const i = r + 1;
        const off = Kp[i][i - 1] * pRey[i - 1] + Kp[i][i + 1] * pRey[i + 1];
        const gs = (rhsRey[r] - off) / Kp[i][i];
        const next = Math.max(pCav, pRey[i] + 1.55 * (gs - pRey[i]));
        const d = Math.abs(next - pRey[i]);
        if (d > maxDiff) maxDiff = d;
        pRey[i] = next;
      }
      if (maxDiff < 1e-11) break;
    }

    function evalResidual(pArr, thArr) {
      const mass = new Float64Array(nFree);
      const phi = new Float64Array(nFree);
      const da = new Float64Array(nFree);
      const db = new Float64Array(nFree);
      let maxNorm = 0;
      let merit = 0;
      for (let r = 0; r < nFree; r++) {
        const i = r + 1;
        let m = 0;
        for (let c = Math.max(0, i - 1); c <= Math.min(nNodes - 1, i + 1); c++) {
          m += Kp[i][c] * pArr[c] + Kt[i][c] * thArr[c];
        }
        mass[r] = m / qRef;
        const a = (pArr[i] - pCav) / pRef;
        const b = 1.0 - thArr[i];
        const rad = Math.hypot(a, b);
        phi[r] = a + b - rad;
        if (rad === 0.0) {
          da[r] = 1.0 - Math.SQRT1_2;
          db[r] = 1.0 - Math.SQRT1_2;
        } else {
          da[r] = 1.0 - a / rad;
          db[r] = 1.0 - b / rad;
        }
        merit += 0.5 * (mass[r] * mass[r] + phi[r] * phi[r]);
        const mn = Math.max(Math.abs(mass[r]), Math.abs(phi[r]));
        if (mn > maxNorm) maxNorm = mn;
      }
      return { mass, phi, da, db, merit, maxNorm };
    }

    let state = evalResidual(p, theta);
    let bestP = new Float64Array(p);
    let bestTh = new Float64Array(theta);
    let bestState = state;
    let stalled = 0;
    let activeSet = false;
    let iters = 0;
    const tol = 1e-10;
    const maxIters = 60;

    for (let it = 1; it <= maxIters; it++) {
      if (state.maxNorm <= tol) break;
      iters = it;
      if (!activeSet && stalled >= 8) {
        activeSet = true;
        p.set(bestP);
        theta.set(bestTh);
        state = bestState;
      }
      const usePhi = new Float64Array(nFree);
      const useDa = new Float64Array(nFree);
      const useDb = new Float64Array(nFree);
      if (activeSet) {
        for (let r = 0; r < nFree; r++) {
          const a = (p[r + 1] - pCav) / pRef;
          const b = 1.0 - theta[r + 1];
          const held = a < b;
          usePhi[r] = Math.min(a, b);
          useDa[r] = held ? 1.0 : 0.0;
          useDb[r] = held ? 0.0 : 1.0;
        }
      } else {
        usePhi.set(state.phi);
        useDa.set(state.da);
        useDb.set(state.db);
      }

      const dA0 = new Float64Array(nFree);
      const dB0 = new Float64Array(nFree);
      for (let r = 0; r < nFree; r++) {
        const n2 = useDa[r] * useDa[r] + useDb[r] * useDb[r];
        dA0[r] = (-usePhi[r] * useDa[r]) / n2;
        dB0[r] = (-usePhi[r] * useDb[r]) / n2;
      }
      const schur = Array.from({ length: nFree }, () => new Float64Array(nFree));
      const rhs = new Float64Array(nFree);
      for (let r = 0; r < nFree; r++) {
        const i = r + 1;
        let rv = -state.mass[r];
        for (let c = Math.max(0, r - 1); c <= Math.min(nFree - 1, r + 1); c++) {
          const kps = (Kp[i][c + 1] * pRef) / qRef;
          const kts = Kt[i][c + 1] / qRef;
          schur[r][c] = kps * useDb[c] + kts * useDa[c];
          rv += -kps * dA0[c] + kts * dB0[c];
        }
        rhs[r] = rv;
      }
      const tVec = solveLinear(schur, rhs);
      if (!tVec) break;
      for (let r = 0; r < nFree; r++) {
        p[r + 1] += pRef * (dA0[r] + useDb[r] * tVec[r]);
        theta[r + 1] -= dB0[r] - useDa[r] * tVec[r];
      }
      state = evalResidual(p, theta);
      if (state.merit < (1.0 - 1e-4) * bestState.merit) {
        bestP = new Float64Array(p);
        bestTh = new Float64Array(theta);
        bestState = state;
        stalled = 0;
      } else {
        stalled += 1;
      }
    }

    // Boundary flows & mass balance
    const qIn = faceCond[0] * (p[0] - p[1]) + faceCou[0] * theta[0];
    const qOut = faceCond[nFaces - 1] * (p[nNodes - 2] - p[nNodes - 1]) + faceCou[nFaces - 1] * theta[nNodes - 2];
    const massBalance = Math.abs(qIn - qOut) / Math.max(Math.abs(qIn), 1e-3 * qRef);

    const cavitated = new Array(nNodes).fill(false);
    for (let r = 0; r < nFree; r++) {
      cavitated[r + 1] = 1.0 - theta[r + 1] > (p[r + 1] - pCav) / pRef;
    }

    return {
      x: Array.from(x),
      h: Array.from(h),
      p: Array.from(p),
      theta: Array.from(theta),
      pRey: Array.from(pRey),
      cavitated,
      iters,
      converged: state.maxNorm <= tol,
      massBalance,
      qIn,
      qOut,
    };
  }

  // --- 2E. Exact Complex Schur Condensation (ross/bearings/film/condense.py) ---
  function cAdd(a, b) {
    return [a[0] + b[0], a[1] + b[1]];
  }
  function cSub(a, b) {
    return [a[0] - b[0], a[1] - b[1]];
  }
  function cMul(a, b) {
    return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  }
  function cDiv(a, b) {
    const d = b[0] * b[0] + b[1] * b[1];
    return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
  }
  function cAbs(a) {
    return Math.hypot(a[0], a[1]);
  }

  // Solve complex linear system (m x m, m = 1 or 2)
  function solveComplexSmall(Z, rhs) {
    const m = rhs.length;
    if (m === 1) {
      return [cDiv(rhs[0], Z[0][0])];
    }
    const det = cSub(cMul(Z[0][0], Z[1][1]), cMul(Z[0][1], Z[1][0]));
    const x0 = cDiv(cSub(cMul(Z[1][1], rhs[0]), cMul(Z[0][1], rhs[1])), det);
    const x1 = cDiv(cSub(cMul(Z[0][0], rhs[1]), cMul(Z[1][0], rhs[0])), det);
    return [x0, x1];
  }

  function condenseImpedance(padSet, sComplex, mScale = 1.0) {
    const s2 = cMul(sComplex, sComplex);
    const D = [
      [[0, 0], [0, 0]],
      [[0, 0], [0, 0]],
    ];
    for (let k = 0; k < padSet.K.length; k++) {
      const K = padSet.K[k];
      const C = padSet.C[k];
      const M = padSet.M[k];
      const sz = K.length;
      const nE = sz - 2;
      const Z = Array.from({ length: sz }, (_, r) =>
        Array.from({ length: sz }, (_, c) => {
          const krc = K[r][c];
          const crc = C[r][c];
          const mrc = M[r][c] * mScale;
          return [
            krc + sComplex[0] * crc + s2[0] * mrc,
            sComplex[1] * crc + s2[1] * mrc,
          ];
        })
      );
      if (nE === 0) {
        for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) D[i][j] = cAdd(D[i][j], Z[i][j]);
        continue;
      }
      const Zee = Array.from({ length: nE }, (_, r) =>
        Array.from({ length: nE }, (_, c) => Z[2 + r][2 + c])
      );
      // Solve Zee * X = Zeu for columns j = 0, 1
      for (let j = 0; j < 2; j++) {
        const col = Array.from({ length: nE }, (_, r) => Z[2 + r][j]);
        const sol = solveComplexSmall(Zee, col);
        for (let i = 0; i < 2; i++) {
          let corr = [0, 0];
          for (let r = 0; r < nE; r++) corr = cAdd(corr, cMul(Z[i][2 + r], sol[r]));
          D[i][j] = cAdd(D[i][j], cSub(Z[i][j], corr));
        }
      }
    }
    return D;
  }

  function condenseStatic(padSet) {
    const K0 = [[0, 0], [0, 0]];
    const C0 = [[0, 0], [0, 0]];
    for (let k = 0; k < padSet.K.length; k++) {
      const K = padSet.K[k];
      const C = padSet.C[k];
      const sz = K.length;
      const nE = sz - 2;
      const Kee = Array.from({ length: nE }, (_, r) =>
        Array.from({ length: nE }, (_, c) => [K[2 + r][2 + c], 0])
      );
      const A = [[], []]; // A[j] = Kee^-1 Keu[:,j]
      const B = [[], []]; // B[j] = Kee^-1 Ceu[:,j]
      for (let j = 0; j < 2; j++) {
        A[j] = solveComplexSmall(Kee, Array.from({ length: nE }, (_, r) => [K[2 + r][j], 0])).map((v) => v[0]);
        B[j] = solveComplexSmall(Kee, Array.from({ length: nE }, (_, r) => [C[2 + r][j], 0])).map((v) => v[0]);
      }
      const KeeT = Array.from({ length: nE }, (_, r) =>
        Array.from({ length: nE }, (_, c) => [K[2 + c][2 + r], 0])
      );
      const G = [[], []]; // G[i] = (Kue[i,:] Kee^-1)
      for (let i = 0; i < 2; i++) {
        G[i] = solveComplexSmall(KeeT, Array.from({ length: nE }, (_, r) => [K[i][2 + r], 0])).map((v) => v[0]);
      }
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
          let kSub = 0;
          let cSub1 = 0;
          let cSub2 = 0;
          let cAdd3 = 0;
          for (let r = 0; r < nE; r++) {
            kSub += K[i][2 + r] * A[j][r];
            cSub1 += C[i][2 + r] * A[j][r];
            cSub2 += K[i][2 + r] * B[j][r];
            for (let q = 0; q < nE; q++) {
              cAdd3 += G[i][r] * C[2 + r][2 + q] * A[j][q];
            }
          }
          K0[i][j] += K[i][j] - kSub;
          C0[i][j] += C[i][j] - cSub1 - cSub2 + cAdd3;
        }
      }
    }
    return { K: K0, C: C0 };
  }

  function condenseAtOmega(padSet, omega, mScale = 1.0) {
    if (omega === 0) return condenseStatic(padSet);
    const D = condenseImpedance(padSet, [0, omega], mScale);
    return {
      K: [
        [D[0][0][0], D[0][1][0]],
        [D[1][0][0], D[1][1][0]],
      ],
      C: [
        [D[0][0][1] / omega, D[0][1][1] / omega],
        [D[1][0][1] / omega, D[1][1][1] / omega],
      ],
    };
  }

  function frozenMatrices(padSet) {
    const K = [[0, 0], [0, 0]];
    const C = [[0, 0], [0, 0]];
    for (let k = 0; k < padSet.K.length; k++) {
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
          K[i][j] += padSet.K[k][i][j];
          C[i][j] += padSet.C[k][i][j];
        }
      }
    }
    return { K, C };
  }

  // --- 2E. Fast 1-D active-set Reynolds pad-tilt moment balance M_k(delta_k) = 0 ---
  // Solves the exact ROSS film_thickness_jit geometry on 19 nodes per pad via O(n)
  // tridiagonal Thomas elimination with Reynolds cavitation (p >= 0) so Figure 1's
  // 3D and 2D pads tilt according to real bearing physics (scaled to visual clearance).
  function solveTiltingPadTilts1D(ex, ey, preload, offset) {
    const R = 50.8e-3;
    const cb = 74.9e-6;
    const tPad = 12.7e-3;
    const rPivPhys = R + cb + tPad;
    const beta = (60.0 * Math.PI) / 180.0;
    const cp = cb / Math.max(0.05, 1.0 - preload);
    const thP = offset * beta;
    const xj = ex * cb;
    const yj = ey * cb;
    const n = 19;
    const dx = beta / (n - 1);

    const th = new Float64Array(n);
    const dth = new Float64Array(n);
    const sinD = new Float64Array(n);
    const cosD = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      th[i] = i * dx;
      dth[i] = th[i] - thP;
      sinD[i] = Math.sin(dth[i]);
      cosD[i] = Math.cos(dth[i]);
    }

    const hBase = new Float64Array(n);
    const h = new Float64Array(n);
    const kFace = new Float64Array(n - 1);
    const rhs = new Float64Array(n);
    const p = new Float64Array(n);
    const active = new Uint8Array(n);
    const cPrime = new Float64Array(n);
    const dPrime = new Float64Array(n);

    function solve1DPressure(delta) {
      for (let i = 0; i < n; i++) {
        h[i] = hBase[i] - delta * rPivPhys * sinD[i];
        if (h[i] <= 0) return { M: NaN, pMax: 0 };
      }
      for (let i = 0; i < n - 1; i++) {
        const hm = 0.5 * (h[i] + h[i + 1]);
        kFace[i] = (hm * hm * hm) / dx;
      }
      for (let i = 1; i < n - 1; i++) {
        rhs[i] = -0.5 * (h[i + 1] - h[i - 1]);
        active[i] = 1;
      }
      active[0] = 0;
      active[n - 1] = 0;

      for (let iter = 0; iter < 6; iter++) {
        p.fill(0);
        // Solve each contiguous active segment with O(m) Thomas algorithm
        let segStart = 1;
        while (segStart < n - 1) {
          if (!active[segStart]) {
            segStart++;
            continue;
          }
          let segEnd = segStart;
          while (segEnd + 1 < n - 1 && active[segEnd + 1]) segEnd++;

          // Forward sweep on [segStart .. segEnd]
          for (let i = segStart; i <= segEnd; i++) {
            const diag = kFace[i - 1] + kFace[i];
            const lower = i > segStart ? -kFace[i - 1] : 0;
            const upper = i < segEnd ? -kFace[i] : 0;
            if (i === segStart) {
              cPrime[i] = upper / diag;
              dPrime[i] = rhs[i] / diag;
            } else {
              const denom = diag - lower * cPrime[i - 1];
              cPrime[i] = upper / denom;
              dPrime[i] = (rhs[i] - lower * dPrime[i - 1]) / denom;
            }
          }
          p[segEnd] = dPrime[segEnd];
          for (let i = segEnd - 1; i >= segStart; i--) {
            p[i] = dPrime[i] - cPrime[i] * p[i + 1];
          }
          segStart = segEnd + 1;
        }

        let anyNeg = false;
        for (let i = 1; i < n - 1; i++) {
          if (active[i] && p[i] < 0) {
            active[i] = 0;
            p[i] = 0;
            anyNeg = true;
          }
        }
        if (!anyNeg) break;
      }

      let M = 0;
      let pMax = 0;
      for (let i = 0; i < n; i++) {
        if (p[i] > pMax) pMax = p[i];
        const w = i === 0 || i === n - 1 ? 0.5 : 1.0;
        M -= w * p[i] * sinD[i] * dx;
      }
      return { M, pMax };
    }

    const tilts = [];
    const tiltDimless = [];
    const hFloor = 0.03 * cb;
    for (let k = 0; k < TPB_PIVOT_DEG.length; k++) {
      const piv = (TPB_PIVOT_DEG[k] * Math.PI) / 180.0;
      let lo = -1e-2;
      let hi = 1e-2;
      for (let i = 0; i < n; i++) {
        const thG = piv - thP + th[i];
        const hb = cp - xj * Math.cos(thG) - yj * Math.sin(thG) - (cp - cb) * cosD[i];
        hBase[i] = hb;
        const sa = rPivPhys * sinD[i];
        if (sa > 1e-9) hi = Math.min(hi, (hb - hFloor) / sa);
        else if (sa < -1e-9) lo = Math.max(lo, (hb - hFloor) / sa);
      }

      let dRoot = (xj * Math.sin(piv) - yj * Math.cos(piv)) / rPivPhys;
      if (lo < hi) {
        const span = hi - lo;
        const aMin = lo + 0.02 * span;
        const aMax = hi - 0.02 * span;
        const nScan = 15;
        let prevD = aMin;
        let prev = solve1DPressure(prevD);
        let bracketed = false;
        let bLo = aMin;
        let bHi = aMax;
        let mLo = prev.M;
        for (let s = 1; s <= nScan; s++) {
          const curD = aMin + (s / nScan) * (aMax - aMin);
          const cur = solve1DPressure(curD);
          if (prev.pMax > 0 && cur.pMax > 0 && prev.M * cur.M <= 0) {
            bLo = prevD;
            bHi = curD;
            mLo = prev.M;
            bracketed = true;
            break;
          }
          prevD = curD;
          prev = cur;
        }
        if (bracketed) {
          for (let it = 0; it < 22; it++) {
            const mid = 0.5 * (bLo + bHi);
            const mMid = solve1DPressure(mid).M;
            if (Math.abs(bHi - bLo) < 1e-7 || Math.abs(mMid) < 1e-18) {
              dRoot = mid;
              break;
            }
            if (mLo * mMid <= 0) {
              bHi = mid;
            } else {
              bLo = mid;
              mLo = mMid;
            }
            dRoot = 0.5 * (bLo + bHi);
          }
        }
      }
      tilts.push(dRoot);
      tiltDimless.push((rPivPhys / cb) * dRoot);
    }
    return { tilts, tiltDimless };
  }

  // --- 2F. Exact complex pad-tilt frequency response from PadMatrices ---
  // Solves Z_ee(i*w) * eta_hat = -Z_eu(i*w) * u_hat for forward circular whirl u_hat = [1, -i]^T.
  function solvePadTiltFRF(padSet, omega, mScale = 1.0) {
    const out = [];
    for (let k = 0; k < padSet.K.length; k++) {
      const K = padSet.K[k];
      const C = padSet.C[k];
      const M = padSet.M[k];
      const sz = K.length;
      const Z = (i, j) => [K[i][j] - omega * omega * mScale * M[i][j], omega * C[i][j]];
      const rhs = (r) => {
        const z0 = Z(r, 0);
        const z1 = Z(r, 1);
        return [-(z0[0] + z1[1]), -(z0[1] - z1[0])];
      };
      if (sz === 3) {
        const d = cDiv(rhs(2), Z(2, 2));
        out.push({ delta: d, piv: [0, 0] });
      } else {
        const a = Z(2, 2);
        const b = Z(2, 3);
        const c = Z(3, 2);
        const d = Z(3, 3);
        const det = cSub(cMul(a, d), cMul(b, c));
        const r0 = rhs(2);
        const r1 = rhs(3);
        const del = cDiv(cSub(cMul(d, r0), cMul(b, r1)), det);
        const pv = cDiv(cSub(cMul(a, r1), cMul(c, r0)), det);
        out.push({ delta: del, piv: pv });
      }
    }
    return out;
  }

  // Expose pure physics helpers for Node parity verification when imported/run outside DOM
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      LUBRICANT_PRESETS,
      TPB_SPEED,
      TPB_RIGID,
      TPB_FLEX,
      apiDensity,
      cragoeSpecificHeat,
      cragoeThermalConductivity,
      buildLubricantFromDatasheet,
      fitLubricantLaws,
      computeTurbulenceAndCrossFilm,
      solveElrodAdams1D,
      condenseImpedance,
      condenseStatic,
      condenseAtOmega,
      frozenMatrices,
      solveTiltingPadTilts1D,
      solvePadTiltFRF,
    };
  }

  // =========================================================================
  // 3. SVG Drawing Helpers (strictly semantic ROSS design tokens)
  // =========================================================================
  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) el.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function addArrowDef(defs, id, color) {
    const m = svgEl("marker", {
      id,
      viewBox: "0 0 10 10",
      refX: "8.5",
      refY: "5",
      markerWidth: "6",
      markerHeight: "6",
      orient: "auto-start-reverse",
    });
    m.appendChild(svgEl("path", { d: "M 0 1.2 L 9 5 L 0 8.8 z", fill: color }));
    defs.appendChild(m);
  }

  function themeToken(name, fallback) {
    const v = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  // =========================================================================
  // 4. Lazy Three.js ESM Loader (AMD-safe, shared module instance)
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
  // 5. Figure 1 · 3D Three.js & 2D Fluid-Film Journal Bearing Anatomy Explorer
  // Consistent with ross/interface/frontend/components/rotor3d_shapes.js
  // =========================================================================
  function createBearing3DViewer(stageEl, statusEl) {
    if (!stageEl) return null;

    const CUT = { from: Math.PI, to: 2.5 * Math.PI };
    const HOUSING_HEX = 0x355d7a; // ROSS bearing colour
    const BABBITT_HEX = 0xc9c2a8; // WHITE_METAL in rotor3d_shapes.js
    const STEEL_HEX = 0xb4bcc4; // STEEL bolts & pivots
    const SHAFT_HEX = 0x9aa7b4; // machined shaft
    const METAL_FINISH = { metalness: 0.78, roughness: 0.30 };

    let lib = null;
    let renderer = null;
    let scene = null;
    let camera = null;
    let controls = null;
    let rootGroup = null;
    let housingGroup = null;
    let padGroup = null;
    let rotorGroup = null;
    let filmGroup = null;
    let outlineMat = null;

    let disposables = [];
    let padPivotGroups = []; // [{ group, pivotAngle, baseTilt }]
    let filmMesh = null;
    let filmGeom = null;

    let brgType = "tilting_pad";
    let rotorMode = "cut";
    let currentGeomKey = "";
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
      padPivotGroups = [];
      filmMesh = null;
      filmGeom = null;
      if (housingGroup) housingGroup.clear();
      if (padGroup) padGroup.clear();
      if (rotorGroup) rotorGroup.clear();
      if (filmGroup) filmGroup.clear();
    }

    function makeSector(THREE, rIn, rOut, a0, a1, z0, z1, segs = 40) {
      const pos = [];
      const norm = [];
      const pushTri = (p0, p1, p2, n0, n1, n2) => {
        pos.push(...p0, ...p1, ...p2);
        norm.push(...n0, ...n1, ...n2);
      };
      const pushFlatQuad = (p0, p1, p2, p3, n) => {
        pushTri(p0, p1, p2, n, n, n);
        pushTri(p0, p2, p3, n, n, n);
      };

      const cos = [];
      const sin = [];
      for (let i = 0; i <= segs; i++) {
        const a = a0 + (i / segs) * (a1 - a0);
        cos.push(Math.cos(a));
        sin.push(Math.sin(a));
      }

      for (let i = 0; i < segs; i++) {
        const c0 = cos[i], s0 = sin[i];
        const c1 = cos[i + 1], s1 = sin[i + 1];

        // 1. Outer cylindrical wall (smooth outward normals)
        const o00 = [rOut * c0, rOut * s0, z0];
        const o10 = [rOut * c1, rOut * s1, z0];
        const o11 = [rOut * c1, rOut * s1, z1];
        const o01 = [rOut * c0, rOut * s0, z1];
        const no0 = [c0, s0, 0];
        const no1 = [c1, s1, 0];
        pushTri(o00, o10, o11, no0, no1, no1);
        pushTri(o00, o11, o01, no0, no1, no0);

        // 2. Inner cylindrical bore (smooth inward normals)
        const i00 = [rIn * c0, rIn * s0, z0];
        const i10 = [rIn * c1, rIn * s1, z0];
        const i11 = [rIn * c1, rIn * s1, z1];
        const i01 = [rIn * c0, rIn * s0, z1];
        if (rIn > 1e-6) {
          const ni0 = [-c0, -s0, 0];
          const ni1 = [-c1, -s1, 0];
          pushTri(i00, i01, i11, ni0, ni0, ni1);
          pushTri(i00, i11, i10, ni0, ni1, ni1);
        }

        // 3. Front cap (z = z0, normal -z) and Back cap (z = z1, normal +z)
        if (rIn > 1e-6) {
          pushFlatQuad(i00, i10, o10, o00, [0, 0, -1]);
          pushFlatQuad(i01, o01, o11, i11, [0, 0, 1]);
        } else {
          pushTri([0, 0, z0], o10, o00, [0, 0, -1], [0, 0, -1], [0, 0, -1]);
          pushTri([0, 0, z1], o01, o11, [0, 0, 1], [0, 0, 1], [0, 0, 1]);
        }
      }

      // 4. Radial cutaway end faces (when not a full 2*pi loop)
      if (a1 - a0 < 2 * Math.PI - 1e-4) {
        const c0 = cos[0], s0 = sin[0];
        pushFlatQuad(
          [rIn * c0, rIn * s0, z0],
          [rOut * c0, rOut * s0, z0],
          [rOut * c0, rOut * s0, z1],
          [rIn * c0, rIn * s0, z1],
          [s0, -c0, 0]
        );
        const c1 = cos[segs], s1 = sin[segs];
        pushFlatQuad(
          [rIn * c1, rIn * s1, z0],
          [rIn * c1, rIn * s1, z1],
          [rOut * c1, rOut * s1, z1],
          [rOut * c1, rOut * s1, z0],
          [-s1, c1, 0]
        );
      }

      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      geom.setAttribute("normal", new THREE.Float32BufferAttribute(norm, 3));
      return track(geom);
    }

    function makeSolidWedge(THREE, radius, a0, a1, z0, z1, segs = 44) {
      return makeSector(THREE, 0, radius, a0, a1, z0, z1, segs);
    }

    function makeCylinderZ(THREE, radius, z0, z1, segs = 44) {
      const geom = new THREE.CylinderGeometry(radius, radius, z1 - z0, segs);
      geom.rotateX(Math.PI / 2);
      geom.translate(0, 0, 0.5 * (z0 + z1));
      geom.computeVertexNormals();
      return track(geom);
    }

    function addOutlinedMesh(THREE, parent, geom, mat) {
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      parent.add(mesh);
      const edges = track(new THREE.EdgesGeometry(geom, 28));
      const lines = new THREE.LineSegments(edges, outlineMat);
      parent.add(lines);
      return mesh;
    }

    function buildHexBolt(THREE, radius, height, x, y, z) {
      const g = new THREE.CylinderGeometry(radius, radius, height, 6);
      g.rotateX(Math.PI / 2);
      g.translate(x, y, z);
      g.computeVertexNormals();
      return track(g);
    }

    function buildGeometry(state) {
      if (!lib || !isReady) return;
      const { THREE } = lib;
      clearModelDisposables();

      const R = 0.72; // visual shaft radius
      const clearVis = 0.095; // exaggerated radial clearance for visibility
      const rPadIn = R + clearVis;
      const tPad = 0.16;
      const rPadOut = rPadIn + tPad;
      const rHouseIn = brgType === "tilting_pad" ? rPadOut + 0.09 : rPadOut;
      const rHouseOut = rHouseIn + 0.24;
      const rFlange = 1.2 * rHouseOut;
      const w = 1.32;
      const z0 = -w / 2;
      const z1 = w / 2;
      const flangeFrom = 0.3 * w;

      const matHousing = track(
        new THREE.MeshStandardMaterial({ color: HOUSING_HEX, ...METAL_FINISH })
      );
      const matBabbitt = track(
        new THREE.MeshStandardMaterial({ color: BABBITT_HEX, ...METAL_FINISH })
      );
      const matSteel = track(
        new THREE.MeshStandardMaterial({ color: STEEL_HEX, ...METAL_FINISH })
      );
      const matShaft = track(
        new THREE.MeshStandardMaterial({ color: SHAFT_HEX, ...METAL_FINISH })
      );

      // 1. Cutaway bearing housing (80% barrel + 20% bolted flange)
      // For TiltingPad, cut cleanly through the inter-pad oil grooves around Pad 2 (122°..195°)
      // so every remaining pad keeps its full axial length and full 60° arc inside the housing.
      const cutFrom = brgType === "tilting_pad" ? (195 * Math.PI) / 180 : CUT.from;
      const cutTo = brgType === "tilting_pad" ? ((360 + 122) * Math.PI) / 180 : CUT.to;

      const barrel = makeSector(THREE, rHouseIn, rHouseOut, cutFrom, cutTo, z0, flangeFrom, 44);
      addOutlinedMesh(THREE, housingGroup, barrel, matHousing);
      const flange = makeSector(THREE, rHouseIn, rFlange, cutFrom, cutTo, flangeFrom, z1, 44);
      addOutlinedMesh(THREE, housingGroup, flange, matHousing);

      const nBolts = 6;
      const rb = 0.5 * (rHouseOut + rFlange);
      for (let i = 0; i < nBolts; i++) {
        const a = cutFrom + ((i + 0.5) / nBolts) * (cutTo - cutFrom);
        const bolt = buildHexBolt(
          THREE,
          0.062 * rHouseOut,
          0.055 * rHouseOut,
          rb * Math.cos(a),
          rb * Math.sin(a),
          flangeFrom - 0.028 * rHouseOut
        );
        addOutlinedMesh(THREE, housingGroup, bolt, matSteel);
      }

      // 2. Pads / Babbitt lands
      const padZ0 = z0 + 0.08;
      const padZ1 = z1 - 0.08;
      if (brgType === "tilting_pad") {
        const padArc = (60 * Math.PI) / 180;
        const offFrac = state.offset;
        for (let k = 0; k < 5; k++) {
          // Omit Pad 2 (162°, centered in the removed housing cutaway window 122°..195°)
          // so the 4 visible pads all have full axial length and full 60° arc.
          if (k === 2) continue;
          const pivRad = (TPB_PIVOT_DEG[k] * Math.PI) / 180;
          const aStart = pivRad - offFrac * padArc;
          const aEnd = aStart + padArc;

          // Group centered at the pivot contact on the pad back so the pad rocks physically on its pivot
          const rPiv = rPadOut + 0.025;
          const px = rPiv * Math.cos(pivRad);
          const py = rPiv * Math.sin(pivRad);
          const pivGroup = new THREE.Group();
          pivGroup.position.set(px, py, 0);

          const padGeom = makeSector(THREE, rPadIn, rPadOut, aStart, aEnd, padZ0, padZ1, 20);
          padGeom.translate(-px, -py, 0);
          addOutlinedMesh(THREE, pivGroup, padGeom, matBabbitt);

          // Stationary steel pivot button seated in the housing bore (pad rocks on top of it)
          const btnLen = rHouseIn - rPadOut + 0.015;
          const btn = new THREE.BoxGeometry(0.11, btnLen, (padZ1 - padZ0) * 0.45);
          btn.translate(0, 0.5 * btnLen, 0);
          btn.rotateZ(pivRad - Math.PI / 2);
          btn.translate(
            rPadOut * Math.cos(pivRad),
            rPadOut * Math.sin(pivRad),
            0.5 * (padZ0 + padZ1)
          );
          btn.computeVertexNormals();
          addOutlinedMesh(THREE, padGroup, track(btn), matSteel);

          padGroup.add(pivGroup);
          padPivotGroups.push({ group: pivGroup, pivotRad: pivRad, padIdx: k, rPiv });
        }
      } else if (brgType === "plain") {
        // Two 170° babbitt lands separated by axial oil grooves at 0° and 180°
        // Clipped cleanly to CUT = [pi, 2.5pi] so the front quadrant stays open
        const grooveHalf = (6 * Math.PI) / 180;
        // Lower loaded land: [pi + grooveHalf, 2*pi - grooveHalf]
        const lower = makeSector(
          THREE,
          rPadIn,
          rPadOut,
          Math.PI + grooveHalf,
          2 * Math.PI - grooveHalf,
          padZ0,
          padZ1,
          36
        );
        addOutlinedMesh(THREE, padGroup, lower, matBabbitt);
        // Upper land inside cutaway: [2*pi + grooveHalf, 2.5*pi]
        const upper = makeSector(
          THREE,
          rPadIn,
          rPadOut,
          2 * Math.PI + grooveHalf,
          2.5 * Math.PI,
          padZ0,
          padZ1,
          20
        );
        addOutlinedMesh(THREE, padGroup, upper, matBabbitt);
      } else {
        // Elliptical (lemon bore): two preloaded 150° lobes with shifted centers
        const lobeShift = 0.055 * (0.4 + state.preload);
        const lobeArc = (150 * Math.PI) / 180;
        // Lower lobe shifted up (+y) to tighten vertical clearance
        const lower = makeSector(
          THREE,
          rPadIn + lobeShift * 0.65,
          rPadOut,
          1.5 * Math.PI - lobeArc / 2,
          1.5 * Math.PI + lobeArc / 2,
          padZ0,
          padZ1,
          32
        );
        lower.translate(0, lobeShift * 0.65, 0);
        addOutlinedMesh(THREE, padGroup, lower, matBabbitt);
        // Upper lobe clipped to cutaway quadrant (0..pi/2)
        const upper = makeSector(
          THREE,
          rPadIn + lobeShift * 0.65,
          rPadOut,
          0.18,
          Math.PI / 2,
          padZ0,
          padZ1,
          20
        );
        upper.translate(0, -lobeShift * 0.65, 0);
        addOutlinedMesh(THREE, padGroup, upper, matBabbitt);
      }

      // 3. Journal shaft (full, cutaway, ghost, or none)
      const shaftZ0 = z0 - 0.55;
      const shaftZ1 = z1 + 0.55;
      if (rotorMode !== "none") {
        if (rotorMode === "cut") {
          // Solid machined stub ends + clean 270° cutaway section over the bearing span
          const sLeft = makeCylinderZ(THREE, R, shaftZ0, z0 + 0.05, 44);
          addOutlinedMesh(THREE, rotorGroup, sLeft, matShaft);
          const sRight = makeCylinderZ(THREE, R, z1 - 0.05, shaftZ1, 44);
          addOutlinedMesh(THREE, rotorGroup, sRight, matShaft);
          const shaftCut = makeSolidWedge(THREE, R, cutFrom, cutTo, z0 + 0.05, z1 - 0.05, 40);
          addOutlinedMesh(THREE, rotorGroup, shaftCut, matShaft);
        } else {
          const sMat =
            rotorMode === "ghost"
              ? track(
                  new THREE.MeshStandardMaterial({
                    color: SHAFT_HEX,
                    metalness: 0.3,
                    roughness: 0.4,
                    transparent: true,
                    opacity: 0.28,
                    depthWrite: false,
                  })
                )
              : matShaft;
          const cyl = new THREE.CylinderGeometry(R, R, shaftZ1 - shaftZ0, 44);
          cyl.rotateX(Math.PI / 2);
          cyl.computeVertexNormals();
          track(cyl);
          const mesh = new THREE.Mesh(cyl, sMat);
          mesh.castShadow = rotorMode !== "ghost";
          mesh.receiveShadow = true;
          rotorGroup.add(mesh);
          if (rotorMode !== "ghost") {
            const edges = track(new THREE.EdgesGeometry(cyl, 28));
            rotorGroup.add(new THREE.LineSegments(edges, outlineMat));
          }
          // Rotation stripes on shaft ends so journal rotation is visible
          const stripeMat = track(
            new THREE.MeshStandardMaterial({ color: 0x3b4856, roughness: 0.5, metalness: 0.4 })
          );
          for (let s = 0; s < 4; s++) {
            const ang = (s * Math.PI) / 2;
            const bar = new THREE.BoxGeometry(0.05, 0.03, 0.36);
            bar.translate(0, R + 0.005, 0);
            bar.rotateZ(ang);
            bar.translate(0, 0, shaftZ0 + 0.22);
            track(bar);
            rotorGroup.add(new THREE.Mesh(bar, stripeMat));
          }
        }
      }

      // 4. Glowing hydrodynamic oil-film sleeve inside the clearance
      const nSeg = 72;
      const nAx = 12;
      const pos = [];
      const col = [];
      const idx = [];
      const rFilm = R + 0.48 * clearVis;
      for (let iz = 0; iz <= nAx; iz++) {
        const fz = iz / nAx;
        const z = padZ0 + (padZ1 - padZ0) * fz;
        for (let ia = 0; ia <= nSeg; ia++) {
          const a = (ia / nSeg) * 2 * Math.PI;
          pos.push(rFilm * Math.cos(a), rFilm * Math.sin(a), z);
          col.push(0.2, 0.6, 0.8);
        }
      }
      for (let iz = 0; iz < nAx; iz++) {
        for (let ia = 0; ia < nSeg; ia++) {
          const a00 = iz * (nSeg + 1) + ia;
          const a10 = a00 + 1;
          const a01 = a00 + (nSeg + 1);
          const a11 = a01 + 1;
          idx.push(a00, a10, a11, a00, a11, a01);
        }
      }
      filmGeom = track(new THREE.BufferGeometry());
      filmGeom.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      filmGeom.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
      filmGeom.setIndex(idx);
      filmGeom.computeVertexNormals();
      const filmMat = track(
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.35,
          metalness: 0.1,
          transparent: true,
          opacity: 0.72,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      filmMesh = new THREE.Mesh(filmGeom, filmMat);
      filmGroup.add(filmMesh);
    }

    function updateFrame(state) {
      if (!isReady || !renderer || !scene || !camera) return;
      const key = `${brgType}|${rotorMode}|${state.preload.toFixed(2)}|${state.offset.toFixed(2)}`;
      if (key !== currentGeomKey) {
        currentGeomKey = key;
        buildGeometry(state);
      }

      // Journal displacement in exaggerated visual clearance (shared smooth kinematics with 2D)
      const clearVis = 0.095;
      const att = brgType === "tilting_pad" ? 0.305 : 0.62;
      const ex0 = state.ecc * Math.sin(att);
      const ey0 = -state.ecc * Math.cos(att);
      const orb = state.mode === "whirl" ? Math.min(0.20, 0.50 * state.ecc, 0.88 - state.ecc) : 0;
      const ex = ex0 + orb * Math.cos(state.phase);
      const ey = ey0 + orb * Math.sin(state.phase);
      const eccInst = Math.min(0.92, Math.hypot(ex, ey));
      const xjVis = ex * clearVis * 0.88;
      const yjVis = ey * clearVis * 0.88;
      if (rotorGroup) {
        rotorGroup.position.set(xjVis, yjVis, 0);
        if (rotorMode !== "cut") rotorGroup.rotation.z = state.phase;
      }

      // Live pad tilting from 1-D hydrodynamic moment balance M_k(delta_k) = 0,
      // scaled with exact geometric similarity (clearVis / rPiv) * (R_piv / C_b) * delta_k
      if (padPivotGroups.length && state.tiltDimless) {
        padPivotGroups.forEach(({ group, padIdx, rPiv }) => {
          const td = state.tiltDimless[padIdx] || 0;
          const tilt3D = Math.max(-0.22, Math.min(0.22, (clearVis / rPiv) * td * 0.85));
          group.rotation.z = tilt3D;
        });
      }

      // Live hydrodynamic pressure colors on oil-film sleeve
      if (filmGeom && lib) {
        const { THREE } = lib;
        const pColor = new THREE.Color(themeToken("--plot-orange", "#f28e2b"));
        const cColor = new THREE.Color(themeToken("--plot-cyan", "#76b7b2"));
        const bColor = new THREE.Color(themeToken("--plot-blue", "#4e79a7"));
        const posAttr = filmGeom.attributes.position;
        const colAttr = filmGeom.attributes.color;
        const nSeg = 72;
        const nAx = 12;
        const tmp = new THREE.Color();
        const thMin = Math.atan2(ey, ex); // direction of minimum clearance
        let maxWedge = 1e-6;
        const wProfile = new Float64Array(nSeg + 1);
        for (let ia = 0; ia <= nSeg; ia++) {
          const a = (ia / nSeg) * 2 * Math.PI;
          const dAng = Math.sin(thMin - a);
          const hRel = Math.max(0.22, 1.0 - eccInst * Math.cos(a - thMin));
          const val = dAng > 0 ? dAng / Math.pow(hRel, 2.5) : 0;
          wProfile[ia] = val;
          if (val > maxWedge) maxWedge = val;
        }
        const amp = Math.min(1.0, 0.35 + 1.15 * eccInst);
        for (let iz = 0; iz <= nAx; iz++) {
          const fz = iz / nAx;
          const axialBell = Math.sin(Math.PI * fz); // parabolic axial pressure profile
          for (let ia = 0; ia <= nSeg; ia++) {
            const vi = iz * (nSeg + 1) + ia;
            const pNorm = Math.min(1.0, (wProfile[ia] / maxWedge) * axialBell * amp);
            if (wProfile[ia] > 0.02 * maxWedge) {
              tmp.copy(bColor).lerp(pColor, pNorm);
            } else {
              tmp.copy(cColor);
            }
            colAttr.setXYZ(vi, tmp.r, tmp.g, tmp.b);
          }
        }
        colAttr.needsUpdate = true;
        posAttr.needsUpdate = false;
      }

      if (isVisible) renderer.render(scene, camera);
    }

    function setCameraPreset(preset) {
      if (!camera || !controls) return;
      if (preset === "wedge") {
        camera.position.set(-1.35, 0.42, -1.75);
        controls.target.set(0.15, -0.52, 0.0);
      } else if (preset === "axial") {
        camera.position.set(-0.04, 0.05, -4.35);
        controls.target.set(0, -0.02, 0);
      } else {
        camera.position.set(-4.15, 2.35, -4.25);
        controls.target.set(0.04, -0.04, 0.02);
      }
      controls.update();
      if (isReady && isVisible) renderer.render(scene, camera);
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
        floor.position.y = -1.65;
        floor.receiveShadow = true;
        scene.add(floor);

        outlineMat = new THREE.LineBasicMaterial({
          color: themeToken("--text-strong", "#0b1826"),
          transparent: true,
          opacity: 0.28,
          depthWrite: false,
        });

        rootGroup = new THREE.Group();
        housingGroup = new THREE.Group();
        padGroup = new THREE.Group();
        rotorGroup = new THREE.Group();
        filmGroup = new THREE.Group();
        rootGroup.add(housingGroup, padGroup, filmGroup, rotorGroup);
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
      setBearingType(next) {
        brgType = next;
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

  function initAnatomyExplorer() {
    const stageEl = document.getElementById("ff-3d-stage");
    const statusEl = document.getElementById("ff-3d-status");
    const svg2d = document.getElementById("ff-anatomy-svg");
    const panel3d = document.getElementById("ff-3d-panel");
    const panel2d = document.getElementById("ff-2d-panel");
    if (!stageEl || !svg2d) return;

    const eccEl = document.getElementById("ff-anat-ecc");
    const mpEl = document.getElementById("ff-anat-mp");
    const offEl = document.getElementById("ff-anat-off");
    const playBtn = document.getElementById("ff-anat-play");

    const state = {
      brgType: "tilting_pad",
      view: "3d",
      mode: "steady",
      ecc: 0.34,
      preload: 0.5,
      offset: 0.5,
      phase: 0,
      playing: !prefersReducedMotion,
    };

    const viewer = createBearing3DViewer(stageEl, statusEl);
    if (playBtn) {
      playBtn.setAttribute("aria-pressed", String(!state.playing));
      playBtn.textContent = state.playing ? "Pause" : "Animate";
    }

    function draw2D() {
      svg2d.innerHTML = "";
      const defs = svgEl("defs");
      addArrowDef(defs, "ff-arr-b", "var(--plot-blue)");
      addArrowDef(defs, "ff-arr-o", "var(--plot-orange)");
      addArrowDef(defs, "ff-arr-r", "var(--plot-red)");
      addArrowDef(defs, "ff-arr-m", "var(--text-muted)");
      svg2d.appendChild(defs);

      const cx = 215;
      const cy = 144;
      const rHousing = 114;
      const rPadOut = 96;
      const rPadIn = 80;
      const clearVis = 16;
      const rJournal = rPadIn - clearVis;

      // Outer housing ring
      svg2d.appendChild(
        svgEl("circle", {
          cx,
          cy,
          r: rHousing,
          fill: "var(--surface-sunken)",
          stroke: "var(--border-strong)",
          "stroke-width": 2,
        })
      );
      svg2d.appendChild(
        svgEl("circle", {
          cx,
          cy,
          r: rPadOut + 4,
          fill: "var(--surface-card)",
          stroke: "var(--border-default)",
          "stroke-width": 1.2,
        })
      );

      // Helper for SVG arc path (standard math CCW angle theta from +x, SVG y inverted)
      function sectorPath(r1, r2, a0, a1) {
        const x1 = cx + r2 * Math.cos(a0);
        const y1 = cy - r2 * Math.sin(a0);
        const x2 = cx + r2 * Math.cos(a1);
        const y2 = cy - r2 * Math.sin(a1);
        const x3 = cx + r1 * Math.cos(a1);
        const y3 = cy - r1 * Math.sin(a1);
        const x4 = cx + r1 * Math.cos(a0);
        const y4 = cy - r1 * Math.sin(a0);
        const large = Math.abs(a1 - a0) > Math.PI ? 1 : 0;
        return `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r2} ${r2} 0 ${large} 0 ${x2.toFixed(1)} ${y2.toFixed(1)} L ${x3.toFixed(1)} ${y3.toFixed(1)} A ${r1} ${r1} 0 ${large} 1 ${x4.toFixed(1)} ${y4.toFixed(1)} Z`;
      }

      // Draw pads/lands (for TiltingPad, each pad rocks physically about its pivot dot)
      if (state.brgType === "tilting_pad") {
        const padArc = (60 * Math.PI) / 180;
        const rPiv2D = rPadOut + 2;
        TPB_PIVOT_DEG.forEach((deg, idx) => {
          const piv = (deg * Math.PI) / 180;
          const a0 = piv - state.offset * padArc;
          const a1 = a0 + padArc;
          const loaded = deg === 234 || deg === 306;
          const px = cx + rPiv2D * Math.cos(piv);
          const py = cy - rPiv2D * Math.sin(piv);
          // Positive delta_k (CCW, closing trailing edge) = negative SVG rotate angle (since +y is down)
          const td = state.tiltDimless ? state.tiltDimless[idx] || 0 : 0;
          const tilt2DRad = Math.max(-0.22, Math.min(0.22, 0.72 * (clearVis / rPiv2D) * td));
          const tilt2DDeg = (tilt2DRad * 180) / Math.PI;
          svg2d.appendChild(
            svgEl("path", {
              d: sectorPath(rPadIn, rPadOut, a0, a1),
              fill: loaded ? "var(--surface-tint)" : "var(--surface-sunken)",
              stroke: loaded ? "var(--plot-blue)" : "var(--border-strong)",
              "stroke-width": loaded ? 1.8 : 1.2,
              transform: `rotate(${(-tilt2DDeg).toFixed(2)} ${px.toFixed(1)} ${py.toFixed(1)})`,
            })
          );
          // Stationary pivot pin dot
          svg2d.appendChild(
            svgEl("circle", {
              cx: px.toFixed(1),
              cy: py.toFixed(1),
              r: 3.8,
              fill: "var(--text-strong)",
            })
          );
          const lx = cx + (rHousing + 12) * Math.cos(piv);
          const ly = cy - (rHousing + 12) * Math.sin(piv);
          svg2d.appendChild(
            svgEl(
              "text",
              {
                x: lx.toFixed(1),
                y: (ly + 3.5).toFixed(1),
                "text-anchor": "middle",
                fill: "var(--text-muted)",
                "font-size": 9.5,
                "font-family": "var(--font-mono)",
              },
              `P${idx}`
            )
          );
        });
      } else if (state.brgType === "plain") {
        const g = (6 * Math.PI) / 180;
        svg2d.appendChild(
          svgEl("path", {
            d: sectorPath(rPadIn, rPadOut, g, Math.PI - g),
            fill: "var(--surface-sunken)",
            stroke: "var(--border-strong)",
            "stroke-width": 1.3,
          })
        );
        svg2d.appendChild(
          svgEl("path", {
            d: sectorPath(rPadIn, rPadOut, Math.PI + g, 2 * Math.PI - g),
            fill: "var(--surface-tint)",
            stroke: "var(--plot-blue)",
            "stroke-width": 1.8,
          })
        );
      } else {
        const g = (15 * Math.PI) / 180;
        const sh = 6 * (0.4 + state.preload);
        const upper = svgEl("path", {
          d: sectorPath(rPadIn + sh * 0.6, rPadOut, g, Math.PI - g),
          fill: "var(--surface-sunken)",
          stroke: "var(--border-strong)",
          "stroke-width": 1.3,
          transform: `translate(0, ${sh.toFixed(1)})`,
        });
        const lower = svgEl("path", {
          d: sectorPath(rPadIn + sh * 0.6, rPadOut, Math.PI + g, 2 * Math.PI - g),
          fill: "var(--surface-tint)",
          stroke: "var(--plot-blue)",
          "stroke-width": 1.8,
          transform: `translate(0, ${(-sh).toFixed(1)})`,
        });
        svg2d.appendChild(upper);
        svg2d.appendChild(lower);
      }

      // Journal position (shared smooth perturbation orbit around static equilibrium)
      const att = state.brgType === "tilting_pad" ? 0.305 : 0.62;
      const ex0 = state.ecc * Math.sin(att);
      const ey0 = -state.ecc * Math.cos(att);
      const orb = state.mode === "whirl" ? Math.min(0.20, 0.50 * state.ecc, 0.88 - state.ecc) : 0;
      const ex = ex0 + orb * Math.cos(state.phase);
      const ey = ey0 + orb * Math.sin(state.phase);
      const eccInst = Math.min(0.92, Math.hypot(ex, ey));
      const dx = ex * clearVis * 0.90;
      const dy = ey * clearVis * 0.90;
      const jx0 = cx + ex0 * clearVis * 0.90;
      const jy0 = cy - ey0 * clearVis * 0.90;
      const jx = cx + dx;
      const jy = cy - dy;

      // Hydrodynamic pressure lobe ribbon peaking in converging wedge approaching thMin
      const pts = [];
      const nP = 72;
      const thMin = Math.atan2(ey, ex);
      let maxW2 = 1e-6;
      const wArr = new Float64Array(nP + 1);
      for (let i = 0; i <= nP; i++) {
        const a = (i / nP) * 2 * Math.PI;
        const hRel = Math.max(0.22, 1.0 - eccInst * Math.cos(a - thMin));
        const val = Math.max(0, Math.sin(thMin - a)) / Math.pow(hRel, 2.6);
        wArr[i] = val;
        if (val > maxW2) maxW2 = val;
      }
      for (let i = 0; i <= nP; i++) {
        const a = (i / nP) * 2 * Math.PI;
        const pMag = (wArr[i] / maxW2) * (6 + 20 * eccInst);
        const rr = rPadIn - 2 - pMag * 0.48;
        pts.push(`${(cx + rr * Math.cos(a)).toFixed(1)},${(cy - rr * Math.sin(a)).toFixed(1)}`);
      }
      svg2d.appendChild(
        svgEl("polygon", {
          points: pts.join(" "),
          fill: "var(--plot-orange)",
          "fill-opacity": 0.24,
          stroke: "var(--plot-orange)",
          "stroke-width": 1.4,
        })
      );

      // Journal disc
      svg2d.appendChild(
        svgEl("circle", {
          cx: jx.toFixed(1),
          cy: jy.toFixed(1),
          r: rJournal,
          fill: "var(--surface-card)",
          stroke: "var(--text-strong)",
          "stroke-width": 2,
        })
      );

      // Orbit path & static equilibrium center when Whirling Orbit is active
      if (state.mode === "whirl" && orb > 0) {
        svg2d.appendChild(
          svgEl("circle", {
            cx: jx0.toFixed(1),
            cy: jy0.toFixed(1),
            r: (orb * clearVis * 0.90).toFixed(1),
            fill: "none",
            stroke: "var(--plot-purple)",
            "stroke-width": 1.3,
            "stroke-dasharray": "3 2",
          })
        );
        svg2d.appendChild(
          svgEl("circle", {
            cx: jx.toFixed(1),
            cy: jy.toFixed(1),
            r: 2.6,
            fill: "var(--plot-purple)",
          })
        );
      }

      // Coordinate axes (+x right, +y up) from bearing center
      svg2d.appendChild(
        svgEl("line", {
          x1: cx - 22,
          y1: cy,
          x2: cx + 48,
          y2: cy,
          stroke: "var(--text-muted)",
          "stroke-width": 1.1,
          "stroke-dasharray": "3 2",
          "marker-end": "url(#ff-arr-m)",
        })
      );
      svg2d.appendChild(
        svgEl("line", {
          x1: cx,
          y1: cy + 22,
          x2: cx,
          y2: cy - 48,
          stroke: "var(--text-muted)",
          "stroke-width": 1.1,
          "stroke-dasharray": "3 2",
          "marker-end": "url(#ff-arr-m)",
        })
      );
      svg2d.appendChild(
        svgEl("text", { x: cx + 52, y: cy + 4, fill: "var(--text-muted)", "font-size": 10, "font-family": "var(--font-mono)" }, "+x")
      );
      svg2d.appendChild(
        svgEl("text", { x: cx + 5, y: cy - 48, fill: "var(--text-muted)", "font-size": 10, "font-family": "var(--font-mono)" }, "+y")
      );

      // Static gravity load vector W (-y)
      svg2d.appendChild(
        svgEl("line", {
          x1: jx.toFixed(1),
          y1: jy.toFixed(1),
          x2: jx.toFixed(1),
          y2: (jy + 36).toFixed(1),
          stroke: "var(--plot-red)",
          "stroke-width": 2.2,
          "marker-end": "url(#ff-arr-r)",
        })
      );
      svg2d.appendChild(
        svgEl("text", { x: (jx + 6).toFixed(1), y: (jy + 33).toFixed(1), fill: "var(--plot-red)", "font-size": 10, "font-weight": 600, "font-family": "var(--font-mono)" }, "W")
      );

      // CCW rotation arrow inside journal
      svg2d.appendChild(
        svgEl("path", {
          d: `M ${(jx + 22).toFixed(1)} ${(jy - 6).toFixed(1)} A 23 23 0 0 0 ${(jx - 6).toFixed(1)} ${(jy - 22).toFixed(1)}`,
          fill: "none",
          stroke: "var(--plot-blue)",
          "stroke-width": 1.8,
          "marker-end": "url(#ff-arr-b)",
        })
      );
      svg2d.appendChild(
        svgEl("text", { x: (jx + 10).toFixed(1), y: (jy - 20).toFixed(1), fill: "var(--plot-blue)", "font-size": 10, "font-weight": 600, "font-family": "var(--font-mono)" }, "Ω")
      );

      // Right-hand side: Unwrapped film-thickness & pressure profile panel
      const px0 = 408;
      const py0 = 36;
      const pw = 324;
      const ph = 186;
      svg2d.appendChild(
        svgEl("rect", {
          x: px0,
          y: py0,
          width: pw,
          height: ph,
          rx: 4,
          fill: "var(--surface-sunken)",
          stroke: "var(--border-default)",
        })
      );
      svg2d.appendChild(
        svgEl("text", {
          x: px0 + 8,
          y: py0 - 10,
          fill: "var(--text-strong)",
          "font-size": 11,
          "font-weight": 600,
          "font-family": "var(--font-mono)",
        }, "Unwrapped Film h(θ)/C_b & Wedge Pressure")
      );

      // Plot live h(theta)/Cb and converging-wedge pressure p(theta) across 0..360 deg
      const cb = 74.9e-6;
      const cp = cb / Math.max(0.1, 1.0 - state.preload);
      const hPath = [];
      const pPath = [];
      const xj = ex * cb;
      const yj = ey * cb;
      const pRaw = new Float64Array(121);
      let pRawMax = 1e-6;
      for (let i = 0; i <= 120; i++) {
        const rad = ((i / 120) * 360 * Math.PI) / 180;
        const hRel = Math.max(0.22, 1.0 - eccInst * Math.cos(rad - thMin));
        const v = Math.max(0, Math.sin(thMin - rad)) / Math.pow(hRel, 2.6);
        pRaw[i] = v;
        if (v > pRawMax) pRawMax = v;
      }
      const pScale = Math.min(0.95, 0.22 + 1.12 * eccInst);
      for (let i = 0; i <= 120; i++) {
        const deg = (i / 120) * 360;
        const rad = (deg * Math.PI) / 180;
        let hVal = cb - xj * Math.cos(rad) - yj * Math.sin(rad);
        if (state.brgType === "tilting_pad") {
          let bestPad = -1;
          let bestSigned = 999;
          const offDeg = state.offset * 60.0;
          TPB_PIVOT_DEG.forEach((pd, k) => {
            const signed = (((deg - pd + 540) % 360) - 180);
            if (signed >= -offDeg && signed <= 60.0 - offDeg && Math.abs(signed) < Math.abs(bestSigned)) {
              bestSigned = signed;
              bestPad = k;
            }
          });
          if (bestPad >= 0) {
            const dRad = (bestSigned * Math.PI) / 180;
            const td = state.tiltDimless ? state.tiltDimless[bestPad] || 0 : 0;
            hVal = cp - xj * Math.cos(rad) - yj * Math.sin(rad) - (cp - cb) * Math.cos(dRad) - cb * td * Math.sin(dRad);
          }
        } else if (state.brgType === "elliptical") {
          const lobeP = deg < 180 ? Math.PI / 2 : 1.5 * Math.PI;
          hVal = cp - xj * Math.cos(rad) - yj * Math.sin(rad) - (cp - cb) * Math.cos(rad - lobeP);
        }
        const hNorm = Math.max(0.1, Math.min(2.6, hVal / cb));
        const px = px0 + (i / 120) * pw;
        const pyH = py0 + ph - ((hNorm - 0) / 2.8) * (ph - 18) - 8;
        hPath.push(`${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${pyH.toFixed(1)}`);

        const pVal = (pRaw[i] / pRawMax) * pScale;
        const pyP = py0 + ph - pVal * (ph - 26) - 8;
        pPath.push(`${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${pyP.toFixed(1)}`);
      }
      // Nominal Cb reference line (h/Cb = 1)
      const yOne = py0 + ph - (1.0 / 2.8) * (ph - 18) - 8;
      svg2d.appendChild(
        svgEl("line", {
          x1: px0,
          y1: yOne.toFixed(1),
          x2: px0 + pw,
          y2: yOne.toFixed(1),
          stroke: "var(--border-strong)",
          "stroke-dasharray": "4 3",
        })
      );
      svg2d.appendChild(
        svgEl("text", { x: px0 + pw - 4, y: (yOne - 4).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, "h = C_b")
      );
      svg2d.appendChild(
        svgEl("path", { d: hPath.join(" "), fill: "none", stroke: "var(--plot-blue)", "stroke-width": 2 })
      );
      svg2d.appendChild(
        svgEl("path", { d: pPath.join(" "), fill: "none", stroke: "var(--plot-orange)", "stroke-width": 2 })
      );

      // X-axis ticks 0°, 90°, 180°, 270°, 360°
      [0, 90, 180, 270, 360].forEach((deg) => {
        const tx = px0 + (deg / 360) * pw;
        svg2d.appendChild(
          svgEl("text", { x: tx.toFixed(1), y: py0 + ph + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9.5, "font-family": "var(--font-mono)" }, `${deg}°`)
        );
      });
      // Legend below unwrapped chart
      svg2d.appendChild(svgEl("line", { x1: px0 + 6, y1: py0 + ph + 32, x2: px0 + 24, y2: py0 + ph + 32, stroke: "var(--plot-blue)", "stroke-width": 2 }));
      svg2d.appendChild(svgEl("text", { x: px0 + 29, y: py0 + ph + 35, fill: "var(--text-muted)", "font-size": 9.5, "font-family": "var(--font-mono)" }, "Film h(θ)/C_b"));
      svg2d.appendChild(svgEl("line", { x1: px0 + 135, y1: py0 + ph + 32, x2: px0 + 153, y2: py0 + ph + 32, stroke: "var(--plot-orange)", "stroke-width": 2 }));
      svg2d.appendChild(svgEl("text", { x: px0 + 158, y: py0 + ph + 35, fill: "var(--text-muted)", "font-size": 9.5, "font-family": "var(--font-mono)" }, "Wedge pressure p(θ)"));
    }

    function updateStats() {
      const cb = 74.9; // µm (5-pad benchmark)
      const R = 50.8e3; // µm
      const mp = state.brgType === "plain" ? 0.0 : state.preload;
      const cp = cb / Math.max(0.1, 1.0 - mp);
      const hMin = Math.max(4.0, cb * (1.0 - state.ecc) * (state.brgType === "tilting_pad" ? 0.87 : 1.0));
      document.getElementById("ff-anat-ecc-val").textContent = state.ecc.toFixed(2);
      document.getElementById("ff-anat-mp-val").textContent = mp.toFixed(2);
      document.getElementById("ff-anat-off-val").textContent = state.offset.toFixed(2);
      document.getElementById("ff-anat-cp").textContent = `${cp.toFixed(1)} µm (${(cp / cb).toFixed(2)}·C_b)`;
      document.getElementById("ff-anat-hmin").textContent = `${hMin.toFixed(1)} µm`;
      document.getElementById("ff-anat-cbr").textContent = `${((cb / R) * 1e3).toFixed(2)} × 10⁻³`;
      document.getElementById("ff-anat-kin").textContent =
        state.brgType === "tilting_pad"
          ? `5 tilting pads · M_k(δ_k)=0`
          : state.brgType === "plain"
            ? "2 fixed lands (176°)"
            : "2 preloaded lemon lobes";
    }

    function renderAll() {
      const att = state.brgType === "tilting_pad" ? 0.305 : 0.62;
      const ex0 = state.ecc * Math.sin(att);
      const ey0 = -state.ecc * Math.cos(att);
      const orb = state.mode === "whirl" ? Math.min(0.20, 0.50 * state.ecc, 0.88 - state.ecc) : 0;
      const ex = ex0 + orb * Math.cos(state.phase);
      const ey = ey0 + orb * Math.sin(state.phase);
      if (state.brgType === "tilting_pad") {
        const solved = solveTiltingPadTilts1D(ex, ey, state.preload, state.offset);
        state.tilts = solved.tilts;
        state.tiltDimless = solved.tiltDimless;
      } else {
        state.tilts = null;
        state.tiltDimless = null;
      }
      updateStats();
      if (state.view !== "3d") draw2D();
      if (viewer && state.view !== "2d") viewer.updateFrame(state);
    }

    document.querySelectorAll("[data-ff-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-ff-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.view = btn.dataset.ffView;
        panel3d.style.display = state.view === "2d" ? "none" : "block";
        panel2d.style.display = state.view === "3d" ? "none" : "block";
        if (viewer && state.view !== "2d") {
          viewer.resize();
        }
        renderAll(0);
      });
    });

    document.querySelectorAll("[data-ff-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-ff-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.mode = btn.dataset.ffMode;
        renderAll(0);
      });
    });

    document.querySelectorAll("[data-brgtype]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-brgtype]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.brgType = btn.dataset.brgtype;
        if (state.brgType === "plain") {
          state.preload = 0.0;
          mpEl.value = "0.00";
        } else if (state.preload === 0.0) {
          state.preload = 0.5;
          mpEl.value = "0.50";
        }
        if (viewer) viewer.setBearingType(state.brgType);
        renderAll(0);
      });
    });

    document.querySelectorAll("[data-ff3d-rotor]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-ff3d-rotor]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        if (viewer) viewer.setRotorMode(btn.dataset.ff3dRotor);
        renderAll(0);
      });
    });

    document.querySelectorAll("[data-ff3d-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (viewer) viewer.setCameraPreset(btn.dataset.ff3dCam);
      });
    });

    eccEl.addEventListener("input", () => {
      state.ecc = parseFloat(eccEl.value);
      renderAll(0);
    });
    mpEl.addEventListener("input", () => {
      state.preload = parseFloat(mpEl.value);
      renderAll(0);
    });
    offEl.addEventListener("input", () => {
      state.offset = parseFloat(offEl.value);
      renderAll(0);
    });

    let rafId = null;
    let lastTs = null;
    function tick(ts) {
      if (!state.playing) {
        rafId = null;
        lastTs = null;
        return;
      }
      const dt = lastTs === null ? 0.016 : Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      state.phase = (state.phase + dt * 1.8) % (2 * Math.PI);
      renderAll();
      rafId = requestAnimationFrame(tick);
    }

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        state.playing = !state.playing;
        playBtn.setAttribute("aria-pressed", String(!state.playing));
        playBtn.textContent = state.playing ? "Pause" : "Animate";
        if (state.playing && rafId === null) {
          lastTs = null;
          rafId = requestAnimationFrame(tick);
        }
      });
    }

    if (viewer) {
      viewer.ready.then(() => {
        renderAll(0);
        if (state.playing && rafId === null) rafId = requestAnimationFrame(tick);
      });
      viewer.onChange(() => {
        if (!state.playing) renderAll(0);
      });
    }
    renderAll(0);
  }

  // =========================================================================
  // 6. Figure 2 · Interactive Lubricant Viscosity & Datasheet Explorer
  // =========================================================================
  function initLubricantExplorer() {
    const svg = document.getElementById("ff-lube-svg");
    if (!svg) return;

    const nu40El = document.getElementById("ff-oil-nu40");
    const nu100El = document.getElementById("ff-oil-nu100");
    const rho15El = document.getElementById("ff-oil-rho15");
    const tempEl = document.getElementById("ff-oil-temp");

    let activePreset = "ISOVG32";

    function currentOil() {
      if (activePreset && activePreset !== "custom") {
        const p = LUBRICANT_PRESETS[activePreset];
        return p.fromDatasheet ? buildLubricantFromDatasheet(p.nu40, p.nu100, p.rho15) : p;
      }
      const nu40 = parseFloat(nu40El.value);
      const nu100 = Math.min(nu40 * 0.85, parseFloat(nu100El.value));
      const rho15 = parseFloat(rho15El.value);
      return buildLubricantFromDatasheet(nu40, nu100, rho15);
    }

    function draw() {
      const oil = currentOil();
      const laws = fitLubricantLaws(oil);
      const probeC = parseFloat(tempEl.value);
      const probeK = probeC + 273.15;

      const nu40Disp = (oil.mu1 / oil.rho1) * 1e6;
      const rho2 = oil.rho1 * (1.0 - oil.av * (oil.t2 - oil.t1));
      const nu100Disp = (oil.mu2 / rho2) * 1e6;

      document.getElementById("ff-oil-nu40-val").textContent = `${nu40Disp.toFixed(1)} cSt`;
      document.getElementById("ff-oil-nu100-val").textContent = `${nu100Disp.toFixed(2)} cSt`;
      document.getElementById("ff-oil-rho15-val").textContent = `${oil.rho15.toFixed(0)} kg/m³`;
      document.getElementById("ff-oil-temp-val").textContent = `${probeC.toFixed(0)} °C`;

      const muE = laws.muExp(probeK) * 1e3;
      const muW = laws.muWalther(probeK) * 1e3;
      const gapPct = 100.0 * (muE / muW - 1.0);
      document.getElementById("ff-oil-muexp").textContent = `${muE.toFixed(2)} mPa·s`;
      document.getElementById("ff-oil-muwal").textContent = `${muW.toFixed(2)} mPa·s`;
      document.getElementById("ff-oil-gap").textContent = `${gapPct >= 0 ? "+" : ""}${gapPct.toFixed(1)} %`;
      document.getElementById("ff-oil-props").textContent =
        `${oil.rho1.toFixed(1)} · ${oil.cp.toFixed(0)} / ${oil.k.toFixed(3)}`;

      svg.innerHTML = "";
      const tMin = 20;
      const tMax = 120;
      const nPts = 80;
      const ts = [];
      const es = [];
      const ws = [];
      const gs = [];
      for (let i = 0; i <= nPts; i++) {
        const tc = tMin + ((tMax - tMin) * i) / nPts;
        const tk = tc + 273.15;
        const me = laws.muExp(tk) * 1e3;
        const mw = laws.muWalther(tk) * 1e3;
        ts.push(tc);
        es.push(me);
        ws.push(mw);
        gs.push(100.0 * (me / mw - 1.0));
      }

      // Left panel: log10 dynamic viscosity vs T
      const lx0 = 56;
      const ly0 = 28;
      const lw = 314;
      const lh = 178;
      svg.appendChild(svgEl("rect", { x: lx0, y: ly0, width: lw, height: lh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: lx0 + 4, y: ly0 - 9, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Dynamic Viscosity μ(T) [mPa·s, log]"));

      const logMin = Math.floor(Math.log10(Math.min(...es, ...ws) * 0.7));
      const logMax = Math.ceil(Math.log10(Math.max(...es, ...ws) * 1.3));
      const mapLX = (tc) => lx0 + ((tc - tMin) / (tMax - tMin)) * lw;
      const mapLY = (m) => ly0 + lh - ((Math.log10(Math.max(1e-4, m)) - logMin) / Math.max(0.5, logMax - logMin)) * lh;

      for (let p = logMin; p <= logMax; p++) {
        const y = mapLY(Math.pow(10, p));
        svg.appendChild(svgEl("line", { x1: lx0, y1: y.toFixed(1), x2: lx0 + lw, y2: y.toFixed(1), stroke: "var(--grid-line)", "stroke-dasharray": "3 3" }));
        svg.appendChild(svgEl("text", { x: lx0 - 6, y: (y + 3).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, Math.pow(10, p).toString()));
      }
      [20, 40, 60, 80, 100, 120].forEach((tc) => {
        const x = mapLX(tc);
        svg.appendChild(svgEl("text", { x: x.toFixed(1), y: ly0 + lh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${tc}°`));
      });

      const dExp = ts.map((tc, i) => `${i === 0 ? "M" : "L"} ${mapLX(tc).toFixed(1)} ${mapLY(es[i]).toFixed(1)}`).join(" ");
      const dWal = ts.map((tc, i) => `${i === 0 ? "M" : "L"} ${mapLX(tc).toFixed(1)} ${mapLY(ws[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: dExp, fill: "none", stroke: "var(--plot-orange)", "stroke-width": 2.2, "stroke-dasharray": "6 3" }));
      svg.appendChild(svgEl("path", { d: dWal, fill: "none", stroke: "var(--plot-blue)", "stroke-width": 2.4 }));

      // Table reference points T1, T2
      [
        [oil.t1 - 273.15, oil.mu1 * 1e3],
        [oil.t2 - 273.15, oil.mu2 * 1e3],
      ].forEach(([tc, m]) => {
        svg.appendChild(svgEl("circle", { cx: mapLX(tc).toFixed(1), cy: mapLY(m).toFixed(1), r: 4.2, fill: "var(--plot-green)", stroke: "var(--surface-card)", "stroke-width": 1.3 }));
      });
      // Probe cursor line
      const pxL = mapLX(probeC);
      svg.appendChild(svgEl("line", { x1: pxL.toFixed(1), y1: ly0, x2: pxL.toFixed(1), y2: ly0 + lh, stroke: "var(--text-muted)", "stroke-dasharray": "3 2" }));
      svg.appendChild(svgEl("circle", { cx: pxL.toFixed(1), cy: mapLY(muE).toFixed(1), r: 3.8, fill: "var(--plot-orange)" }));
      svg.appendChild(svgEl("circle", { cx: pxL.toFixed(1), cy: mapLY(muW).toFixed(1), r: 3.8, fill: "var(--plot-blue)" }));

      // Legend left
      svg.appendChild(svgEl("line", { x1: lx0 + 4, y1: ly0 + lh + 32, x2: lx0 + 22, y2: ly0 + lh + 32, stroke: "var(--plot-blue)", "stroke-width": 2.4 }));
      svg.appendChild(svgEl("text", { x: lx0 + 27, y: ly0 + lh + 35, fill: "var(--text-muted)", "font-size": 9.5, "font-family": "var(--font-mono)" }, "Walther (ASTM D341)"));
      svg.appendChild(svgEl("line", { x1: lx0 + 166, y1: ly0 + lh + 32, x2: lx0 + 184, y2: ly0 + lh + 32, stroke: "var(--plot-orange)", "stroke-width": 2.2, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("text", { x: lx0 + 189, y: ly0 + lh + 35, fill: "var(--text-muted)", "font-size": 9.5, "font-family": "var(--font-mono)" }, "Exponential"));

      // Right panel: (exp / Walther - 1) %
      const rx0 = 426;
      const ry0 = 28;
      const rw = 314;
      const rh = 178;
      svg.appendChild(svgEl("rect", { x: rx0, y: ry0, width: rw, height: rh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: rx0 + 4, y: ry0 - 9, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Relative Gap (μ_exp / μ_Walther − 1) [%]"));

      const gMin = -45;
      const gMax = 30;
      const mapRX = (tc) => rx0 + ((tc - tMin) / (tMax - tMin)) * rw;
      const mapRY = (g) => ry0 + rh - ((Math.max(gMin, Math.min(gMax, g)) - gMin) / (gMax - gMin)) * rh;

      [-40, -20, 0, 20].forEach((gv) => {
        const y = mapRY(gv);
        svg.appendChild(svgEl("line", { x1: rx0, y1: y.toFixed(1), x2: rx0 + rw, y2: y.toFixed(1), stroke: gv === 0 ? "var(--border-strong)" : "var(--grid-line)", "stroke-dasharray": gv === 0 ? "" : "3 3" }));
        svg.appendChild(svgEl("text", { x: rx0 - 6, y: (y + 3).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, `${gv > 0 ? "+" : ""}${gv}%`));
      });
      [20, 40, 60, 80, 100, 120].forEach((tc) => {
        svg.appendChild(svgEl("text", { x: mapRX(tc).toFixed(1), y: ry0 + rh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${tc}°`));
      });

      // Shaded operating band [40, 100] °C
      const x40 = mapRX(oil.t1 - 273.15);
      const x100 = mapRX(oil.t2 - 273.15);
      svg.appendChild(svgEl("rect", { x: x40.toFixed(1), y: ry0 + 1, width: Math.max(2, x100 - x40).toFixed(1), height: rh - 2, fill: "var(--plot-orange)", "fill-opacity": 0.08 }));
      const dGap = ts.map((tc, i) => `${i === 0 ? "M" : "L"} ${mapRX(tc).toFixed(1)} ${mapRY(gs[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: dGap, fill: "none", stroke: "var(--plot-purple)", "stroke-width": 2.4 }));

      const pxR = mapRX(probeC);
      const pyR = mapRY(gapPct);
      svg.appendChild(svgEl("line", { x1: pxR.toFixed(1), y1: ry0, x2: pxR.toFixed(1), y2: ry0 + rh, stroke: "var(--text-muted)", "stroke-dasharray": "3 2" }));
      svg.appendChild(svgEl("circle", { cx: pxR.toFixed(1), cy: pyR.toFixed(1), r: 4.5, fill: "var(--plot-purple)", stroke: "var(--surface-card)", "stroke-width": 1.4 }));
      svg.appendChild(svgEl("text", { x: rx0 + 8, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.5, "font-family": "var(--font-mono)" }, "Shaded: between table points (exp > Walther)"));
    }

    document.querySelectorAll("[data-oilpreset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activePreset = btn.dataset.oilpreset;
        const p = LUBRICANT_PRESETS[activePreset];
        if (p.fromDatasheet) {
          nu40El.value = p.nu40;
          nu100El.value = p.nu100;
          rho15El.value = p.rho15;
        } else {
          nu40El.value = Math.min(100, Math.max(10, (p.mu1 / p.rho1) * 1e6)).toFixed(1);
          nu100El.value = Math.min(18, Math.max(2.5, (p.mu2 / p.rho1) * 1e6)).toFixed(1);
          rho15El.value = Math.min(920, Math.max(820, p.rho15)).toFixed(0);
        }
        draw();
      });
    });

    [nu40El, nu100El, rho15El].forEach((el) =>
      el.addEventListener("input", () => {
        activePreset = "custom";
        draw();
      })
    );
    tempEl.addEventListener("input", draw);
    draw();
  }

  // =========================================================================
  // 7. Figure 3 · Interactive Turbulence Onset & Reichardt Cross-Film Profile
  // =========================================================================
  function initTurbulenceExplorer() {
    const svg = document.getElementById("ff-turb-svg");
    if (!svg) return;

    const rpmEl = document.getElementById("ff-tb-rpm");
    const cbEl = document.getElementById("ff-tb-cb");
    const mpEl = document.getElementById("ff-tb-mp");

    const state = {
      rule: "num",
      radius: 0.15, // 300 mm diameter default for visible transition
      rpm: 12000,
      cbUm: 250,
      preload: 0.0,
      ecc: 0.45,
      mu: 0.0187, // ISOVG32 around 50 °C
      rho: 874.0,
    };

    function draw() {
      document.getElementById("ff-tb-rpm-val").textContent = `${state.rpm.toFixed(0)} RPM`;
      document.getElementById("ff-tb-cb-val").textContent = `${state.cbUm.toFixed(0)} µm`;
      document.getElementById("ff-tb-mp-val").textContent = state.preload.toFixed(2);

      const res = computeTurbulenceAndCrossFilm({
        rpm: state.rpm,
        radius: state.radius,
        cb: state.cbUm * 1e-6,
        preload: state.preload,
        ecc: state.ecc,
        rho: state.rho,
        mu: state.mu,
        rule: state.rule,
      });

      const regimeLabel = ["Laminar", "Transition", "Turbulent"][res.regime];
      document.getElementById("ff-tb-re").textContent = `${res.reCb.toFixed(0)} / ${res.reMax.toFixed(0)}`;
      document.getElementById("ff-tb-tay").textContent = res.reTaylor.toFixed(0);
      document.getElementById("ff-tb-sturb").textContent = `${regimeLabel} · ${res.sTurb.toFixed(2)}`;
      document.getElementById("ff-tb-gam").textContent = `${res.poiseuilleRatio.toFixed(3)}×`;

      svg.innerHTML = "";

      // Left panel: local Re(theta) across pad vs Re_lower / Re_upper
      const lx0 = 54;
      const ly0 = 28;
      const lw = 316;
      const lh = 176;
      svg.appendChild(svgEl("rect", { x: lx0, y: ly0, width: lw, height: lh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: lx0 + 4, y: ly0 - 9, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Local Film Re(θ) vs. Transition Limits"));

      const yMax = Math.max(res.reUpper * 1.2, res.reMax * 1.18, res.reCb * 1.15, 1200);
      const mapLX = (d) => lx0 + ((d + 30) / 60) * lw;
      const mapLY = (v) => ly0 + lh - (Math.min(yMax, v) / yMax) * lh;

      // Transition band fill
      const yLo = mapLY(res.reLower);
      const yHi = mapLY(res.reUpper);
      svg.appendChild(svgEl("rect", { x: lx0 + 1, y: yHi.toFixed(1), width: lw - 2, height: Math.max(1, yLo - yHi).toFixed(1), fill: "var(--plot-orange)", "fill-opacity": 0.12 }));

      // Horizontal thresholds
      svg.appendChild(svgEl("line", { x1: lx0, y1: yLo.toFixed(1), x2: lx0 + lw, y2: yLo.toFixed(1), stroke: "var(--plot-orange)", "stroke-width": 1.4, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("line", { x1: lx0, y1: yHi.toFixed(1), x2: lx0 + lw, y2: yHi.toFixed(1), stroke: "var(--plot-red)", "stroke-width": 1.4, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("text", { x: lx0 + lw - 4, y: (yLo - 3).toFixed(1), "text-anchor": "end", fill: "var(--plot-orange)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `Re_low = ${res.reLower.toFixed(0)}`));
      svg.appendChild(svgEl("text", { x: lx0 + lw - 4, y: (yHi - 3).toFixed(1), "text-anchor": "end", fill: "var(--plot-red)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `Re_up = ${res.reUpper.toFixed(0)}`));

      // Re_Cb dashed baseline
      const yCb = mapLY(res.reCb);
      svg.appendChild(svgEl("line", { x1: lx0, y1: yCb.toFixed(1), x2: lx0 + lw, y2: yCb.toFixed(1), stroke: "var(--text-subtle)", "stroke-width": 1.2, "stroke-dasharray": "2 3" }));
      svg.appendChild(svgEl("text", { x: lx0 + 6, y: (yCb - 3).toFixed(1), fill: "var(--text-subtle)", "font-size": 8.6, "font-family": "var(--font-mono)" }, `Re_Cb = ${res.reCb.toFixed(0)}`));

      const dRe = res.thDeg.map((d, i) => `${i === 0 ? "M" : "L"} ${mapLX(d).toFixed(1)} ${mapLY(res.reLocal[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: dRe, fill: "none", stroke: "var(--plot-blue)", "stroke-width": 2.4 }));

      [-30, -15, 0, 15, 30].forEach((d) => {
        svg.appendChild(svgEl("text", { x: mapLX(d).toFixed(1), y: ly0 + lh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${d >= 0 ? "+" : ""}${d}°`));
      });
      [0, 0.5, 1.0].forEach((f) => {
        const v = Math.round((yMax * f) / 100) * 100;
        svg.appendChild(svgEl("text", { x: lx0 - 5, y: (mapLY(v) + 3).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, String(v)));
      });
      svg.appendChild(svgEl("text", { x: lx0 + 4, y: ly0 + lh + 33, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Solid: local Re(θ) · Dotted: Re_Cb · Band: transition"));

      // Right panel: cross-film Reichardt mu_eff / mu and Couette velocity u_f / U vs eta = y/h
      const rx0 = 426;
      const ry0 = 28;
      const rw = 314;
      const rh = 176;
      svg.appendChild(svgEl("rect", { x: rx0, y: ry0, width: rw, height: rh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: rx0 + 4, y: ry0 - 9, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Cross-Film μ_eff/μ & Couette u_f/U vs. y/h"));

      const muMax = Math.max(2.0, Math.max(...res.muEffRatio) * 1.15);
      const mapRX = (e) => rx0 + e * rw;
      const mapRYmu = (m) => ry0 + rh - ((m - 0.8) / (muMax - 0.8)) * (rh - 14) - 6;
      const mapRYu = (u) => ry0 + rh - u * (rh - 14) - 6;

      // Laminar Couette straight diagonal
      svg.appendChild(svgEl("line", { x1: mapRX(0).toFixed(1), y1: mapRYu(0).toFixed(1), x2: mapRX(1).toFixed(1), y2: mapRYu(1).toFixed(1), stroke: "var(--border-strong)", "stroke-dasharray": "4 3" }));

      const dMu = res.muEffRatio.map((m, i) => `${i === 0 ? "M" : "L"} ${mapRX(res.eta[i]).toFixed(1)} ${mapRYmu(m).toFixed(1)}`).join(" ");
      const dVel = res.uCouette.map((u, i) => `${i === 0 ? "M" : "L"} ${mapRX(res.eta[i]).toFixed(1)} ${mapRYu(u).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: dMu, fill: "none", stroke: "var(--plot-orange)", "stroke-width": 2.4 }));
      svg.appendChild(svgEl("path", { d: dVel, fill: "none", stroke: "var(--plot-cyan)", "stroke-width": 2.2 }));

      [0, 0.25, 0.5, 0.75, 1.0].forEach((e) => {
        svg.appendChild(svgEl("text", { x: mapRX(e).toFixed(1), y: ry0 + rh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, e.toFixed(2)));
      });
      svg.appendChild(svgEl("text", { x: rx0 - 5, y: ry0 + 12, "text-anchor": "end", fill: "var(--plot-orange)", "font-size": 9, "font-family": "var(--font-mono)" }, `${muMax.toFixed(1)}×`));
      svg.appendChild(svgEl("text", { x: rx0 - 5, y: ry0 + rh - 4, "text-anchor": "end", fill: "var(--plot-orange)", "font-size": 9, "font-family": "var(--font-mono)" }, "1.0×"));

      svg.appendChild(svgEl("line", { x1: rx0 + 4, y1: ry0 + rh + 32, x2: rx0 + 22, y2: ry0 + rh + 32, stroke: "var(--plot-orange)", "stroke-width": 2.4 }));
      svg.appendChild(svgEl("text", { x: rx0 + 27, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "μ_eff/μ (Reichardt)"));
      svg.appendChild(svgEl("line", { x1: rx0 + 162, y1: ry0 + rh + 32, x2: rx0 + 180, y2: ry0 + rh + 32, stroke: "var(--plot-cyan)", "stroke-width": 2.2 }));
      svg.appendChild(svgEl("text", { x: rx0 + 185, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Couette u_f/U"));
    }

    document.querySelectorAll("[data-turb-rule]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-turb-rule]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.rule = btn.dataset.turbRule;
        draw();
      });
    });

    document.querySelectorAll("[data-tpreset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.tpreset;
        if (k === "tpb3000") {
          state.radius = 0.0508;
          state.rpm = 3000;
          state.cbUm = 75;
          state.preload = 0.5;
        } else if (k === "turb300") {
          state.radius = 0.15;
          state.rpm = 12000;
          state.cbUm = 250;
          state.preload = 0.0;
        } else {
          state.radius = 0.12;
          state.rpm = 9000;
          state.cbUm = 180;
          state.preload = 0.6;
        }
        rpmEl.value = state.rpm;
        cbEl.value = state.cbUm;
        mpEl.value = state.preload;
        draw();
      });
    });

    rpmEl.addEventListener("input", () => {
      state.rpm = parseFloat(rpmEl.value);
      draw();
    });
    cbEl.addEventListener("input", () => {
      state.cbUm = parseFloat(cbEl.value);
      draw();
    });
    mpEl.addEventListener("input", () => {
      state.preload = parseFloat(mpEl.value);
      draw();
    });
    draw();
  }

  // =========================================================================
  // 8. Figure 4 · Differential Thin-Film Control Volume (dx × dz × h) Explorer
  // =========================================================================
  function initControlVolumeExplorer() {
    const svg = document.getElementById("ff-cv-svg");
    const bd = document.getElementById("ff-cv-breakdown");
    if (!svg || !bd) return;

    const LAWS = {
      reynolds: {
        title: "1. Mass Continuity → Safar–Szeri Generalized Reynolds",
        cols: [
          {
            label: "Parent Slice Balance (dx × dz × h)",
            eq: "∂q_x/∂x + ∂q_z/∂z + ∂h/∂t = 0",
            note: "Combines Poiseuille pressure flow −h³Γ∇p and Couette drag U G h integrated across the film thickness h(x, z).",
          },
          {
            label: "Zeroth-Order Equilibrium (pressure.py)",
            eq: "∇·(−h³Γ∇p) = −∂(U G h)/∂x",
            note: "Solved pad-by-pad with Q4 finite elements + banded LU clamp (Reynolds) or finite-volume Elrod–Adams LCP (mass_conserving).",
          },
          {
            label: "First-Order Perturbation (coefficients.py)",
            eq: "L[p₁] = Q_x, Q_y, Q_δ, Q_ẋ, Q_ẏ, Q_δ̇",
            note: "Reuses one banded LU factorization per pad across all displacement and squeeze-velocity RHS vectors with cavitated nodes held at p₁ = 0.",
          },
        ],
      },
      energy: {
        title: "2. Film & Pad Energy Balance (Adiabatic vs. Full THD)",
        cols: [
          {
            label: "Parent Energy Balance",
            eq: "ρ c_p (u ∂T/∂x + v ∂T/∂y + w ∂T/∂z) = ∇·(k_eff ∇T) + Φ_visc",
            note: "Viscous shear dissipation Φ_visc = μ_eff [(∂u/∂y)² + (∂w/∂y)²] heats the oil; turbulent Prandtl number Pr_t augments conductivity k_eff.",
          },
          {
            label: "Thermal Models (thermal.py, thd.py)",
            eq: "thermal_type = None | 'adiabatic' | 'full'",
            note: "'adiabatic' solves 2-D (x, z) film temperature; 'full' couples 2-D (x, y) film convection with solid pad conduction and edge convection.",
          },
          {
            label: "Feedback to Viscosity & Deformation",
            eq: "T(x, y) → μ(T) → (Γ, G) & Δh_thermal",
            note: "Updated viscosity feeds back into the inner Reynolds solve; solid pad temperature drives plane-strain thermal crowning in deform.py.",
          },
        ],
      },
      tilt: {
        title: "3. Pad Pivot Moment Balance & Pivot Compliance",
        cols: [
          {
            label: "Pad Rigid-Body Moment about Pivot P",
            eq: "M_k(δ_k) = −∫∫ p (R+t) sin(θ − θ_p) dA − k_rot δ_k = 0",
            note: "Hydrodynamic pressure integrated against the pivot lever arm balances any rotational pivot stiffness k_rot.",
          },
          {
            label: "Brent Tilt Root Search (PadTiltSearch)",
            eq: "|M_k| ≤ 10⁻⁹ M_scale  or  bracket ≤ 10⁻¹⁰ rad",
            note: "Brackets the root from the previous tilt/slope and refines by Brent's method; skips Reynolds solves on flat fully cavitated pads.",
          },
          {
            label: "Dynamic Pad Coordinates (padmatrices.py)",
            eq: "η_k = [δ_k, v_k]ᵀ,  M_ee = [[I_P, c], [c, m]]",
            note: "Unreduced pad tilt and flexible-pivot coordinates are condensed exactly at whirl frequency ω via Schur complement D(s).",
          },
        ],
      },
      equil: {
        title: "4. Journal Static Force Balance & Newton Search",
        cols: [
          {
            label: "Total Film + Groove Force on Journal",
            eq: "F_x = −Σ∫∫ p cos θ_g dA + F_gx,  F_y = −Σ∫∫ p sin θ_g dA + F_gy",
            note: "Integrates nodal pressure over every pad plus inter-pad groove pressure (which cancels only for symmetric pad layouts).",
          },
          {
            label: "Load-Matched Equilibrium (hydrodynamics.py)",
            eq: "K_eff · Δu = F_hydro + F_ext,  |F_net|/|F_ext| < 2×10⁻³",
            note: "Tilting pads condense tilt DOFs statically into K_eff; warm-started speeds take full Newton steps (newton_relax = 1.0).",
          },
          {
            label: "Dynamic Coefficients (BearingElement)",
            eq: "−ΔF(s) = D(s) Δu  →  K(ω), C(ω)",
            note: "Condensed 2×2 matrices populate a 1-D (speed) or 2-D (speed, frequency) PCHIP table consumed by Rotor analyses.",
          },
        ],
      },
    };

    let activeLaw = "reynolds";

    function draw() {
      svg.innerHTML = "";
      const defs = svgEl("defs");
      addArrowDef(defs, "cv-b", "var(--plot-blue)");
      addArrowDef(defs, "cv-o", "var(--plot-orange)");
      addArrowDef(defs, "cv-g", "var(--plot-green)");
      addArrowDef(defs, "cv-r", "var(--plot-red)");
      addArrowDef(defs, "cv-p", "var(--plot-purple)");
      addArrowDef(defs, "cv-c", "var(--plot-cyan)");
      svg.appendChild(defs);

      // Isometric thin-film slab (left half of SVG, x = 40..440)
      // Bottom slab: Stationary / tilting pad solid (y = 0)
      svg.appendChild(
        svgEl("polygon", {
          points: "86,216 322,216 382,174 146,174",
          fill: "var(--surface-sunken)",
          stroke: "var(--border-strong)",
          "stroke-width": 1.6,
        })
      );
      svg.appendChild(
        svgEl("polygon", {
          points: "86,216 322,216 322,240 86,240",
          fill: "var(--surface-tint)",
          stroke: "var(--border-strong)",
          "stroke-width": 1.4,
        })
      );
      svg.appendChild(
        svgEl("polygon", {
          points: "322,216 382,174 382,198 322,240",
          fill: "var(--surface-sunken)",
          stroke: "var(--border-strong)",
          "stroke-width": 1.4,
        })
      );
      svg.appendChild(
        svgEl("text", { x: 204, y: 232, "text-anchor": "middle", fill: "var(--text-strong)", "font-size": 10.5, "font-weight": 600, "font-family": "var(--font-mono)" }, "Bearing Pad (y = 0, u = 0)")
      );

      // Oil film control volume (h(x, z) converging gently left -> right)
      svg.appendChild(
        svgEl("polygon", {
          points: "86,120 322,138 382,96 146,78",
          fill: "var(--plot-blue)",
          "fill-opacity": 0.14,
          stroke: "var(--plot-blue)",
          "stroke-width": 1.6,
        })
      );
      svg.appendChild(
        svgEl("polygon", {
          points: "86,120 322,138 322,216 86,216",
          fill: "var(--plot-cyan)",
          "fill-opacity": 0.12,
          stroke: "var(--plot-blue)",
          "stroke-width": 1.4,
        })
      );
      svg.appendChild(
        svgEl("polygon", {
          points: "322,138 382,96 382,174 322,216",
          fill: "var(--plot-blue)",
          "fill-opacity": 0.08,
          stroke: "var(--plot-blue)",
          "stroke-width": 1.4,
        })
      );

      // Top spinning journal surface (y = h, u = U = Omega*R)
      svg.appendChild(
        svgEl("polygon", {
          points: "86,102 322,120 382,78 146,60",
          fill: "var(--surface-card)",
          stroke: "var(--text-strong)",
          "stroke-width": 1.8,
        })
      );
      svg.appendChild(
        svgEl("line", {
          x1: 155,
          y1: 88,
          x2: 295,
          y2: 99,
          stroke: "var(--plot-blue)",
          "stroke-width": 2.4,
          "marker-end": "url(#cv-b)",
        })
      );
      svg.appendChild(
        svgEl("text", { x: 228, y: 44, "text-anchor": "middle", fill: "var(--text-strong)", "font-size": 10.5, "font-weight": 600, "font-family": "var(--font-mono)" }, "Spinning Journal · U = ΩR (y = h)")
      );

      // Dimension annotations dx, dz, h
      svg.appendChild(svgEl("text", { x: 204, y: 274, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 10, "font-family": "var(--font-mono)" }, "← dx (circumferential) →"));
      svg.appendChild(svgEl("text", { x: 374, y: 224, fill: "var(--text-muted)", "font-size": 10, "font-family": "var(--font-mono)" }, "dz (axial)"));
      svg.appendChild(svgEl("line", { x1: 68, y1: 120, x2: 68, y2: 216, stroke: "var(--text-muted)", "stroke-width": 1.1, "stroke-dasharray": "3 2" }));
      svg.appendChild(svgEl("text", { x: 58, y: 171, "text-anchor": "end", fill: "var(--text-strong)", "font-size": 10.5, "font-weight": 600, "font-family": "var(--font-mono)" }, "h(x,z)"));

      // Right-hand callout panel (dedicated space so arrows never overlap text)
      const cx0 = 446;
      const cy0 = 24;
      const cw = 294;
      const ch = 238;
      svg.appendChild(svgEl("rect", { x: cx0, y: cy0, width: cw, height: ch, rx: 6, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));

      // Law-specific overlays on control volume + right-hand legend/callout
      if (activeLaw === "reynolds") {
        // Couette + Poiseuille flux arrows entering/exiting
        svg.appendChild(svgEl("line", { x1: 52, y1: 168, x2: 112, y2: 168, stroke: "var(--plot-blue)", "stroke-width": 2.4, "marker-end": "url(#cv-b)" }));
        svg.appendChild(svgEl("line", { x1: 296, y1: 176, x2: 356, y2: 176, stroke: "var(--plot-blue)", "stroke-width": 2.4, "marker-end": "url(#cv-b)" }));
        // Side axial Poiseuille leakage arrow along +z
        svg.appendChild(svgEl("line", { x1: 256, y1: 138, x2: 300, y2: 108, stroke: "var(--plot-orange)", "stroke-width": 2.2, "marker-end": "url(#cv-o)" }));
        // Squeeze velocity dh/dt downward
        svg.appendChild(svgEl("line", { x1: 204, y1: 106, x2: 204, y2: 146, stroke: "var(--plot-red)", "stroke-width": 2.2, "marker-end": "url(#cv-r)" }));
        // Cross-film velocity curve inside front face
        svg.appendChild(svgEl("path", { d: "M 164,216 C 186,192 204,162 216,130", fill: "none", stroke: "var(--plot-cyan)", "stroke-width": 2.2 }));

        const lines = [
          ["Active Fluxes · Generalized Reynolds", "var(--text-strong)", 11, true],
          ["• Blue: q_x = U G h − h³Γ ∂p/∂x", "var(--plot-blue)", 9.8, false],
          ["• Orange: axial leakage q_z = −h³Γ ∂p/∂z", "var(--plot-orange)", 9.8, false],
          ["• Red: squeeze term ∂h/∂t (damping)", "var(--plot-red)", 9.8, false],
          ["• Cyan: cross-film profile u_f(η) via μ_eff(y)", "var(--plot-cyan)", 9.8, false],
          ["", "", 0, false],
          ["Laminar isoviscous limit:", "var(--text-strong)", 10, true],
          ["  G = 1/2,   −h³Γ = h³ / (12 μ)", "var(--text-muted)", 9.6, false],
          ["", "", 0, false],
          ["Cavitation switch:", "var(--text-strong)", 10, true],
          ["  'reynolds' → clamp p ≥ p_cav in LU", "var(--text-muted)", 9.5, false],
          ["  'mass_conserving' → Elrod–Adams (p, θ)", "var(--text-muted)", 9.5, false],
        ];
        let yy = cy0 + 24;
        lines.forEach(([txt, fill, fs, bold]) => {
          if (!txt) {
            yy += 8;
            return;
          }
          svg.appendChild(svgEl("text", { x: cx0 + 14, y: yy, fill, "font-size": fs, "font-weight": bold ? 600 : 400, "font-family": "var(--font-mono)" }, txt));
          yy += 18;
        });
      } else if (activeLaw === "energy") {
        // Viscous shear heat source glow inside film
        svg.appendChild(svgEl("ellipse", { cx: 204, cy: 170, rx: 66, ry: 21, fill: "var(--plot-orange)", "fill-opacity": 0.24, stroke: "var(--plot-orange)", "stroke-dasharray": "4 2" }));
        svg.appendChild(svgEl("text", { x: 204, y: 166, "text-anchor": "middle", fill: "var(--plot-orange)", "font-size": 10.5, "font-weight": 700, "font-family": "var(--font-mono)" }, "Φ_visc"));
        svg.appendChild(svgEl("text", { x: 204, y: 180, "text-anchor": "middle", fill: "var(--plot-orange)", "font-size": 9.2, "font-weight": 600, "font-family": "var(--font-mono)" }, "μ_eff (∂u/∂y)²"));
        // Heat conduction downward into pad top surface (stops cleanly above pad label)
        svg.appendChild(svgEl("line", { x1: 168, y1: 193, x2: 168, y2: 215, stroke: "var(--plot-red)", "stroke-width": 2.2, "marker-end": "url(#cv-r)" }));
        svg.appendChild(svgEl("line", { x1: 242, y1: 193, x2: 242, y2: 215, stroke: "var(--plot-red)", "stroke-width": 2.2, "marker-end": "url(#cv-r)" }));
        // Hot oil advection left -> right
        svg.appendChild(svgEl("line", { x1: 90, y1: 170, x2: 132, y2: 170, stroke: "var(--plot-purple)", "stroke-width": 2.2, "marker-end": "url(#cv-p)" }));
        svg.appendChild(svgEl("line", { x1: 276, y1: 172, x2: 336, y2: 172, stroke: "var(--plot-purple)", "stroke-width": 2.2, "marker-end": "url(#cv-p)" }));

        const lines = [
          ["Active Heat Paths · Energy Balance", "var(--text-strong)", 11, true],
          ["• Orange: shear dissipation Φ_visc", "var(--plot-orange)", 9.8, false],
          ["• Purple: convection ρ c_p u ∂T/∂x", "var(--plot-purple)", 9.8, false],
          ["• Red: pad conduction −k_pad ∇²T = 0", "var(--plot-red)", 9.8, false],
          ["", "", 0, false],
          ["Three thermal modes (thermal_type):", "var(--text-strong)", 10, true],
          ["  None       → isoviscous (T = T_sup)", "var(--text-muted)", 9.5, false],
          ["  'adiabatic'→ 2-D (x,z) film energy", "var(--text-muted)", 9.5, false],
          ["  'full'     → 2-D (x,y) film + pad solid", "var(--text-muted)", 9.5, false],
          ["", "", 0, false],
          ["Mass-conserving film scales Φ_visc by θ.", "var(--text-subtle)", 9.3, false],
        ];
        let yy = cy0 + 24;
        lines.forEach(([txt, fill, fs, bold]) => {
          if (!txt) {
            yy += 8;
            return;
          }
          svg.appendChild(svgEl("text", { x: cx0 + 14, y: yy, fill, "font-size": fs, "font-weight": bold ? 600 : 400, "font-family": "var(--font-mono)" }, txt));
          yy += 18;
        });
      } else if (activeLaw === "tilt") {
        // Pressure arrows pushing downward on pad surface
        [130, 178, 226, 274].forEach((xx, idx) => {
          const len = [26, 42, 46, 24][idx];
          svg.appendChild(svgEl("line", { x1: xx, y1: 214 - len, x2: xx, y2: 212, stroke: "var(--plot-orange)", "stroke-width": 2.2, "marker-end": "url(#cv-o)" }));
        });
        // Pivot fulcrum triangle under pad (clear of bottom dx label)
        svg.appendChild(svgEl("polygon", { points: "204,240 194,255 214,255", fill: "var(--plot-green)", stroke: "var(--text-strong)", "stroke-width": 1.3 }));
        // Curved moment arrow M_k around pivot
        svg.appendChild(svgEl("path", { d: "M 178,250 A 26 14 0 0 1 230,250", fill: "none", stroke: "var(--plot-purple)", "stroke-width": 2.2, "marker-end": "url(#cv-p)" }));

        const lines = [
          ["Pad Tilt & Pivot Mechanics", "var(--text-strong)", 11, true],
          ["• Orange: film pressure load p(x, z)", "var(--plot-orange)", 9.8, false],
          ["• Green: pivot support (rigid or k_pivot)", "var(--plot-green)", 9.8, false],
          ["• Purple: pivot moment M_k(δ_k) = 0", "var(--plot-purple)", 9.8, false],
          ["", "", 0, false],
          ["PadTiltSearch (hydrodynamics.py):", "var(--text-strong)", 10, true],
          ["  |M_k| ≤ 10⁻⁹ M_scale or width ≤ 10⁻¹⁰ rad", "var(--text-muted)", 9.4, false],
          ["  Closed film rejected at h ≤ 10⁻⁹ C_b", "var(--text-muted)", 9.4, false],
          ["", "", 0, false],
          ["Dynamic pad coordinates [δ_k, v_k]:", "var(--text-strong)", 10, true],
          ["  Condensed at whirl ω in PadMatrices", "var(--text-muted)", 9.5, false],
        ];
        let yy = cy0 + 24;
        lines.forEach(([txt, fill, fs, bold]) => {
          if (!txt) {
            yy += 8;
            return;
          }
          svg.appendChild(svgEl("text", { x: cx0 + 14, y: yy, fill, "font-size": fs, "font-weight": bold ? 600 : 400, "font-family": "var(--font-mono)" }, txt));
          yy += 18;
        });
      } else {
        // Hydrodynamic reaction upward vs external load downward on journal
        svg.appendChild(svgEl("line", { x1: 204, y1: 172, x2: 204, y2: 112, stroke: "var(--plot-green)", "stroke-width": 2.8, "marker-end": "url(#cv-g)" }));
        svg.appendChild(svgEl("line", { x1: 248, y1: 68, x2: 248, y2: 112, stroke: "var(--plot-red)", "stroke-width": 2.8, "marker-end": "url(#cv-r)" }));
        svg.appendChild(svgEl("text", { x: 196, y: 150, "text-anchor": "end", fill: "var(--plot-green)", "font-size": 10.5, "font-weight": 700, "font-family": "var(--font-mono)" }, "F_hydro"));
        svg.appendChild(svgEl("text", { x: 256, y: 82, fill: "var(--plot-red)", "font-size": 10.5, "font-weight": 700, "font-family": "var(--font-mono)" }, "F_ext"));

        const lines = [
          ["Journal Static Load Equilibrium", "var(--text-strong)", 11, true],
          ["• Green: film + groove reaction F_hydro", "var(--plot-green)", 9.8, false],
          ["• Red: applied load F_ext = (F_x, F_y − W)", "var(--plot-red)", 9.8, false],
          ["", "", 0, false],
          ["Newton update (hydrodynamics.py):", "var(--text-strong)", 10, true],
          ["  K_eff · [Δx_j, Δy_j]ᵀ = F_hydro + F_ext", "var(--text-muted)", 9.4, false],
          ["  Stops when |F_net| / |F_ext| < 2×10⁻³", "var(--text-muted)", 9.4, false],
          ["", "", 0, false],
          ["Starved mass-conserving safeguard:", "var(--text-strong)", 10, true],
          ["  Backtracking step halving + 10⁻³× tol", "var(--text-muted)", 9.4, false],
          ["  inside inlet film-fraction loop.", "var(--text-muted)", 9.4, false],
        ];
        let yy = cy0 + 24;
        lines.forEach(([txt, fill, fs, bold]) => {
          if (!txt) {
            yy += 8;
            return;
          }
          svg.appendChild(svgEl("text", { x: cx0 + 14, y: yy, fill, "font-size": fs, "font-weight": bold ? 600 : 400, "font-family": "var(--font-mono)" }, txt));
          yy += 18;
        });
      }

      // Render 3-column breakdown below SVG
      const law = LAWS[activeLaw];
      bd.innerHTML = law.cols
        .map(
          (col) => `
          <div class="cv-col">
            <div class="cv-col-label">${col.label}</div>
            <div class="cv-col-eq">${col.eq}</div>
            <div class="cv-col-note">${col.note}</div>
          </div>`
        )
        .join("");
    }

    document.querySelectorAll("[data-cv-law]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-cv-law]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeLaw = btn.dataset.cvLaw;
        draw();
      });
    });

    draw();
  }

  // =========================================================================
  // 9. Figure 5 · Interactive Cavitation Sandbox (1-D Live + 2-D Precomputed)
  // =========================================================================
  function initCavitationExplorer() {
    const svg = document.getElementById("ff-cav-svg");
    const ctrl1d = document.getElementById("ff-cav-1d-controls");
    if (!svg) return;

    const epsEl = document.getElementById("ff-cav-eps");
    const thinEl = document.getElementById("ff-cav-thin");
    const pcavEl = document.getElementById("ff-cav-pcav");

    let mode = "1d";

    function draw1D() {
      const eps = parseFloat(epsEl.value);
      const thIn = parseFloat(thinEl.value);
      const pCav = parseFloat(pcavEl.value);

      document.getElementById("ff-cav-eps-val").textContent = eps.toFixed(2);
      document.getElementById("ff-cav-thin-val").textContent = thIn.toFixed(2);
      document.getElementById("ff-cav-pcav-val").textContent = pCav.toFixed(2);

      const sol = solveElrodAdams1D(eps, thIn, pCav, 61);
      const pMaxEA = Math.max(...sol.p);
      const pMaxRey = Math.max(...sol.pRey);
      const thMin = Math.min(...sol.theta);

      // Identify reformation and rupture x positions
      let reformIdx = -1;
      let ruptIdx = -1;
      for (let i = 1; i < sol.x.length - 1; i++) {
        if (reformIdx < 0 && !sol.cavitated[i] && sol.p[i] > pCav + 1e-4) reformIdx = i;
        if (reformIdx >= 0 && ruptIdx < 0 && sol.cavitated[i]) ruptIdx = i;
      }

      document.getElementById("ff-cav-pmax").textContent = `${pMaxEA.toFixed(3)} (Rey ${pMaxRey.toFixed(3)})`;
      document.getElementById("ff-cav-th").textContent = `${thMin.toFixed(3)} – 1.000`;
      document.getElementById("ff-cav-mb").textContent = `${sol.iters} iters · ${sol.massBalance.toExponential(1)}`;
      document.getElementById("ff-cav-zone").textContent =
        reformIdx >= 0
          ? `Full: x=${sol.x[reformIdx].toFixed(2)} → ${ruptIdx >= 0 ? sol.x[ruptIdx].toFixed(2) : "1.00"}`
          : "Fully cavitated";

      svg.innerHTML = "";

      // Left panel: Pressure p(x) (Elrod-Adams solid vs Reynolds dashed)
      const lx0 = 52;
      const ly0 = 28;
      const lw = 318;
      const lh = 190;
      svg.appendChild(svgEl("rect", { x: lx0, y: ly0, width: lw, height: lh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: lx0 + 4, y: ly0 - 9, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Gauge Pressure p(x) · Elrod–Adams vs. Reynolds"));

      const pLo = Math.min(-0.22, pCav - 0.05);
      const pHi = Math.max(pMaxEA, pMaxRey, 0.5) * 1.15;
      const mapLX = (xv) => lx0 + xv * lw;
      const mapLY = (pv) => ly0 + lh - ((pv - pLo) / (pHi - pLo)) * lh;

      // Shade cavitated zones
      for (let i = 1; i < sol.x.length - 1; i++) {
        if (sol.cavitated[i]) {
          const xL = mapLX(sol.x[i] - 0.5 / 60);
          const wS = lw / 60;
          svg.appendChild(svgEl("rect", { x: xL.toFixed(1), y: ly0 + 1, width: (wS + 0.5).toFixed(1), height: lh - 2, fill: "var(--plot-cyan)", "fill-opacity": 0.14 }));
        }
      }

      // p = p_cav line
      const yCav = mapLY(pCav);
      svg.appendChild(svgEl("line", { x1: lx0, y1: yCav.toFixed(1), x2: lx0 + lw, y2: yCav.toFixed(1), stroke: "var(--plot-red)", "stroke-dasharray": "4 3" }));
      svg.appendChild(svgEl("text", { x: lx0 + lw - 4, y: (yCav - 3).toFixed(1), "text-anchor": "end", fill: "var(--plot-red)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `p_cav = ${pCav.toFixed(2)}`));

      const dRey = sol.x.map((xv, i) => `${i === 0 ? "M" : "L"} ${mapLX(xv).toFixed(1)} ${mapLY(sol.pRey[i]).toFixed(1)}`).join(" ");
      const dEA = sol.x.map((xv, i) => `${i === 0 ? "M" : "L"} ${mapLX(xv).toFixed(1)} ${mapLY(sol.p[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: dRey, fill: "none", stroke: "var(--plot-orange)", "stroke-width": 2, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("path", { d: dEA, fill: "none", stroke: "var(--plot-blue)", "stroke-width": 2.5 }));

      [0, 0.25, 0.5, 0.75, 1.0].forEach((xv) => {
        svg.appendChild(svgEl("text", { x: mapLX(xv).toFixed(1), y: ly0 + lh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, xv.toFixed(2)));
      });
      svg.appendChild(svgEl("text", { x: lx0 - 5, y: ly0 + 10, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, pHi.toFixed(1)));
      svg.appendChild(svgEl("text", { x: lx0 - 5, y: mapLY(0).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, "0.0"));

      svg.appendChild(svgEl("line", { x1: lx0 + 4, y1: ly0 + lh + 32, x2: lx0 + 22, y2: ly0 + lh + 32, stroke: "var(--plot-blue)", "stroke-width": 2.5 }));
      svg.appendChild(svgEl("text", { x: lx0 + 27, y: ly0 + lh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Elrod–Adams p(x)"));
      svg.appendChild(svgEl("line", { x1: lx0 + 146, y1: ly0 + lh + 32, x2: lx0 + 164, y2: ly0 + lh + 32, stroke: "var(--plot-orange)", "stroke-width": 2, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("text", { x: lx0 + 169, y: ly0 + lh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Reynolds (flooded)"));

      // Right panel: Film fraction theta(x) and film thickness h(x)
      const rx0 = 426;
      const ry0 = 28;
      const rw = 314;
      const rh = 190;
      svg.appendChild(svgEl("rect", { x: rx0, y: ry0, width: rw, height: rh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: rx0 + 4, y: ry0 - 9, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Film Fraction θ(x) & Clearance h(x)"));

      const mapRX = (xv) => rx0 + xv * rw;
      const mapRYth = (tv) => ry0 + rh - (Math.max(0, Math.min(1.1, tv)) / 1.15) * rh;
      const mapRYh = (hv) => ry0 + rh - (hv / 2.2) * rh;

      const yFull = mapRYth(1.0);
      svg.appendChild(svgEl("line", { x1: rx0, y1: yFull.toFixed(1), x2: rx0 + rw, y2: yFull.toFixed(1), stroke: "var(--border-strong)", "stroke-dasharray": "3 3" }));

      const dH = sol.x.map((xv, i) => `${i === 0 ? "M" : "L"} ${mapRX(xv).toFixed(1)} ${mapRYh(sol.h[i]).toFixed(1)}`).join(" ");
      const dTh = sol.x.map((xv, i) => `${i === 0 ? "M" : "L"} ${mapRX(xv).toFixed(1)} ${mapRYth(sol.theta[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: dH, fill: "none", stroke: "var(--text-subtle)", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
      svg.appendChild(svgEl("path", { d: dTh, fill: "none", stroke: "var(--plot-cyan)", "stroke-width": 2.6 }));

      [0, 0.25, 0.5, 0.75, 1.0].forEach((xv) => {
        svg.appendChild(svgEl("text", { x: mapRX(xv).toFixed(1), y: ry0 + rh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, xv.toFixed(2)));
      });
      [0, 0.5, 1.0].forEach((tv) => {
        svg.appendChild(svgEl("text", { x: rx0 - 5, y: (mapRYth(tv) + 3).toFixed(1), "text-anchor": "end", fill: "var(--plot-cyan)", "font-size": 9, "font-family": "var(--font-mono)" }, tv.toFixed(1)));
      });

      svg.appendChild(svgEl("line", { x1: rx0 + 4, y1: ry0 + rh + 32, x2: rx0 + 22, y2: ry0 + rh + 32, stroke: "var(--plot-cyan)", "stroke-width": 2.6 }));
      svg.appendChild(svgEl("text", { x: rx0 + 27, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Film fraction θ(x)"));
      svg.appendChild(svgEl("line", { x1: rx0 + 158, y1: ry0 + rh + 32, x2: rx0 + 176, y2: ry0 + rh + 32, stroke: "var(--text-subtle)", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
      svg.appendChild(svgEl("text", { x: rx0 + 181, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Gap h(x)"));
    }

    function draw2D(key) {
      const data = JOURNAL_2D[key];
      document.getElementById("ff-cav-pmax").textContent = data.stats.pMax;
      document.getElementById("ff-cav-th").textContent = data.stats.thRange;
      document.getElementById("ff-cav-mb").textContent = data.stats.mb;
      document.getElementById("ff-cav-zone").textContent = data.stats.zone;

      svg.innerHTML = "";

      // Left panel: Center-plane pressure p(theta) [MPa] across 0..360°
      const lx0 = 52;
      const ly0 = 28;
      const lw = 318;
      const lh = 190;
      svg.appendChild(svgEl("rect", { x: lx0, y: ly0, width: lw, height: lh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: lx0 + 4, y: ly0 - 9, fill: "var(--text-strong)", "font-size": 10.6, "font-weight": 600, "font-family": "var(--font-mono)" }, "Center-Plane Pressure p(θ) [MPa]"));

      const pMax = key === "starv" ? 4.0 : 3.0;
      const mapLX = (deg) => lx0 + (deg / 360) * lw;
      const mapLY = (pv) => ly0 + lh - (pv / pMax) * (lh - 12) - 4;

      // Vertical groove separator at 180°
      svg.appendChild(svgEl("line", { x1: mapLX(180).toFixed(1), y1: ly0, x2: mapLX(180).toFixed(1), y2: ly0 + lh, stroke: "var(--border-strong)", "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: mapLX(90).toFixed(1), y: ly0 + 16, "text-anchor": "middle", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, "Pad 1 (unloaded)"));
      svg.appendChild(svgEl("text", { x: mapLX(270).toFixed(1), y: ly0 + 16, "text-anchor": "middle", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, "Pad 2 (loaded)"));

      [0, 1].forEach((pIdx) => {
        const pr = data.rey[pIdx];
        const pm = data.mc[pIdx];
        const dR = pr.th.map((t, i) => `${i === 0 ? "M" : "L"} ${mapLX(t).toFixed(1)} ${mapLY(pr.p[i]).toFixed(1)}`).join(" ");
        const dM = pm.th.map((t, i) => `${i === 0 ? "M" : "L"} ${mapLX(t).toFixed(1)} ${mapLY(pm.p[i]).toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("path", { d: dR, fill: "none", stroke: "var(--plot-orange)", "stroke-width": 2, "stroke-dasharray": "5 3" }));
        svg.appendChild(svgEl("path", { d: dM, fill: "none", stroke: "var(--plot-blue)", "stroke-width": 2.4 }));
      });
      [0, 90, 180, 270, 360].forEach((d) => {
        svg.appendChild(svgEl("text", { x: mapLX(d).toFixed(1), y: ly0 + lh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${d}°`));
      });
      [0, 1, 2, 3, 4].filter((v) => v <= pMax).forEach((v) => {
        svg.appendChild(svgEl("text", { x: lx0 - 5, y: (mapLY(v) + 3).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, `${v}`));
      });
      svg.appendChild(svgEl("line", { x1: lx0 + 4, y1: ly0 + lh + 32, x2: lx0 + 22, y2: ly0 + lh + 32, stroke: "var(--plot-blue)", "stroke-width": 2.4 }));
      svg.appendChild(svgEl("text", { x: lx0 + 27, y: ly0 + lh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "mass_conserving"));
      svg.appendChild(svgEl("line", { x1: lx0 + 142, y1: ly0 + lh + 32, x2: lx0 + 160, y2: ly0 + lh + 32, stroke: "var(--plot-orange)", "stroke-width": 2, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("text", { x: lx0 + 165, y: ly0 + lh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "reynolds (default)"));

      // Right panel: Center-plane film fraction theta(theta)
      const rx0 = 426;
      const ry0 = 28;
      const rw = 314;
      const rh = 190;
      svg.appendChild(svgEl("rect", { x: rx0, y: ry0, width: rw, height: rh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: rx0 + 4, y: ry0 - 9, fill: "var(--text-strong)", "font-size": 10.6, "font-weight": 600, "font-family": "var(--font-mono)" }, "Elrod–Adams Film Fraction θ(θ) [—]"));

      const mapRX = (deg) => rx0 + (deg / 360) * rw;
      const mapRY = (tv) => ry0 + rh - (tv / 1.1) * (rh - 12) - 4;
      svg.appendChild(svgEl("line", { x1: mapRX(180).toFixed(1), y1: ry0, x2: mapRX(180).toFixed(1), y2: ry0 + rh, stroke: "var(--border-strong)", "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("line", { x1: rx0, y1: mapRY(1.0).toFixed(1), x2: rx0 + rw, y2: mapRY(1.0).toFixed(1), stroke: "var(--border-strong)", "stroke-dasharray": "3 3" }));

      [0, 1].forEach((pIdx) => {
        const pm = data.mc[pIdx];
        const col = pIdx === 0 ? "var(--plot-cyan)" : "var(--plot-blue)";
        const dF = pm.th.map((t, i) => `${i === 0 ? "M" : "L"} ${mapRX(t).toFixed(1)} ${mapRY(pm.ff[i]).toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("path", { d: dF, fill: "none", stroke: col, "stroke-width": 2.5 }));
      });
      [0, 90, 180, 270, 360].forEach((d) => {
        svg.appendChild(svgEl("text", { x: mapRX(d).toFixed(1), y: ry0 + rh + 14, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${d}°`));
      });
      [0, 0.5, 1.0].forEach((v) => {
        svg.appendChild(svgEl("text", { x: rx0 - 5, y: (mapRY(v) + 3).toFixed(1), "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 9, "font-family": "var(--font-mono)" }, v.toFixed(1)));
      });
      svg.appendChild(svgEl("line", { x1: rx0 + 4, y1: ry0 + rh + 32, x2: rx0 + 22, y2: ry0 + rh + 32, stroke: "var(--plot-cyan)", "stroke-width": 2.5 }));
      svg.appendChild(svgEl("text", { x: rx0 + 27, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Pad 1 (cavitated)"));
      svg.appendChild(svgEl("line", { x1: rx0 + 152, y1: ry0 + rh + 32, x2: rx0 + 170, y2: ry0 + rh + 32, stroke: "var(--plot-blue)", "stroke-width": 2.5 }));
      svg.appendChild(svgEl("text", { x: rx0 + 175, y: ry0 + rh + 35, fill: "var(--text-muted)", "font-size": 9.2, "font-family": "var(--font-mono)" }, "Pad 2 (loaded)"));
    }

    function render() {
      if (ctrl1d) ctrl1d.style.display = mode === "1d" ? "block" : "none";
      if (mode === "1d") draw1D();
      else if (mode === "2d_flood") draw2D("flood");
      else draw2D("starv");
    }

    document.querySelectorAll("[data-cav-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-cav-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        mode = btn.dataset.cavMode;
        render();
      });
    });

    document.querySelectorAll("[data-cpreset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.cpreset;
        if (k === "flooded") {
          epsEl.value = "0.65";
          thinEl.value = "1.00";
          pcavEl.value = "0.00";
        } else if (k === "starved") {
          epsEl.value = "0.65";
          thinEl.value = "0.24";
          pcavEl.value = "0.00";
        } else if (k === "severe") {
          epsEl.value = "0.65";
          thinEl.value = "0.22";
          pcavEl.value = "0.00";
        } else {
          epsEl.value = "0.65";
          thinEl.value = "0.26";
          pcavEl.value = "-0.10";
        }
        render();
      });
    });

    [epsEl, thinEl, pcavEl].forEach((el) => el.addEventListener("input", render));
    render();
  }

  // =========================================================================
  // 10. Figure 6 · Interactive Nested Solver Loop Stack & Warm-Start Explorer
  // =========================================================================
  function initLoopsExplorer() {
    const svg = document.getElementById("ff-loops-svg");
    if (!svg) return;

    const nEl = document.getElementById("ff-sw-n");
    const chkEl = document.getElementById("ff-sw-chk");
    const jobsEl = document.getElementById("ff-sw-jobs");
    const warmEl = document.getElementById("ff-sw-warm");
    const mcEl = document.getElementById("ff-sw-mc");

    let stack = "iso";

    const STACK_LOOPS = {
      iso: new Set(["newton", "tilt", "turbulence", "film_onset"]),
      adiab: new Set(["mixing", "journal_temperature", "viscosity", "newton", "tilt", "turbulence", "film_onset"]),
      full: new Set(["sump", "mixing", "journal_temperature", "viscosity", "newton", "tilt", "turbulence", "film_onset"]),
      tehd: new Set(["sump", "pivot", "elasto", "mixing", "journal_temperature", "viscosity", "newton", "tilt", "turbulence", "film_onset"]),
    };

    const NEST_ORDER = [
      { id: "sump", label: "sump (ΔT < 0.5 K)" },
      { id: "pivot", label: "pivot (RMS Δv/C_b < 0.01)" },
      { id: "elasto", label: "elasto (Δh/C_b < 1e-3)" },
      { id: "mixing", label: "mixing (ΔT_in < 0.25 K)" },
      { id: "journal_temperature", label: "journal_temp (ΔT_j < 0.05 K)" },
      { id: "viscosity", label: "viscosity (RMS ΔT < 5e-3 K)" },
      { id: "film_onset", label: "film_onset / θ_in (0 / 1e-6)" },
      { id: "newton", label: "newton (|F_net|/|F_ext| < 2e-3)" },
      { id: "tilt", label: "tilt (Brent: 1e-9 M_sc / 1e-10 rad)" },
    ];

    function draw() {
      const nSpeeds = parseInt(nEl.value, 10);
      const chunk = parseInt(chkEl.value, 10);
      const jobs = parseInt(jobsEl.value, 10);
      const warm = warmEl.checked;
      const mc = mcEl.checked;

      document.getElementById("ff-sw-n-val").textContent = `${nSpeeds} speeds`;
      document.getElementById("ff-sw-chk-val").textContent = String(chunk);
      document.getElementById("ff-sw-jobs-val").textContent = `${jobs} ${jobs === 1 ? "worker" : "workers"}`;

      const active = new Set(STACK_LOOPS[stack]);
      if (mc) active.add("cavitation");

      const effChunk = warm ? chunk : 1;
      const chains = [];
      for (let i = 0; i < nSpeeds; i += effChunk) {
        const len = Math.min(effChunk, nSpeeds - i);
        chains.push(Array.from({ length: len }, (_, k) => i + k));
      }
      const workersUsed = Math.min(jobs, chains.length);
      const mcCompatible = !mc || stack === "iso" || stack === "adiab";

      document.getElementById("ff-sw-active").textContent = `${active.size} of 11 loops`;
      document.getElementById("ff-sw-chains").textContent = `${chains.length} chains · ${workersUsed} proc`;
      document.getElementById("ff-sw-budget").textContent = "2.0M case / 20k eq.";
      document.getElementById("ff-sw-compat").textContent = mc
        ? mcCompatible
          ? "Supported (tol 1e-13)"
          : "NotImpl. (full+MC)"
        : "Reynolds (all modes)";

      svg.innerHTML = "";

      // Left panel: nested loop stack (clean stepped bars from outer -> inner)
      const lx0 = 14;
      const ly0 = 26;
      const lw = 358;
      svg.appendChild(svgEl("text", { x: lx0 + 4, y: 16, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Nested Loop Stack (Outer → Inner)"));

      NEST_ORDER.forEach((lp, idx) => {
        const on = active.has(lp.id);
        const x = lx0 + idx * 9;
        const y = ly0 + idx * 24;
        const w = lw - idx * 9;
        svg.appendChild(
          svgEl("rect", {
            x,
            y,
            width: w,
            height: 21,
            rx: 4,
            fill: on ? "var(--surface-tint)" : "var(--surface-sunken)",
            stroke: on ? "var(--plot-blue)" : "var(--border-subtle)",
            "stroke-width": on ? 1.4 : 1,
          })
        );
        svg.appendChild(
          svgEl(
            "text",
            {
              x: x + 8,
              y: y + 14,
              fill: on ? "var(--text-strong)" : "var(--text-subtle)",
              "font-size": 9.4,
              "font-weight": on ? 600 : 400,
              "font-family": "var(--font-mono)",
            },
            `${idx + 1}. ${lp.label}`
          )
        );
        svg.appendChild(
          svgEl(
            "text",
            {
              x: x + w - 8,
              y: y + 14,
              "text-anchor": "end",
              fill: on ? "var(--plot-blue)" : "var(--text-subtle)",
              "font-size": 8.5,
              "font-family": "var(--font-mono)",
            },
            on ? "ACTIVE" : "skip"
          )
        );
      });

      // Bottom bar: Film solve kernel (Reynolds Q4 LU vs Elrod-Adams Newton-Schur)
      const by = ly0 + NEST_ORDER.length * 24 + 4;
      svg.appendChild(
        svgEl("rect", {
          x: lx0 + 82,
          y: by,
          width: lw - 82,
          height: 24,
          rx: 4,
          fill: !mcCompatible ? "var(--danger-100)" : mc ? "var(--info-100)" : "var(--warning-100)",
          stroke: !mcCompatible ? "var(--plot-red)" : mc ? "var(--plot-cyan)" : "var(--plot-orange)",
          "stroke-width": 1.6,
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: lx0 + 90,
            y: by + 15.5,
            fill: "var(--text-strong)",
            "font-size": 9.4,
            "font-weight": 600,
            "font-family": "var(--font-mono)",
          },
          !mcCompatible
            ? "GUARD: NotImplementedError (full/deform + MC)"
            : mc
              ? "Kernel: solve_elrod_adams() [tol 1e-13]"
              : "Kernel: press() Q4 banded LU + clamp"
        )
      );

      // Right panel: Warm-start chains distributed across n_jobs workers
      const rx0 = 396;
      const ry0 = 26;
      const rw = 350;
      svg.appendChild(svgEl("text", { x: rx0 + 4, y: 16, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, `sweep_chains() · ${chains.length} Chains on ${workersUsed} Worker(s)`));
      svg.appendChild(svgEl("rect", { x: rx0, y: ry0, width: rw, height: 170, rx: 5, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));

      const rowH = Math.min(26, Math.floor(152 / Math.max(1, Math.min(chains.length, 6))));
      const showChains = chains.slice(0, 6);
      showChains.forEach((chain, ci) => {
        const cy = ry0 + 12 + ci * rowH;
        const wId = ci % workersUsed;
        svg.appendChild(
          svgEl("text", { x: rx0 + 10, y: cy + 13, fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `W${wId + 1} C${ci + 1}:`)
        );
        const startX = rx0 + 62;
        const stepX = Math.min(44, Math.floor((rw - 76) / Math.max(1, chain.length)));
        chain.forEach((sIdx, pos) => {
          const isCold = pos === 0;
          const bx = startX + pos * stepX;
          svg.appendChild(
            svgEl("rect", {
              x: bx,
              y: cy + 1,
              width: Math.max(20, stepX - 6),
              height: Math.max(15, rowH - 7),
              rx: 3,
              fill: isCold ? "var(--warning-100)" : "var(--success-100)",
              stroke: isCold ? "var(--plot-orange)" : "var(--plot-green)",
              "stroke-width": 1.2,
            })
          );
          svg.appendChild(
            svgEl("text", { x: bx + Math.max(20, stepX - 6) / 2, y: cy + Math.max(15, rowH - 7) / 2 + 4, "text-anchor": "middle", fill: "var(--text-strong)", "font-size": 8.5, "font-weight": 600, "font-family": "var(--font-mono)" }, `Ω${sIdx + 1}`)
          );
        });
      });
      if (chains.length > 6) {
        svg.appendChild(svgEl("text", { x: rx0 + rw - 10, y: ry0 + 162, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `+ ${chains.length - 6} more chains…`));
      }

      // Legend & 5-pad benchmark speedup box below chains
      const sy0 = ry0 + 180;
      svg.appendChild(svgEl("rect", { x: rx0, y: sy0, width: rw, height: 64, rx: 5, fill: "var(--surface-card)", stroke: "var(--border-default)" }));
      svg.appendChild(svgEl("text", { x: rx0 + 10, y: sy0 + 17, fill: "var(--text-strong)", "font-size": 9.8, "font-weight": 600, "font-family": "var(--font-mono)" }, "5-Pad TPB Benchmark (3000 → 4000 → 5000 RPM)"));
      const coldCount = chains.length;
      const warmCount = nSpeeds - coldCount;
      const estSolves = coldCount * 245 + warmCount * 67;
      svg.appendChild(svgEl("text", { x: rx0 + 10, y: sy0 + 35, fill: "var(--plot-orange)", "font-size": 9.2, "font-family": "var(--font-mono)" }, `■ Cold starts: ${coldCount} × ~245 Reynolds solves`));
      svg.appendChild(svgEl("text", { x: rx0 + 10, y: sy0 + 51, fill: "var(--plot-green)", "font-size": 9.2, "font-family": "var(--font-mono)" }, `■ Warm starts: ${warmCount} × ~67 solves  (est. total ${estSolves})`));
    }

    document.querySelectorAll("[data-stack]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-stack]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        stack = btn.dataset.stack;
        draw();
      });
    });

    [nEl, chkEl, jobsEl, warmEl, mcEl].forEach((el) => el.addEventListener("input", draw));
    draw();
  }

  // =========================================================================
  // 11. Figure 7 · Interactive Unreduced Pad Matrix Inspector (3×3 & 4×4)
  // =========================================================================
  function initPadMatrixInspector() {
    const grid = document.getElementById("ff-pad-grid");
    const inspector = document.getElementById("ff-pad-inspector");
    if (!grid || !inspector) return;

    let pivotMode = "rigid"; // "rigid" | "flex"
    let kind = "K"; // "K" | "C" | "M"
    let padIdx = 4; // Pad 4 (306°, heavily loaded bottom pad)

    function fmtVal(val, mKind, r, c) {
      if (Math.abs(val) < 1e-12) return "0";
      if (mKind === "K") {
        if (Math.abs(val) >= 1e6) return `${(val / 1e6).toFixed(1)}M`;
        if (Math.abs(val) >= 1e3) return `${(val / 1e3).toFixed(1)}k`;
        return val.toFixed(0);
      }
      if (mKind === "C") {
        if (Math.abs(val) >= 1e3) return `${(val / 1e3).toFixed(1)}k`;
        return val.toFixed(1);
      }
      return val.toExponential(2);
    }

    function cellUnit(mKind, r, c) {
      const rotR = r === 2;
      const rotC = c === 2;
      if (mKind === "K") {
        if (rotR && rotC) return "N·m/rad";
        if (rotR) return "N·m/m = N";
        if (rotC) return "N/rad";
        return "N/m";
      }
      if (mKind === "C") {
        if (rotR && rotC) return "N·m·s/rad";
        if (rotR || rotC) return "N·s";
        return "N·s/m";
      }
      if (rotR && rotC) return "kg·m²";
      if (rotR || rotC) return "kg·m";
      return "kg";
    }

    function cellClass(r, c) {
      if (r < 2 && c < 2) return "nz-xz";
      if (r === 3 || c === 3) return "nz-ax";
      if (r === 2 && c === 2) return "nz-tor";
      return "nz-yz";
    }

    function cellFormula(mKind, r, c, flex) {
      const names = ["x", "y", `δ_${padIdx}`, `v_${padIdx}`];
      const base = `${mKind}[${names[r]}, ${names[c]}]`;
      if (mKind === "M") {
        if (r === 2 && c === 2) return [`I_P = I_O + m r_P² − 2 m r_P r_g cos φ_off`, `Annular-sector moment of inertia about pivot P (padmatrices.py:149).`];
        if (r === 3 && c === 3) return [`m = ρ L β (R_o² − R_i²)/2`, `Annular-sector pad mass translating radially along pivot direction n_${padIdx} (padmatrices.py:145).`];
        if ((r === 2 && c === 3) || (r === 3 && c === 2)) return [`c = m r_g sin φ_off = 0`, `Tilt–translation inertia coupling; identically zero for centered pivots (offset = 0.5).`];
        return ["0", "Journal translational coordinates carry no pad mass in M_k."];
      }
      if (!flex) {
        if (r < 2 && c < 2) return [`${mKind}_uu[${r},${c}]`, `Per-pad journal ${mKind === "K" ? "stiffness" : "damping"} block (${mKind === "K" ? "coefficients.py:953" : "coefficients.py:637"}).`];
        if (r === 2 && c === 2) return [mKind === "K" ? `K_δδ + k_rot` : `C_δδ`, `Direct pad-tilt moment ${mKind === "K" ? "stiffness plus pivot rotational stiffness" : "squeeze damping"} about pivot P.`];
        if (r < 2 && c === 2) return [`${mKind}_${names[r]}δ`, `Journal force per unit pad tilt ${mKind === "K" ? "angle" : "angular velocity"} (block ${mKind}_uη).`];
        return [`${mKind}_δ${names[c]}`, `Pivot moment per unit journal ${mKind === "K" ? "displacement" : "velocity"} (block ${mKind}_ηu).`];
      }
      if (r === 3 && c === 3) {
        return [
          mKind === "K" ? `nᵀ K_uu n + k_pivot` : `nᵀ C_uu n`,
          `Radial pivot-coordinate ${mKind === "K" ? "stiffness (film radial stiffness in parallel with k_pivot = 500 MN/m)" : "damping"} from Tᵀ ${mKind}_film T (padmatrices.py:310–337).`,
        ];
      }
      return [
        `(Tᵀ ${mKind}_film T)[${r},${c}]`,
        `Transformed ${mKind === "K" ? "stiffness" : "damping"} entry for flexible pivot: film sees relative journal motion u − v_${padIdx} n_${padIdx} (padmatrices.py:329).`,
      ];
    }

    function render() {
      const set = pivotMode === "rigid" ? TPB_RIGID : TPB_FLEX;
      const mat = set[kind][padIdx];
      const sz = mat.length;
      const labels = sz === 3 ? ["x", "y", `tilt_${padIdx}`] : ["x", "y", `tilt_${padIdx}`, `piv_${padIdx}`];

      document.querySelectorAll("[data-pm-pad]").forEach((btn) => {
        const on = parseInt(btn.dataset.pmPad, 10) === padIdx;
        btn.style.borderColor = on ? "var(--accent)" : "";
        btn.style.color = on ? "var(--text-strong)" : "";
        btn.style.background = on ? "var(--surface-tint)" : "";
      });

      const cellW = sz === 3 ? 74 : 62;
      grid.style.gridTemplateColumns = `52px repeat(${sz}, ${cellW}px)`;
      grid.innerHTML = "";
      const corner = document.createElement("div");
      corner.className = "mat-hdr";
      corner.textContent = `${kind}_${padIdx}`;
      grid.appendChild(corner);

      labels.forEach((lb) => {
        const h = document.createElement("div");
        h.className = "mat-hdr";
        h.textContent = lb;
        grid.appendChild(h);
      });

      for (let r = 0; r < sz; r++) {
        const rh = document.createElement("div");
        rh.className = "mat-hdr";
        rh.textContent = labels[r];
        grid.appendChild(rh);

        for (let c = 0; c < sz; c++) {
          const val = mat[r][c];
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "mat-cell";
          btn.style.width = `${cellW}px`;
          btn.style.height = "34px";
          if (Math.abs(val) > 1e-12) btn.classList.add(cellClass(r, c));
          btn.textContent = fmtVal(val, kind, r, c);
          btn.addEventListener("click", () => {
            grid.querySelectorAll(".mat-cell.selected").forEach((el) => el.classList.remove("selected"));
            btn.classList.add("selected");
            const [sym, desc] = cellFormula(kind, r, c, pivotMode === "flex");
            inspector.innerHTML = `
              <h4>${kind}_${padIdx}[${labels[r]}, ${labels[c]}] · Pad ${padIdx} (${TPB_PIVOT_DEG[padIdx]}°)</h4>
              <p><strong>Value:</strong> <code>${val.toExponential(4)}</code> ${cellUnit(kind, r, c)}</p>
              <p><strong>Formula:</strong> <code>${sym}</code></p>
              <p>${desc}</p>`;
          });
          grid.appendChild(btn);
        }
      }
    }

    document.querySelectorAll("[data-pm-pivot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-pm-pivot]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        pivotMode = btn.dataset.pmPivot;
        render();
      });
    });

    document.querySelectorAll("[data-pm-kind]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-pm-kind]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        kind = btn.dataset.pmKind;
        render();
      });
    });

    document.querySelectorAll("[data-pm-pad]").forEach((btn) => {
      btn.addEventListener("click", () => {
        padIdx = parseInt(btn.dataset.pmPad, 10);
        render();
      });
    });

    render();
  }

  // =========================================================================
  // 12. Figure 8 · Live Whirl-Frequency Condensation & Complex D(s) Explorer
  // =========================================================================
  function initFrequencyExplorer() {
    const svgOrbit = document.getElementById("ff-orbit-svg");
    const svgPlots = document.getElementById("ff-freq-svg");
    if (!svgOrbit || !svgPlots) return;

    const ratEl = document.getElementById("ff-fq-rat");
    const zetaEl = document.getElementById("ff-fq-zeta");
    const mscaleEl = document.getElementById("ff-fq-mscale");
    const playBtn = document.getElementById("ff-fq-play");

    const state = {
      pivot: "rigid",
      ratio: 1.0,
      zeta: 0.0,
      mScale: 1.0,
      phase: 0,
      playing: !prefersReducedMotion,
    };

    if (playBtn) {
      playBtn.setAttribute("aria-pressed", String(!state.playing));
      playBtn.textContent = state.playing ? "Pause Orbit" : "Animate Orbit";
    }

    function activeSet() {
      return state.pivot === "rigid" ? TPB_RIGID : TPB_FLEX;
    }

    function drawPlots() {
      const set = activeSet();
      const omega = state.ratio * TPB_SPEED;
      const cur = condenseAtOmega(set, omega, state.mScale);
      const stat = condenseStatic(set);
      const frz = frozenMatrices(set);

      // Compute damped eigenvalue gap |K(w_d) + i w_d C(w_d) - D(s)| / |D(s)| at s = omega_n (-zeta + i sqrt(1-zeta^2))
      const wRef = Math.max(TPB_SPEED * 0.1, omega || TPB_SPEED);
      const wd = wRef * Math.sqrt(Math.max(1e-6, 1.0 - state.zeta * state.zeta));
      const sDamp = [-state.zeta * wRef, wd];
      const Dexact = condenseImpedance(set, sDamp, state.mScale);
      const matched = condenseAtOmega(set, wd, state.mScale);
      let maxDiff = 0;
      let maxNorm = 0;
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
          const m = [matched.K[i][j], wd * matched.C[i][j]];
          const d = cAbs(cSub(m, Dexact[i][j]));
          const n = cAbs(Dexact[i][j]);
          if (d > maxDiff) maxDiff = d;
          if (n > maxNorm) maxNorm = n;
        }
      }
      const gap = maxNorm > 0 ? maxDiff / maxNorm : 0;

      document.getElementById("ff-fq-rat-val").textContent = `${state.ratio.toFixed(2)}×`;
      document.getElementById("ff-fq-zeta-val").textContent = state.zeta.toFixed(2);
      document.getElementById("ff-fq-mscale-val").textContent = `${state.mScale.toFixed(1)}×`;
      document.getElementById("ff-fq-kk").textContent = `${(cur.K[0][0] / 1e6).toFixed(1)} / ${(cur.K[1][1] / 1e6).toFixed(1)} MN/m`;
      document.getElementById("ff-fq-cc").textContent = `${(cur.C[0][0] / 1e3).toFixed(1)} / ${(cur.C[1][1] / 1e3).toFixed(1)} kN·s/m`;
      document.getElementById("ff-fq-frz").textContent = `K_yy: ${(stat.K[1][1] / 1e6).toFixed(1)} vs ${(frz.K[1][1] / 1e6).toFixed(1)} MN/m`;
      document.getElementById("ff-fq-gap").textContent = `${(gap * 100).toFixed(1)}% (${gap.toExponential(2)})`;

      // Sweep whirl ratios 0..3
      const nPts = 61;
      const rats = [];
      const kxx = [];
      const kyy = [];
      const cxx = [];
      const cyy = [];
      for (let i = 0; i < nPts; i++) {
        const r = (3.0 * i) / (nPts - 1);
        const res = condenseAtOmega(set, r * TPB_SPEED, state.mScale);
        rats.push(r);
        kxx.push(res.K[0][0] / 1e6);
        kyy.push(res.K[1][1] / 1e6);
        cxx.push(res.C[0][0] / 1e3);
        cyy.push(res.C[1][1] / 1e3);
      }

      svgPlots.innerHTML = "";
      // Left panel: Direct stiffness K_xx, K_yy condensed vs frozen
      const lx0 = 54;
      const ly0 = 24;
      const lw = 316;
      const lh = 166;
      svgPlots.appendChild(svgEl("rect", { x: lx0, y: ly0, width: lw, height: lh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svgPlots.appendChild(svgEl("text", { x: lx0 + 4, y: ly0 - 8, fill: "var(--text-strong)", "font-size": 10.6, "font-weight": 600, "font-family": "var(--font-mono)" }, "Direct Stiffness K(ω) [MN/m] vs. Frozen"));

      const kMin = Math.min(0, ...kxx, ...kyy) * 1.1;
      const kMax = Math.max(frz.K[0][0] / 1e6, frz.K[1][1] / 1e6, ...kxx, ...kyy) * 1.1;
      const mapLX = (r) => lx0 + (r / 3.0) * lw;
      const mapLY = (v) => ly0 + lh - ((v - kMin) / Math.max(1, kMax - kMin)) * lh;

      // Frozen dashed lines
      const yFxx = mapLY(frz.K[0][0] / 1e6);
      const yFyy = mapLY(frz.K[1][1] / 1e6);
      svgPlots.appendChild(svgEl("line", { x1: lx0, y1: yFyy.toFixed(1), x2: lx0 + lw, y2: yFyy.toFixed(1), stroke: "var(--plot-blue)", "stroke-dasharray": "4 3", opacity: 0.75 }));
      svgPlots.appendChild(svgEl("line", { x1: lx0, y1: yFxx.toFixed(1), x2: lx0 + lw, y2: yFxx.toFixed(1), stroke: "var(--plot-orange)", "stroke-dasharray": "4 3", opacity: 0.75 }));
      if (kMin < 0) {
        const y0 = mapLY(0);
        svgPlots.appendChild(svgEl("line", { x1: lx0, y1: y0.toFixed(1), x2: lx0 + lw, y2: y0.toFixed(1), stroke: "var(--border-strong)" }));
      }
      // Synchronous 1X line
      svgPlots.appendChild(svgEl("line", { x1: mapLX(1.0).toFixed(1), y1: ly0, x2: mapLX(1.0).toFixed(1), y2: ly0 + lh, stroke: "var(--plot-purple)", "stroke-dasharray": "3 3", opacity: 0.7 }));

      svgPlots.appendChild(svgEl("path", { d: rats.map((r, i) => `${i === 0 ? "M" : "L"} ${mapLX(r).toFixed(1)} ${mapLY(kyy[i]).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--plot-blue)", "stroke-width": 2.4 }));
      svgPlots.appendChild(svgEl("path", { d: rats.map((r, i) => `${i === 0 ? "M" : "L"} ${mapLX(r).toFixed(1)} ${mapLY(kxx[i]).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--plot-orange)", "stroke-width": 2.4 }));

      // Marker at current ratio
      const cxL = mapLX(state.ratio);
      svgPlots.appendChild(svgEl("line", { x1: cxL.toFixed(1), y1: ly0, x2: cxL.toFixed(1), y2: ly0 + lh, stroke: "var(--text-muted)", "stroke-dasharray": "2 2" }));
      svgPlots.appendChild(svgEl("circle", { cx: cxL.toFixed(1), cy: mapLY(cur.K[1][1] / 1e6).toFixed(1), r: 4, fill: "var(--plot-blue)" }));
      svgPlots.appendChild(svgEl("circle", { cx: cxL.toFixed(1), cy: mapLY(cur.K[0][0] / 1e6).toFixed(1), r: 4, fill: "var(--plot-orange)" }));

      [0, 1, 2, 3].forEach((r) => {
        svgPlots.appendChild(svgEl("text", { x: mapLX(r).toFixed(1), y: ly0 + lh + 13, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${r}X`));
      });
      svgPlots.appendChild(svgEl("text", { x: lx0 - 5, y: ly0 + 10, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `${kMax.toFixed(0)}`));
      svgPlots.appendChild(svgEl("text", { x: lx0 - 5, y: ly0 + lh, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `${kMin.toFixed(0)}`));

      svgPlots.appendChild(svgEl("line", { x1: lx0 + 4, y1: ly0 + lh + 30, x2: lx0 + 20, y2: ly0 + lh + 30, stroke: "var(--plot-blue)", "stroke-width": 2.4 }));
      svgPlots.appendChild(svgEl("text", { x: lx0 + 25, y: ly0 + lh + 33, fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, "k_yy (dashed: frozen)"));
      svgPlots.appendChild(svgEl("line", { x1: lx0 + 162, y1: ly0 + lh + 30, x2: lx0 + 178, y2: ly0 + lh + 30, stroke: "var(--plot-orange)", "stroke-width": 2.4 }));
      svgPlots.appendChild(svgEl("text", { x: lx0 + 183, y: ly0 + lh + 33, fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, "k_xx"));

      // Right panel: Direct damping C_xx, C_yy
      const rx0 = 426;
      const ry0 = 24;
      const rw = 314;
      const rh = 166;
      svgPlots.appendChild(svgEl("rect", { x: rx0, y: ry0, width: rw, height: rh, rx: 4, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svgPlots.appendChild(svgEl("text", { x: rx0 + 4, y: ry0 - 8, fill: "var(--text-strong)", "font-size": 10.6, "font-weight": 600, "font-family": "var(--font-mono)" }, "Direct Damping C(ω) [kN·s/m]"));

      const cMin = Math.min(...cxx, ...cyy) * 0.85;
      const cMax = Math.max(...cxx, ...cyy, 400) * 1.1;
      const mapRX = (r) => rx0 + (r / 3.0) * rw;
      const mapRY = (v) => ry0 + rh - ((v - cMin) / Math.max(1, cMax - cMin)) * rh;

      svgPlots.appendChild(svgEl("line", { x1: mapRX(1.0).toFixed(1), y1: ry0, x2: mapRX(1.0).toFixed(1), y2: ry0 + rh, stroke: "var(--plot-purple)", "stroke-dasharray": "3 3", opacity: 0.7 }));
      svgPlots.appendChild(svgEl("path", { d: rats.map((r, i) => `${i === 0 ? "M" : "L"} ${mapRX(r).toFixed(1)} ${mapRY(cyy[i]).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--plot-green)", "stroke-width": 2.4 }));
      svgPlots.appendChild(svgEl("path", { d: rats.map((r, i) => `${i === 0 ? "M" : "L"} ${mapRX(r).toFixed(1)} ${mapRY(cxx[i]).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--plot-cyan)", "stroke-width": 2.4 }));

      const cxR = mapRX(state.ratio);
      svgPlots.appendChild(svgEl("line", { x1: cxR.toFixed(1), y1: ry0, x2: cxR.toFixed(1), y2: ry0 + rh, stroke: "var(--text-muted)", "stroke-dasharray": "2 2" }));
      svgPlots.appendChild(svgEl("circle", { cx: cxR.toFixed(1), cy: mapRY(cur.C[1][1] / 1e3).toFixed(1), r: 4, fill: "var(--plot-green)" }));
      svgPlots.appendChild(svgEl("circle", { cx: cxR.toFixed(1), cy: mapRY(cur.C[0][0] / 1e3).toFixed(1), r: 4, fill: "var(--plot-cyan)" }));

      [0, 1, 2, 3].forEach((r) => {
        svgPlots.appendChild(svgEl("text", { x: mapRX(r).toFixed(1), y: ry0 + rh + 13, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, `${r}X`));
      });
      svgPlots.appendChild(svgEl("text", { x: rx0 - 5, y: ry0 + 10, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `${cMax.toFixed(0)}`));
      svgPlots.appendChild(svgEl("text", { x: rx0 - 5, y: ry0 + rh, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 8.8, "font-family": "var(--font-mono)" }, `${cMin.toFixed(0)}`));

      svgPlots.appendChild(svgEl("line", { x1: rx0 + 4, y1: ry0 + rh + 30, x2: rx0 + 20, y2: ry0 + rh + 30, stroke: "var(--plot-green)", "stroke-width": 2.4 }));
      svgPlots.appendChild(svgEl("text", { x: rx0 + 25, y: ry0 + rh + 33, fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, "c_yy condensed"));
      svgPlots.appendChild(svgEl("line", { x1: rx0 + 134, y1: ry0 + rh + 30, x2: rx0 + 150, y2: ry0 + rh + 30, stroke: "var(--plot-cyan)", "stroke-width": 2.4 }));
      svgPlots.appendChild(svgEl("text", { x: rx0 + 155, y: ry0 + rh + 33, fill: "var(--text-muted)", "font-size": 9, "font-family": "var(--font-mono)" }, "c_xx condensed"));
    }

    function drawOrbit() {
      svgOrbit.innerHTML = "";
      const defs = svgEl("defs");
      addArrowDef(defs, "orb-b", "var(--plot-blue)");
      addArrowDef(defs, "orb-g", "var(--plot-green)");
      addArrowDef(defs, "orb-o", "var(--plot-orange)");
      svgOrbit.appendChild(defs);

      const cx = 135;
      const cy = 98;
      const rPad = 68;
      const rOrb = 20;

      // Exact complex pad-tilt frequency response from PadMatrices: Z_ee(i*w)*eta_hat = -Z_eu(i*w)*u_hat
      const padSet = state.pivot === "rigid" ? TPB_RIGID : TPB_FLEX;
      const omega = state.ratio * TPB_SPEED;
      const frf0 = solvePadTiltFRF(padSet, 0, state.mScale);
      const frf = solvePadTiltFRF(padSet, omega, state.mScale);
      const a0Pad4 = Math.atan2(frf0[4].delta[1], frf0[4].delta[0]);
      const awPad4 = Math.atan2(frf[4].delta[1], frf[4].delta[0]);
      let dPhiDeg = ((awPad4 - a0Pad4) * 180) / Math.PI;
      while (dPhiDeg < -180) dPhiDeg += 360;
      while (dPhiDeg > 180) dPhiDeg -= 360;

      // 5 pads pinned on their pivots (each pad rocks about (px, py) instead of sliding)
      const padArc = (52 * Math.PI) / 180;
      const ux = Math.cos(state.phase);
      const uy = Math.sin(state.phase);

      TPB_PIVOT_DEG.forEach((deg, k) => {
        const piv = (deg * Math.PI) / 180;
        const deltaK = frf[k].delta[0] * ux - frf[k].delta[1] * uy; // Re(delta_hat * e^{i*phase})
        const pivDisp = frf[k].piv[0] * ux - frf[k].piv[1] * uy; // dimensionless radial pivot motion / u
        const drPiv = state.pivot === "flex" ? Math.max(-4.5, Math.min(4.5, pivDisp * 5.0)) : 0;
        const rPivDraw = rPad + 6 + drPiv;
        const px = cx + rPivDraw * Math.cos(piv);
        const py = cy - rPivDraw * Math.sin(piv);

        // Visual tilt angle (CCW positive delta_k = negative SVG rotate angle around pivot (px, py))
        const tiltVisDeg = Math.max(-16, Math.min(16, (deltaK * 0.011 * 180) / Math.PI));

        const a0 = piv - padArc / 2;
        const a1 = piv + padArc / 2;
        const rArc = rPad + drPiv;
        const x1 = cx + rArc * Math.cos(a0);
        const y1 = cy - rArc * Math.sin(a0);
        const x2 = cx + rArc * Math.cos(a1);
        const y2 = cy - rArc * Math.sin(a1);
        svgOrbit.appendChild(
          svgEl("path", {
            d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${rArc.toFixed(1)} ${rArc.toFixed(1)} 0 0 0 ${x2.toFixed(1)} ${y2.toFixed(1)}`,
            fill: "none",
            stroke: deg === 234 || deg === 306 ? "var(--plot-blue)" : "var(--border-strong)",
            "stroke-width": 8,
            "stroke-linecap": "round",
            transform: `rotate(${(-tiltVisDeg).toFixed(2)} ${px.toFixed(1)} ${py.toFixed(1)})`,
          })
        );
        svgOrbit.appendChild(svgEl("circle", { cx: px.toFixed(1), cy: py.toFixed(1), r: 3.2, fill: "var(--text-strong)" }));
      });

      // Whirl orbit circle & journal dot
      svgOrbit.appendChild(svgEl("circle", { cx, cy, r: rOrb, fill: "none", stroke: "var(--border-strong)", "stroke-dasharray": "3 3" }));
      const jx = cx + rOrb * ux;
      const jy = cy - rOrb * uy;
      svgOrbit.appendChild(svgEl("circle", { cx: jx.toFixed(1), cy: jy.toFixed(1), r: 9, fill: "var(--surface-card)", stroke: "var(--text-strong)", "stroke-width": 2 }));

      // Restoring stiffness force (-radial) and damping force (-tangential)
      const fRadLen = 32 * Math.max(0.35, 1.0 - 0.16 * state.ratio);
      const fTanLen = 22 * (0.7 + 0.25 * state.ratio);
      svgOrbit.appendChild(svgEl("line", { x1: jx.toFixed(1), y1: jy.toFixed(1), x2: (jx - fRadLen * ux).toFixed(1), y2: (jy + fRadLen * uy).toFixed(1), stroke: "var(--plot-blue)", "stroke-width": 2.2, "marker-end": "url(#orb-b)" }));
      svgOrbit.appendChild(svgEl("line", { x1: jx.toFixed(1), y1: jy.toFixed(1), x2: (jx + fTanLen * uy).toFixed(1), y2: (jy + fTanLen * ux).toFixed(1), stroke: "var(--plot-green)", "stroke-width": 2.2, "marker-end": "url(#orb-g)" }));

      // Right-hand side: clean phase/physics readout card
      const bx = 278;
      svgOrbit.appendChild(svgEl("rect", { x: bx, y: 14, width: 462, height: 164, rx: 6, fill: "var(--surface-sunken)", stroke: "var(--border-default)" }));
      svgOrbit.appendChild(svgEl("text", { x: bx + 16, y: 36, fill: "var(--text-strong)", "font-size": 11, "font-weight": 600, "font-family": "var(--font-mono)" }, "Pad-Tilt Phase Lag & Complex Eigenvalue D(s)"));
      const notes = [
        [`• Orbit mode: ${state.pivot === "rigid" ? "Rigid Pivot (3×3/pad)" : "Flexible Pivot (4×4, k_p = 500 MN/m)"}`, "var(--text-body)"],
        [`• Whirl frequency: ω = ${state.ratio.toFixed(2)} Ω (${(state.ratio * 50).toFixed(1)} Hz at 3000 RPM)`, "var(--plot-blue)"],
        [`• Pad 4 tilt phase shift: Δφ = ${dPhiDeg >= 0 ? "+" : ""}${dPhiDeg.toFixed(1)}° (exact Z_ηη⁻¹ Z_ηu)`, "var(--plot-green)"],
        [`• Complex s = ω_n(−ζ + i√(1−ζ²)): ζ = ${state.zeta.toFixed(2)}`, "var(--plot-orange)"],
        [`• Blue arrow: restoring force −K(ω) u · Green: damping −C(ω) u̇`, "var(--text-muted)"],
      ];
      notes.forEach(([txt, fill], i) => {
        svgOrbit.appendChild(svgEl("text", { x: bx + 16, y: 60 + i * 22, fill, "font-size": 9.8, "font-family": "var(--font-mono)" }, txt));
      });
    }

    let rafId = null;
    let lastTs = null;
    function tick(ts) {
      if (!state.playing) {
        rafId = null;
        lastTs = null;
        return;
      }
      const dt = lastTs === null ? 0.016 : Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      state.phase += dt * (1.2 + 0.9 * state.ratio);
      drawOrbit();
      rafId = requestAnimationFrame(tick);
    }

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        state.playing = !state.playing;
        playBtn.setAttribute("aria-pressed", String(!state.playing));
        playBtn.textContent = state.playing ? "Pause Orbit" : "Animate Orbit";
        if (state.playing && rafId === null) {
          lastTs = null;
          rafId = requestAnimationFrame(tick);
        }
      });
    }

    document.querySelectorAll("[data-fqpreset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.fqpreset;
        if (k === "rigid") {
          state.pivot = "rigid";
          state.ratio = 1.0;
          state.zeta = 0.0;
          state.mScale = 1.0;
        } else if (k === "flex") {
          state.pivot = "flex";
          state.ratio = 1.0;
          state.zeta = 0.0;
          state.mScale = 1.0;
        } else if (k === "massless") {
          state.pivot = "rigid";
          state.ratio = 1.0;
          state.zeta = 0.0;
          state.mScale = 0.0;
        } else {
          state.pivot = "rigid";
          state.ratio = 1.0;
          state.zeta = 0.3;
          state.mScale = 1.0;
        }
        ratEl.value = state.ratio.toFixed(2);
        zetaEl.value = state.zeta.toFixed(2);
        mscaleEl.value = state.mScale.toFixed(1);
        drawPlots();
        drawOrbit();
      });
    });

    ratEl.addEventListener("input", () => {
      state.ratio = parseFloat(ratEl.value);
      drawPlots();
      drawOrbit();
    });
    zetaEl.addEventListener("input", () => {
      state.zeta = parseFloat(zetaEl.value);
      drawPlots();
      drawOrbit();
    });
    mscaleEl.addEventListener("input", () => {
      state.mScale = parseFloat(mscaleEl.value);
      drawPlots();
      drawOrbit();
    });

    drawPlots();
    drawOrbit();
    if (state.playing) rafId = requestAnimationFrame(tick);
  }

  // =========================================================================
  // 13. Complete Symbol & Equation-Term Dictionaries (100% page coverage)
  // =========================================================================
  const SYMBOL_DB = {
    // --- Geometry ---
    "sym-r": {
      sym: "R = D / 2",
      cat: "Geometry",
      unit: "m",
      desc: "Journal outer radius; sets surface speed U = ΩR, pad arc lengths, and Sommerfeld clearance ratio R/C_b.",
      ideal: "50.8 mm on the 5-pad benchmark",
      code: "pads.journal_radius (driver.py:302)",
    },
    "sym-d": {
      sym: "D = 2 R",
      cat: "Geometry",
      unit: "m",
      desc: "Journal outer diameter used in specific load W/(LD) and Sommerfeld number S.",
      ideal: "101.6 mm on the 5-pad benchmark",
      code: "journal_diameter (fluid_film_bearing.py:377)",
    },
    "sym-l": {
      sym: "L",
      cat: "Geometry",
      unit: "m",
      desc: "Axial length of each bearing pad along the shaft axis z.",
      ideal: "50.8 mm (L/D = 0.5) on the 5-pad benchmark",
      code: "pads.axial_length (driver.py:306)",
    },
    "sym-cb": {
      sym: "C_b",
      cat: "Geometry",
      unit: "m",
      desc: "Assembled (bearing-set) radial clearance between journal and inscribed bore circle; normalizes eccentricity ε and Reynolds clearance number.",
      ideal: "C_b = C_p (1 − m_p)",
      code: "radial_clearance / cb (driver.py:310)",
    },
    "sym-cp": {
      sym: "C_p = C_b / (1 − m_p)",
      cat: "Geometry",
      unit: "m",
      desc: "Machined pad radial clearance (pad bore radius minus journal radius); exceeds C_b whenever preload m_p > 0.",
      ideal: "Equals 2 C_b at preload m_p = 0.5",
      code: "pads.cp (driver.py:310)",
    },
    "sym-mp": {
      sym: "m_p = 1 − C_b / C_p",
      cat: "Geometry",
      unit: "—",
      desc: "Pad preload factor in [0, 1); creates a built-in converging wedge on every pad even when the journal is centered.",
      ideal: "0 for plain cylindrical bore, 0.5 typical TPB",
      code: "preload (fluid_film_bearing.py:390)",
    },
    "sym-tpad": {
      sym: "t",
      cat: "Geometry",
      unit: "m",
      desc: "Radial thickness of the bearing pad (distinct from time coordinate t and Celsius temperature t_C).",
      ideal: "12.7 mm on the 5-pad benchmark",
      code: "pads.pad_thickness (driver.py:130)",
    },
    "sym-beta": {
      sym: "β_k",
      cat: "Geometry",
      unit: "rad",
      desc: "Circumferential angular arc spanned by pad k; a first pad of exactly 2π selects the short-bearing oil-seal model.",
      ideal: "60° (π/3 rad) per pad on 5-pad TPB",
      code: "pads.arc_length_rad (driver.py:305)",
    },
    "sym-offset": {
      sym: "offset_k",
      cat: "Geometry",
      unit: "—",
      desc: "Dimensionless pivot position along pad k measured from the leading edge (0.5 = centered pivot, > 0.5 = offset toward trailing edge).",
      ideal: "0.5 gives zero tilt–translation inertia coupling c = 0",
      code: "pads.offset (fluid_film_bearing.py:393)",
    },
    "sym-thetale": {
      sym: "θ_LE,k = pivot_angle_k − offset_k · β_k",
      cat: "Geometry",
      unit: "rad",
      desc: "Global angular location of pad k's leading edge measured CCW from +x toward +y.",
      ideal: "Checked for non-overlap in _validate_pad_layout()",
      code: "pads.leading_angle_rad (driver.py:306)",
    },
    "sym-thetap": {
      sym: "θ_p,k = offset_k · β_k",
      cat: "Geometry",
      unit: "rad",
      desc: "Local angular distance from pad k's leading edge to its pivot line.",
      ideal: "β_k / 2 for centered pivots",
      code: "pads.x_pivot_rad (driver.py:311)",
    },
    "sym-thetaang": {
      sym: "θ (pad angle)",
      cat: "Geometry",
      unit: "rad",
      desc: "Local circumferential angle along pad k measured from its leading edge in [0, β_k] (distinct from Elrod–Adams film fraction θ).",
      ideal: "x = R · θ along the pad arc",
      code: "mesh.x_rad (bearing_results.py:872)",
    },
    "sym-thetag": {
      sym: "θ_g = θ_LE,k + θ",
      cat: "Geometry",
      unit: "rad",
      desc: "Global circumferential angle on the bearing bore measured CCW from +x toward +y (direction of journal rotation).",
      ideal: "0 = +x, π/2 = +y, 3π/2 = −y (bottom)",
      code: "leading_angle_rad[p] + x_reynolds_rad (kernel:2086)",
    },
    "sym-ri": {
      sym: "R_i = R + C_p",
      cat: "Geometry",
      unit: "m",
      desc: "Inner bore radius of the annular-sector pad model used to compute pad mass and pivot inertia.",
      ideal: "Used in pad_inertia_about_pivot()",
      code: "r_i (padmatrices.py:142)",
    },
    "sym-ro": {
      sym: "R_o = R_i + t",
      cat: "Geometry",
      unit: "m",
      desc: "Outer back radius of the annular-sector pad model.",
      ideal: "R + C_p + t",
      code: "r_o (padmatrices.py:143)",
    },
    "sym-rp": {
      sym: "r_P = R + t",
      cat: "Geometry",
      unit: "m",
      desc: "Pivot lever-arm radius used in pad_inertia_about_pivot() and hydrodynamic moment integration (film_thickness_jit uses R + C_b + t).",
      ideal: "Parallel-axis distance from bearing center O to pivot P",
      code: "r_p (padmatrices.py:141)",
    },
    "sym-rg": {
      sym: "r_g",
      cat: "Geometry",
      unit: "m",
      desc: "Radial distance from the bearing center to the mass centroid G of an annular-sector pad.",
      ideal: "4 sin(β/2) (R_o³ − R_i³) / [3 β (R_o² − R_i²)]",
      code: "r_g (padmatrices.py:147)",
    },
    "sym-phioff": {
      sym: "φ_off = (offset − 1/2) β",
      cat: "Geometry",
      unit: "rad",
      desc: "Angle from the pad's geometric centerline to its pivot line; nonzero only for offset pivots (distinct from journal attitude angle φ).",
      ideal: "0 for centered pivots",
      code: "phi (padmatrices.py:148)",
    },

    // --- Film & Equilibrium ---
    "sym-xj": {
      sym: "x_j",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Equilibrium journal center displacement along the +x bearing axis.",
      ideal: "ε C_b sin φ",
      code: "g['xj'], operating_results['xj']",
    },
    "sym-yj": {
      sym: "y_j",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Equilibrium journal center displacement along the +y bearing axis (typically negative under downward gravity load).",
      ideal: "−ε C_b cos φ",
      code: "g['yj'], operating_results['yj']",
    },
    "sym-ecc": {
      sym: "ε = √(x_j² + y_j²) / C_b",
      cat: "Film & Equilibrium",
      unit: "—",
      desc: "Journal eccentricity ratio normalized by assembled bearing clearance C_b.",
      ideal: "0 = centered, → 1 as journal approaches contact",
      code: "operating_results['eccentricity']",
    },
    "sym-phiatt": {
      sym: "φ",
      cat: "Film & Equilibrium",
      unit: "rad",
      desc: "Journal attitude angle measured from −y toward +x (distinct from pivot offset angle φ_off and Fischer–Burmeister function φ(a,b)).",
      ideal: "atan2(x_j, −y_j)",
      code: "operating_results['attitude'] (driver.py:2387)",
    },
    "sym-delta": {
      sym: "δ_k",
      cat: "Film & Equilibrium",
      unit: "rad",
      desc: "Tilt rotation of pad k about its pivot, positive CCW in direction of rotation (closes trailing edge, opens leading edge).",
      ideal: "Solved to M_k(δ_k) = 0 by PadTiltSearch",
      code: "tilt_angle (hydrodynamics.py:1668)",
    },
    "sym-vk": {
      sym: "v_k",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Outward radial elastic deflection of pad k's flexible pivot along pivot unit vector n_k (positive opens the film).",
      ideal: "Zero for rigid pivots (deform_type=None)",
      code: "deform_pivot (deform.py:1093)",
    },
    "sym-h": {
      sym: "h(x, z)",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Local hydrodynamic oil film thickness combining clearance, eccentricity, preload, pad tilt, pivot deflection, and pad deformation.",
      ideal: "Must remain > 10⁻⁹ C_b (CLOSED_FILM)",
      code: "h_n (hydrodynamics.py:2157)",
    },
    "sym-dhdef": {
      sym: "Δh_def",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Combined pad elastic/thermal surface crowning plus shaft/shell thermal growth and crush deflection added to h.",
      ideal: "Zero when deform_type=None",
      code: "dh_n (driver.py:650)",
    },
    "sym-hmin": {
      sym: "h_min",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Smallest local oil film thickness across all pads; h_min ≤ 0 flags a 'contact' failure.",
      ideal: "43–50 µm on the 5-pad benchmark",
      code: "operating_results['h_min']",
    },
    "sym-p": {
      sym: "p(x, z)",
      cat: "Film & Equilibrium",
      unit: "Pa",
      desc: "Gauge hydrodynamic film pressure relative to drain; bounded below by cavitation pressure p_cav.",
      ideal: "Zero on flooded pad edges",
      code: "nodal_pressure (pressure.py:553)",
    },
    "sym-pcav": {
      sym: "p_cav",
      cat: "Film & Equilibrium",
      unit: "Pa",
      desc: "Gauge cavitation pressure floor (default 0 Pa); cavitated nodes are held at p = p_cav.",
      ideal: "Boundary pressures must be ≥ p_cav for mass_conserving",
      code: "cavitation_pressure / press_cavitate",
    },
    "sym-xcoord": {
      sym: "x = R θ",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Circumferential arc-length coordinate along a pad in the direction of journal motion.",
      ideal: "0 at leading edge, R β_k at trailing edge",
      code: "mesh.x (pressure.py:21)",
    },
    "sym-ycoord": {
      sym: "y",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Cross-film radial coordinate spanning from pad surface (y = 0) to spinning journal (y = h).",
      ideal: "Discretized by total_ey_film elements",
      code: "mesh.y_3d (pressure.py:25)",
    },
    "sym-zcoord": {
      sym: "z",
      cat: "Film & Equilibrium",
      unit: "m",
      desc: "Axial coordinate across the bearing width from 0 to L.",
      ideal: "Discretized by total_ez_film elements",
      code: "mesh.z (pressure.py:21)",
    },
    "sym-eta": {
      sym: "η = y / h",
      cat: "Film & Equilibrium",
      unit: "—",
      desc: "Normalized cross-film coordinate in [0, 1] used to integrate Safar–Szeri functions Γ and G (distinct from pad coordinate vector η_k).",
      ideal: "0 on pad bore, 1 on journal surface",
      code: "t[jj - 1] (_numba_kernels.py:252)",
    },
    "sym-time": {
      sym: "t (time)",
      cat: "Film & Equilibrium",
      unit: "s",
      desc: "Time coordinate in the squeeze-film term ∂h/∂t (distinct from pad thickness t and Celsius temperature t_C).",
      ideal: "Zero in steady equilibrium; gives damping Q_ẋ, Q_ẏ, Q_δ̇",
      code: "damping_press_* (coefficients.py:473)",
    },
    "sym-fnet": {
      sym: "F_net = F_hydro + F_ext",
      cat: "Film & Equilibrium",
      unit: "N",
      desc: "Residual net force vector on the journal; Newton equilibrium converges when |F_net| / |F_ext| < 2×10⁻³.",
      ideal: "Zero at exact static equilibrium",
      code: "fx_net, fy_net (hydrodynamics.py:267)",
    },
    "sym-fext": {
      sym: "F_ext = (F_x, F_y − W)",
      cat: "Film & Equilibrium",
      unit: "N",
      desc: "Applied static load vector acting on the journal (external loads plus gravity weight in −y).",
      ideal: "Must be nonzero for equilibrium_type='match_load'",
      code: "fx_ext, fy_ext (driver.py:397)",
    },
    "sym-wload": {
      sym: "W = |F_ext|",
      cat: "Film & Equilibrium",
      unit: "N",
      desc: "Total static load magnitude carried by the bearing; enters Sommerfeld number S and specific load W/(LD).",
      ideal: "2813 N on the 5-pad benchmark",
      code: "x_tot_ld / operating_results",
    },
    "sym-mpiv": {
      sym: "M_k(δ_k)",
      cat: "Film & Equilibrium",
      unit: "N·m",
      desc: "Hydrodynamic pressure moment acting on pad k about its pivot; PadTiltSearch drives M_k → 0.",
      ideal: "Zero at pad tilt equilibrium",
      code: "film_moment() (hydrodynamics.py:2836)",
    },
    "sym-mscale": {
      sym: "M_scale",
      cat: "Film & Equilibrium",
      unit: "N·m",
      desc: "Characteristic pivot moment scale normalizing the tilt convergence test |M_k| / (10⁻⁹ M_scale) ≤ 1.",
      ideal: "Computed from pad force & pivot lever arm",
      code: "moment_scale() (hydrodynamics.py:2095)",
    },

    // --- Lubricant & Turbulence ---
    "sym-temp": {
      sym: "T",
      cat: "Lubricant & Turbulence",
      unit: "K",
      desc: "Absolute lubricant or pad temperature in Kelvin; used by both exponential and ASTM D341 Walther viscosity laws.",
      ideal: "313.15 K = 40 °C supply temperature",
      code: "temp_3d, temp1, temp2 (lubricant.py:391)",
    },
    "sym-tc": {
      sym: "t_C = T − 273.15",
      cat: "Lubricant & Turbulence",
      unit: "°C",
      desc: "Temperature in degrees Celsius used in Cragoe's petroleum specific-heat and conductivity correlations (distinct from pad thickness t and time t).",
      ideal: "40 °C at ISO 3104 reference point",
      code: "t (lubricant.py:292, 323)",
    },
    "sym-mu": {
      sym: "μ(T)",
      cat: "Lubricant & Turbulence",
      unit: "Pa·s",
      desc: "Molecular dynamic viscosity of the lubricant evaluated by exponential or ASTM D341 Walther law.",
      ideal: "27.97 mPa·s for ISOVG32 at 40 °C",
      code: "Lubricant.viscosity() (lubricant.py:676)",
    },
    "sym-nu": {
      sym: "ν = μ / ρ",
      cat: "Lubricant & Turbulence",
      unit: "mm²/s (cSt)",
      desc: "Kinematic viscosity; ASTM D341 Walther operates on ν in cSt (mm²/s) and requires ν > 0.3 cSt at both table points.",
      ideal: "32 cSt at 40 °C for ISO VG 32",
      code: "nu (lubricant.py:219, 444)",
    },
    "sym-betaexp": {
      sym: "β_exp = ln(μ₂/μ₁) / (T₂ − T₁)",
      cat: "Lubricant & Turbulence",
      unit: "1/K",
      desc: "Negative temperature-viscosity exponent of the two-point exponential law (distinct from pad arc β_k).",
      ideal: "−0.02985 K⁻¹ for ISOVG32",
      code: "beta / -exponential_b (lubricant.py:176)",
    },
    "sym-walta": {
      sym: "A, B (Walther)",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "ASTM D341 Walther double-logarithmic intercept A and slope B fitted to (T₁, ν₁) and (T₂, ν₂).",
      ideal: "A = 9.609, B = 3.778 for ISOVG32",
      code: "walther_a, walther_b (lubricant.py:454)",
    },
    "sym-rho": {
      sym: "ρ(T)",
      cat: "Lubricant & Turbulence",
      unit: "kg/m³",
      desc: "Lubricant mass density (linear in temperature with slope −ρ₁ a_v; held constant at supply temperature in the journal energy equation).",
      ideal: "874.0 kg/m³ for ISOVG32 table",
      code: "Lubricant.density_at() (lubricant.py:728)",
    },
    "sym-rho15": {
      sym: "ρ₁₅",
      cat: "Lubricant & Turbulence",
      unit: "kg/m³",
      desc: "Oil datasheet density at 15 °C (288.15 K) passed to Lubricant.from_datasheet().",
      ideal: "Typical turbine oil: 860–880 kg/m³",
      code: "rho15 (lubricant.py:541)",
    },
    "sym-av": {
      sym: "a_v",
      cat: "Lubricant & Turbulence",
      unit: "1/K",
      desc: "Volumetric thermal expansion coefficient in ρ(T) = ρ₁[1 − a_v(T − T₁)]; zero by default for table lubricants.",
      ideal: "~7.4×10⁻⁴ K⁻¹ from API MPMS 11.1 at 40 °C",
      code: "volumetric_expansion (lubricant.py:620)",
    },
    "sym-a15": {
      sym: "a₁₅ = K₁ / ρ₁₅",
      cat: "Lubricant & Turbulence",
      unit: "1/K",
      desc: "Thermal expansion parameter in API MPMS 11.1 lubricating-oil density form with K₁ = 0.6278 kg/(m³·K).",
      ideal: "Linearized at 40 °C in from_datasheet()",
      code: "a15 (lubricant.py:258)",
    },
    "sym-sgrav": {
      sym: "d = ρ₁₅ / 999",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Specific gravity at 60/60 °F (relative to water at 999 kg/m³) used in Cragoe's thermal property correlations.",
      ideal: "0.8718 matches ISOVG32 table c_p",
      code: "gravity (lubricant.py:625)",
    },
    "sym-cph": {
      sym: "c_p",
      cat: "Lubricant & Turbulence",
      unit: "J/(kg·K)",
      desc: "Lubricant specific heat capacity controlling oil temperature rise for a given viscous power loss.",
      ideal: "1949 J/(kg·K) for ISOVG32 at 40 °C",
      code: "specific_heat_at() (lubricant.py:762)",
    },
    "sym-sc": {
      sym: "s_c = dc_p/dT",
      cat: "Lubricant & Turbulence",
      unit: "J/(kg·K²)",
      desc: "Linear temperature slope of specific heat (3.39 / √d in from_datasheet; 0 by default).",
      ideal: "3.63 J/(kg·K²) for d = 0.87",
      code: "specific_heat_slope (lubricant.py:629)",
    },
    "sym-kcond": {
      sym: "k",
      cat: "Lubricant & Turbulence",
      unit: "W/(m·K)",
      desc: "Lubricant thermal conductivity across the film.",
      ideal: "0.131 W/(m·K) for ISOVG32",
      code: "thermal_conductivity_at() (lubricant.py:788)",
    },
    "sym-bigomega": {
      sym: "Ω",
      cat: "Lubricant & Turbulence",
      unit: "rad/s",
      desc: "Rotor shaft angular speed (`speed`); one equilibrium case is solved per distinct Ω (distinct from whirl frequency ω).",
      ideal: "314.16 rad/s at 3000 RPM",
      code: "speed / speed_range (fluid_film_bearing.py:364)",
    },
    "sym-nrev": {
      sym: "N = Ω / (2π)",
      cat: "Lubricant & Turbulence",
      unit: "rev/s",
      desc: "Shaft rotational speed in revolutions per second used in the Sommerfeld number S.",
      ideal: "50 rev/s at 3000 RPM",
      code: "speed / (2 * pi) (bearing_results.py:953)",
    },
    "sym-u": {
      sym: "U = Ω R",
      cat: "Lubricant & Turbulence",
      unit: "m/s",
      desc: "Journal surface linear speed driving Couette oil drag and viscous shear heating.",
      ideal: "15.96 m/s on 101.6 mm journal at 3000 RPM",
      code: "speed_surface (driver.py:402)",
    },
    "sym-somm": {
      sym: "S = (μ N L D / W) (R / C_b)²",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Bearing Sommerfeld number characterizing hydrodynamic load intensity (higher S = lighter load / lower eccentricity).",
      ideal: "1.18 to 1.97 across 3000–5000 RPM benchmark",
      code: "operating_results['sommerfeld']",
    },
    "sym-remax": {
      sym: "Re_max = max(ρ U h / μ̄)",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Largest local film Reynolds number across a pad; compared against re_laminar and re_turbulent to trigger turbulence.",
      ideal: "Exceeds Re_Cb on preloaded pads where h reaches ~2 C_b",
      code: "operating_results['re_max'] (kernel:2934)",
    },
    "sym-recb": {
      sym: "Re_Cb = ρ U C_b / μ_sup",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Nominal clearance Reynolds number evaluated with assembled clearance C_b and supply viscosity.",
      ideal: "37.4 at 3000 RPM on 5-pad benchmark",
      code: "operating_results['re_cb']",
    },
    "sym-retaylor": {
      sym: "Re_Taylor = 41.2 √(R / C_b)",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Taylor (1923) vortex-flow onset Reynolds number selected via re_laminar='taylor'.",
      ideal: "1073 on 5-pad benchmark (R/C_b = 678)",
      code: "operating_results['re_taylor'] (fluid_film_bearing.py:263)",
    },
    "sym-relam": {
      sym: "Re_lower, Re_upper",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Laminar and fully turbulent Reynolds limits bracketing the transition blending region (default 500 and 1000, or Re_Taylor and 2 Re_Taylor).",
      ideal: "Flow is laminar below Re_lower, turbulent above Re_upper",
      code: "re_laminar, re_turbulent (_turbulence_limits)",
    },
    "sym-sturb": {
      sym: "s_turb ∈ [0, 1]",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Turbulence blending factor scaling Reichardt eddy viscosity smoothly from 0 (laminar) to 1 (fully turbulent).",
      ideal: "1 − ((Re_upper − Re_max)/(Re_upper − Re_lower))^α",
      code: "scale_turb_track / scale_turb_dam (kernel:2945)",
    },
    "sym-yplus": {
      sym: "y⁺ = y_wall √(τ_w ρ) / μ̄",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Dimensionless distance from the nearer solid wall (pad or journal) entering Reichardt's eddy-viscosity law.",
      ideal: "Zero on both walls, peaking at film mid-plane",
      code: "y_plus (_numba_kernels.py:3043)",
    },
    "sym-mueff": {
      sym: "μ_eff = μ (1 + μ_t / μ)",
      cat: "Lubricant & Turbulence",
      unit: "Pa·s",
      desc: "Effective cross-film viscosity combining temperature-dependent molecular viscosity μ and Reichardt turbulent eddy viscosity.",
      ideal: "Equals μ in laminar flow (s_turb = 0)",
      code: "vis_effect_3d (_numba_kernels.py:3085)",
    },
    "sym-gamma": {
      sym: "Γ",
      cat: "Lubricant & Turbulence",
      unit: "1/(Pa·s)",
      desc: "Safar–Szeri Poiseuille cross-film viscosity integral (negative); −h³Γ is the local pressure diffusion conductance.",
      ideal: "Laminar isoviscous limit: Γ = −1 / (12 μ)",
      code: "gamma (pressure.py:160, kernel:224)",
    },
    "sym-gfunc": {
      sym: "G",
      cat: "Lubricant & Turbulence",
      unit: "—",
      desc: "Safar–Szeri Couette cross-film viscosity integral scaling surface-drag transport U G h.",
      ideal: "Laminar isoviscous limit: G = 1/2",
      code: "g (pressure.py:160, kernel:224)",
    },
    "sym-xi": {
      sym: "ξ₁(η), ξ₂(η)",
      cat: "Lubricant & Turbulence",
      unit: "1/(Pa·s)",
      desc: "Cumulative zeroth and first cross-film inverse-viscosity moments ∫₀^η (1/μ_eff) dη' and ∫₀^η (η'/μ_eff) dη'.",
      ideal: "Integrated by trapezoidal rule in gamma_g_node_jit",
      code: "cum_xi1, cum_xi2 (_numba_kernels.py:272)",
    },

    // --- Cavitation (Elrod-Adams) ---
    "sym-thetaff": {
      sym: "θ (film fraction)",
      cat: "Cavitation",
      unit: "—",
      desc: "Elrod–Adams fraction of the gap filled with liquid oil in [0, 1]: θ = 1 in full film, θ < 1 in cavitated streamers (distinct from angle θ).",
      ideal: "h · θ ≈ const along an unloaded cavitated pad",
      code: "CavitationSolution.theta / film_fraction_fields",
    },
    "sym-qflux": {
      sym: "q = −A∇p + c h θ e_x",
      cat: "Cavitation",
      unit: "m²/s",
      desc: "Mass/volume flux per unit width in the Elrod–Adams equation; discrete divergence vanishes identically across full and cavitated zones.",
      ideal: "Pure Couette c h θ in cavitated zones (∇p = 0)",
      code: "CavitationGrid.face_flux() (cavitation.py:314)",
    },
    "sym-adiff": {
      sym: "A = −h³ Γ",
      cat: "Cavitation",
      unit: "m³/(Pa·s)",
      desc: "Positive Poiseuille pressure-diffusion conductance passed to CavitationGrid.",
      ideal: "h³ / (12 μ) for laminar isoviscous film",
      code: "grid.diffusion (cavitation.py:149)",
    },
    "sym-ccou": {
      sym: "c = U G",
      cat: "Cavitation",
      unit: "m/s",
      desc: "Couette advection speed multiplying h θ in the mass-conserving film flux (distinct from pad inertia coupling c).",
      ideal: "U / 2 for laminar isoviscous film",
      code: "grid.couette (cavitation.py:152)",
    },
    "sym-fbphi": {
      sym: "φ(a, b) = a + b − √(a² + b²)",
      cat: "Cavitation",
      unit: "—",
      desc: "Fischer–Burmeister nonlinear complementarity function encoding a ≥ 0, b ≥ 0, a·b = 0 smoothly for Newton's method.",
      ideal: "Zero iff (p − p_cav)(1 − θ) = 0 with p ≥ p_cav, θ ≤ 1",
      code: "_fischer_burmeister() (cavitation.py:415)",
    },
    "sym-pref": {
      sym: "p_ref",
      cat: "Cavitation",
      unit: "Pa",
      desc: "Characteristic pressure scale normalizing complementarity variable a = (p − p_cav)/p_ref.",
      ideal: "max(max(|c h|) L / max(A), max(|p_bc − p_cav|))",
      code: "_pressure_scale() (cavitation.py:452)",
    },
    "sym-avar": {
      sym: "a, b",
      cat: "Cavitation",
      unit: "—",
      desc: "Dimensionless Elrod–Adams complementarity pair a = (p − p_cav)/p_ref and b = 1 − θ.",
      ideal: "Full film: a > 0, b = 0; cavitated: a = 0, b > 0",
      code: "solve_elrod_adams() (cavitation.py:564)",
    },
    "sym-tvar": {
      sym: "t_schur",
      cat: "Cavitation",
      unit: "—",
      desc: "Single scalar unknown per free node after eliminating the diagonal Fischer–Burmeister complementarity block via Schur reduction.",
      ideal: "One n_free × n_free sparse LU solve per Newton step",
      code: "t (_newton_step, cavitation.py:441)",
    },

    // --- Pad Matrices & Condensation ---
    "sym-uvec": {
      sym: "u = (x, y)ᵀ",
      cat: "Pad Matrices",
      unit: "m",
      desc: "Shared translational journal coordinates retained after condensing internal pad coordinates η_k.",
      ideal: "n_u = 2 journal coordinates",
      code: "PadMatrices.n_u (padmatrices.py:199)",
    },
    "sym-etavec": {
      sym: "η_k = (δ_k[, v_k])ᵀ",
      cat: "Pad Matrices",
      unit: "rad, m",
      desc: "Internal coordinates of tilting pad k (tilt angle δ_k and, with flexible pivot, radial deflection v_k), eliminated by Schur condensation.",
      ideal: "Empty for rigid fixed-geometry pads",
      code: "PadMatrices.labels (padmatrices.py:195)",
    },
    "sym-omega": {
      sym: "ω",
      cat: "Pad Matrices",
      unit: "rad/s",
      desc: "Excitation / whirl frequency at which pad coordinates are condensed (distinct from rotor speed Ω).",
      ideal: "ω = Ω synchronous; ω = 0 static condensation",
      code: "frequency / whirl_frequency (condense.py:203)",
    },
    "sym-svar": {
      sym: "s = λ",
      cat: "Pad Matrices",
      unit: "1/s",
      desc: "Complex Laplace variable or damped rotor eigenvalue s = ω_n(−ζ + i√(1 − ζ²)); imaginary axis s = iω gives K(ω) and C(ω).",
      ideal: "Passed to pads.impedance(s)",
      code: "s (padmatrices.py:389, condense.py:61)",
    },
    "sym-zeta": {
      sym: "ζ",
      cat: "Pad Matrices",
      unit: "—",
      desc: "Modal damping ratio of a complex rotor eigenvalue s; nonzero ζ causes K(ω_d) + iω_d C(ω_d) to depart from exact D(s).",
      ideal: "Gap is 0% at ζ = 0, 10.4% at ζ = 0.1, 39.7% at ζ = 0.3",
      code: "zeta (impedance comparison)",
    },
    "sym-mpad": {
      sym: "m",
      cat: "Pad Matrices",
      unit: "kg",
      desc: "Mass of one annular-sector pad translating along its flexible pivot direction.",
      ideal: "0.3031 kg per pad on 5-pad benchmark",
      code: "pad_mass (padmatrices.py:145)",
    },
    "sym-io": {
      sym: "I_O",
      cat: "Pad Matrices",
      unit: "kg·m²",
      desc: "Polar mass moment of inertia of the annular-sector pad about the bearing center O.",
      ideal: "m (R_o² + R_i²) / 2",
      code: "inertia_centre (padmatrices.py:146)",
    },
    "sym-ip": {
      sym: "I_P",
      cat: "Pad Matrices",
      unit: "kg·m²",
      desc: "Pad moment of inertia about its pivot axis P via the parallel-axis theorem; governs high-frequency stiffness softening.",
      ideal: "1.147×10⁻⁴ kg·m² per pad on 5-pad benchmark",
      code: "pad_inertia (padmatrices.py:149)",
    },
    "sym-cpad": {
      sym: "c = m r_g sin φ_off",
      cat: "Pad Matrices",
      unit: "kg·m",
      desc: "Off-diagonal inertia coupling between pad tilt δ_k and radial pivot translation v_k (distinct from Couette speed c = U G).",
      ideal: "Identically zero for centered pivots (offset = 0.5)",
      code: "pad_coupling (padmatrices.py:150)",
    },
    "sym-tmat": {
      sym: "T",
      cat: "Pad Matrices",
      unit: "—",
      desc: "3×4 kinematic map from [x, y, δ_k, v_k] to film coordinates [u − v_k n_k, δ_k] for flexible pivots.",
      ideal: "K_k = Tᵀ K_film T + diag(0, 0, k_rot, k_pivot)",
      code: "T (padmatrices.py:314–329)",
    },
    "sym-npiv": {
      sym: "n_k = (cos θ_P,k, sin θ_P,k)ᵀ",
      cat: "Pad Matrices",
      unit: "—",
      desc: "Unit outward radial vector pointing from bearing center toward pad k's pivot.",
      ideal: "θ_P,k = θ_LE,k + θ_p,k",
      code: "n / pivot_direction (padmatrices.py:313)",
    },
    "sym-krot": {
      sym: "k_rot",
      cat: "Pad Matrices",
      unit: "N·m/rad",
      desc: "Rotational stiffness of pad k's pivot added to the (δ_k, δ_k) stiffness entry (default 0 for free pivot).",
      ideal: "0 for unconstrained tilting pads",
      code: "k_rotate (padmatrices.py:331)",
    },
    "sym-kpiv": {
      sym: "k_pivot",
      cat: "Pad Matrices",
      unit: "N/m",
      desc: "Radial translational stiffness of pad k's flexible pivot (Hertzian ball-in-socket/button/rocker-back or user-specified).",
      ideal: "Series compliance with oil film softens bearing",
      code: "k_pivot (deform.py:1093, padmatrices.py:332)",
    },
    "sym-zmat": {
      sym: "Z_k(s) = K_k + s C_k + s² M_k",
      cat: "Pad Matrices",
      unit: "N/m, N·m/rad",
      desc: "Unreduced complex dynamic stiffness matrix of pad k on [u; η_k].",
      ideal: "Partitioned into Z_uu, Z_uη, Z_ηu, Z_ηη",
      code: "Z (condense.py:93)",
    },
    "sym-dmat": {
      sym: "D(s)",
      cat: "Pad Matrices",
      unit: "N/m",
      desc: "Exact 2×2 complex condensed dynamic stiffness on journal coordinates u = (x, y) summed over all pads.",
      ideal: "D(iω) = K(ω) + i ω C(ω)",
      code: "PadMatrices.impedance(s) (padmatrices.py:389)",
    },
    "sym-kmat": {
      sym: "K(ω) = Re D(iω)",
      cat: "Pad Matrices",
      unit: "N/m",
      desc: "Condensed 2×2 bearing stiffness matrix [[kxx, kxy], [kyx, kyy]] at whirl frequency ω.",
      ideal: "Falls monotonically over 0–3X on the 5-pad benchmark",
      code: "results.coefficients(i, frequency) (condense.py:242)",
    },
    "sym-cmat": {
      sym: "C(ω) = Im D(iω) / ω",
      cat: "Pad Matrices",
      unit: "N·s/m",
      desc: "Condensed 2×2 bearing damping matrix [[cxx, cxy], [cyx, cyy]] at whirl frequency ω.",
      ideal: "Rises monotonically over 0–3X on the 5-pad benchmark",
      code: "results.coefficients(i, frequency) (condense.py:243)",
    },
    "sym-kblock": {
      sym: "K_k, C_k, M_k",
      cat: "Pad Matrices",
      unit: "SI",
      desc: "Unreduced per-pad stiffness, damping, and mass matrices stored inside PadMatrices for exact condensation at any ω or s.",
      ideal: "3×3 rigid pivot, 4×4 flexible pivot, 2×2 fixed pad",
      code: "pads.K, pads.C, pads.M (padmatrices.py:193)",
    },
  };

  const TERM_DB = {
    "term-film-ecc": {
      sym: "Eccentric journal clearance profile",
      unit: "m",
      desc: "Machined pad clearance C_p modulated by journal center displacement −x_j cos θ_g − y_j sin θ_g.",
      code: "film_thickness_jit (_numba_kernels.py:2084)",
    },
    "term-film-preload": {
      sym: "Preload converging-lobe offset",
      unit: "m",
      desc: "Shift of pad center of curvature toward bearing center by (C_p − C_b) = m_p C_p, pinching the clearance to C_b at the pivot.",
      code: "-preload_new_p * cp_new_p * cos(θ − θ_p) (kernel:2088)",
    },
    "term-film-tilt": {
      sym: "Pad tilt clearance change",
      unit: "m",
      desc: "Linearized clearance wedge −(R + C_b + t) δ_k sin(θ − θ_p); positive CCW tilt closes the trailing edge (θ > θ_p) and opens the leading edge.",
      code: "-radius * tilt_angle_p * sin(θ − θ_p) (kernel:2089)",
    },
    "term-film-def": {
      sym: "Pivot deflection & pad/shaft deformation",
      unit: "m",
      desc: "Adds outward flexible-pivot movement v_k cos(θ − θ_p) plus mechanical/thermal surface crowning Δh_def.",
      code: "+ dh_n[p, node] & cb_new (kernel:2090)",
    },
    "term-visc-exp": {
      sym: "Two-point exponential viscosity law",
      unit: "Pa·s",
      desc: "Default viscosity law for lubricant names/dicts (matches pre-3.2 ROSS results); sits 11–18% above Walther between 40 and 100 °C.",
      code: "exponential_viscosity() (lubricant.py:147)",
    },
    "term-visc-walther": {
      sym: "ASTM D341 Walther viscosity law",
      unit: "—",
      desc: "Double-log kinematic viscosity relation reproducing realistic petroleum oil curvature between and beyond 40/100 °C table points.",
      code: "walther_viscosity() (lubricant.py:185)",
    },
    "term-prop-lin": {
      sym: "Linear thermal property laws",
      unit: "kg/m³, J/(kg·K)",
      desc: "Temperature-linear density and specific heat about T₁; constant when volumetric_expansion = specific_heat_slope = 0.",
      code: "density_at(), specific_heat_at() (lubricant.py:728–785)",
    },
    "term-api-rho": {
      sym: "API MPMS 11.1 lubricating-oil density",
      unit: "kg/m³",
      desc: "Thermal expansion correlation from 15 °C reference density ρ₁₅, linearized at 40 °C inside from_datasheet().",
      code: "api_density() (lubricant.py:229)",
    },
    "term-cragoe-cp": {
      sym: "Cragoe (1929) specific heat correlation",
      unit: "J/(kg·K)",
      desc: "Petroleum specific heat vs. specific gravity d and Celsius temperature (estimated accuracy 5%).",
      code: "cragoe_specific_heat() (lubricant.py:264)",
    },
    "term-cragoe-k": {
      sym: "Cragoe (1929) thermal conductivity correlation",
      unit: "W/(m·K)",
      desc: "Petroleum thermal conductivity vs. specific gravity d and Celsius temperature (estimated accuracy 10%).",
      code: "cragoe_thermal_conductivity() (lubricant.py:296)",
    },
    "term-re-taylor": {
      sym: "Taylor vortex-onset Reynolds number",
      unit: "—",
      desc: "Critical Reynolds number 41.2 √(R/C_b) for Taylor vortex formation between concentric rotating cylinders.",
      code: "_turbulence_limits() (fluid_film_bearing.py:263)",
    },
    "term-turb-blend": {
      sym: "Transition blending factor s_turb",
      unit: "—",
      desc: "Blends Reichardt eddy viscosity smoothly from 0 (laminar) to 1 (turbulent) across [Re_lower, Re_upper].",
      code: "flow_regime_jit() (_numba_kernels.py:2938–2962)",
    },
    "term-reichardt": {
      sym: "Reichardt wall eddy-viscosity law",
      unit: "Pa·s",
      desc: "Adds turbulent eddy viscosity μ_t/μ = s_turb κ [y⁺ − δ⁺ tanh(y⁺/δ⁺)] across the 3-D cross-film mesh.",
      code: "effective_viscosity_jit() (_numba_kernels.py:3080–3085)",
    },
    "term-rey-poiseuille": {
      sym: "2-D Poiseuille pressure-driven flow divergence",
      unit: "m/s",
      desc: "Circumferential and axial pressure-gradient flow −∇·(h³Γ∇p); 360° pads zero the x term for short-bearing behavior.",
      code: "element_press() (pressure.py:269)",
    },
    "term-rey-couette": {
      sym: "Couette hydrodynamic wedge source",
      unit: "m/s",
      desc: "Surface-drag oil entrainment −∂(U G h)/∂x; a converging gap (∂h/∂x < 0) creates positive source driving hydrodynamic pressure.",
      code: "q = speed_surface * g_e * dhdx_e (pressure.py:279)",
    },
    "term-rey-squeeze": {
      sym: "Squeeze-film damping term −∂h/∂t",
      unit: "m/s",
      desc: "Vanishes in steady equilibrium; produces the velocity-perturbation damping RHS sources Q_ẋ, Q_ẏ, Q_δ̇ in Section 4.",
      code: "_damping_sources() (coefficients.py:473)",
    },
    "term-gg-couette": {
      sym: "Safar–Szeri Couette cross-film integral G",
      unit: "—",
      desc: "Cross-film average of normalized Couette velocity ξ₁(η)/ξ₁(1); equals 1/2 for constant viscosity.",
      code: "g_node (_numba_kernels.py:279)",
    },
    "term-gg-poiseuille": {
      sym: "Safar–Szeri Poiseuille cross-film integral Γ",
      unit: "1/(Pa·s)",
      desc: "Cross-film average of pressure-flow kernel ξ₂(η) − (ξ₂(1)/ξ₁(1))ξ₁(η); equals −1/(12μ) for constant viscosity.",
      code: "gamma_node (_numba_kernels.py:278)",
    },
    "term-d3-vel": {
      sym: "Cross-film velocity profile u_f(η)",
      unit: "m/s",
      desc: "Exact integral of thin-film momentum balance combining variable-viscosity Couette shear and Poiseuille curvature.",
      code: "velocity() (hydrodynamics.py:899)",
    },
    "term-d3-lam": {
      sym: "Laminar isoviscous cross-film limit",
      unit: "—, 1/(Pa·s)",
      desc: "Exact analytical values G = 1/2 and Γ = −1/(12μ) when μ_eff(y) = μ is uniform across the film.",
      code: "Classical Reynolds limit of Safar–Szeri",
    },
    "term-ea-flux": {
      sym: "Elrod–Adams mass flux per unit width",
      unit: "m²/s",
      desc: "Combines Poiseuille diffusion −A∇p with film-fraction-scaled Couette transport c h θ e_x.",
      code: "CavitationGrid.face_flux() (cavitation.py:314)",
    },
    "term-ea-div": {
      sym: "Mass conservation across full and cavitated zones",
      unit: "m/s",
      desc: "Telescoping finite-volume flux balance enforcing JFO rupture and reformation automatically without tracking boundaries.",
      code: "CavitationGrid.residual() (cavitation.py:337)",
    },
    "term-ea-comp": {
      sym: "Giacopini complementarity conditions",
      unit: "Pa, —",
      desc: "Enforces full film (θ = 1) wherever p > p_cav and constant cavitation pressure (p = p_cav) wherever θ < 1.",
      code: "_fischer_burmeister() (cavitation.py:415)",
    },
    "term-d3-fvflux": {
      sym: "Finite-volume discrete face flux",
      unit: "m³/s",
      desc: "Central pressure diffusion k_f(p_L − p_R) plus first-order upwind Couette transport b_f θ_up (Ausas et al. 2007).",
      code: "face_flux() (cavitation.py:331–334)",
    },
    "term-d3-schur": {
      sym: "Node-by-node Schur elimination of complementarity",
      unit: "—",
      desc: "Eliminates the 2×n_free Newton system into one n_free×n_free sparse LU solve for t_schur per iteration (Woloszynski et al. 2015).",
      code: "_newton_step() (cavitation.py:426–449)",
    },
    "term-sommerfeld": {
      sym: "Bearing Sommerfeld number",
      unit: "—",
      desc: "Dimensionless operating parameter (μ N L D / W)(R / C_b)² evaluated with supply viscosity and shaft rev/s.",
      code: "operating_results['sommerfeld'] (bearing_results.py:952)",
    },
    "term-pert-damp": {
      sym: "Squeeze-film damping perturbation sources",
      unit: "—, m",
      desc: "Element RHS sources for x-velocity, y-velocity, and tilt-velocity perturbations solved against one shared banded LU per pad.",
      code: "_damping_sources() (coefficients.py:473–503)",
    },
    "term-pad-mass": {
      sym: "Annular-sector pad mass",
      unit: "kg",
      desc: "Solid pad mass ρ_pad L β (R_o² − R_i²) / 2 entering M_k[3, 3] for flexible pivots.",
      code: "pad_inertia_about_pivot() (padmatrices.py:145)",
    },
    "term-pad-io": {
      sym: "Polar inertia about bearing center O",
      unit: "kg·m²",
      desc: "Annular-sector moment of inertia m (R_o² + R_i²) / 2 about the shaft axis before shifting to the pivot.",
      code: "inertia_centre (padmatrices.py:146)",
    },
    "term-pad-rg": {
      sym: "Annular-sector centroid radius",
      unit: "m",
      desc: "Radial position of the pad center of mass G used in the parallel-axis shift to pivot P.",
      code: "r_g (padmatrices.py:147)",
    },
    "term-pad-ip": {
      sym: "Parallel-axis inertia about pivot P",
      unit: "kg·m²",
      desc: "Exact pad rotational inertia I_P = I_O + m r_P² − 2 m r_P r_g cos φ_off entering M_k[2, 2].",
      code: "inertia (padmatrices.py:149)",
    },
    "term-pad-couple": {
      sym: "Offset-pivot inertia coupling",
      unit: "kg·m",
      desc: "Cross-inertia c = m r_g sin φ_off coupling tilt δ_k and radial pivot motion v_k; zero for centered pivots.",
      code: "coupling (padmatrices.py:150)",
    },
    "term-flex-map": {
      sym: "Flexible-pivot congruence transformation",
      unit: "N/m, N·m/rad",
      desc: "Maps 3×3 film matrix onto [x, y, δ_k, v_k] using relative journal motion u − v_k n_k and adds diag(0, 0, k_rot, k_pivot).",
      code: "PadMatrices.from_blocks() (padmatrices.py:329–332)",
    },
    "term-cond-zk": {
      sym: "Unreduced pad dynamic stiffness Z_k(s)",
      unit: "N/m, N·m/rad",
      desc: "Combines pad stiffness K_k, damping s C_k, and inertia s² M_k on [u; η_k].",
      code: "dynamic_matrix() (condense.py:93)",
    },
    "term-cond-schur": {
      sym: "Exact Schur complement condensation D(s)",
      unit: "N/m",
      desc: "Eliminates internal pad DOFs η_k per pad and sums onto the 2×2 journal coordinates u = (x, y).",
      code: "dynamic_matrix() (condense.py:105)",
    },
    "term-cond-kc": {
      sym: "Frequency-dependent condensed K(ω) & C(ω)",
      unit: "N/m, N·s/m",
      desc: "Real and imaginary/ω parts of D(iω) at whirl frequency ω (using closed-form condense_static at ω = 0).",
      code: "condense() (condense.py:242–243)",
    },
    "term-d4-static": {
      sym: "Closed-form static condensation (ω = 0)",
      unit: "N/m, N·s/m",
      desc: "Exact ω → 0 limits for both stiffness K(0) and finite damping C(0) without dividing by ω.",
      code: "condense_static() (condense.py:143–147)",
    },
    "term-d4-kinf": {
      sym: "High-frequency asymptote (ω → ∞)",
      unit: "N/m, N·s/m",
      desc: "Mathematical asymptote K_∞ = Σ(K_uu − C_uη M_ηη⁻¹ C_ηu) with pad inertia; NOT a stiffness to use in a rotor model.",
      code: "condense_limit() (condense.py:198–199)",
    },
  };

  // =========================================================================
  // 14. Verbatim Source Slices for Right-Side Code Inspector (CODE_DB)
  // =========================================================================
  const CODE_DB = {
    "film-thickness": {"file":"ross/bearings/fluid_film/_numba_kernels.py","badge":"_numba_kernels.py:2082-2118","shortBadge":"film_thickness","symbol":"film_thickness_jit()","eqLabel":"Sec. 1 · Local Film Thickness","eqAnchor":"#eq-film-thickness","summary":"Evaluates local pad film thickness h(theta) from machined clearance C_p, journal offset (xj, yj), preload, pad tilt delta_k, deformation dh_n, and optional pocket/taper ramps.","hunks":[{"label":"film_thickness_jit — nodal h(theta) & taper ramps","start":2082,"focus":[2083,2084,2085,2086,2087,2088,2089],"folds":[{"start":2091,"end":2104,"label":"pocket depth & unloaded-pad uniform C_p guard"},{"start":2105,"end":2118,"label":"leading- and trailing-edge taper ramps"}],"code":"        xr_rad = x_reynolds_rad[p, node]\n        base_partial = (\n            cp_new_p\n            - xj * np.cos(leading_angle_rad_p + xr_rad)\n            - yj * np.sin(leading_angle_rad_p + xr_rad)\n            - preload_new_p * cp_new_p * np.cos(xr_rad - x_pivot_rad_p)\n            - radius * tilt_angle_p * np.sin(xr_rad - x_pivot_rad_p)\n            + dh_n[p, node]\n        )\n        if region == 0:  # pocket\n            h_n[p, node] = base_partial + depth_track_p\n            if unloaded_p and special:\n                h_n[p, node] = cp_new_p + depth_track_p\n        else:\n            h_n[p, node] = base_partial\n            if unloaded_p and special:\n                h_n[p, node] = cp_new_p\n\n        # Small clearance excluding the pocket depth.\n        h_ns[node] = base_partial\n        if unloaded_p and special:\n            h_ns[node] = cp_new_p\n\n        # Leading-edge taper.\n        if x_reynolds[p, node] < length_ramp_le_p and length_ramp_le_p > 1.0e-6:\n            ramp = dh_ramp_le_p * (1.0 - x_reynolds[p, node] / length_ramp_le_p)\n            h_n[p, node] += ramp\n            h_ns[node] += ramp\n\n        # Trailing-edge taper.\n        if (\n            x_reynolds[p, node] > (pad_length_p - length_ramp_te_p)\n            and length_ramp_te_p > 1.0e-6\n        ):\n            ramp = dh_ramp_te_p * (\n                1.0 - ((pad_length_p - x_reynolds[p, node]) / length_ramp_te_p)\n            )"}],"lineLinks":{"sym-h":[2083,2096],"sym-cp":[2084,2087],"sym-xj":[2085],"sym-yj":[2086],"sym-thetale":[2085,2086],"sym-thetaang":[2082,2085,2086,2087,2088],"sym-thetag":[2085,2086],"sym-mp":[2087],"sym-thetap":[2087,2088],"sym-r":[2088],"sym-cb":[2088],"sym-tpad":[2088],"sym-delta":[2088],"sym-dhdef":[2089],"term-film-ecc":[2084,2085,2086],"term-film-preload":[2087],"term-film-tilt":[2088],"term-film-def":[2089]},"lineNotes":{"2084":["term-film-ecc","C_p − x_j cos(θ_g) − y_j sin(θ_g)"],"2087":["term-film-preload","−(C_p − C_b) cos(θ − θ_p)"],"2088":["term-film-tilt","−(R + C_b + t) δ_k sin(θ − θ_p)"],"2089":["term-film-def","+ Δh_def (elastic + thermal + pivot)"]}},
    "resolve-lubricant": {"file":"ross/bearings/fluid_film_bearing.py","badge":"fluid_film_bearing.py:170-215","shortBadge":"_resolve_lubricant","symbol":"_resolve_lubricant()","eqLabel":"Sec. 2.1 · Lubricant Precedence","eqAnchor":"#eq-lubricant-laws","summary":"Resolves string, dict, or Lubricant inputs into engine properties and viscosity-law parameters, warning if an explicit viscosity_model conflicts with a Lubricant's own law.","hunks":[{"label":"_resolve_lubricant — precedence & Walther law pack","start":170,"focus":[176,178,184,188,202,208,209,210,211],"folds":[{"start":189,"end":196,"label":"specific_heat/conductivity checks & isoviscous temp2"}],"code":"            warnings.warn(\n                f\"the lubricant carries its own viscosity law: {own!r} is used \"\n                f\"and viscosity_model={viscosity_model!r} is ignored\",\n                UserWarning,\n                skip_file_prefixes=_INTERNAL_FILES,\n            )\n        model = own\n    else:\n        model = \"exponential\" if viscosity_model is None else viscosity_model\n\n    no_law = {\"lube_model\": 0}\n    if own is None and model == \"exponential\":\n        return _lubricant_properties(lubricant), no_law, model\n\n    if isinstance(lubricant, Lubricant):\n        oil = lubricant\n    else:\n        _lubricant_properties(lubricant)  # the errors of a name or dict\n        oil = Lubricant.create(lubricant, model)\n    for name in (\"specific_heat\", \"thermal_conductivity\"):\n        if getattr(oil, name) is None:\n            raise ValueError(\n                f\"the lubricant has no {name}; the journal bearing needs it\"\n            )\n    temp2 = oil.temperature_2\n    if oil.isoviscous and temp2 == oil.temperature_1:\n        temp2 = oil.temperature_1 + 1.0  # the exponential law needs two temperatures\n    properties = {\n        \"viscosity1\": float(oil.viscosity_1),\n        \"temp1\": float(oil.temperature_1),\n        \"viscosity2\": float(oil.viscosity_2),\n        \"temp2\": float(temp2),\n        \"lube_density\": float(oil.density_at(temperature)),\n        \"lube_cp\": float(oil.specific_heat_at(temperature)),\n        \"lube_conduct\": float(oil.thermal_conductivity_at(temperature)),\n    }\n    if model == \"exponential\" or oil.isoviscous:\n        return properties, no_law, model\n    law = {\n        \"lube_model\": 1,\n        \"walther_a\": float(oil.walther_a),\n        \"walther_b\": float(oil.walther_b),\n        \"walther_density\": float(oil.density),\n        \"walther_expansion\": float(oil.volumetric_expansion),\n    }\n    return properties, law, model"}],"lineLinks":{"sym-mu":[198,200],"sym-temp":[199,201],"sym-rho":[202,212],"sym-cph":[203],"sym-kcond":[204],"sym-walta":[210,211],"sym-av":[213]},"lineNotes":{"178":["term-visc-exp","default law: exponential"],"202":["sym-rho","ρ(T_sup) evaluated at supply temperature"],"209":["term-visc-walther","lube_model=1 activates Walther in kernels"]}},
    "lubricant-laws": {"file":"ross/bearings/film/lubricant.py","badge":"film/lubricant.py:147-324, 607-640","shortBadge":"lubricant.py","symbol":"exponential / walther / from_datasheet","eqLabel":"Sec. 2.1 · Viscosity & Oil Properties","eqAnchor":"#eq-lubricant-laws","summary":"Implements two-point exponential and ASTM D341 Walther viscosity laws, API MPMS 11.1 density, Cragoe specific heat and thermal conductivity, and the ISO 3104 datasheet constructor.","hunks":[{"label":"exponential_viscosity & walther_viscosity","start":147,"focus":[176,177,220,221],"folds":[{"start":150,"end":175,"label":"exponential_viscosity docstring"},{"start":186,"end":219,"label":"walther_viscosity docstring"}],"code":"def exponential_viscosity(\n    viscosity_1, viscosity_2, temperature_1, temperature_2, temperature\n):\n    \"\"\"Two-point exponential viscosity law ``mu_1 exp(beta (T - T_1))``.\n\n    ``beta = ln(mu_2 / mu_1) / (T_2 - T_1)``. The journal engine evaluates it\n    with numpy (``fluid_film.state.Lubricant.viscosity_at``) and in its numba\n    kernels (:func:`exponential_viscosity_jit`, the same source compiled), and\n    :class:`Lubricant` with ``viscosity_model=\"exponential\"``.\n\n    Parameters\n    ----------\n    viscosity_1, viscosity_2 : float\n        Dynamic viscosity at ``temperature_1`` and ``temperature_2``, Pa*s.\n    temperature_1, temperature_2 : float\n        Table temperatures, K (different).\n    temperature : float or array_like\n        Temperature, K.\n\n    Returns\n    -------\n    float or numpy.ndarray\n        Dynamic viscosity, Pa*s.\n\n    Examples\n    --------\n    >>> round(float(exponential_viscosity(0.04, 0.01, 313.15, 373.15, 343.15)), 12)\n    0.02\n    \"\"\"\n    beta = np.log(viscosity_2 / viscosity_1) / (temperature_2 - temperature_1)\n    return viscosity_1 * np.exp(beta * (temperature - temperature_1))\n\n\n#: :func:`exponential_viscosity` compiled by numba (scalar arguments), for the\n#: journal kernels.\nexponential_viscosity_jit = njit(cache=True, fastmath=False)(exponential_viscosity)\n\n\ndef walther_viscosity(a, b, density, expansion, t_ref, temperature):\n    \"\"\"Walther (ASTM D341) dynamic viscosity.\n\n    ``log10(log10(nu + 0.7)) = a - b log10(T)`` with the kinematic viscosity\n    ``nu`` in mm^2/s (cSt) and ``T`` in K, converted to a dynamic viscosity\n    with the linear density ``density (1 - expansion (T - t_ref))``. This is\n    the law of :meth:`Lubricant.viscosity` with ``viscosity_model=\"walther\"``\n    (same arithmetic): the result is ``nu * 1e-6 * rho(T)``, Pa*s.\n\n    Parameters\n    ----------\n    a, b : float\n        Walther constants (:attr:`Lubricant.walther_a`,\n        :attr:`Lubricant.walther_b`).\n    density : float\n        Density at ``t_ref``, kg/m^3.\n    expansion : float\n        Volumetric expansion coefficient, 1/K.\n    t_ref : float\n        Reference temperature of the density, K.\n    temperature : float or array_like\n        Temperature, K.\n\n    Returns\n    -------\n    float or numpy.ndarray\n        Dynamic viscosity, Pa*s.\n\n    Examples\n    --------\n    >>> oil = Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0)\n    >>> mu = walther_viscosity(oil.walther_a, oil.walther_b, 855.0, 0.0, 313.15, 373.15)\n    >>> round(float(mu), 12)\n    0.0054\n    \"\"\"\n    nu = 10.0 ** (10.0 ** (a - b * np.log10(temperature))) - _WALTHER_SHIFT\n    return nu * 1e-6 * (density * (1.0 - expansion * (temperature - t_ref)))\n"},{"label":"api_density & Cragoe c_p / k correlations","start":229,"focus":[258,259,260,291,292,322,323],"folds":[{"start":230,"end":255,"label":"api_density docstring"},{"start":265,"end":290,"label":"cragoe_specific_heat docstring"},{"start":297,"end":321,"label":"cragoe_thermal_conductivity docstring"}],"code":"def api_density(rho15, temperature):\n    \"\"\"Density of a lubricating oil, API MPMS 11.1 (ASTM D1250) form.\n\n    ``rho(T) = rho15 exp(-a15 dT (1 + 0.8 a15 dT))`` with\n    ``a15 = K1 / rho15``, ``K1 = 0.6278 kg/(m^3 K)`` (``K0 = 0``, the\n    lubricating-oil constants) and ``dT = T - 288.15 K``. The form and the\n    constant ``K1`` have not been checked against a copy of the standard.\n\n    Parameters\n    ----------\n    rho15 : float, pint.Quantity\n        Density at 15 C, kg/m^3.\n    temperature : float, array_like, pint.Quantity\n        Temperature, K.\n\n    Returns\n    -------\n    float or numpy.ndarray\n        Density, kg/m^3 (``rho15`` exactly at 15 C).\n\n    Examples\n    --------\n    >>> api_density(870.0, 288.15)\n    870.0\n    >>> round(float(api_density(870.0, 313.15)), 3)\n    854.223\n    \"\"\"\n    rho15 = float(_to_base_unit(rho15, \"kg/m**3\"))\n    t = np.asarray(_to_base_unit(temperature, \"K\"), dtype=float)\n    a15 = _API_K1 / rho15\n    dt = t - _T15\n    rho = rho15 * np.exp(-a15 * dt * (1.0 + 0.8 * a15 * dt))\n    return rho if rho.ndim else float(rho)\n\n\ndef cragoe_specific_heat(specific_gravity, temperature):\n    \"\"\"Specific heat of a petroleum oil, Cragoe (1929).\n\n    ``c_p = (1684 + 3.39 t) / sqrt(d)`` J/(kg K), with ``t`` in C and ``d``\n    the specific gravity at 60/60 F: equation (5) of Cragoe (1929),\n    ``c = (0.388 + 0.00045 t_F) / sqrt(d)`` Btu/(lb F), converted to SI and\n    rounded (1684.8 and 3.391 with the international-table calorie). The\n    publication gives it for ``d`` from 0.72 to 0.96 and 0 to 400 C, with\n    an estimated accuracy of 5 %.\n\n    Parameters\n    ----------\n    specific_gravity : float\n        Specific gravity ``d`` at 60/60 F.\n    temperature : float, array_like, pint.Quantity\n        Temperature, K.\n\n    Returns\n    -------\n    float or numpy.ndarray\n        Specific heat, J/(kg K).\n\n    Examples\n    --------\n    >>> round(float(cragoe_specific_heat(0.8718, 313.15)), 1)\n    1948.8\n    \"\"\"\n    t = np.asarray(_to_base_unit(temperature, \"K\"), dtype=float) - 273.15\n    cp = (1684.0 + 3.39 * t) / np.sqrt(float(specific_gravity))\n    return cp if cp.ndim else float(cp)\n\n\ndef cragoe_thermal_conductivity(specific_gravity, temperature):\n    \"\"\"Thermal conductivity of a petroleum oil, Cragoe (1929).\n\n    ``k = 0.1172 (1 - 0.00054 t) / d`` W/(m K), with ``t`` in C and ``d``\n    the specific gravity at 60/60 F: equation (4) of Cragoe (1929),\n    ``K = 0.813 [1 - 0.0003 (t_F - 32)] / d`` Btu in/(h ft^2 F), converted\n    to SI and rounded (0.11726). The publication gives it for ``d`` from\n    0.78 to 0.95 and 0 to 200 C, with an estimated accuracy of 10 %.\n\n    Parameters\n    ----------\n    specific_gravity : float\n        Specific gravity ``d`` at 60/60 F.\n    temperature : float, array_like, pint.Quantity\n        Temperature, K.\n\n    Returns\n    -------\n    float or numpy.ndarray\n        Thermal conductivity, W/(m K).\n\n    Examples\n    --------\n    >>> round(float(cragoe_thermal_conductivity(0.8718, 313.15)), 4)\n    0.1315\n    \"\"\"\n    t = np.asarray(_to_base_unit(temperature, \"K\"), dtype=float) - 273.15\n    k = 0.1172 * (1.0 - 0.00054 * t) / float(specific_gravity)\n    return k if k.ndim else float(k)"},{"label":"Lubricant.from_datasheet — 40/100 °C fit","start":607,"focus":[615,616,619,623,626,627],"folds":[{"start":607,"end":613,"label":"unit conversion & positivity checks"}],"code":"        nu_40 = _to_base_unit(nu40, \"m**2/s\")\n        nu_100 = _to_base_unit(nu100, \"m**2/s\")\n        rho_15 = _to_base_unit(rho15, \"kg/m**3\")\n        for label, value in ((\"nu40\", nu_40), (\"nu100\", nu_100), (\"rho15\", rho_15)):\n            if not (np.isfinite(value) and value > 0.0):\n                raise ValueError(f\"{label} must be positive and finite, got {value!r}\")\n        nu_40, nu_100, rho_15 = float(nu_40), float(nu_100), float(rho_15)\n        if volumetric_expansion is None:\n            a15 = _API_K1 / rho_15\n            volumetric_expansion = a15 * (1.0 + 1.6 * a15 * (_T40 - _T15))\n        else:\n            volumetric_expansion = float(_to_base_unit(volumetric_expansion, \"1/K\"))\n        density = api_density(rho_15, _T40)\n        gravity = rho_15 / _RHO_WATER_60F\n        specific_heat_slope = 0.0\n        if specific_heat is None:\n            specific_heat = cragoe_specific_heat(gravity, _T40)\n            specific_heat_slope = 3.39 / np.sqrt(gravity)\n        if thermal_conductivity is None:\n            thermal_conductivity = cragoe_thermal_conductivity(gravity, _T40)\n        density_100 = density * (1.0 - volumetric_expansion * (_T100 - _T40))\n        return cls(\n            nu_40 * density,\n            _T40,\n            nu_100 * density_100,\n            _T100,\n            density,\n            viscosity_model=viscosity_model,\n            name=name,\n            specific_heat=specific_heat,\n            thermal_conductivity=thermal_conductivity,\n            volumetric_expansion=volumetric_expansion,\n            specific_heat_slope=specific_heat_slope,\n        )"}],"lineLinks":{"sym-mu":[177,221],"sym-betaexp":[176,177],"sym-temp":[176,177,220,221,259],"sym-nu":[220,221],"sym-walta":[220],"sym-rho":[221,260,619,627],"sym-av":[221,616,627],"sym-rho15":[258,260,615,619,620],"sym-a15":[258,260,615,616],"sym-cph":[292,623],"sym-kcond":[323,626],"sym-tc":[291,292,322,323],"sym-sgrav":[292,323,620],"term-visc-exp":[176,177],"term-visc-walther":[220,221],"term-api-rho":[258,259,260],"term-cragoe-cp":[291,292],"term-cragoe-k":[322,323]},"lineNotes":{"176":["sym-betaexp","β_exp = ln(μ₂/μ₁) / (T₂ − T₁)"],"177":["term-visc-exp","μ₁ exp[β_exp (T − T₁)]"],"220":["term-visc-walther","ν = 10^(10^(A − B log₁₀ T)) − 0.7"],"221":["sym-mu","μ = 10⁻⁶ ν ρ(T)"],"260":["term-api-rho","ρ₁₅ exp(−a₁₅ ΔT (1 + 0.8 a₁₅ ΔT))"],"292":["term-cragoe-cp","c_p = (1684 + 3.39 t_C) / √d"],"323":["term-cragoe-k","k = 0.1172 (1 − 0.00054 t_C) / d"],"616":["sym-av","API density linearized at 40 °C"]}},
    "turbulence-limits": {"file":"ross/bearings/fluid_film_bearing.py","badge":"fluid_film_bearing.py:218-273","shortBadge":"_turbulence_limits","symbol":"_turbulence_limits()","eqLabel":"Sec. 2.2 · Taylor Onset Limits","eqAnchor":"#eq-turbulence","summary":"Maps numeric or 'taylor' re_laminar / re_turbulent arguments into (re_lower, re_upper) using Taylor's vortex onset Re_c = 41.2 sqrt(R / C_b).","hunks":[{"label":"_turbulence_limits — default 500/1000 vs. 'taylor'","start":218,"focus":[258,259,260,261,262,263,264,265],"folds":[{"start":219,"end":254,"label":"_turbulence_limits docstring & examples"}],"code":"def _turbulence_limits(re_laminar, re_turbulent, radius, clearance):\n    \"\"\"Laminar and turbulent Reynolds limits of an element.\n\n    ``re_laminar=\"taylor\"`` sets the laminar limit to Taylor's onset of\n    vortex flow, ``Re_c = 41.2 sqrt(R / C_b)``. ``re_turbulent=None`` is\n    1000 with a numerical laminar limit and ``2 Re_c`` with\n    ``re_laminar=\"taylor\"``; ``re_turbulent=\"taylor\"`` is ``2 Re_c`` with any\n    laminar limit; a number is used as given. With ``\"taylor\"`` the limits\n    must increase; numerical limits are not checked.\n\n    Parameters\n    ----------\n    re_laminar : float or str\n        The element's laminar limit, a number or ``\"taylor\"``.\n    re_turbulent : float, str or None\n        The element's turbulent limit, a number, ``\"taylor\"`` or None.\n    radius, clearance : float\n        Journal radius and radial clearance ``C_b``, m.\n\n    Returns\n    -------\n    tuple of float\n        ``(re_lower, re_upper)``.\n\n    Raises\n    ------\n    ValueError\n        A string other than ``\"taylor\"``, or ``\"taylor\"`` limits that are\n        not increasing.\n\n    Examples\n    --------\n    >>> [round(v, 1) for v in _turbulence_limits(\"taylor\", None, 0.15, 250e-6)]\n    [1009.2, 2018.4]\n    >>> _turbulence_limits(500, None, 0.15, 250e-6)\n    (500.0, 1000.0)\n    \"\"\"\n    for name, value in ((\"re_laminar\", re_laminar), (\"re_turbulent\", re_turbulent)):\n        if isinstance(value, str) and value != \"taylor\":\n            raise ValueError(f\"{name} must be a number or 'taylor', not {value!r}\")\n    if \"taylor\" not in (re_laminar, re_turbulent):\n        if re_turbulent is None:\n            re_turbulent = _RE_TURBULENT_DEFAULT\n        return float(re_laminar), float(re_turbulent)\n    re_c = 41.2 * np.sqrt(float(radius) / float(clearance))\n    lower = re_c if re_laminar == \"taylor\" else float(re_laminar)\n    if re_turbulent is None or re_turbulent == \"taylor\":\n        upper = 2.0 * re_c\n    else:\n        upper = float(re_turbulent)\n    if not lower < upper:\n        raise ValueError(\n            \"with 'taylor' the turbulence limits must satisfy re_laminar < \"\n            f\"re_turbulent, got {lower!r} and {upper!r}\"\n        )\n    return float(lower), float(upper)"}],"lineLinks":{"sym-retaylor":[262,263,265],"sym-relam":[261,263,265,273],"sym-r":[262],"sym-cb":[262],"term-re-taylor":[262]},"lineNotes":{"262":["term-re-taylor","Re_Taylor = 41.2 √(R / C_b)"],"265":["sym-relam","Re_upper = 2 Re_Taylor by convention"]}},
    "turbulence-reichardt": {"file":"ross/bearings/fluid_film/_numba_kernels.py","badge":"_numba_kernels.py:2936-2976, 3045-3089","shortBadge":"Reichardt / Re_max","symbol":"flow_regime_jit & effective_viscosity_jit","eqLabel":"Sec. 2.2 · Flow Regime & Eddy Viscosity","eqAnchor":"#eq-turbulence","summary":"Computes local Reynolds number Re_n = rho U h / mu_avg, transition blending factor s_turb, wall distance y+, and Reichardt's cross-film effective viscosity mu_eff.","hunks":[{"label":"flow_regime_jit — Re_max & transition factor s_turb","start":2932,"focus":[2936,2937,2943,2946,2948,2949,2950,2968],"folds":[{"start":2956,"end":2967,"label":"pressure-dam region duplicate regime blend"}],"code":"        inte_trap = 0.0\n        for ii in range(jlo, limit2):\n            h = t[ii + 1] - t[ii]\n            inte_trap += 0.5 * h * (f[ii + 1] + f[ii])\n        vis_n_average[p, node] = inte_trap / h_n[p, node]\n        re_n = lube_density * speed_surface * h_n[p, node] / vis_n_average[p, node]\n        if region == 0:\n            re_max_track = max(re_max_track, re_n)\n        else:\n            re_max_dam = max(re_max_dam, re_n)\n\n    if re_max_track < re_lower:\n        flow_regime_track_p = 0\n        scale_turb_track_p = 0.0\n    elif re_lower <= re_max_track < re_upper:\n        flow_regime_track_p = 1\n        scale_turb_track_p = (\n            1.0\n            - ((re_upper - re_max_track) / (re_upper - re_lower)) ** turb_scal_fac_exp\n        )\n    else:\n        flow_regime_track_p = 2\n        scale_turb_track_p = 1.0\n\n    if re_max_dam < re_lower:\n        flow_regime_dam_p = 0\n        scale_turb_dam_p = 0.0\n    elif re_lower <= re_max_dam < re_upper:\n        flow_regime_dam_p = 1\n        scale_turb_dam_p = (\n            1.0 - ((re_upper - re_max_dam) / (re_upper - re_lower)) ** turb_scal_fac_exp\n        )\n    else:\n        flow_regime_dam_p = 2\n        scale_turb_dam_p = 1.0\n\n    re_max_p = max(re_max_track, re_max_dam)\n\n    return (\n        flow_regime_track_p,\n        scale_turb_track_p,\n        flow_regime_dam_p,\n        scale_turb_dam_p,\n        re_max_p,\n    )"},{"label":"effective_viscosity_jit — wall y+ & Reichardt eddy viscosity","start":3045,"focus":[3050,3051,3052,3053,3082,3083,3084,3085,3087],"folds":[{"start":3062,"end":3080,"label":"pressure-dam wall-distance branch"}],"code":"        for j in range(1, nf + 1):\n            m = match_nodes_xz[node, j - 1]\n            if region == 0:\n                if j <= nf // 2:\n                    wall = match_nodes_xz[node, 0]\n                    y_plus = (\n                        (y_3d[p, m] - pad_thickness)\n                        * (shear_stress[p, wall] * lube_density) ** 0.5\n                        / vis_n_average[p, node]\n                    )\n                else:\n                    wall = match_nodes_xz[node, nf - 1]\n                    y_plus = (\n                        (h_n[p, node] - y_3d[p, m] + pad_thickness)\n                        * (shear_stress[p, wall] * lube_density) ** 0.5\n                        / vis_n_average[p, node]\n                    )\n            else:\n                mid = tbl + tcore + dbl + (dcore + 1) // 2\n                if tbl + tcore < j <= mid:\n                    wall = match_nodes_xz[node, tbl + tcore + 1 - 1]\n                    y_plus = (\n                        (y_3d[p, m] - pad_thickness - depth_track[p])\n                        * (shear_stress[p, wall] * lube_density) ** 0.5\n                        / vis_n_average[p, node]\n                    )\n                elif mid < j <= nf:\n                    wall = match_nodes_xz[node, nf - 1]\n                    y_plus = (\n                        (h_n[p, node] - y_3d[p, m] + pad_thickness + depth_track[p])\n                        * (shear_stress[p, wall] * lube_density) ** 0.5\n                        / vis_n_average[p, node]\n                    )\n                else:\n                    y_plus = 0.0\n\n            y_plus_max = max(y_plus_max, y_plus)\n            vis_eddy_3d[p, m] = (\n                scale_turb\n                * reichardt_kappa\n                * (y_plus - reichardt_delta * np.tanh(y_plus / reichardt_delta))\n            )\n            vis_effect_3d[p, m] = vis_n_3d[p, m] * (1.0 + vis_eddy_3d[p, m])\n\n    return y_plus_max"}],"lineLinks":{"sym-remax":[2939,2943,2946,2950,2968],"sym-relam":[2943,2946,2950],"sym-sturb":[2945,2948,2954,3083],"sym-yplus":[3050,3057,3085],"sym-mueff":[3087],"sym-mu":[2936,3053,3087],"sym-rho":[2937,3052],"sym-u":[2937],"sym-h":[2936,2937,3058],"term-turb-blend":[2948,2949,2950],"term-reichardt":[3082,3083,3084,3085,3087]},"lineNotes":{"2937":["sym-remax","local Re_n = ρ U h / μ_avg"],"2950":["term-turb-blend","s_turb = 1 − ((Re_up − Re_max)/(Re_up − Re_low))^α"],"3050":["sym-yplus","y⁺ = y_wall √(τ_w ρ) / μ_avg"],"3085":["term-reichardt","s_turb κ (y⁺ − δ⁺ tanh(y⁺/δ⁺))"],"3087":["sym-mueff","μ_eff = μ (1 + ν_t / ν)"]}},
    "gamma-g": {"file":"ross/bearings/fluid_film/_numba_kernels.py","badge":"_numba_kernels.py:226-286","shortBadge":"gamma_g","symbol":"gamma_g_node_jit()","eqLabel":"Sec. 3.1 · Cross-Film Integrals","eqAnchor":"#eq-reynolds","summary":"Evaluates Safar-Szeri cross-film viscosity integrals (Gamma, G) at every Reynolds node via trapezoidal quadrature of 1/mu_eff and eta/mu_eff.","hunks":[{"label":"gamma_g_node_jit — trapezoidal ξ₁, ξ₂, Γ, G","start":226,"focus":[254,256,257,263,264,276,277,283,284],"folds":[{"start":237,"end":245,"label":"gamma_g_node_jit docstring"}],"code":"def gamma_g_node_jit(\n    nid,\n    lo,\n    hi,\n    offset,\n    p,\n    match_nodes_xz,\n    y_3d,\n    h_n,\n    vis_effect_3d,\n):\n    \"\"\"Per-node Gamma/G integrals for the perturbation Reynolds system.\n\n    ``nid`` is a 0-based Reynolds node id; ``match_nodes_xz`` stores 0-based\n    3-D node ids and is indexed ``[nid, jj - 1]`` (the cross-film column ``jj``\n    is 1-based, slot ``jj - 1``). ``y_3d``/``vis_effect_3d``/``h_n`` are indexed\n    directly with the 0-based pad row ``p`` and 0-based node ids. ``lo``/``hi``\n    are 1-based inclusive cross-film column bounds (unchanged: they index local\n    scratch buffers, not a mesh array).\n    \"\"\"\n    t = np.zeros(hi, dtype=np.float64)\n    f1 = np.zeros(hi, dtype=np.float64)\n    f2 = np.zeros(hi, dtype=np.float64)\n\n    h_at_nid = h_n[p, nid]\n\n    for jj in range(lo, hi + 1):\n        m = match_nodes_xz[nid, jj - 1]\n        t[jj - 1] = (y_3d[p, m] - offset) / h_at_nid\n        ve = vis_effect_3d[p, m]\n        f1[jj - 1] = 1.0 / ve\n        f2[jj - 1] = t[jj - 1] / ve\n\n    xi1h = 0.0\n    xi2h = 0.0\n    for i in range(lo, hi):\n        h = t[i] - t[i - 1]\n        xi1h += 0.5 * h * (f1[i] + f1[i - 1])\n        xi2h += 0.5 * h * (f2[i] + f2[i - 1])\n\n    integrand_gamma = np.zeros(hi, dtype=np.float64)\n    integrand_g = np.zeros(hi, dtype=np.float64)\n    cum_xi1 = 0.0\n    cum_xi2 = 0.0\n    integrand_gamma[lo - 1] = 0.0\n    integrand_g[lo - 1] = 0.0\n    for jj in range(lo + 1, hi + 1):\n        h = t[jj - 1] - t[jj - 2]\n        cum_xi1 += 0.5 * h * (f1[jj - 1] + f1[jj - 2])\n        cum_xi2 += 0.5 * h * (f2[jj - 1] + f2[jj - 2])\n        integrand_gamma[jj - 1] = cum_xi2 - (xi2h / xi1h) * cum_xi1\n        integrand_g[jj - 1] = cum_xi1 / xi1h\n\n    gamma_node = 0.0\n    g_node = 0.0\n    for i in range(lo, hi):\n        h = t[i] - t[i - 1]\n        gamma_node += 0.5 * h * (integrand_gamma[i] + integrand_gamma[i - 1])\n        g_node += 0.5 * h * (integrand_g[i] + integrand_g[i - 1])\n\n    return gamma_node, g_node"}],"lineLinks":{"sym-eta":[254,257],"sym-mueff":[255,256,257],"sym-xi":[263,264,274,275,276,277],"sym-gamma":[276,283],"sym-gfunc":[277,284],"term-gg-couette":[277,284],"term-gg-poiseuille":[276,283]},"lineNotes":{"254":["sym-eta","η = (y − y_pad) / h ∈ [0, 1]"],"263":["sym-xi","ξ₁(1) = ∫ dη / μ_eff"],"276":["term-gg-poiseuille","ξ₂(η) − (ξ₂(1)/ξ₁(1)) ξ₁(η)"],"277":["term-gg-couette","ξ₁(η) / ξ₁(1)"]}},
    "reynolds-press": {"file":"ross/bearings/fluid_film/pressure.py","badge":"pressure.py:269-292, 657-721","shortBadge":"pressure.py","symbol":"element_press() & press()","eqLabel":"Sec. 3.1 · Q4 Reynolds Assembly & LU","eqAnchor":"#eq-reynolds","summary":"Builds Allaire's 4x4 bilinear Q4 element stiffness, switches 360-degree pads to short-bearing k_x = 0, and solves the banded system with Reynolds cavitation clamping.","hunks":[{"label":"element_press() — Allaire 4x4 Q4 element stiffness","start":269,"focus":[269,278,279,281,292],"folds":[{"start":270,"end":291,"label":"element_press docstring & parameters"}],"code":"def element_press(k_x, k_z, q, l_e, w_e):\n    \"\"\"Build the 4-node element matrix and column of the Reynolds equation.\n\n    The closed-form Q4 element stiffness for the 2nd-order Reynolds operator,\n    after Allaire.\n\n    Parameters\n    ----------\n    k_x, k_z : float\n        Circumferential / axial diffusion coefficients\n        (``h_e**3 * gamma_e``); ``k_x`` is forced to zero for a 360-degree pad.\n    q : float\n        Source term (``speed_surface * g_e * dhdx_e``).\n    l_e, w_e : float\n        Element circumferential length and axial width.\n\n    Returns\n    -------\n    e_matrix_reynolds : numpy.ndarray, shape (4, 4)\n        Element matrix.\n    e_column_reynolds : numpy.ndarray, shape (4,)\n        Element column.\n    \"\"\"\n    return element_press_jit(float(k_x), float(k_z), float(q), float(l_e), float(w_e))"},{"label":"press() — global Q4 assembly, 360° switch & banded LU clamp","start":657,"focus":[658,671,675,708,711,718],"folds":[{"start":676,"end":694,"label":"press_assemble_all_jit argument list"},{"start":696,"end":705,"label":"prescribed Dirichlet boundary pressures"}],"code":"    # Cross-film Gamma and G functions at each node.\n    gamma, g = gamma_g(\n        mesh,\n        pad_index,\n        pads,\n        h_n,\n        vis_effect_3d,\n    )\n\n    # Zero the global system.\n    global_matrix_p, global_column_p = zero_pressure_system(\n        mesh.dim_xz, total_column_reynolds\n    )\n\n    is_360 = abs(arc_length_rad[0] - 2.0 * PI) < 1.0e-6\n\n    # Assemble every element in a single JIT call (eliminates ~14k\n    # per-element Python<->JIT crossings on the full mesh).\n    press_assemble_all_jit(\n        p,\n        mesh.total_elements,\n        np.ascontiguousarray(mesh.e_index, dtype=np.int64),\n        np.ascontiguousarray(mesh.node_i, dtype=np.int64),\n        np.ascontiguousarray(mesh.node_j, dtype=np.int64),\n        np.ascontiguousarray(mesh.node_k, dtype=np.int64),\n        np.ascontiguousarray(mesh.node_l, dtype=np.int64),\n        np.ascontiguousarray(gamma, dtype=np.float64),\n        np.ascontiguousarray(g, dtype=np.float64),\n        h_n,\n        np.ascontiguousarray(dx_reynolds, dtype=np.float64),\n        e_length_reynolds,\n        e_width_reynolds,\n        float(operating.speed_surface),\n        bool(is_360),\n        int(mesh.bandwidth),\n        global_matrix_p,\n        global_column_p,\n    )\n\n    # Include the prescribed nodal pressures.\n    global_matrix_p, global_column_p = include_press(\n        global_matrix_p,\n        global_column_p,\n        mesh.bandwidth,\n        total_bc_reynolds,\n        press_bc_index,\n        prescribed_press,\n        mesh.total_nodes,\n    )\n\n    # Banded LU solve with the Reynolds cavitation floor.\n    global_matrix_p, a_lower, index1, _d = banded.lu_factor(\n        global_matrix_p, mesh.total_nodes, mesh.bandwidth\n    )\n    global_column_p, clamped = banded.lu_solve_cavitating(\n        global_matrix_p,\n        mesh.total_nodes,\n        mesh.bandwidth,\n        a_lower,\n        index1,\n        global_column_p,\n        operating.press_cavitate,\n        return_clamped=True,\n    )\n"}],"lineLinks":{"sym-gamma":[658],"sym-gfunc":[658],"sym-beta":[671],"sym-pcav":[718],"term-rey-poiseuille":[269,675],"term-rey-couette":[269,675]},"lineNotes":{"269":["term-rey-poiseuille","Allaire closed-form Q4 element stiffness"],"671":["sym-beta","360° pad triggers short-bearing k_x = 0"],"711":["sym-pcav","Reynolds cavitation floor p ≥ p_cav in back-sub"]}},
    "elrod-adams": {"file":"ross/bearings/film/cavitation.py","badge":"film/cavitation.py:256-357, 415-450, 562-646","shortBadge":"cavitation.py","symbol":"CavitationGrid / _newton_step / solve_elrod_adams","eqLabel":"Sec. 3.2 · Elrod-Adams LCP","eqAnchor":"#eq-elrod-adams","summary":"Builds node-centered finite-volume pressure/upwind-Couette operators and solves Giacopini's complementarity problem via Fischer-Burmeister Newton-Schur with PDAS watchdog fallback.","hunks":[{"label":"CavitationGrid._build_operators & face_flux / residual","start":256,"focus":[276,277,293,294,304,306,333,334,354,355],"folds":[{"start":258,"end":273,"label":"mesh indexing & periodic wrap faces"},{"start":279,"end":288,"label":"axial z-face conductances"},{"start":315,"end":329,"label":"face_flux docstring"},{"start":338,"end":352,"label":"residual docstring"}],"code":"    def _build_operators(self):\n        nx, nz = self.shape\n        index = np.arange(nx * nz).reshape(nx, nz)\n        width_x = _control_widths(self.x, self.period)\n        width_z = _control_widths(self.z)\n        a = self.diffusion\n        ch = self.couette * self.h\n\n        left = [index[:-1, :].ravel()]\n        right = [index[1:, :].ravel()]\n        gap = np.diff(self.x)[:, None] * np.ones((1, nz))\n        if self.period is not None:\n            left.append(index[-1, :])\n            right.append(index[0, :])\n            wrap = self.period - (self.x[-1] - self.x[0])\n            gap = np.vstack([gap, np.full((1, nz), wrap)])\n        left_x = np.concatenate(left)\n        right_x = np.concatenate(right)\n        a_flat, ch_flat = a.ravel(), ch.ravel()\n        face_width = np.tile(width_z, gap.shape[0])\n        cond_x = face_width * 0.5 * (a_flat[left_x] + a_flat[right_x]) / gap.ravel()\n        couette_x = face_width * 0.5 * (ch_flat[left_x] + ch_flat[right_x])\n\n        if nz > 1:\n            left_z = index[:, :-1].ravel()\n            right_z = index[:, 1:].ravel()\n            gap_z = np.tile(np.diff(self.z), nx)\n            width = np.repeat(width_x, nz - 1)\n            cond_z = width * 0.5 * (a_flat[left_z] + a_flat[right_z]) / gap_z\n        else:\n            left_z = right_z = np.zeros(0, dtype=int)\n            cond_z = np.zeros(0)\n\n        self.face_left = np.concatenate([left_x, left_z])\n        self.face_right = np.concatenate([right_x, right_z])\n        self.face_conductance = np.concatenate([cond_x, cond_z])\n        self.face_couette = np.concatenate([couette_x, np.zeros(cond_z.size)])\n        self.face_upwind = np.where(\n            self.face_couette >= 0.0, self.face_left, self.face_right\n        )\n        self.control_area = np.outer(width_x, width_z)\n\n        n = nx * nz\n        fl, fr, fu = self.face_left, self.face_right, self.face_upwind\n        k = self.face_conductance\n        rows = np.concatenate([fl, fl, fr, fr])\n        cols = np.concatenate([fl, fr, fl, fr])\n        vals = np.concatenate([k, -k, -k, k])\n        self.pressure_operator = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))\n        b = self.face_couette\n        self.fraction_operator = sp.csr_matrix(\n            (\n                np.concatenate([b, -b]),\n                (np.concatenate([fl, fr]), np.concatenate([fu, fu])),\n            ),\n            shape=(n, n),\n        )\n\n    def face_flux(self, p, theta):\n        \"\"\"Return the mass flux through every face, positive from left to right.\n\n        Parameters\n        ----------\n        p : array_like\n            Nodal pressure, Pa.\n        theta : array_like\n            Nodal film fraction.\n\n        Returns\n        -------\n        flux : numpy.ndarray\n            Flux through each face (``x`` faces first, then ``z`` faces), m^3/s\n            (m^2/s for a one-dimensional grid).\n        \"\"\"\n        p = np.ravel(p)\n        theta = np.ravel(theta)\n        return (\n            self.face_conductance * (p[self.face_left] - p[self.face_right])\n            + self.face_couette * theta[self.face_upwind]\n        )\n\n    def residual(self, p, theta):\n        \"\"\"Return the net outflow of every control volume.\n\n        Parameters\n        ----------\n        p : array_like\n            Nodal pressure, Pa.\n        theta : array_like\n            Nodal film fraction.\n\n        Returns\n        -------\n        outflow : numpy.ndarray\n            Net outflow of each control volume, shape ``grid.shape``. At a\n            Dirichlet node it is the flow the boundary supplies to the film.\n        \"\"\"\n        return (\n            self.pressure_operator @ np.ravel(p)\n            + self.fraction_operator @ np.ravel(theta)\n        ).reshape(self.shape)\n"},{"label":"_fischer_burmeister & _newton_step (Schur reduction)","start":415,"focus":[418,421,422,435,436,437,438,440,447,448],"folds":[{"start":427,"end":432,"label":"_newton_step docstring"}],"code":"def _fischer_burmeister(a, b):\n    \"\"\"Return ``phi(a, b)`` and its generalised derivatives ``(da, db)``.\"\"\"\n    r = np.hypot(a, b)\n    phi = a + b - r\n    corner = r == 0.0\n    safe = np.where(corner, 1.0, r)\n    da = np.where(corner, 1.0 - np.sqrt(0.5), 1.0 - a / safe)\n    db = np.where(corner, 1.0 - np.sqrt(0.5), 1.0 - b / safe)\n    return phi, da, db\n\n\ndef _newton_step(state, kp_ffs, kt_ffs, free, n, p_ref):\n    \"\"\"Return the Fischer-Burmeister-Newton step ``(dp, dtheta)`` or None.\n\n    Per free node, the linearised ``phi + da da_ + db db_ = 0`` is solved by\n    ``(delta a, delta b) = -phi (da, db) / (da^2 + db^2) + t (db, -da)``, and\n    the scaled mass equations give the Schur system for ``t``.\n    \"\"\"\n    _, _, mass, phi, da, db, _ = state\n    norm2 = da * da + db * db\n    delta_a0 = -phi * da / norm2\n    delta_b0 = -phi * db / norm2\n    schur = (kp_ffs @ sp.diags(db) + kt_ffs @ sp.diags(da)).tocsc()\n    rhs = -mass - kp_ffs @ delta_a0 + kt_ffs @ delta_b0\n    try:\n        t = splu(schur).solve(rhs)\n    except RuntimeError:\n        return None\n    if not np.all(np.isfinite(t)):\n        return None\n    dp = np.zeros(n)\n    dtheta = np.zeros(n)\n    dp[free] = p_ref * (delta_a0 + db * t)\n    dtheta[free] = -(delta_b0 - da * t)\n    return dp, dtheta\n"},{"label":"solve_elrod_adams — Newton loop, PDAS watchdog & mass balance","start":562,"focus":[563,564,585,586,595,642,644],"folds":[{"start":600,"end":633,"label":"step-halving guard, best-merit & cycle check"}],"code":"    def residual(p, theta):\n        mass = (kp_f @ p + kt_f @ theta) / q_ref\n        phi, da, db = _fischer_burmeister((p[free] - p_cav) / p_ref, 1.0 - theta[free])\n        return mass, phi, da, db\n\n    mass, phi, da, db = residual(p, theta)\n    merit = 0.5 * (mass @ mass + phi @ phi)\n    record = ConvergenceRecord(\"elrod_adams\")\n    record.residual_history.append(max(np.max(np.abs(mass)), np.max(np.abs(phi))))\n    kp_ffs = (kp_ff * (p_ref / q_ref)).tocsc()\n    kt_ffs = (kt_f[:, free] / q_ref).tocsc()\n    best = (p, theta, mass, phi, da, db, merit)\n    stalled = 0\n    active_set = False\n    visited = []\n    for it in range(1, max_iterations + 1):\n        if record.residual_history[-1] <= tol:\n            record.converged, record.reason = True, \"converged\"\n            break\n        if not np.isfinite(record.residual_history[-1]):\n            record.reason = \"nan\"\n            break\n        record.iterations = it\n        if not active_set and stalled >= _WATCHDOG:\n            active_set = True\n            p, theta, mass, phi, da, db, merit = best\n        if active_set:\n            a_min, da_min, db_min = _min_function(\n                (p[free] - p_cav) / p_ref, 1.0 - theta[free]\n            )\n            state = (p, theta, mass, a_min, da_min, db_min, merit)\n        else:\n            state = (p, theta, mass, phi, da, db, merit)\n        step_state = _newton_step(state, kp_ffs, kt_ffs, free, n, p_ref)\n        if step_state is None:\n            record.reason = \"singular\"\n            break\n        dp, dtheta = step_state\n        step = 1.0\n        while True:\n            p_new = p + step * dp\n            theta_new = theta + step * dtheta\n            mass_n, phi_n, da_n, db_n = residual(p_new, theta_new)\n            merit_new = 0.5 * (mass_n @ mass_n + phi_n @ phi_n)\n            finite = np.isfinite(merit_new)\n            if finite or step < 1e-10:\n                break\n            step *= 0.5\n        if not finite:\n            record.residual_history.append(np.nan)\n            record.reason = \"nan\"\n            break\n        p, theta = p_new, theta_new\n        mass, phi, da, db, merit = mass_n, phi_n, da_n, db_n, merit_new\n        record.residual_history.append(max(np.max(np.abs(mass)), np.max(np.abs(phi))))\n        if merit < (1.0 - 1e-4) * best[-1]:\n            best = (p, theta, mass, phi, da, db, merit)\n            stalled = 0\n        else:\n            stalled += 1\n        if active_set and record.residual_history[-1] > tol:\n            if any(abs(merit - old) <= 1e-10 * merit for old in visited):\n                record.reason = \"stalled\"\n                break\n            visited = visited[1 - _MEMORY :] + [merit]\n    else:\n        if record.residual_history[-1] <= tol:\n            record.converged, record.reason = True, \"converged\"\n        else:\n            record.reason = \"max_iterations\"\n    record.warn(stacklevel=2)\n\n    flux = grid.face_flux(p, theta)\n    film = ~(dirichlet[grid.face_left] & dirichlet[grid.face_right])\n    outflow = np.bincount(grid.face_left[film], flux[film], minlength=n) - np.bincount(\n        grid.face_right[film], flux[film], minlength=n\n    )\n    boundary_flow = np.where(dirichlet, outflow, 0.0)\n    flow_in = float(np.sum(np.clip(boundary_flow, 0.0, None)))\n    flow_out = float(-np.sum(np.clip(boundary_flow, None, 0.0)))\n    mass_balance = abs(flow_in - flow_out) / max(flow_in, 1e-3 * q_ref)\n    cavitated = np.zeros(n, dtype=bool)\n    cavitated[free] = (1.0 - theta[free]) > (p[free] - p_cav) / p_ref\n    shape = grid.shape\n    return CavitationSolution("}],"lineLinks":{"sym-adiff":[276],"sym-ccou":[277],"sym-p":[333,354,447,564,644],"sym-thetaff":[334,355,448,564,644],"sym-pcav":[564,644],"sym-pref":[447,564,644],"sym-avar":[418,421,422,435,436],"sym-fbphi":[418,435,436,564],"sym-tvar":[440,447,448],"term-ea-flux":[333,334],"term-ea-div":[354,355,563],"term-ea-comp":[418,564],"term-d3-fvflux":[276,277,333,334],"term-d3-schur":[435,436,437,438,440,447,448]},"lineNotes":{"276":["term-d3-fvflux","central diffusion conductance k_f"],"277":["term-d3-fvflux","face-averaged Couette coefficient b_f"],"334":["term-ea-flux","upwind Couette flux b_f θ_up"],"418":["term-ea-comp","φ(a, b) = a + b − √(a² + b²)"],"437":["term-d3-schur","Schur matrix K_p diag(d_b) + K_θ diag(d_a)"],"440":["sym-tvar","single sparse splu of size n_free"],"585":["sym-fbphi","PDAS active-set fallback after _WATCHDOG=8"],"642":["term-ea-div","discrete boundary mass balance (~1e-15)"]}},
    "cavitation-scope": {"file":"ross/bearings/fluid_film/pressure.py","badge":"pressure.py:927-966 · driver.py:2179-2233","shortBadge":"MC scope & K_mc","symbol":"check_cavitation_model & _mass_conserving_stiffness","eqLabel":"Sec. 3.2 · Mass-Conserving Scope & K","eqAnchor":"#eq-elrod-adams","summary":"Enforces supported model combinations before solving (raising NotImplementedError on full THD, deformation, or starved tilting pads) and computes mass-conserving stiffness by central differences.","hunks":[{"label":"pressure.py — check_cavitation_model() pre-solve guards","start":927,"focus":[935,939,943,948,953,955,962],"folds":[],"code":"    if cavitation_model not in CAVITATION_MODELS:\n        raise ValueError(\n            f\"cavitation_model must be one of {list(CAVITATION_MODELS)}, \"\n            f\"not {cavitation_model!r}\"\n        )\n    if cavitation_model == \"reynolds\":\n        return\n    model = \"cavitation_model='mass_conserving'\"\n    if thermal_type not in MASS_CONSERVING_THERMAL_TYPES:\n        raise NotImplementedError(\n            f\"{model} needs thermal_type None or 'adiabatic', got {thermal_type!r}\"\n        )\n    if deform_type is not None:\n        raise NotImplementedError(\n            f\"{model} needs rigid pads (deform_type None), got {deform_type!r}\"\n        )\n    if operating_type not in MASS_CONSERVING_OPERATING_TYPES:\n        raise NotImplementedError(\n            f\"{model} needs operating_type 'regular_flooded' or \"\n            f\"'starved_condition_even', got {operating_type!r}\"\n        )\n    if operating_type == \"starved_condition_even\" and bearing_type in TILTING_PAD_TYPES:\n        raise NotImplementedError(\n            f\"{model} with operating_type 'starved_condition_even' needs a \"\n            f\"fixed-geometry bearing, got bearing_type {bearing_type!r}\"\n        )\n    if bearing_type == \"pressure_dam\":\n        raise NotImplementedError(f\"{model} does not model the pressure dam\")\n    if abs(float(np.atleast_1d(pad_arc)[0]) - 2.0 * PI) < 1.0e-6:\n        raise NotImplementedError(\n            f\"{model} does not model the 360 deg pad (short-bearing oil seal)\"\n        )\n    boundary = 0.0\n    if operating_type != \"regular_flooded\":\n        boundary = min(0.0, float(ambient_pressure_1), float(ambient_pressure_2))\n    if float(cavitation_pressure) > boundary:\n        raise ValueError(\n            f\"{model} needs the film boundary pressures (lowest {boundary} Pa) at \"\n            f\"or above cavitation_pressure, got {float(cavitation_pressure)} Pa\"\n        )"},{"label":"driver.py — _mass_conserving_stiffness() central differences","start":2179,"focus":[2179,2180,2197,2203,2204,2205,2206,2212],"folds":[{"start":2182,"end":2195,"label":"per-pad stiffness block dict init"}],"code":"    step = 1e-4 * cb\n    tilt_step = step / float(pads.journal_radius)\n    tilts = np.array(g[\"tilt_angle\"], dtype=float)\n    blocks = {\n        name: np.zeros(total_pads)\n        for name in (\n            \"xxi\",\n            \"yxi\",\n            \"xyi\",\n            \"yyi\",\n            \"deltax\",\n            \"deltay\",\n            \"xdelta\",\n            \"ydelta\",\n            \"deltadelta\",\n        )\n    }\n    for k in range(total_pads):\n        if not film.full_film[k]:\n            # A pad cavitated everywhere carries no film force; its force\n            # grows on one side only, so it has no derivative (zero blocks,\n            # as the perturbation solves of the Reynolds model give).\n            continue\n        for column, (dx, dy) in ((\"x\", (step, 0.0)), (\"y\", (0.0, step))):\n            slope = -(\n                pad_load(k, xj + dx, yj + dy, tilts[k])\n                - pad_load(k, xj - dx, yj - dy, tilts[k])\n            ) / (2.0 * step)\n            blocks[f\"x{column}i\"][k] = slope[0]\n            blocks[f\"y{column}i\"][k] = slope[1]\n            if tilting:\n                blocks[f\"delta{column}\"][k] = slope[2]\n        if tilting:\n            slope = -(\n                pad_load(k, xj, yj, tilts[k] + tilt_step)\n                - pad_load(k, xj, yj, tilts[k] - tilt_step)\n            ) / (2.0 * tilt_step)\n            blocks[\"xdelta\"][k] = slope[0]\n            blocks[\"ydelta\"][k] = slope[1]\n            blocks[\"deltadelta\"][k] = slope[2]\n    return CoefficientBlock(\n        float(np.sum(blocks[\"xxi\"])),","file":"ross/bearings/fluid_film/driver.py"}],"lineLinks":{"sym-cb":[2179,2180],"sym-r":[2180],"sym-pcav":[962]},"lineNotes":{"935":["sym-temp","requires thermal_type None or 'adiabatic'"],"939":["sym-dhdef","requires rigid pads (deform_type None)"],"2179":["sym-cb","central difference step ±1e-4 C_b"],"2206":["sym-kblock","finite-difference force slope −ΔF/(2 step)"]}},
    "sweep-chains": {"file":"ross/bearings/fluid_film/sweep.py","badge":"fluid_film/sweep.py:424-453, 585-611","shortBadge":"sweep_chains","symbol":"sweep_chains() & solve_sweep()","eqLabel":"Sec. 3.3 · Warm-Start Chains","eqAnchor":"#ff-loops-svg","summary":"Sorts speeds ascending into deterministic warm-start chains of chunk_size and distributes chains across spawn worker processes running single-threaded BLAS.","hunks":[{"label":"sweep_chains — ascending stable sort & chunking","start":424,"focus":[452,453],"folds":[{"start":425,"end":447,"label":"sweep_chains docstring & examples"}],"code":"def sweep_chains(speeds, chunk_size):\n    \"\"\"Split a list of speeds into warm-start chains.\n\n    The speeds are sorted ascending (a stable sort) and cut into consecutive\n    chains of ``chunk_size`` speeds (the last one may be shorter). The chains\n    depend only on the speeds and ``chunk_size``.\n\n    Parameters\n    ----------\n    speeds : array_like of float\n        Rotor speeds, rad/s, in any order.\n    chunk_size : int\n        Speeds per chain, >= 1.\n\n    Returns\n    -------\n    list of numpy.ndarray of int\n        Each chain as indices into ``speeds``, in ascending speed.\n\n    Examples\n    --------\n    >>> [c.tolist() for c in sweep_chains([300.0, 100.0, 200.0, 400.0], 3)]\n    [[1, 2, 0], [3]]\n    \"\"\"\n    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)):\n        raise TypeError(f\"chunk_size must be an integer, got {chunk_size!r}\")\n    if chunk_size < 1:\n        raise ValueError(f\"chunk_size must be >= 1, got {chunk_size}\")\n    order = np.argsort(np.asarray(speeds, dtype=float).ravel(), kind=\"stable\")\n    return [order[i : i + chunk_size] for i in range(0, order.size, chunk_size)]"},{"label":"solve_sweep — serial vs. worker pool & output reorder","start":585,"focus":[588,598,599,606,608,609,610],"folds":[{"start":589,"end":597,"label":"per-speed solver options dict"}],"code":"    speeds = np.atleast_1d(np.asarray(speeds, dtype=float)).ravel()\n    if speeds.size == 0:\n        return []\n    chains = sweep_chains(speeds, chunk_size if warm_start else 1)\n    options = {\n        \"excitation_ratio\": float(excitation_ratio),\n        \"diagnostics\": bool(diagnostics),\n        \"field_outputs\": bool(field_outputs),\n        \"pad_matrices\": bool(pad_matrices),\n        \"tolerance_scale\": float(_tolerance_scale),\n    }\n    if frequency is not None:\n        options[\"frequency\"] = list(np.atleast_1d(np.asarray(frequency, dtype=float)))\n    jobs = [([float(speeds[i]) for i in chain], chain) for chain in chains]\n    workers = _n_workers(n_jobs, len(jobs))\n    if workers == 1:\n        solved = [\n            _solve_chain(setup, chain_speeds, warm_start, dict(options))\n            for chain_speeds, _ in jobs\n        ]\n    else:\n        solved = _solve_chains_in_processes(setup, jobs, warm_start, options, workers)\n    outputs = [None] * speeds.size\n    for (_, chain), results in zip(jobs, solved, strict=True):\n        for i, out in zip(chain, results, strict=True):\n            outputs[int(i)] = out\n    return outputs"}],"lineLinks":{"sym-bigomega":[452,585,588],"sym-omega":[596,597]},"lineNotes":{"452":["sym-bigomega","stable ascending sort of speed array"],"588":["sym-bigomega","warm_start=False forces 1 speed per chain"],"606":["sym-bigomega","spawn worker pool with blas_single_thread()"]}},
    "diagnostics-budget": {"file":"ross/bearings/fluid_film/diagnostics.py","badge":"fluid_film/diagnostics.py:182-278","shortBadge":"CaseBudget","symbol":"CaseBudget","eqLabel":"Sec. 3.3 · Work Budget & Caps","eqAnchor":"#ff-loops-svg","summary":"Enforces per-case and per-equilibrium Reynolds-solve caps and wall-clock time limits, stopping non-convergent solves cleanly with reason='budget' or 'time_limit'.","hunks":[{"label":"CaseBudget — charge() cap checks & elapsed timer","start":182,"focus":[208,211,242,247,253,257,258],"folds":[{"start":183,"end":205,"label":"CaseBudget docstring & examples"},{"start":227,"end":239,"label":"charge() docstring"},{"start":261,"end":273,"label":"count() non-stopping MC FD counter"}],"code":"class CaseBudget:\n    \"\"\"Reynolds-solve and wall-clock budget of one case.\n\n    Parameters\n    ----------\n    max_reynolds_solves : int, optional\n        Zeroth-order Reynolds solves allowed for the case. Default is the\n        five-pad value of :func:`default_budget`.\n    max_solves_per_call : int, optional\n        Solves allowed within one equilibrium solve (one ``hydrodynamics``\n        call). Default is the five-pad value of :func:`default_budget`.\n    time_limit : float or None, optional\n        Wall-clock limit of the case, s. Default is None (no limit).\n\n    Examples\n    --------\n    >>> budget = CaseBudget(max_reynolds_solves=2)\n    >>> budget.charge(); budget.charge()\n    >>> try:\n    ...     budget.charge()\n    ... except SolverBudgetExceeded as error:\n    ...     error.reason\n    'budget'\n    \"\"\"\n\n    max_reynolds_solves: int = field(\n        default_factory=lambda: default_budget(constants.BUDGET_MIN_PADS)[0]\n    )\n    max_solves_per_call: int = field(\n        default_factory=lambda: default_budget(constants.BUDGET_MIN_PADS)[1]\n    )\n    time_limit: float = None\n    solves: int = 0\n    call_solves: int = 0\n    max_call_solves: int = 0\n    calls: int = 0\n    enabled: bool = True\n    start: float = field(default_factory=time.perf_counter)\n\n    def start_call(self):\n        \"\"\"Start counting the solves of a new equilibrium solve.\"\"\"\n        self.calls += 1\n        self.call_solves = 0\n\n    def charge(self, n=1):\n        \"\"\"Count ``n`` Reynolds solves, or stop the case if they exceed a limit.\n\n        Parameters\n        ----------\n        n : int, optional\n            Number of solves. Default is 1.\n\n        Raises\n        ------\n        SolverBudgetExceeded\n            When the case or the current equilibrium solve has used more\n            solves than allowed, or the case ran longer than ``time_limit``.\n        \"\"\"\n        if not self.enabled:\n            return\n        if self.solves + n > self.max_reynolds_solves:\n            raise SolverBudgetExceeded(\n                \"budget\",\n                f\"{self.max_reynolds_solves} Reynolds solves used, the case budget\",\n            )\n        if self.call_solves + n > self.max_solves_per_call:\n            raise SolverBudgetExceeded(\n                \"budget\",\n                f\"{self.max_solves_per_call} Reynolds solves used in one \"\n                \"equilibrium solve, the cap per equilibrium\",\n            )\n        if self.time_limit is not None and self.elapsed > self.time_limit:\n            raise SolverBudgetExceeded(\n                \"time_limit\", f\"case ran longer than {self.time_limit} s\"\n            )\n        self.solves += n\n        self.call_solves += n\n        self.max_call_solves = max(self.max_call_solves, self.call_solves)\n\n    def count(self, n=1):\n        \"\"\"Count ``n`` solves that cannot stop the case.\n\n        The finite-difference solves of the mass-conserving stiffness are a\n        fixed number per case, run after the equilibrium.\n\n        Parameters\n        ----------\n        n : int, optional\n            Number of solves. Default is 1.\n        \"\"\"\n        self.solves += n\n\n    @property\n    def elapsed(self):\n        \"\"\"Wall time since the budget was created, s.\"\"\"\n        return time.perf_counter() - self.start\n"}],"lineLinks":{},"lineNotes":{"242":["sym-fnet","stops case at max_reynolds_solves (2.0M for 5 pads)"],"247":["sym-fnet","stops single equilibrium at max_solves_per_call (20k)"],"253":["sym-time","optional wall-clock time_limit guard"]}},
    "operating-results": {"file":"ross/bearings/bearing_results.py","badge":"bearing_results.py:827-897","shortBadge":"operating_results","symbol":"FluidFilmBearingResults.operating_results","eqLabel":"Sec. 1 & 3.3 · Conventions & Summary","eqAnchor":"#eq-film-thickness","summary":"Documents the sign conventions for journal position, attitude angle, pad tilt, and dimensionless groups (Sommerfeld, Re_max, Re_cb, Re_taylor) exposed by operating_results.","hunks":[{"label":"operating_results — sign conventions & output columns","start":827,"focus":[834,835,836,843,844],"folds":[{"start":846,"end":885,"label":"dimensionless groups & full film-thickness notes"}],"code":"    def operating_results(self):\n        \"\"\"Operating quantities of every case, one row per case.\n\n        Columns: ``speed`` and ``frequency`` (whirl, rad/s); ``converged``,\n        ``reason``, ``iterations`` (equilibrium Newton), ``residual``\n        (``|F_net| / |F_ext|``, NaN for a held journal position),\n        ``reynolds_solves``, ``wall_time`` (s); ``eccentricity`` (relative to\n        the bore clearance ``C_b``), ``attitude`` (rad, from ``-y`` towards\n        ``+x``), ``attitude_from_load`` (rad, the same angle measured from the\n        direction of the applied load; NaN without an applied load), ``xj``, ``yj`` (m); ``h_min`` (m,\n        smallest film thickness over the pads) and ``h_min_pad`` (its pad,\n        0-based); ``p_max`` (Pa, largest film pressure, also for the\n        isoviscous model); ``T_max_pad`` (K, largest pad temperature) and\n        ``T_max_film`` (K, largest radially averaged film temperature), NaN\n        for the isoviscous model; ``power_loss`` (W); ``q_supply``,\n        ``q_side`` and ``q_carryover`` (m**3/s: supply flow, total side\n        leakage, hot-oil carry-over summed over the pads); ``sommerfeld``,\n        ``mu N L D / W (R / C_b)**2`` with the supply viscosity and ``N`` in\n        rev/s; ``specific_load`` (Pa), ``W / (L D)``; both with ``L`` the\n        axial length of the first pad; ``re_max`` (largest\n        local film Reynolds number ``rho U h / mu``), ``re_cb``\n        (``rho U C_b / mu`` at the supply viscosity) and ``re_taylor``\n        (``41.2 sqrt(R / C_b)``, Taylor's onset of vortex flow); ``pad_load``\n        (N, film force of each pad) and ``tilt_angle`` (rad, per pad, see\n        Notes), as lists.\n\n        Returns\n        -------\n        pandas.DataFrame\n\n        Notes\n        -----\n        ``xj`` and ``yj`` are the journal-centre displacements along the\n        bearing ``x`` and ``y`` axes. Angles on the bearing circumference\n        (``pivot_angle``, ``leading_edge_angles``) are measured from ``+x``\n        towards ``+y``, which is also the direction of journal rotation: a\n        pad runs from its leading edge at ``pivot_angle - offset * pad_arc``\n        to its trailing edge. ``tilt_angle`` is the rotation ``delta`` of\n        each pad, in rad, about its pivot, which sits on the pivot line at\n        the pad back, at radius ``R + C_b + t`` from the bearing centre\n        (``R`` the journal radius, ``C_b`` the radial clearance, ``t`` the\n        pad thickness). It is zero for the pad of the as-machined geometry\n        and positive in the direction of rotation, so a positive tilt\n        closes the trailing edge and opens the leading edge.\n\n        For rigid pads and pivots the film thickness at the angle ``theta``\n        from the leading edge of pad ``k`` (global angle ``theta_g =\n        leading_edge_angles[k] + theta``) is::\n\n            h = C_p - xj cos(theta_g) - yj sin(theta_g)\n                - (C_p - C_b) cos(theta - theta_p)\n                - (R + C_b + t) delta_k sin(theta - theta_p)\n\n        with the pad clearance ``C_p = C_b / (1 - preload_k)`` and the\n        pivot angle from the leading edge ``theta_p = offset_k *\n        pad_arc_k``. A flexible pivot (``deform_type`` with pivot\n        deformation) adds ``d_k cos(theta - theta_p)``, with ``d_k`` the\n        pivot deflection (m, positive opening the film) in\n        ``results.outputs[i][\"deform_pivot\"]``. Pad deformation, the\n        leading- and trailing-edge tapers and a pocket depth add to ``h``\n        further terms that are not reported separately; in the\n        ``\"axial_flow\"`` and ``\"high_ambient_pressure\"`` operating modes an\n        unloaded pad's film is the uniform ``C_p``.\n\n        The film thickness itself, with every term, is\n        ``results.film_thickness_fields[i]`` (m, one\n        ``(n_theta, n_axial)`` grid per pad, the field drawn by\n        ``plot_film_thickness_2d``), on the grids ``results.theta_grids[i]``\n        (rad, from the leading edge) and ``results.z_grids[i]`` (m), with\n        ``results.leading_edge_angles`` (rad) placing the pads.\n        \"\"\""}],"lineLinks":{"sym-ecc":[833],"sym-phiatt":[834,835],"sym-xj":[836],"sym-yj":[836],"sym-hmin":[836],"sym-somm":[843,844],"term-sommerfeld":[843,844]},"lineNotes":{"834":["sym-phiatt","attitude angle measured from −y toward +x"],"844":["term-sommerfeld","S = (μ N L D / W) (R / C_b)²"]}},
    "perturbation-lu": {"file":"ross/bearings/fluid_film/coefficients.py","badge":"coefficients.py:354-422 · _numba_kernels.py:1768-1797","shortBadge":"perturbation LU","symbol":"_solve_pert_pressures / stiffness_source_terms_jit","eqLabel":"Sec. 4.1 · Linearized Perturbation","eqAnchor":"#eq-perturbation","summary":"Reuses a single banded LU factorization per pad across all perturbation right-hand sides, assembles displacement-perturbation element sources, and statically condenses tilts for Newton.","hunks":[{"label":"coefficients.py — single LU factorization reused across RHS columns","start":354,"focus":[359,378,402,413,414,416],"folds":[{"start":360,"end":376,"label":"pert_press_assemble_all_jit arguments"},{"start":380,"end":392,"label":"pert_press_rhs_all_jit arguments"},{"start":404,"end":412,"label":"include_press Dirichlet BCs"}],"code":"    # Matrix and the first right-hand side in one pass; the other\n    # right-hand sides by the column part of the same assembly.\n    global_matrix_p, first_column = helpers.zero_pressure_system(\n        mesh.dim_xz, mesh.total_nodes, total_column_reynolds\n    )\n    pert_press_assemble_all_jit(\n        p,\n        int(mesh.total_elements),\n        e_index_reynolds,\n        node_i_reynolds,\n        node_j_reynolds,\n        node_k_reynolds,\n        node_l_reynolds,\n        np.ascontiguousarray(gamma, dtype=np.float64),\n        np.ascontiguousarray(h_n, dtype=np.float64),\n        e_length,\n        e_width,\n        sources[0],\n        bool(oil_seal),\n        int(mesh.bandwidth),\n        global_matrix_p,\n        first_column,\n    )\n    columns = [first_column]\n    for q_per_element in sources[1:]:\n        column = np.zeros(first_column.shape, dtype=np.float64)\n        pert_press_rhs_all_jit(\n            p,\n            int(mesh.total_elements),\n            e_index_reynolds,\n            node_i_reynolds,\n            node_j_reynolds,\n            node_k_reynolds,\n            node_l_reynolds,\n            e_length,\n            e_width,\n            q_per_element,\n            column,\n        )\n        columns.append(column)\n\n    # The prescribed nodes change the matrix the same way for every\n    # right-hand side; each column gets its own pass on a copy of the\n    # assembled matrix, so the column operations are those of a single solve.\n    assembled = global_matrix_p.copy() if len(columns) > 1 else global_matrix_p\n    idx = np.asarray(mesh.n_index, dtype=np.int64)[: int(mesh.total_nodes)]\n    results = []\n    factors = None\n    for k, column in enumerate(columns):\n        matrix = global_matrix_p if k == 0 else assembled.copy()\n        matrix, column = helpers.include_press(\n            matrix,\n            column,\n            mesh.bandwidth,\n            total_bc,\n            press_bc_index,\n            prescribed_press,\n            mesh.total_nodes,\n        )\n        if factors is None:\n            factors = banded.lu_factor(matrix, mesh.total_nodes, mesh.bandwidth)\n        a, a_lower, index1, _d = factors\n        column = banded.lu_solve(\n            a, mesh.total_nodes, mesh.bandwidth, a_lower, index1, column\n        )\n        n_press_pert = np.zeros(mesh.dim_xz, dtype=np.float64)\n        n_press_pert[idx] = column[idx]\n        results.append(n_press_pert)\n    return results"},{"label":"_numba_kernels.py — stiffness_source_terms_jit (3 displacement RHS terms)","start":1768,"focus":[1786,1790,1791,1792,1794,1795,1796],"folds":[],"code":"    nodes_arr = (ni, nj, nk, nl)\n    angle_offsets = (\n        angle_offset_0,\n        angle_offset_1,\n        angle_offset_2,\n        angle_offset_3,\n    )\n\n    term_i = 0.0\n    term_ii = 0.0\n    term_iii_sum = 0.0\n    for k in range(4):\n        node = nodes_arr[k]\n        theta = angle_offsets[k] + x_reynolds_rad[p, node]\n        if angle_kind == 0:\n            ang = np.cos(theta)\n        else:\n            ang = np.sin(theta)\n        h2 = h_n[p, node] * h_n[p, node]\n        gam = gamma[node]\n        dx = dx_reynolds[p, current_element, k]\n        dz = dz_reynolds[p, current_element, k]\n        term_i += dx * ang * h2 * gam * dpdx_n[p, node]\n        term_ii += dz * ang * h2 * gam * dpdz_n[p, node]\n        term_iii_sum += dx * ang\n\n    term_i_e = 3.0 * scale * term_i\n    term_ii_e = 3.0 * scale * term_ii\n    term_iii_e = speed_surface * g_e * scale * term_iii_sum\n    return term_i_e, term_ii_e, term_iii_e","file":"ross/bearings/fluid_film/_numba_kernels.py"},{"label":"hydrodynamics.py — effective_stiffness (static tilt condensation for Newton)","start":878,"focus":[888,890,891,892,893,894],"folds":[],"code":"    kxx_effect = kxx\n    kyx_effect = kyx\n    kxy_effect = kxy\n    kyy_effect = kyy\n\n    if bearing_type in (\n        \"conventional_tilting_pad\",\n        \"inlet_groove_tilting_pad\",\n        \"spray_bar_tilting_pad\",\n    ):\n        for pad_index in range(total_pads):\n            if abs(kdeltadelta[pad_index]) > 1.0e-8:\n                denom = kdeltadelta[pad_index] + k_rotate[pad_index]\n                kxx_effect -= kxdelta[pad_index] * kdeltax[pad_index] / denom\n                kyx_effect -= kydelta[pad_index] * kdeltax[pad_index] / denom\n                kxy_effect -= kxdelta[pad_index] * kdeltay[pad_index] / denom\n                kyy_effect -= kydelta[pad_index] * kdeltay[pad_index] / denom\n\n    return kxx_effect, kxy_effect, kyx_effect, kyy_effect","file":"ross/bearings/fluid_film/hydrodynamics.py"}],"lineLinks":{"sym-h":[1786],"sym-gamma":[1787,1790,1791],"sym-gfunc":[1796],"sym-u":[1796],"sym-krot":[890],"sym-kblock":[891,892,893,894],"term-pert-damp":[414,416]},"lineNotes":{"414":["sym-kblock","banded LU factored once per pad (k == 0)"],"416":["sym-kblock","reused for x, y, δ (and ẋ, ẏ, δ̇) solves"],"1794":["sym-gamma","3 h² Γ (∂p/∂x) δh circumferential source"],"1796":["sym-gfunc","U G ∂(δh)/∂x Couette source"],"891":["sym-kblock","Schur static tilt reduction for Newton Jacobian"]}},
    "pad-inertia": {"file":"ross/bearings/fluid_film/padmatrices.py","badge":"padmatrices.py:130-147, 306-352","shortBadge":"PadMatrices","symbol":"pad_inertia_about_pivot & PadMatrices.from_blocks","eqLabel":"Sec. 4.2 · Pad Inertia & Pivot Map","eqAnchor":"#eq-pad-inertia","summary":"Computes annular-sector pad mass, centroid, pivot inertia I_P, and offset coupling c, then maps 3x3 film matrices onto [x, y, tilt_k, pivot_k] via T^T K_film T.","hunks":[{"label":"pad_inertia_about_pivot — annular-sector m, I_O, r_g, I_P, c","start":130,"focus":[137,138,139,141,142,143,144,145,146],"folds":[{"start":131,"end":136,"label":"array broadcasting of per-pad geometry"}],"code":"    thickness = float(pad_thickness)\n    beta, clearance, length, offset = np.broadcast_arrays(\n        *(\n            np.atleast_1d(np.asarray(a, dtype=float))\n            for a in (pad_arc, pad_clearance, axial_length, offset)\n        )\n    )\n    r_p = radius + thickness if pivot_radius is None else float(pivot_radius)\n    r_i = radius + clearance\n    r_o = r_i + thickness\n    area = r_o**2 - r_i**2\n    mass = density * length * beta * area / 2.0\n    inertia_centre = mass * (r_o**2 + r_i**2) / 2.0\n    r_g = 4.0 * np.sin(beta / 2.0) * (r_o**3 - r_i**3) / (3.0 * beta * area)\n    phi = (offset - 0.5) * beta\n    inertia = inertia_centre + mass * r_p**2 - 2.0 * mass * r_p * r_g * np.cos(phi)\n    coupling = mass * r_g * np.sin(phi)\n    return mass, inertia, coupling"},{"label":"PadMatrices.from_blocks — flexible-pivot T^T K_film T & M_k","start":314,"focus":[317,320,332,334,335,338,339,340],"folds":[{"start":323,"end":331,"label":"unpack 3x3 film block"},{"start":344,"end":352,"label":"return frozen PadMatrices dataclass"}],"code":"        keep = [0, 1] + ([2] if tilting else []) + ([3] if flexible else [])\n        index = np.ix_(keep, keep)\n        for k in range(n_pads):\n            n = np.array([np.cos(direction[k]), np.sin(direction[k])])\n            T = np.zeros((3, 4))\n            T[:2, :2] = np.eye(2)\n            T[:2, 3] = -n\n            T[2, 2] = 1.0\n            for out, block, is_stiffness in ((K, stiffness, True), (C, damping, False)):\n                film = np.zeros((3, 3))\n                if per_pad_uu:\n                    film[:2, :2] = [\n                        [block.xxi[k], block.xyi[k]],\n                        [block.yxi[k], block.yyi[k]],\n                    ]\n                film[:2, 2] = (block.xdelta[k], block.ydelta[k])\n                film[2, :2] = (block.deltax[k], block.deltay[k])\n                film[2, 2] = block.deltadelta[k]\n                full = T.T @ film @ T if flexible else np.pad(film, ((0, 1), (0, 1)))\n                if is_stiffness:\n                    full[2, 2] += rotate[k]\n                    full[3, 3] += pivot[k]\n                out.append(full[index])\n            full_mass = np.zeros((4, 4))\n            full_mass[2, 2] = inertia[k]\n            full_mass[2, 3] = full_mass[3, 2] = coupling[k]\n            full_mass[3, 3] = mass[k]\n            M.append(full_mass[index])\n            names = (\"x\", \"y\", f\"tilt_{k}\", f\"pivot_{k}\")\n            labels.append(tuple(names[i] for i in keep))\n        return cls(\n            K=tuple(K),\n            C=tuple(C),\n            M=tuple(M),\n            labels=tuple(labels),\n            pad_mass=mass if (tilting or flexible) else None,\n            pad_inertia=inertia if tilting else None,\n            pad_coupling=coupling if tilting else None,\n        )"}],"lineLinks":{"sym-rp":[137,145],"sym-ri":[138,140,142,143],"sym-ro":[139,140,142,143],"sym-mpad":[141,142,145,146,340],"sym-io":[142,145],"sym-rg":[143,145,146],"sym-phioff":[144,145,146],"sym-ip":[145,338],"sym-cpad":[146,339],"sym-npiv":[317,320],"sym-tmat":[318,320,332],"sym-krot":[334],"sym-kpiv":[335],"term-pad-mass":[141],"term-pad-io":[142],"term-pad-rg":[143],"term-pad-ip":[145],"term-pad-couple":[146],"term-flex-map":[317,320,332,334,335]},"lineNotes":{"141":["term-pad-mass","m = ρ L β (R_o² − R_i²) / 2"],"142":["term-pad-io","I_O = m (R_o² + R_i²) / 2"],"143":["term-pad-rg","centroid radius r_g"],"145":["term-pad-ip","I_P = I_O + m r_P² − 2 m r_P r_g cos φ_off"],"146":["term-pad-couple","c = m r_g sin φ_off (0 at offset=0.5)"],"332":["term-flex-map","Tᵀ K_film T couples pivot_k into every block"],"335":["sym-kpiv","adds radial pivot stiffness k_pivot"]}},
    "schur-condense": {"file":"ross/bearings/film/condense.py","badge":"film/condense.py:61-246","shortBadge":"condense.py","symbol":"dynamic_matrix / condense_static / condense_limit / condense","eqLabel":"Sec. 4.2 · Exact Complex Condensation","eqAnchor":"#eq-schur-condense","summary":"Eliminates internal pad coordinates eta_k via exact complex Schur complement D(s), closed-form static (w=0) and high-frequency (w->inf) limits, and K(w), C(w) extraction.","hunks":[{"label":"dynamic_matrix — Z_k(s) and Schur complement D(s)","start":61,"focus":[93,94,95,96,97,105],"folds":[{"start":62,"end":88,"label":"dynamic_matrix docstring & examples"}],"code":"def dynamic_matrix(K, C, M, n_u, s):\n    \"\"\"Condensed dynamic matrix ``D(s)`` on the shared coordinates.\n\n    Parameters\n    ----------\n    K, C, M : array_like or sequence of array_like\n        Per-pad stiffness, damping and mass matrices on ``[u; eta_k]`` (one\n        2-D array, or a sequence/stack of them). ``M`` may be None (no pad\n        inertia).\n    n_u : int\n        Number of shared coordinates (first rows/columns).\n    s : complex or array_like\n        Laplace variable(s), for example ``1j * w``.\n\n    Returns\n    -------\n    numpy.ndarray\n        ``(n_u, n_u)`` complex matrix, or ``(len(s), n_u, n_u)`` for an array\n        of ``s``.\n\n    Examples\n    --------\n    >>> import numpy as np\n    >>> K = np.array([[2.0, 1.0], [1.0, 1.0]])\n    >>> C = np.eye(2)\n    >>> complex(dynamic_matrix(K, C, None, 1, 0.0)[0, 0])\n    (1+0j)\n    \"\"\"\n    Ks, Cs, Ms = _pads(K, C, M)\n    s_arr = np.atleast_1d(np.asarray(s, dtype=complex))\n    D = np.zeros((s_arr.size, n_u, n_u), dtype=complex)\n    for k, c, m in zip(Ks, Cs, Ms, strict=True):\n        Z = (\n            k[None]\n            + s_arr[:, None, None] * c[None]\n            + (s_arr**2)[:, None, None] * m[None]\n        )\n        Zuu, Zue, Zeu, Zee = (\n            Z[:, :n_u, :n_u],\n            Z[:, :n_u, n_u:],\n            Z[:, n_u:, :n_u],\n            Z[:, n_u:, n_u:],\n        )\n        if Zee.shape[-1]:\n            D += Zuu - Zue @ np.linalg.solve(Zee, Zeu)\n        else:\n            D += Zuu\n    return D if np.ndim(s) else D[0]"},{"label":"condense_static (w=0) & condense_limit (w -> infinity)","start":133,"focus":[143,144,146,147,191,192,198,199],"folds":[{"start":151,"end":176,"label":"condense_limit docstring"}],"code":"    Ks, Cs, _ = _pads(K, C, None)\n    K0 = np.zeros((n_u, n_u))\n    C0 = np.zeros((n_u, n_u))\n    for k, c in zip(Ks, Cs, strict=True):\n        Kuu, Kue, Keu, Kee = _blocks(k, n_u)\n        Cuu, Cue, Ceu, Cee = _blocks(c, n_u)\n        if Kee.shape[0] == 0:\n            K0 += Kuu\n            C0 += Cuu\n            continue\n        A = np.linalg.solve(Kee, Keu)  # Kb^-1 K_eu\n        B = np.linalg.solve(Kee, Ceu)  # Kb^-1 C_eu\n        Kb_inv_Kue_T = np.linalg.solve(Kee.T, Kue.T).T  # K_ue Kb^-1\n        K0 += Kuu - Kue @ A\n        C0 += Cuu - Cue @ A - Kue @ B + Kb_inv_Kue_T @ Cee @ A\n    return K0, C0\n\n\ndef condense_limit(K, C, M, n_u):\n    \"\"\"Condensed stiffness and damping as ``w -> infinity`` (closed form).\n\n    Parameters\n    ----------\n    K, C, M : array_like or sequence of array_like\n        Per-pad matrices on ``[u; eta_k]``; ``M`` may be None. A pad whose\n        ``M_ee`` is zero uses the no-inertia limit, otherwise ``M_ee`` must be\n        non-singular.\n    n_u : int\n        Number of shared coordinates.\n\n    Returns\n    -------\n    K_inf, C_inf : numpy.ndarray\n        ``(n_u, n_u)`` limits of ``K(w)`` and ``C(w)``.\n\n    Examples\n    --------\n    >>> import numpy as np\n    >>> K = np.array([[2.0, 1.0], [1.0, 1.0]])\n    >>> C = np.array([[1.0, 0.5], [0.5, 1.0]])\n    >>> Ki, Ci = condense_limit(K, C, None, 1)\n    >>> float(Ci[0, 0])\n    0.75\n    \"\"\"\n    Ks, Cs, Ms = _pads(K, C, M)\n    Ki = np.zeros((n_u, n_u))\n    Ci = np.zeros((n_u, n_u))\n    for k, c, m in zip(Ks, Cs, Ms, strict=True):\n        Kuu, Kue, Keu, Kee = _blocks(k, n_u)\n        Cuu, Cue, Ceu, Cee = _blocks(c, n_u)\n        Mee = m[n_u:, n_u:]\n        if Kee.shape[0] == 0:\n            Ki += Kuu\n            Ci += Cuu\n            continue\n        if not np.any(m):\n            A = np.linalg.solve(Cee, Ceu)  # Cb^-1 C_eu\n            G = np.linalg.solve(Cee.T, Cue.T).T  # C_ue Cb^-1\n            Ki += Kuu - Kue @ A - G @ Keu + G @ Kee @ A\n            Ci += Cuu - Cue @ A\n        else:\n            if np.any(m[:n_u, :]) or np.any(m[:, :n_u]):\n                raise ValueError(\"the shared coordinates must carry no mass in M\")\n            if np.linalg.matrix_rank(Mee) < Mee.shape[0]:\n                raise ValueError(\"M_ee must be zero or non-singular\")\n            Ki += Kuu - Cue @ np.linalg.solve(Mee, Ceu)\n            Ci += Cuu\n    return Ki, Ci"},{"label":"condense — K(w) = Re D(iw), C(w) = Im D(iw) / w","start":231,"focus":[238,241,242,243],"folds":[],"code":"    w = np.atleast_1d(np.asarray(frequency, dtype=float))\n    if np.any(w < 0.0) or not np.all(np.isfinite(w)):\n        raise ValueError(\"frequencies must be finite and non-negative\")\n    Kw = np.empty((w.size, n_u, n_u))\n    Cw = np.empty((w.size, n_u, n_u))\n    zero = w == 0.0\n    if zero.any():\n        K0, C0 = condense_static(K, C, n_u)\n        Kw[zero], Cw[zero] = K0, C0\n    if (~zero).any():\n        D = dynamic_matrix(K, C, M, n_u, 1j * w[~zero])\n        Kw[~zero] = D.real\n        Cw[~zero] = D.imag / w[~zero][:, None, None]\n    if np.ndim(frequency) == 0:\n        return Kw[0], Cw[0]\n    return Kw, Cw"}],"lineLinks":{"sym-svar":[90,95,96],"sym-zmat":[93,98,105],"sym-dmat":[91,105,241,242,243],"sym-kmat":[146,191,198,242],"sym-cmat":[147,192,199,243],"sym-omega":[231,241,243],"term-cond-zk":[93,94,95,96,97],"term-cond-schur":[105],"term-cond-kc":[241,242,243],"term-d4-static":[143,144,145,146,147],"term-d4-kinf":[198,199]},"lineNotes":{"93":["term-cond-zk","Z_k(s) = K_k + s C_k + s² M_k"],"105":["term-cond-schur","D(s) += Z_uu − Z_uη Z_ηη⁻¹ Z_ηu"],"146":["term-d4-static","K(0) = Σ(K_uu − K_uη K_ηη⁻¹ K_ηu)"],"147":["term-d4-static","closed-form finite C(0) avoids 0/0"],"198":["term-d4-kinf","K_∞ = Σ(K_uu − C_uη M_ηη⁻¹ C_ηu) asymptote"],"242":["term-cond-kc","K(ω) = Re D(iω)"],"243":["term-cond-kc","C(ω) = Im D(iω) / ω"]}}
  };

  // Attach codeId / codeLine onto SYMBOL_DB entries from CODE_DB.lineLinks so every
  // linked symbol badge in the ? Symbols drawer becomes a direct jump button.
  (function attachSymbolCodeRefs() {
    for (const [cid, entry] of Object.entries(CODE_DB)) {
      const links = entry.lineLinks || {};
      for (const [key, lns] of Object.entries(links)) {
        if (key.startsWith("sym-") && SYMBOL_DB[key] && !SYMBOL_DB[key].codeId && lns.length) {
          SYMBOL_DB[key].codeId = cid;
          SYMBOL_DB[key].codeLine = lns[0];
        }
      }
    }
    if (typeof module !== "undefined" && module.exports) {
      module.exports.CODE_DB = CODE_DB;
      module.exports.SYMBOL_DB = SYMBOL_DB;
      module.exports.TERM_DB = TERM_DB;
    }
  })();

  // =========================================================================
  // 15. Interactive Equation Hover Tooltips & Collapsible MathJax Rerender
  // =========================================================================
  let codeInspectorApi = null;

  function initMathHoverTooltips() {
    const tip = document.createElement("div");
    tip.className = "math-tooltip";
    tip.id = "ff-math-tooltip";
    tip.setAttribute("role", "tooltip");
    document.body.appendChild(tip);

    let activeEl = null;

    function extractKey(el, prefix) {
      if (!el || !el.classList) return null;
      for (const cls of el.classList) {
        if (cls.startsWith(prefix)) return cls;
      }
      return null;
    }

    function positionTooltip(targetEl) {
      const rect = targetEl.getBoundingClientRect();
      const tipRect = tip.getBoundingClientRect();
      const pad = 12;
      let left = rect.left + 0.5 * rect.width - 0.5 * tipRect.width;
      left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));
      let top = rect.top - tipRect.height - 10;
      if (top < pad) top = rect.bottom + 10;
      tip.style.left = `${left.toFixed(1)}px`;
      tip.style.top = `${top.toFixed(1)}px`;
    }

    function showFor(targetEl, symKey, termKey) {
      const entry = symKey ? SYMBOL_DB[symKey] : TERM_DB[termKey];
      if (!entry) return;
      const parentEntry = symKey && termKey ? TERM_DB[termKey] : null;

      let html = `
        <div class="math-tip-head">
          <span class="math-tip-sym">${entry.sym}</span>
          <span class="math-tip-unit">${entry.unit}</span>
        </div>
        <div class="math-tip-desc">${entry.desc}</div>
        <div class="math-tip-meta">
          ${entry.ideal ? `<span>${entry.ideal}</span>` : ""}
          ${entry.code ? `<span class="math-tip-code">${entry.code}</span>` : ""}
        </div>`;
      if (parentEntry) {
        html += `<div class="math-tip-parent">In term: <strong>${parentEntry.sym}</strong> — ${parentEntry.desc}</div>`;
      }
      tip.innerHTML = html;
      tip.classList.add("visible");
      positionTooltip(targetEl);
    }

    function clearHover() {
      if (activeEl) {
        activeEl.classList.remove("is-hovered");
        activeEl = null;
      }
      tip.classList.remove("visible");
      if (codeInspectorApi) codeInspectorApi.clearLinkedLines();
    }

    document.addEventListener("mouseover", (e) => {
      const stationEl = e.target.closest && e.target.closest("[data-sym-tip]");
      if (stationEl) {
        if (activeEl && activeEl !== stationEl) activeEl.classList.remove("is-hovered");
        activeEl = stationEl;
        showFor(stationEl, stationEl.dataset.symTip, null);
        if (codeInspectorApi) codeInspectorApi.highlightForKey(stationEl.dataset.symTip, null);
        return;
      }
      const symEl = e.target.closest && e.target.closest('[class*="sym-"]');
      const termEl = e.target.closest && e.target.closest('[class*="term-"]');
      const symKey = extractKey(symEl, "sym-");
      const termKey = extractKey(termEl, "term-");
      const chosen = symKey ? symEl : termKey ? termEl : null;
      if (!chosen) {
        if (activeEl) clearHover();
        return;
      }
      if (activeEl && activeEl !== chosen) activeEl.classList.remove("is-hovered");
      activeEl = chosen;
      activeEl.classList.add("is-hovered");
      showFor(chosen, symKey, termKey);
      if (codeInspectorApi) codeInspectorApi.highlightForKey(symKey, termKey);
    });

    document.addEventListener(
      "scroll",
      () => {
        if (activeEl) clearHover();
      },
      { passive: true }
    );

    document.querySelectorAll("details.deriv-drawer").forEach((det) => {
      det.addEventListener("toggle", () => {
        if (det.open && !det.dataset.mjChecked) {
          det.dataset.mjChecked = "1";
          if (window.MathJax && window.MathJax.Hub) {
            window.MathJax.Hub.Queue(["Rerender", window.MathJax.Hub, det]);
          }
        }
      });
    });
  }

  // =========================================================================
  // 15. Floating ? Symbols & Subscripts Quick-Reference Drawer
  // =========================================================================
  function initSymbolDrawer() {
    if (!document.getElementById("ff-cv-svg")) return;

    const fab = document.createElement("button");
    fab.type = "button";
    fab.className = "sym-fab";
    fab.id = "ff-sym-fab";
    fab.setAttribute("aria-expanded", "false");
    fab.innerHTML = `<span>? Symbols &amp; Subscripts</span>`;

    const drawer = document.createElement("aside");
    drawer.className = "sym-drawer";
    drawer.id = "ff-sym-drawer";
    drawer.setAttribute("aria-label", "FluidFilmBearing symbol and variable reference");
    drawer.innerHTML = `
      <div class="sym-drawer-head">
        <span class="sym-drawer-title">Notation, Subscripts &amp; Python Variables</span>
        <button type="button" class="copy-btn" id="ff-sym-close" aria-label="Close symbol drawer">× Close</button>
      </div>
      <div class="sym-drawer-controls">
        <div class="sym-note-banner">
          <strong>Key conventions:</strong> <code>Ω</code> is rotor speed (1 equilibrium solve per speed) and <code>ω</code> is whirl frequency (exact pad condensation); <code>θ</code> denotes pad angle in Section 1/4 and Elrod–Adams film fraction in Section 3.2; <code>t</code> denotes pad thickness (<code>t_C</code> in °C for Cragoe); <code>Γ &lt; 0</code> gives positive diffusion <code>−h³Γ</code>.
        </div>
        <input type="search" class="sym-search" id="ff-sym-search" placeholder="Filter symbol, meaning, or Python variable (e.g. Gamma, I_P, Re_Taylor, theta)…" />
        <div class="preset-row" style="margin-bottom:0;" id="ff-sym-cats">
          <button type="button" class="preset-btn" data-scat="All" style="border-color:var(--accent);color:var(--text-strong);">All</button>
          <button type="button" class="preset-btn" data-scat="Geometry">Geometry</button>
          <button type="button" class="preset-btn" data-scat="Film & Equilibrium">Film &amp; Equilibrium</button>
          <button type="button" class="preset-btn" data-scat="Lubricant & Turbulence">Lubricant &amp; Turb.</button>
          <button type="button" class="preset-btn" data-scat="Cavitation">Cavitation</button>
          <button type="button" class="preset-btn" data-scat="Pad Matrices">Pad Matrices</button>
        </div>
      </div>
      <div class="sym-list" id="ff-sym-list"></div>`;

    document.body.appendChild(fab);
    document.body.appendChild(drawer);

    const listEl = drawer.querySelector("#ff-sym-list");
    const searchEl = drawer.querySelector("#ff-sym-search");
    const closeBtn = drawer.querySelector("#ff-sym-close");
    const catBtns = drawer.querySelectorAll("[data-scat]");

    let activeCat = "All";

    function renderList() {
      const q = (searchEl.value || "").trim().toLowerCase();
      const entries = Object.values(SYMBOL_DB).filter((e) => {
        if (activeCat !== "All" && e.cat !== activeCat) return false;
        if (!q) return true;
        return (
          e.sym.toLowerCase().includes(q) ||
          e.desc.toLowerCase().includes(q) ||
          (e.code && e.code.toLowerCase().includes(q)) ||
          (e.ideal && e.ideal.toLowerCase().includes(q))
        );
      });

      if (entries.length === 0) {
        listEl.innerHTML = `<div style="padding:12px 0;color:var(--text-muted);font-size:var(--fs-xs);">No matching symbol found.</div>`;
        return;
      }

      listEl.innerHTML = entries
        .map((e) => {
          const codePart = e.codeId
            ? `<button type="button" class="sym-code-btn" data-code-id="${e.codeId}" data-code-line="${e.codeLine || ""}" title="Open in Code Inspector">${e.code}</button>`
            : `<span class="math-tip-code">${e.code}</span>`;
          return `
          <div class="sym-row">
            <div class="sym-key">${e.sym.split("=")[0].trim()}<span class="sym-unit-small">${e.unit}</span></div>
            <div>
              <div style="color:var(--text-body);line-height:1.4;">${e.desc}</div>
              <div style="margin-top:3px;font-family:var(--font-mono);font-size:var(--fs-micro);color:var(--text-muted);">
                ${e.ideal ? `<span>${e.ideal}</span> · ` : ""}${codePart}
              </div>
            </div>
          </div>`;
        })
        .join("");
    }

    function toggleDrawer(forceOpen) {
      const next = typeof forceOpen === "boolean" ? forceOpen : !drawer.classList.contains("open");
      drawer.classList.toggle("open", next);
      fab.classList.toggle("active", next);
      fab.setAttribute("aria-expanded", next ? "true" : "false");
      if (next) {
        renderList();
        setTimeout(() => searchEl.focus(), 30);
      }
    }

    fab.addEventListener("click", () => toggleDrawer());
    closeBtn.addEventListener("click", () => toggleDrawer(false));
    searchEl.addEventListener("input", renderList);

    catBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCat = btn.dataset.scat;
        catBtns.forEach((b) => {
          const on = b === btn;
          b.style.borderColor = on ? "var(--accent)" : "";
          b.style.color = on ? "var(--text-strong)" : "";
        });
        renderList();
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawer.classList.contains("open")) {
        e.stopImmediatePropagation();
        toggleDrawer(false);
      }
    });

    renderList();
  }

  // =========================================================================
  // 16. Right-Side Source Code Inspector (Split-Dock | Overlay)
  // =========================================================================
  function initCodeInspector() {
    if (!document.getElementById("ff-cv-svg")) return;

    const PY_KW = new Set([
      "False", "None", "True", "and", "as", "assert", "async", "await", "break",
      "class", "continue", "def", "del", "elif", "else", "except", "finally",
      "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
      "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    ]);
    const PY_BI = new Set([
      "abs", "all", "any", "bool", "dict", "enumerate", "float", "getattr", "int",
      "isinstance", "len", "list", "max", "min", "range", "round", "set", "sorted",
      "str", "sum", "tuple", "type", "zip",
    ]);

    function esc(s) {
      return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function highlightPyLines(codeText) {
      const rawLines = codeText.split("\n");
      const tokenRe = /(#[^\n]*)|([furbFURB]{0,2}(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?j?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
      let docDelim = null;
      return rawLines.map((line) => {
        if (docDelim) {
          const endIdx = line.indexOf(docDelim);
          if (endIdx === -1) return `<span class="tok-str">${esc(line)}</span>`;
          const head = line.slice(0, endIdx + 3);
          const tail = line.slice(endIdx + 3);
          docDelim = null;
          return `<span class="tok-str">${esc(head)}</span>${esc(tail)}`;
        }
        const trimmed = line.trimStart();
        if (trimmed.startsWith('"""') || trimmed.startsWith("'''")) {
          const d = trimmed.slice(0, 3);
          const firstPos = line.indexOf(d);
          const secondPos = line.indexOf(d, firstPos + 3);
          if (secondPos === -1) {
            docDelim = d;
            return `<span class="tok-str">${esc(line)}</span>`;
          }
          return `${esc(line.slice(0, firstPos))}<span class="tok-str">${esc(line.slice(firstPos, secondPos + 3))}</span>${esc(line.slice(secondPos + 3))}`;
        }
        let out = "";
        let last = 0;
        let m;
        tokenRe.lastIndex = 0;
        while ((m = tokenRe.exec(line)) !== null) {
          if (m.index > last) out += esc(line.slice(last, m.index));
          const [, cm, str, num, id] = m;
          if (cm) out += `<span class="tok-cm">${esc(cm)}</span>`;
          else if (str) out += `<span class="tok-str">${esc(str)}</span>`;
          else if (num) out += `<span class="tok-num">${esc(num)}</span>`;
          else if (id) {
            if (PY_KW.has(id)) out += `<span class="tok-kw">${id}</span>`;
            else if (PY_BI.has(id) || line[tokenRe.lastIndex] === "(") out += `<span class="tok-fn">${id}</span>`;
            else out += esc(id);
          }
          last = tokenRe.lastIndex;
        }
        if (last < line.length) out += esc(line.slice(last));
        return out || " ";
      });
    }

    const panel = document.createElement("aside");
    panel.className = "code-inspector";
    panel.id = "ff-code-inspector";
    panel.setAttribute("role", "complementary");
    panel.setAttribute("aria-label", "ROSS Python source code inspector");
    panel.setAttribute("aria-hidden", "true");
    panel.innerHTML = `
      <div class="ci-head">
        <div class="ci-title-wrap">
          <span class="ci-eyebrow">ROSS Source Code Inspector</span>
          <span class="ci-filepath" id="ff-ci-file">—</span>
        </div>
        <div class="ci-actions">
          <button type="button" class="copy-btn" id="ff-ci-jump" title="Scroll to governing equation">Jump to Eq</button>
          <button type="button" class="copy-btn" id="ff-ci-copy" title="Copy code slice">Copy</button>
          <button type="button" class="copy-btn" id="ff-ci-close" aria-label="Close code inspector">× Close</button>
        </div>
      </div>
      <div class="ci-toolbar">
        <div class="seg-group" role="tablist" aria-label="Select inspector dock mode">
          <button type="button" class="seg-btn active" data-ci-mode="dock">Split-Dock</button>
          <button type="button" class="seg-btn" data-ci-mode="overlay">Overlay</button>
        </div>
        <span style="font-family:var(--font-mono);font-size:10.5px;color:var(--text-subtle);">Hover math ↔ code · Esc to close</span>
      </div>
      <div class="ci-pills" id="ff-ci-pills" aria-label="Quick-switch cited code slices"></div>
      <div class="ci-meta" id="ff-ci-meta"></div>
      <div class="ci-body" id="ff-ci-body"></div>
      <div class="ci-foot">
        <span id="ff-ci-badge">—</span>
        <span>Verbatim from ross/ source</span>
      </div>`;
    document.body.appendChild(panel);

    const fileEl = panel.querySelector("#ff-ci-file");
    const pillsEl = panel.querySelector("#ff-ci-pills");
    const metaEl = panel.querySelector("#ff-ci-meta");
    const bodyEl = panel.querySelector("#ff-ci-body");
    const badgeEl = panel.querySelector("#ff-ci-badge");
    const jumpBtn = panel.querySelector("#ff-ci-jump");
    const copyBtn = panel.querySelector("#ff-ci-copy");
    const closeBtn = panel.querySelector("#ff-ci-close");
    const modeBtns = panel.querySelectorAll("[data-ci-mode]");

    let activeId = null;
    let isOpen = false;
    let dockMode = window.innerWidth >= 1240 ? "dock" : "overlay";
    let expandedFolds = new Set();

    // Populate quick-switch pills
    Object.entries(CODE_DB).forEach(([cid, entry]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ci-pill";
      b.dataset.ciPill = cid;
      b.textContent = entry.shortBadge;
      b.title = `${entry.symbol} (${entry.badge})`;
      b.addEventListener("click", () => openCode(cid, null));
      pillsEl.appendChild(b);
    });

    function syncDockClasses() {
      const effectiveDock = dockMode === "dock" && window.innerWidth >= 1240;
      document.body.classList.toggle("code-inspector-open", isOpen);
      document.body.classList.toggle("code-inspector-dock", isOpen && effectiveDock);
      modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.ciMode === (effectiveDock ? "dock" : "overlay")));
    }

    function clearPageMathLinks() {
      document.querySelectorAll(".is-code-linked").forEach((el) => el.classList.remove("is-code-linked"));
    }

    function clearLinkedLines() {
      bodyEl.querySelectorAll(".ci-line.is-linked").forEach((el) => el.classList.remove("is-linked"));
    }

    function highlightPageForLine(ln) {
      clearPageMathLinks();
      if (!activeId || !CODE_DB[activeId]) return;
      const entry = CODE_DB[activeId];
      const keys = new Set();
      if (entry.lineNotes && entry.lineNotes[String(ln)]) {
        keys.add(entry.lineNotes[String(ln)][0]);
      }
      if (entry.lineLinks) {
        for (const [k, lns] of Object.entries(entry.lineLinks)) {
          if (lns.includes(ln)) keys.add(k);
        }
      }
      keys.forEach((k) => {
        document.querySelectorAll(`.MathJax .${k}`).forEach((el) => el.classList.add("is-code-linked"));
      });
    }

    function highlightForKey(symKey, termKey) {
      if (!isOpen || !activeId || !CODE_DB[activeId]) return;
      clearLinkedLines();
      const links = CODE_DB[activeId].lineLinks || {};
      const lns = new Set([...(symKey && links[symKey] ? links[symKey] : []), ...(termKey && links[termKey] ? links[termKey] : [])]);
      let firstEl = null;
      lns.forEach((ln) => {
        const el = bodyEl.querySelector(`.ci-line[data-ln="${ln}"]`);
        if (el) {
          el.classList.add("is-linked");
          if (!firstEl) firstEl = el;
        }
      });
    }

    function renderActive(targetLine) {
      const entry = CODE_DB[activeId];
      if (!entry) return;

      fileEl.textContent = entry.file;
      fileEl.title = entry.file;
      badgeEl.textContent = entry.badge;
      metaEl.innerHTML = `
        <div class="ci-meta-top">
          <span class="ci-symbol">${esc(entry.symbol)}</span>
          <span class="ci-eq-label">${esc(entry.eqLabel)}</span>
        </div>
        <p class="ci-summary">${esc(entry.summary)}</p>`;

      pillsEl.querySelectorAll(".ci-pill").forEach((p) => {
        const on = p.dataset.ciPill === activeId;
        p.classList.toggle("active", on);
        if (on) p.scrollIntoView({ inline: "nearest", block: "nearest" });
      });

      document.querySelectorAll(".code-ref-btn, .inline-code-ref").forEach((btn) => {
        btn.classList.toggle("is-active", btn.dataset.codeId === activeId);
      });

      // Auto-expand any fold containing targetLine
      if (targetLine) {
        entry.hunks.forEach((h, hIdx) => {
          (h.folds || []).forEach((f, fIdx) => {
            if (targetLine >= f.start && targetLine <= f.end) {
              expandedFolds.add(`${activeId}:${hIdx}:${fIdx}`);
            }
          });
        });
      }

      const frag = document.createDocumentFragment();
      entry.hunks.forEach((h, hIdx) => {
        const hunkWrap = document.createElement("div");
        hunkWrap.className = "ci-hunk";
        const hlLines = highlightPyLines(h.code);
        const endLn = h.start + hlLines.length - 1;
        const focusSet = new Set(h.focus || []);
        const folds = h.folds || [];

        const head = document.createElement("div");
        head.className = "ci-hunk-head";
        head.innerHTML = `<span>${esc(h.label)}</span><span>L${h.start}–${endLn}</span>`;
        hunkWrap.appendChild(head);

        const table = document.createElement("div");
        table.className = "ci-code-table";

        let i = 0;
        while (i < hlLines.length) {
          const ln = h.start + i;
          const fIdx = folds.findIndex((f) => f.start === ln);
          if (fIdx !== -1) {
            const f = folds[fIdx];
            const fKey = `${activeId}:${hIdx}:${fIdx}`;
            const isExp = expandedFolds.has(fKey);
            const count = f.end - f.start + 1;
            const foldBtn = document.createElement("button");
            foldBtn.type = "button";
            foldBtn.className = "ci-fold-btn";
            foldBtn.textContent = isExp
              ? `▾ Hide ${count} lines (L${f.start}–${f.end}): ${f.label}`
              : `▸ Show ${count} folded lines (L${f.start}–${f.end}): ${f.label}`;
            foldBtn.addEventListener("click", () => {
              if (expandedFolds.has(fKey)) expandedFolds.delete(fKey);
              else expandedFolds.add(fKey);
              renderActive(null);
            });
            table.appendChild(foldBtn);
            if (!isExp) {
              i += count;
              continue;
            }
          }

          const row = document.createElement("div");
          row.className = "ci-line";
          row.dataset.ln = String(ln);
          if (focusSet.has(ln)) row.classList.add("is-focus");
          const note = entry.lineNotes && entry.lineNotes[String(ln)];
          if (note) row.classList.add("has-note");
          row.innerHTML = `<span class="ci-ln">${ln}</span><span class="ci-src">${hlLines[i]}</span>${note ? `<span class="ci-note">${esc(note[1])}</span>` : ""}`;
          row.addEventListener("mouseenter", () => highlightPageForLine(ln));
          row.addEventListener("mouseleave", clearPageMathLinks);
          if (note) {
            row.addEventListener("click", () => {
              const target = document.querySelector(`.MathJax .${note[0]}`) || document.querySelector(entry.eqAnchor);
              if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
            });
          }
          table.appendChild(row);
          i++;
        }

        hunkWrap.appendChild(table);
        frag.appendChild(hunkWrap);
      });

      bodyEl.innerHTML = "";
      bodyEl.appendChild(frag);

      if (targetLine) {
        const lineEl = bodyEl.querySelector(`.ci-line[data-ln="${targetLine}"]`);
        if (lineEl) {
          lineEl.classList.add("is-flash");
          setTimeout(() => lineEl.scrollIntoView({ behavior: "smooth", block: "center" }), 60);
          setTimeout(() => lineEl.classList.remove("is-flash"), 1600);
        }
      } else {
        bodyEl.scrollTop = 0;
      }
    }

    function openCode(cid, targetLine) {
      if (!CODE_DB[cid]) return;
      const changed = activeId !== cid;
      activeId = cid;
      if (changed) expandedFolds = new Set();
      isOpen = true;
      panel.classList.add("open");
      panel.setAttribute("aria-hidden", "false");
      syncDockClasses();
      renderActive(targetLine ? parseInt(targetLine, 10) : null);
    }

    function closeCode() {
      isOpen = false;
      panel.classList.remove("open");
      panel.setAttribute("aria-hidden", "true");
      clearPageMathLinks();
      clearLinkedLines();
      document.querySelectorAll(".code-ref-btn.is-active, .inline-code-ref.is-active").forEach((b) => b.classList.remove("is-active"));
      syncDockClasses();
    }

    closeBtn.addEventListener("click", closeCode);

    jumpBtn.addEventListener("click", () => {
      if (!activeId || !CODE_DB[activeId]) return;
      const anchor = document.querySelector(CODE_DB[activeId].eqAnchor);
      if (anchor) anchor.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    copyBtn.addEventListener("click", () => {
      if (!activeId || !CODE_DB[activeId]) return;
      const entry = CODE_DB[activeId];
      const text = entry.hunks
        .map((h) => `# ${h.file || entry.file}:${h.start}-${h.start + h.code.split("\n").length - 1}\n${h.code}`)
        .join("\n\n");
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(() => {
          copyBtn.textContent = "Copied";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1200);
        });
      }
    });

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        dockMode = btn.dataset.ciMode;
        syncDockClasses();
      });
    });

    window.addEventListener("resize", () => {
      if (isOpen) syncDockClasses();
    });

    // Global delegated click handler for all code-ref triggers (equations, headers, drawers, prose, ? Symbols)
    document.addEventListener("click", (e) => {
      const btn = e.target.closest && e.target.closest("[data-code-id]");
      if (!btn) return;
      e.preventDefault();
      e.stopPropagation();
      openCode(btn.dataset.codeId, btn.dataset.codeLine || null);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && isOpen) {
        const symDrawer = document.getElementById("ff-sym-drawer");
        if (symDrawer && symDrawer.classList.contains("open")) return;
        closeCode();
      }
    });

    codeInspectorApi = { openCode, closeCode, highlightForKey, clearLinkedLines };
  }

  // =========================================================================
  // 17. Bootstrap on DOM Ready
  // =========================================================================
  function initAll() {
    initAnatomyExplorer();
    initLubricantExplorer();
    initTurbulenceExplorer();
    initControlVolumeExplorer();
    initCavitationExplorer();
    initLoopsExplorer();
    initPadMatrixInspector();
    initFrequencyExplorer();
    initMathHoverTooltips();
    initSymbolDrawer();
    initCodeInspector();
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initAll);
    } else {
      initAll();
    }
  }
})();
