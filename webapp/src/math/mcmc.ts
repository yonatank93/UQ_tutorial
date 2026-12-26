import { cost, costGradient, predict, symmetric2x2Eigen } from './core';
import { quantileSorted } from './bootstrap';
import { createRng } from './prng';
import type { Bounds, ModelDefinition, Vector } from './types';

export type McmcSamplerKind = 'mh' | 'ensemble' | 'hmc';

export interface MhMoveTrace {
  readonly step: number;
  readonly from: readonly [number, number];
  readonly proposed: readonly [number, number];
  readonly accepted: boolean;
  readonly deltaU: number;
  readonly acceptProb: number;
}

export interface EnsembleMoveTrace {
  readonly step: number;
  readonly walkerIdx: number;
  readonly partnerIdx: number;
  readonly from: readonly [number, number];
  readonly partner: readonly [number, number];
  readonly proposed: readonly [number, number];
  readonly z: number;
  readonly accepted: boolean;
  readonly acceptProb: number;
  readonly swarmSnapshot: readonly (readonly [number, number])[];
}

export interface HmcTrajectoryTrace {
  readonly step: number;
  readonly path: readonly (readonly [number, number])[];
  readonly initialMomentum: readonly [number, number];
  readonly potentialU: readonly number[];
  readonly kineticK: readonly number[];
  readonly totalH: readonly number[];
  readonly deltaH: number;
  readonly accepted: boolean;
  readonly hitBoundary: boolean;
}

export interface McmcRunResult {
  readonly sampler: McmcSamplerKind;
  /** Shape: [nWalkers][nSteps][2] */
  readonly chains: readonly (readonly (readonly [number, number])[])[];
  readonly acceptanceRate: number;
  readonly burnin: number;
  readonly autocorrTime: readonly [number, number];
  readonly ess: readonly [number, number];
  readonly rhatMulti: number;
  readonly splitRhat: readonly [number, number];
  readonly acfCurve0: readonly number[];
  readonly samplesFlat: readonly (readonly [number, number])[];
  readonly mean: readonly [number, number];
  readonly std: readonly [number, number];
  readonly mhMoves?: readonly MhMoveTrace[];
  readonly ensembleMoves?: readonly EnsembleMoveTrace[];
  readonly hmcTrajectories?: readonly HmcTrajectoryTrace[];
  readonly meanAbsDeltaH?: number;
}

export interface PtSwapEvent {
  readonly fromCold: readonly [number, number];
  readonly fromHot: readonly [number, number];
  readonly accepted: boolean;
  readonly rungIndex: number;
}

export interface PtSwapSnapshot {
  readonly step: number;
  readonly coldWalkers: readonly (readonly [number, number])[];
  readonly hotWalkers: readonly (readonly [number, number])[];
  readonly featuredSwap: PtSwapEvent | null;
}

export interface ParallelTemperingResult {
  readonly temperatures: readonly number[];
  readonly samplesByTemp: readonly (readonly (readonly [number, number])[])[];
  readonly swapRates: readonly number[];
  readonly coldTrail: readonly (readonly [number, number])[];
  /** Fraction of post-burn-in T=1 samples with θ₁ < θ₂ (for exchange-symmetry diagnostics) */
  readonly modeFractionUpper: number;
  readonly swapSnapshots: readonly PtSwapSnapshot[];
}

export interface PosteriorPredictionBand {
  readonly tEval: readonly number[];
  readonly mean: readonly number[];
  readonly lower: readonly number[];
  readonly upper: readonly number[];
  readonly sampleCurves: readonly (readonly number[])[];
}

export function computePosteriorPredictionBand(
  model: ModelDefinition,
  samples: readonly (readonly [number, number])[],
  tEval: Vector,
  confidence = 0.95,
  maxCurves = 160,
): PosteriorPredictionBand {
  const alpha = 1 - confidence;
  const stride = Math.max(1, Math.floor(samples.length / maxCurves));
  const sub: (readonly [number, number])[] = [];
  for (let i = 0; i < samples.length && sub.length < maxCurves; i += stride) {
    sub.push(samples[i]!);
  }
  const curves = sub.map((th) => predict(model, th, tEval));
  const mean: number[] = [];
  const lower: number[] = [];
  const upper: number[] = [];
  for (let i = 0; i < tEval.length; i += 1) {
    const col = curves.map((c) => c[i]!).filter((v) => Number.isFinite(v));
    if (col.length === 0) {
      mean.push(NaN);
      lower.push(NaN);
      upper.push(NaN);
      continue;
    }
    col.sort((a, b) => a - b);
    const mu = col.reduce((a, v) => a + v, 0) / col.length;
    mean.push(mu);
    lower.push(quantileSorted(col, 0.5 * alpha));
    upper.push(quantileSorted(col, 1 - 0.5 * alpha));
  }
  return {
    tEval: [...tEval],
    mean,
    lower,
    upper,
    sampleCurves: curves.slice(0, 24),
  };
}

export function estimateInadequacyTemperature(
  model: ModelDefinition,
  thetaHat: readonly [number, number],
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  mode: 'chi2-dof' | 'sethna' = 'chi2-dof',
): number {
  const chi2Val = 2 * cost(model, thetaHat, observationPoints, data, sigma);
  const denom = mode === 'chi2-dof' ? Math.max(observationPoints.length - 2, 1) : 2;
  return Math.max(1.0, chi2Val / denom);
}

/** MSER-5 equilibration estimator capped at len/2 */
export function computeMserBurnin(series: readonly number[], batchSize = 5): number {
  const nRaw = series.length;
  if (nRaw < 20) return 0;
  const nBatches = Math.floor(nRaw / batchSize);
  const batches: number[] = [];
  for (let b = 0; b < nBatches; b += 1) {
    let s = 0;
    for (let k = 0; k < batchSize; k += 1) s += series[b * batchSize + k]!;
    batches.push(s / batchSize);
  }
  const maxD = Math.max(1, Math.floor(nBatches / 2));
  let bestD = 0;
  let bestSe2 = Infinity;
  for (let d = 0; d < maxD; d += 1) {
    const rem = nBatches - d;
    if (rem <= 2) break;
    let sum = 0;
    for (let i = d; i < nBatches; i += 1) sum += batches[i]!;
    const mu = sum / rem;
    let v = 0;
    for (let i = d; i < nBatches; i += 1) v += (batches[i]! - mu) ** 2;
    const se2 = v / ((rem - 1) * rem);
    if (se2 < bestSe2) {
      bestSe2 = se2;
      bestD = d;
    }
  }
  return bestD * batchSize;
}

/** Direct 1-D normalized autocorrelation function up to maxLag */
export function computeAutocorr1d(series: readonly number[], maxLag = 60): number[] {
  const n = series.length;
  if (n < 4) return [1];
  const L = Math.min(maxLag, n - 2);
  let mean = 0;
  for (let i = 0; i < n; i += 1) mean += series[i]!;
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i += 1) varSum += (series[i]! - mean) ** 2;
  if (varSum <= 1e-18) return new Array<number>(L + 1).fill(0).map((_, k) => (k === 0 ? 1 : 0));

  const acf = new Array<number>(L + 1).fill(0);
  acf[0] = 1;
  for (let lag = 1; lag <= L; lag += 1) {
    let s = 0;
    for (let i = 0; i < n - lag; i += 1) {
      s += (series[i]! - mean) * (series[i + lag]! - mean);
    }
    acf[lag] = s / varSum;
  }
  return acf;
}

function summarizeChains(
  sampler: McmcSamplerKind,
  chains: readonly (readonly (readonly [number, number])[])[],
  acceptanceRate: number,
  extras?: {
    readonly mhMoves?: readonly MhMoveTrace[];
    readonly ensembleMoves?: readonly EnsembleMoveTrace[];
    readonly hmcTrajectories?: readonly HmcTrajectoryTrace[];
    readonly meanAbsDeltaH?: number;
  },
): McmcRunResult {
  const nWalkers = chains.length;
  const nSteps = chains[0]?.length ?? 0;

  // MSER across walkers & both params
  let burnin = 0;
  for (let w = 0; w < nWalkers; w += 1) {
    const b0 = computeMserBurnin(chains[w]!.map((p) => p[0]));
    const b1 = computeMserBurnin(chains[w]!.map((p) => p[1]));
    burnin = Math.max(burnin, b0, b1);
  }
  burnin = Math.min(burnin, Math.floor(nSteps * 0.45));

  const trimmed = chains.map((c) => c.slice(burnin));
  const remLen = trimmed[0]?.length ?? 1;
  const maxLag = Math.min(60, Math.floor(remLen / 2));

  // Ensemble-averaged ACF & integrated autocorrelation time tau_int
  const acfByDim = [0, 1].map((dim) => {
    const avg = new Array<number>(maxLag + 1).fill(0);
    for (let w = 0; w < nWalkers; w += 1) {
      const acf = computeAutocorr1d(
        trimmed[w]!.map((p) => p[dim]!),
        maxLag,
      );
      for (let k = 0; k <= maxLag; k += 1) avg[k] = avg[k]! + (acf[k] ?? 0) / nWalkers;
    }
    let tau = 1;
    for (let k = 1; k <= maxLag; k += 1) {
      const val = avg[k]!;
      if (val <= 0 && k > 4) break;
      tau += 2 * val;
      if (k >= 5 * tau) break;
    }
    return { avg, tau: Math.max(1, tau) };
  });

  const tau0 = acfByDim[0]!.tau;
  const tau1 = acfByDim[1]!.tau;
  const totalSamples = nWalkers * remLen;
  const ess: [number, number] = [totalSamples / tau0, totalSamples / tau1];

  // Split-Rhat per dimension
  const splitRhatPair: [number, number] = [1, 1];
  const half = Math.floor(remLen / 2);
  if (half >= 4) {
    for (const dim of [0, 1] as const) {
      const splitMeans: number[] = [];
      const splitVars: number[] = [];
      for (let w = 0; w < nWalkers; w += 1) {
        for (const slice of [trimmed[w]!.slice(0, half), trimmed[w]!.slice(half, 2 * half)]) {
          let s = 0;
          for (const p of slice) s += p[dim];
          const mu = s / half;
          let v = 0;
          for (const p of slice) v += (p[dim] - mu) ** 2;
          splitMeans.push(mu);
          splitVars.push(v / (half - 1));
        }
      }
      const W = splitVars.reduce((a, b) => a + b, 0) / splitVars.length;
      const grand = splitMeans.reduce((a, b) => a + b, 0) / splitMeans.length;
      const BoverN =
        splitMeans.reduce((a, m) => a + (m - grand) ** 2, 0) / Math.max(splitMeans.length - 1, 1);
      const varHat = ((half - 1) / half) * W + BoverN;
      splitRhatPair[dim] = W > 1e-15 ? Math.max(1, Math.sqrt(varHat / W)) : 1;
    }
  }

  // Multivariate Brooks-Gelman R^p (2x2 symmetric generalized eigenvalue)
  let rhatMulti = Math.max(splitRhatPair[0], splitRhatPair[1]) ** 2;
  if (nWalkers >= 3 && remLen >= 6) {
    let w00 = 0;
    let w01 = 0;
    let w11 = 0;
    const wMeans: [number, number][] = [];
    for (let w = 0; w < nWalkers; w += 1) {
      const ch = trimmed[w]!;
      let m0 = 0;
      let m1 = 0;
      for (const p of ch) {
        m0 += p[0];
        m1 += p[1];
      }
      m0 /= remLen;
      m1 /= remLen;
      wMeans.push([m0, m1]);
      for (const p of ch) {
        const d0 = p[0] - m0;
        const d1 = p[1] - m1;
        w00 += d0 * d0;
        w01 += d0 * d1;
        w11 += d1 * d1;
      }
    }
    const wDen = nWalkers * (remLen - 1);
    w00 /= wDen;
    w01 /= wDen;
    w11 /= wDen;

    const g0 = wMeans.reduce((a, p) => a + p[0], 0) / nWalkers;
    const g1 = wMeans.reduce((a, p) => a + p[1], 0) / nWalkers;
    let b00 = 0;
    let b01 = 0;
    let b11 = 0;
    for (const p of wMeans) {
      b00 += (p[0] - g0) ** 2;
      b01 += (p[0] - g0) * (p[1] - g1);
      b11 += (p[1] - g1) ** 2;
    }
    b00 /= nWalkers - 1;
    b01 /= nWalkers - 1;
    b11 /= nWalkers - 1;

    const eigW = symmetric2x2Eigen([
      [w00, w01],
      [w01, w11],
    ]);
    const eps = Math.max(1e-12, 1e-12 * Math.max(eigW.eigenvalues[0], 1));
    const is0 = 1 / Math.sqrt(Math.max(eigW.eigenvalues[0], eps));
    const is1 = 1 / Math.sqrt(Math.max(eigW.eigenvalues[1], eps));
    const [q0, q1] = eigW.eigenvectors;
    // W^{-1/2}
    const s00 = is0 * q0[0] * q0[0] + is1 * q1[0] * q1[0];
    const s01 = is0 * q0[0] * q0[1] + is1 * q1[0] * q1[1];
    const s11 = is0 * q0[1] * q0[1] + is1 * q1[1] * q1[1];
    // M = W^{-1/2} B W^{-1/2}
    const sb00 = s00 * b00 + s01 * b01;
    const sb01 = s00 * b01 + s01 * b11;
    const sb10 = s01 * b00 + s11 * b01;
    const sb11 = s01 * b01 + s11 * b11;
    const m00 = sb00 * s00 + sb01 * s01;
    const m01 = sb00 * s01 + sb01 * s11;
    const m11 = sb10 * s01 + sb11 * s11;
    const lam1 = Math.max(
      0,
      symmetric2x2Eigen([
        [m00, m01],
        [m01, m11],
      ]).eigenvalues[0],
    );
    rhatMulti = (remLen - 1) / remLen + ((nWalkers + 1) / nWalkers) * lam1;
  }

  const thin = Math.max(1, Math.min(Math.floor(remLen / 15), Math.ceil(Math.max(tau0, tau1) * 0.5)));
  const samplesFlat: (readonly [number, number])[] = [];
  for (let w = 0; w < nWalkers; w += 1) {
    const ch = trimmed[w]!;
    for (let s = 0; s < ch.length; s += thin) samplesFlat.push(ch[s]!);
  }
  const nFlat = Math.max(1, samplesFlat.length);
  const mean0 = samplesFlat.reduce((a, p) => a + p[0], 0) / nFlat;
  const mean1 = samplesFlat.reduce((a, p) => a + p[1], 0) / nFlat;
  const std0 = Math.sqrt(samplesFlat.reduce((a, p) => a + (p[0] - mean0) ** 2, 0) / Math.max(nFlat - 1, 1));
  const std1 = Math.sqrt(samplesFlat.reduce((a, p) => a + (p[1] - mean1) ** 2, 0) / Math.max(nFlat - 1, 1));

  return {
    sampler,
    chains,
    acceptanceRate,
    burnin,
    autocorrTime: [tau0, tau1],
    ess,
    rhatMulti,
    splitRhat: splitRhatPair,
    acfCurve0: acfByDim[0]!.avg,
    samplesFlat,
    mean: [mean0, mean1],
    std: [std0, std1],
    ...extras,
  };
}

export interface McmcConfig {
  readonly model: ModelDefinition;
  readonly observationPoints: Vector;
  readonly data: Vector;
  readonly sigma: Vector;
  readonly bounds: readonly [Bounds, Bounds];
  readonly startCenter: readonly [number, number];
  readonly priorMean: readonly [number, number];
  readonly priorStd: number;
  readonly temperature?: number;
  readonly sampler: McmcSamplerKind;
  readonly nWalkers?: number;
  readonly nSteps?: number;
  readonly stepScale?: number;
  /** Explicit Goodman-Weare stretch scale `a > 1` for ensemble sampler */
  readonly stretchA?: number;
  /** Explicit leapfrog step size ε for HMC */
  readonly hmcStepSize?: number;
  /** Explicit leapfrog steps L for HMC */
  readonly hmcLeapfrogSteps?: number;
  readonly seed?: number;
}

export function runMcmc(cfg: McmcConfig): McmcRunResult {
  const {
    model,
    observationPoints,
    data,
    sigma,
    bounds,
    startCenter,
    priorMean,
    priorStd,
    temperature = 1.0,
    sampler,
    nWalkers = 10,
    nSteps = 450,
    stepScale = 0.14,
    stretchA,
    hmcStepSize,
    hmcLeapfrogSteps,
    seed = 1717,
  } = cfg;

  const [bx, by] = bounds;
  const safeT = Math.max(0.1, temperature);
  const priorPrec = 1 / Math.max(priorStd * priorStd, 1e-4);
  const rng = createRng(seed);

  const inBounds = (th: readonly [number, number]) =>
    th[0] >= bx[0] && th[0] <= bx[1] && th[1] >= by[0] && th[1] <= by[1];

  const logProb = (th: readonly [number, number]): number => {
    if (!inBounds(th)) return -Infinity;
    const c = cost(model, th, observationPoints, data, sigma);
    const d0 = th[0] - priorMean[0];
    const d1 = th[1] - priorMean[1];
    return -c / safeT - 0.5 * priorPrec * (d0 * d0 + d1 * d1);
  };

  const gradLogProb = (th: readonly [number, number]): [number, number] => {
    const g = costGradient(model, th, observationPoints, data, sigma);
    return [
      -g[0]! / safeT - priorPrec * (th[0] - priorMean[0]),
      -g[1]! / safeT - priorPrec * (th[1] - priorMean[1]),
    ];
  };

  const initSpanX = 0.08 * (bx[1] - bx[0]);
  const initSpanY = 0.08 * (by[1] - by[0]);
  const curr: [number, number][] = Array.from({ length: nWalkers }, () => [
    Math.min(bx[1] - 1e-4, Math.max(bx[0] + 1e-4, startCenter[0] + rng.normal(0, initSpanX))),
    Math.min(by[1] - 1e-4, Math.max(by[0] + 1e-4, startCenter[1] + rng.normal(0, initSpanY))),
  ]);
  const currLp = curr.map((p) => logProb(p));
  const chains: [number, number][][] = Array.from({ length: nWalkers }, () => []);
  let accepts = 0;

  if (sampler === 'mh') {
    const mhMoves: MhMoveTrace[] = [];
    for (let s = 0; s < nSteps; s += 1) {
      for (let w = 0; w < nWalkers; w += 1) {
        const fromPt: [number, number] = [curr[w]![0], curr[w]![1]];
        const prop: [number, number] = [
          fromPt[0] + rng.normal(0, stepScale),
          fromPt[1] + rng.normal(0, stepScale),
        ];
        const lp = logProb(prop);
        const deltaU = Number.isFinite(lp) ? -(lp - currLp[w]!) : Infinity;
        const acceptProb = Number.isFinite(deltaU) ? Math.min(1, Math.exp(-deltaU)) : 0;
        const accepted = Number.isFinite(lp) && Math.log(Math.max(rng.next(), 1e-15)) < lp - currLp[w]!;
        if (accepted) {
          curr[w] = prop;
          currLp[w] = lp;
          accepts += 1;
        }
        if (w === 0 && mhMoves.length < 240) {
          mhMoves.push({
            step: s,
            from: fromPt,
            proposed: prop,
            accepted,
            deltaU,
            acceptProb,
          });
        }
        chains[w]!.push([curr[w]![0], curr[w]![1]]);
      }
    }
    return summarizeChains(sampler, chains, accepts / Math.max(nWalkers * nSteps, 1), { mhMoves });
  }

  if (sampler === 'ensemble') {
    const half = Math.floor(nWalkers / 2);
    const a = stretchA !== undefined ? Math.max(1.15, stretchA) : Math.max(1.2, 1 + 6 * stepScale);
    const ensembleMoves: EnsembleMoveTrace[] = [];
    for (let s = 0; s < nSteps; s += 1) {
      for (const [start, end, cStart, cLen] of [
        [0, half, half, nWalkers - half],
        [half, nWalkers, 0, half],
      ] as const) {
        for (let w = start; w < end; w += 1) {
          const partner = cStart + rng.int(cLen);
          const u = rng.next();
          const z = ((a - 1) * u + 1) ** 2 / a;
          const fromPt: [number, number] = [curr[w]![0], curr[w]![1]];
          const partnerPt: [number, number] = [curr[partner]![0], curr[partner]![1]];
          const prop: [number, number] = [
            partnerPt[0] + z * (fromPt[0] - partnerPt[0]),
            partnerPt[1] + z * (fromPt[1] - partnerPt[1]),
          ];
          const lp = logProb(prop);
          const logAcc = Number.isFinite(lp) ? Math.log(z) + lp - currLp[w]! : -Infinity;
          const acceptProb = Number.isFinite(logAcc) ? Math.min(1, Math.exp(logAcc)) : 0;
          const accepted = Number.isFinite(lp) && Math.log(Math.max(rng.next(), 1e-15)) < logAcc;
          if (w === 0 && ensembleMoves.length < 180) {
            ensembleMoves.push({
              step: s,
              walkerIdx: w,
              partnerIdx: partner,
              from: fromPt,
              partner: partnerPt,
              proposed: prop,
              z,
              accepted,
              acceptProb,
              swarmSnapshot: curr.map((pt) => [pt[0], pt[1]] as const),
            });
          }
          if (accepted) {
            curr[w] = prop;
            currLp[w] = lp;
            accepts += 1;
          }
        }
      }
      for (let w = 0; w < nWalkers; w += 1) chains[w]!.push([curr[w]![0], curr[w]![1]]);
    }
    return summarizeChains(sampler, chains, accepts / Math.max(nWalkers * nSteps, 1), {
      ensembleMoves,
    });
  }

  // Hamiltonian Monte Carlo (symplectic leapfrog with explicit synchronized energy diagnostics)
  const eps = hmcStepSize !== undefined ? Math.max(0.004, hmcStepSize) : Math.max(0.01, stepScale * 0.38);
  const nLeap = hmcLeapfrogSteps !== undefined ? Math.max(1, Math.round(hmcLeapfrogSteps)) : 8;
  const hmcTrajectories: HmcTrajectoryTrace[] = [];
  let absDeltaHSum = 0;
  let absDeltaHCount = 0;

  for (let s = 0; s < nSteps; s += 1) {
    for (let w = 0; w < nWalkers; w += 1) {
      let q0 = curr[w]![0];
      let q1 = curr[w]![1];
      let p0 = rng.normal(0, 1);
      let p1 = rng.normal(0, 1);
      const initMom: [number, number] = [p0, p1];
      const uStart = -currLp[w]!;
      const kStart = 0.5 * (p0 * p0 + p1 * p1);
      const currH = uStart + kStart;

      const recordTrace = w === 0 && hmcTrajectories.length < 120;
      const path: [number, number][] = recordTrace ? [[q0, q1]] : [];
      const potentialU: number[] = recordTrace ? [uStart] : [];
      const kineticK: number[] = recordTrace ? [kStart] : [];
      const totalH: number[] = recordTrace ? [currH] : [];

      let valid = true;
      let hitBoundary = false;
      let g = gradLogProb([q0, q1]);
      p0 += 0.5 * eps * g[0];
      p1 += 0.5 * eps * g[1];

      for (let lf = 0; lf < nLeap; lf += 1) {
        q0 += eps * p0;
        q1 += eps * p1;
        if (!inBounds([q0, q1])) {
          valid = false;
          hitBoundary = true;
          if (recordTrace) {
            const clampedQ0 = Math.min(bx[1], Math.max(bx[0], q0));
            const clampedQ1 = Math.min(by[1], Math.max(by[0], q1));
            path.push([clampedQ0, clampedQ1]);
          }
          break;
        }
        g = gradLogProb([q0, q1]);
        if (!Number.isFinite(g[0]) || !Number.isFinite(g[1])) {
          valid = false;
          break;
        }
        // Synchronized momentum p(t + eps) for accurate intermediate energy diagnostics
        const pSync0 = p0 + 0.5 * eps * g[0];
        const pSync1 = p1 + 0.5 * eps * g[1];
        if (recordTrace) {
          const uNow = -logProb([q0, q1]);
          const kNow = 0.5 * (pSync0 * pSync0 + pSync1 * pSync1);
          path.push([q0, q1]);
          potentialU.push(uNow);
          kineticK.push(kNow);
          totalH.push(uNow + kNow);
        }
        const mult = lf < nLeap - 1 ? 1.0 : 0.5;
        p0 += mult * eps * g[0];
        p1 += mult * eps * g[1];
      }

      let accepted = false;
      let deltaH = Infinity;
      if (valid) {
        const propLp = logProb([q0, q1]);
        const propH = -propLp + 0.5 * (p0 * p0 + p1 * p1);
        deltaH = propH - currH;
        if (Number.isFinite(deltaH)) {
          absDeltaHSum += Math.abs(deltaH);
          absDeltaHCount += 1;
        }
        if (Number.isFinite(propH) && Math.log(Math.max(rng.next(), 1e-15)) < currH - propH) {
          curr[w] = [q0, q1];
          currLp[w] = propLp;
          accepts += 1;
          accepted = true;
        }
      }

      if (recordTrace) {
        hmcTrajectories.push({
          step: s,
          path,
          initialMomentum: initMom,
          potentialU,
          kineticK,
          totalH,
          deltaH,
          accepted,
          hitBoundary,
        });
      }
      chains[w]!.push([curr[w]![0], curr[w]![1]]);
    }
  }

  return summarizeChains(sampler, chains, accepts / Math.max(nWalkers * nSteps, 1), {
    hmcTrajectories,
    meanAbsDeltaH: absDeltaHCount > 0 ? absDeltaHSum / absDeltaHCount : NaN,
  });
}

export function runParallelTempering(
  model: ModelDefinition,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  startCenter: readonly [number, number],
  priorMean: readonly [number, number],
  priorStd: number,
  temperatures: readonly number[],
  nSteps = 360,
  nWalkers = 8,
  seed = 1717,
  allowSwaps = true,
): ParallelTemperingResult {
  const [bx, by] = bounds;
  const spanX = Math.max(bx[1] - bx[0], 1e-6);
  const spanY = Math.max(by[1] - by[0], 1e-6);
  const nTemps = temperatures.length;
  const betas = temperatures.map((T) => 1 / Math.max(0.1, T));
  const priorPrec = 1 / Math.max(priorStd * priorStd, 1e-4);
  const rng = createRng(seed);
  const half = Math.floor(nWalkers / 2);

  const inBounds = (th: readonly [number, number]) =>
    th[0] >= bx[0] && th[0] <= bx[1] && th[1] >= by[0] && th[1] <= by[1];
  const logLike = (th: readonly [number, number]) => -cost(model, th, observationPoints, data, sigma);
  const logPrior = (th: readonly [number, number]) => {
    if (!inBounds(th)) return -Infinity;
    const d0 = th[0] - priorMean[0];
    const d1 = th[1] - priorMean[1];
    return -0.5 * priorPrec * (d0 * d0 + d1 * d1);
  };

  // Start all walkers localized near `startCenter` (one mode) so trapping vs. replica-exchange crossing is dramatic
  const curr: [number, number][][] = Array.from({ length: nTemps }, () =>
    Array.from({ length: nWalkers }, () => [
      Math.min(bx[1] - 1e-4, Math.max(bx[0] + 1e-4, startCenter[0] + rng.normal(0, 0.06 * spanX))),
      Math.min(by[1] - 1e-4, Math.max(by[0] + 1e-4, startCenter[1] + rng.normal(0, 0.06 * spanY))),
    ]),
  );
  const currLl = curr.map((row) => row.map((p) => logLike(p)));
  const currLp = curr.map((row) => row.map((p) => logPrior(p)));
  const samplesByTemp: [number, number][][] = Array.from({ length: nTemps }, () => []);
  const coldTrail: [number, number][] = [];
  const swapSnapshots: PtSwapSnapshot[] = [];
  const swapAttempts = new Array<number>(Math.max(nTemps - 1, 0)).fill(0);
  const swapAccepts = new Array<number>(Math.max(nTemps - 1, 0)).fill(0);
  const burn = Math.floor(nSteps * 0.28);

  for (let s = 0; s < nSteps; s += 1) {
    for (let t = 0; t < nTemps; t += 1) {
      const beta = betas[t]!;
      const temp = temperatures[t]!;

      // Alternate hot-rung isotropic MH proposals so hot walkers rapidly cross barriers between modes
      if (t > 0 && s % 2 === 1) {
        const mhScaleX = Math.min(0.42, 0.07 * Math.sqrt(temp)) * spanX;
        const mhScaleY = Math.min(0.42, 0.07 * Math.sqrt(temp)) * spanY;
        for (let w = 0; w < nWalkers; w += 1) {
          const prop: [number, number] = [
            curr[t]![w]![0] + rng.normal(0, mhScaleX),
            curr[t]![w]![1] + rng.normal(0, mhScaleY),
          ];
          const lp = logPrior(prop);
          if (!Number.isFinite(lp)) continue;
          const ll = logLike(prop);
          const logAcc = beta * ll + lp - (beta * currLl[t]![w]! + currLp[t]![w]!);
          if (Math.log(Math.max(rng.next(), 1e-15)) < logAcc) {
            curr[t]![w] = prop;
            currLl[t]![w] = ll;
            currLp[t]![w] = lp;
          }
        }
      } else {
        for (const [st, en, cSt, cLen] of [
          [0, half, half, nWalkers - half],
          [half, nWalkers, 0, half],
        ] as const) {
          for (let w = st; w < en; w += 1) {
            const partner = cSt + rng.int(cLen);
            const u = rng.next();
            const z = (u + 1) ** 2 / 2;
            const prop: [number, number] = [
              curr[t]![partner]![0] + z * (curr[t]![w]![0] - curr[t]![partner]![0]),
              curr[t]![partner]![1] + z * (curr[t]![w]![1] - curr[t]![partner]![1]),
            ];
            const lp = logPrior(prop);
            if (!Number.isFinite(lp)) continue;
            const ll = logLike(prop);
            const logAcc = Math.log(z) + (beta * ll + lp) - (beta * currLl[t]![w]! + currLp[t]![w]!);
            if (Math.log(Math.max(rng.next(), 1e-15)) < logAcc) {
              curr[t]![w] = prop;
              currLl[t]![w] = ll;
              currLp[t]![w] = lp;
            }
          }
        }
      }
    }

    let featuredSwap: PtSwapEvent | null = null;
    if (allowSwaps && nTemps > 1 && (s + 1) % 4 === 0) {
      for (let t = 0; t < nTemps - 1; t += 1) {
        const dBeta = betas[t]! - betas[t + 1]!;
        const perm = rng.permutation(nWalkers);
        for (let wi = 0; wi < nWalkers; wi += 1) {
          const wj = perm[wi]!;
          swapAttempts[t] = swapAttempts[t]! + 1;
          const logR = dBeta * (currLl[t + 1]![wj]! - currLl[t]![wi]!);
          const accepted = Math.log(Math.max(rng.next(), 1e-15)) < logR;
          if (t === 0 && (featuredSwap === null || (accepted && !featuredSwap.accepted))) {
            featuredSwap = {
              fromCold: [curr[0]![wi]![0], curr[0]![wi]![1]],
              fromHot: [curr[1]![wj]![0], curr[1]![wj]![1]],
              accepted,
              rungIndex: 0,
            };
          }
          if (accepted) {
            const tmp = curr[t]![wi]!;
            curr[t]![wi] = curr[t + 1]![wj]!;
            curr[t + 1]![wj] = tmp;
            const tmpL = currLl[t]![wi]!;
            currLl[t]![wi] = currLl[t + 1]![wj]!;
            currLl[t + 1]![wj] = tmpL;
            const tmpP = currLp[t]![wi]!;
            currLp[t]![wi] = currLp[t + 1]![wj]!;
            currLp[t + 1]![wj] = tmpP;
            swapAccepts[t] = swapAccepts[t]! + 1;
          }
        }
      }
    }

    coldTrail.push([curr[0]![0]![0], curr[0]![0]![1]]);

    if ((s + 1) % 4 === 0 && swapSnapshots.length < 90) {
      swapSnapshots.push({
        step: s,
        coldWalkers: curr[0]!.map((p) => [p[0], p[1]] as const),
        hotWalkers: curr[nTemps - 1]!.map((p) => [p[0], p[1]] as const),
        featuredSwap,
      });
    }

    if (s >= burn && s % 2 === 0) {
      for (let t = 0; t < nTemps; t += 1) {
        for (let w = 0; w < nWalkers; w += 1) {
          samplesByTemp[t]!.push([curr[t]![w]![0], curr[t]![w]![1]]);
        }
      }
    }
  }

  const coldSamples = samplesByTemp[0] ?? [];
  const upperCount = coldSamples.filter((p) => p[0] < p[1]).length;
  const modeFractionUpper = coldSamples.length > 0 ? upperCount / coldSamples.length : 0.5;

  return {
    temperatures,
    samplesByTemp,
    swapRates: swapAttempts.map((att, idx) => swapAccepts[idx]! / Math.max(att, 1)),
    coldTrail,
    modeFractionUpper,
    swapSnapshots,
  };
}
