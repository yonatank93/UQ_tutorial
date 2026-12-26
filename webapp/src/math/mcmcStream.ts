import { cost, costGradient, symmetric2x2Eigen } from './core';
import {
  computeAutocorr1d,
  computeMserBurnin,
  computePosteriorPredictionBand,
} from './mcmc';
import type {
  EnsembleMoveTrace,
  HmcTrajectoryTrace,
  McmcConfig,
  McmcSamplerKind,
  MhMoveTrace,
  PosteriorPredictionBand,
  PtSwapEvent,
} from './mcmc';
import { createRng } from './prng';
import type { Bounds, ModelDefinition, Vector } from './types';

export interface McmcStreamDiagnostics {
  readonly stepCount: number;
  readonly totalDraws: number;
  readonly acceptanceRate: number;
  readonly burnin: number;
  readonly autocorrTime: readonly [number, number];
  readonly ess: readonly [number, number];
  readonly rhatMulti: number;
  readonly splitRhat: readonly [number, number];
  readonly acfCurve0: readonly number[];
  readonly meanAbsDeltaH: number;
}

export interface McmcTracePlotData {
  readonly x: readonly number[];
  readonly series: readonly (readonly number[])[];
}

export interface McmcStream {
  readonly sampler: McmcSamplerKind;
  readonly nWalkers: number;
  readonly bounds: readonly [Bounds, Bounds];
  advance(nSteps: number): void;
  getStepCount(): number;
  getTotalDraws(): number;
  getHistograms(): { readonly binsX: readonly number[]; readonly binsY: readonly number[] };
  getCloud(): readonly (readonly [number, number])[];
  getWalker0Trail(): readonly (readonly [number, number])[];
  getRecentRejects(): readonly { readonly from: readonly [number, number]; readonly to: readonly [number, number] }[];
  getGhostRays(): readonly { readonly from: readonly [number, number]; readonly partner: readonly [number, number] }[];
  getGhostTrajs(): readonly HmcTrajectoryTrace[];
  getLastMhMove(): MhMoveTrace | null;
  getLastEnsMove(): EnsembleMoveTrace | null;
  getPrevSwarm(): readonly (readonly [number, number])[];
  getCurrSwarm(): readonly (readonly [number, number])[];
  getLastHmcTraj(): HmcTrajectoryTrace | null;
  getDiagnostics(): McmcStreamDiagnostics;
  getTracePlotData(dim?: 0 | 1, maxWalkers?: number, maxPts?: number): McmcTracePlotData;
  getPredictionBand(tEval: Vector, confidence?: number): PosteriorPredictionBand;
}

const N_HIST_BINS = 32;
const MAX_CLOUD_POINTS = 900;
const MAX_CHAIN_STORAGE = 1200;

function incrementBin(hist: number[], val: number, lo: number, hi: number): void {
  const span = Math.max(hi - lo, 1e-9);
  const idx = Math.floor(((val - lo) / span) * hist.length);
  if (idx >= 0 && idx < hist.length) {
    hist[idx] = hist[idx]! + 1;
  }
}

/**
 * Stateful, bounded-memory streaming MCMC engine supporting unlimited live sampling
 * for Metropolis–Hastings, Goodman–Weare Ensemble (emcee), and symplectic HMC.
 */
export function createMcmcStream(cfg: McmcConfig): McmcStream {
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
    nWalkers = 6,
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
  const half = Math.floor(nWalkers / 2);
  const effA = stretchA !== undefined ? Math.max(1.15, stretchA) : Math.max(1.2, 1 + 6 * stepScale);
  const effEps = hmcStepSize !== undefined ? Math.max(0.004, hmcStepSize) : Math.max(0.01, stepScale * 0.38);
  const effLeap = hmcLeapfrogSteps !== undefined ? Math.max(1, Math.round(hmcLeapfrogSteps)) : 8;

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
  let prevSwarm: (readonly [number, number])[] = curr.map((p) => [p[0], p[1]]);

  const histX = new Array<number>(N_HIST_BINS).fill(0);
  const histY = new Array<number>(N_HIST_BINS).fill(0);
  const cloud: [number, number][] = [];
  const chains: [number, number][][] = Array.from({ length: nWalkers }, () => []);
  const chainSteps: number[] = [];
  let chainStride = 1;

  const walker0Trail: [number, number][] = [[curr[0]![0], curr[0]![1]]];
  const recentRejects: { from: readonly [number, number]; to: readonly [number, number] }[] = [];
  const ghostRays: { from: readonly [number, number]; partner: readonly [number, number] }[] = [];
  const ghostTrajs: HmcTrajectoryTrace[] = [];

  let stepCount = 0;
  let totalDraws = 0;
  let totalProposals = 0;
  let totalAccepts = 0;
  let absDeltaHSum = 0;
  let absDeltaHCount = 0;

  let lastMhMove: MhMoveTrace | null = null;
  let lastEnsMove: EnsembleMoveTrace | null = null;
  let lastHmcTraj: HmcTrajectoryTrace | null = null;

  const recordSamples = () => {
    for (let w = 0; w < nWalkers; w += 1) {
      const pt = curr[w]!;
      totalDraws += 1;
      incrementBin(histX, pt[0], bx[0], bx[1]);
      incrementBin(histY, pt[1], by[0], by[1]);

      if (cloud.length < MAX_CLOUD_POINTS) {
        cloud.push([pt[0], pt[1]]);
      } else {
        const slot = rng.int(totalDraws);
        if (slot < MAX_CLOUD_POINTS) {
          cloud[slot] = [pt[0], pt[1]];
        }
      }
    }

    walker0Trail.push([curr[0]![0], curr[0]![1]]);
    if (walker0Trail.length > 140) walker0Trail.shift();

    if (stepCount % chainStride === 0) {
      chainSteps.push(stepCount);
      for (let w = 0; w < nWalkers; w += 1) {
        chains[w]!.push([curr[w]![0], curr[w]![1]]);
      }
      if (chainSteps.length >= MAX_CHAIN_STORAGE) {
        // Halve stored resolution while preserving full [0, stepCount] trace coverage forever
        const nextSteps: number[] = [];
        for (let i = 0; i < chainSteps.length; i += 2) nextSteps.push(chainSteps[i]!);
        chainSteps.length = 0;
        nextSteps.forEach((v) => chainSteps.push(v));
        for (let w = 0; w < nWalkers; w += 1) {
          const ch = chains[w]!;
          const dec: [number, number][] = [];
          for (let i = 0; i < ch.length; i += 2) dec.push(ch[i]!);
          chains[w] = dec;
        }
        chainStride *= 2;
      }
    }
  };

  const stepOne = () => {
    prevSwarm = curr.map((p) => [p[0], p[1]]);

    if (sampler === 'mh') {
      for (let w = 0; w < nWalkers; w += 1) {
        const fromPt: [number, number] = [curr[w]![0], curr[w]![1]];
        const prop: [number, number] = [
          fromPt[0] + rng.normal(0, stepScale),
          fromPt[1] + rng.normal(0, stepScale),
        ];
        const lp = logProb(prop);
        const deltaU = Number.isFinite(lp) ? -(lp - currLp[w]!) : Infinity;
        const acceptProb = Number.isFinite(deltaU) ? Math.min(1, Math.exp(-deltaU)) : 0;
        const accepted =
          Number.isFinite(lp) && Math.log(Math.max(rng.next(), 1e-15)) < lp - currLp[w]!;
        totalProposals += 1;
        if (accepted) {
          curr[w] = prop;
          currLp[w] = lp;
          totalAccepts += 1;
        }
        if (w === 0) {
          if (lastMhMove && !lastMhMove.accepted) {
            recentRejects.unshift({ from: lastMhMove.from, to: lastMhMove.proposed });
            if (recentRejects.length > 2) recentRejects.pop();
          }
          lastMhMove = {
            step: stepCount,
            from: fromPt,
            proposed: prop,
            accepted,
            deltaU,
            acceptProb,
          };
        }
      }
    } else if (sampler === 'ensemble') {
      for (const [start, end, cStart, cLen] of [
        [0, half, half, nWalkers - half],
        [half, nWalkers, 0, half],
      ] as const) {
        for (let w = start; w < end; w += 1) {
          const partner = cStart + rng.int(cLen);
          const u = rng.next();
          const z = ((effA - 1) * u + 1) ** 2 / effA;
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
          totalProposals += 1;
          if (w === 0) {
            if (lastEnsMove) {
              ghostRays.unshift({ from: lastEnsMove.from, partner: lastEnsMove.partner });
              if (ghostRays.length > 2) ghostRays.pop();
            }
            lastEnsMove = {
              step: stepCount,
              walkerIdx: 0,
              partnerIdx: partner,
              from: fromPt,
              partner: partnerPt,
              proposed: prop,
              z,
              accepted,
              acceptProb,
              swarmSnapshot: curr.map((pt) => [pt[0], pt[1]] as const),
            };
          }
          if (accepted) {
            curr[w] = prop;
            currLp[w] = lp;
            totalAccepts += 1;
          }
        }
      }
    } else {
      for (let w = 0; w < nWalkers; w += 1) {
        let q0 = curr[w]![0];
        let q1 = curr[w]![1];
        let p0 = rng.normal(0, 1);
        let p1 = rng.normal(0, 1);
        const initMom: [number, number] = [p0, p1];
        const uStart = -currLp[w]!;
        const kStart = 0.5 * (p0 * p0 + p1 * p1);
        const currH = uStart + kStart;

        const recordTrace = w === 0;
        const path: [number, number][] = recordTrace ? [[q0, q1]] : [];
        const potentialU: number[] = recordTrace ? [uStart] : [];
        const kineticK: number[] = recordTrace ? [kStart] : [];
        const totalH: number[] = recordTrace ? [currH] : [];

        let valid = true;
        let hitBoundary = false;
        let g = gradLogProb([q0, q1]);
        p0 += 0.5 * effEps * g[0];
        p1 += 0.5 * effEps * g[1];

        for (let lf = 0; lf < effLeap; lf += 1) {
          q0 += effEps * p0;
          q1 += effEps * p1;
          if (!inBounds([q0, q1])) {
            valid = false;
            hitBoundary = true;
            if (recordTrace) {
              path.push([
                Math.min(bx[1], Math.max(bx[0], q0)),
                Math.min(by[1], Math.max(by[0], q1)),
              ]);
            }
            break;
          }
          g = gradLogProb([q0, q1]);
          if (!Number.isFinite(g[0]) || !Number.isFinite(g[1])) {
            valid = false;
            break;
          }
          const pSync0 = p0 + 0.5 * effEps * g[0];
          const pSync1 = p1 + 0.5 * effEps * g[1];
          if (recordTrace) {
            const uNow = -logProb([q0, q1]);
            const kNow = 0.5 * (pSync0 * pSync0 + pSync1 * pSync1);
            path.push([q0, q1]);
            potentialU.push(uNow);
            kineticK.push(kNow);
            totalH.push(uNow + kNow);
          }
          const mult = lf < effLeap - 1 ? 1.0 : 0.5;
          p0 += mult * effEps * g[0];
          p1 += mult * effEps * g[1];
        }

        let accepted = false;
        let deltaH = Infinity;
        totalProposals += 1;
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
            totalAccepts += 1;
            accepted = true;
          }
        }

        if (recordTrace) {
          if (lastHmcTraj && lastHmcTraj.path.length >= 2) {
            ghostTrajs.unshift(lastHmcTraj);
            if (ghostTrajs.length > 5) ghostTrajs.pop();
          }
          lastHmcTraj = {
            step: stepCount,
            path,
            initialMomentum: initMom,
            potentialU,
            kineticK,
            totalH,
            deltaH,
            accepted,
            hitBoundary,
          };
        }
      }
    }

    stepCount += 1;
    recordSamples();
  };

  const getDiagnostics = (): McmcStreamDiagnostics => {
    const acceptanceRate = totalProposals > 0 ? totalAccepts / totalProposals : NaN;
    const meanAbsDeltaH = absDeltaHCount > 0 ? absDeltaHSum / absDeltaHCount : NaN;
    const storedLen = chains[0]?.length ?? 0;
    if (storedLen < 12) {
      return {
        stepCount,
        totalDraws,
        acceptanceRate,
        burnin: 0,
        autocorrTime: [NaN, NaN],
        ess: [totalDraws > 0 ? totalDraws : NaN, totalDraws > 0 ? totalDraws : NaN],
        rhatMulti: NaN,
        splitRhat: [NaN, NaN],
        acfCurve0: totalDraws > 0 ? [1] : [],
        meanAbsDeltaH,
      };
    }

    let burnStored = 0;
    for (let w = 0; w < nWalkers; w += 1) {
      const b0 = computeMserBurnin(chains[w]!.map((p) => p[0]));
      const b1 = computeMserBurnin(chains[w]!.map((p) => p[1]));
      burnStored = Math.max(burnStored, b0, b1);
    }
    burnStored = Math.min(burnStored, Math.floor(storedLen * 0.45));

    const trimmed = chains.map((c) => c.slice(burnStored));
    const remLen = trimmed[0]?.length ?? 1;
    const maxLag = Math.min(55, Math.floor(remLen / 2));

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
      return { avg, tau: Math.max(1, tau) * chainStride };
    });

    const tau0 = acfByDim[0]!.tau;
    const tau1 = acfByDim[1]!.tau;
    const postDraws = Math.max(1, (stepCount - burnStored * chainStride) * nWalkers);
    const ess: [number, number] = [postDraws / tau0, postDraws / tau1];

    const splitRhatPair: [number, number] = [1, 1];
    const halfLen = Math.floor(remLen / 2);
    if (halfLen >= 4) {
      for (const dim of [0, 1] as const) {
        const splitMeans: number[] = [];
        const splitVars: number[] = [];
        for (let w = 0; w < nWalkers; w += 1) {
          for (const slice of [trimmed[w]!.slice(0, halfLen), trimmed[w]!.slice(halfLen, 2 * halfLen)]) {
            let s = 0;
            for (const p of slice) s += p[dim];
            const mu = s / halfLen;
            let v = 0;
            for (const p of slice) v += (p[dim] - mu) ** 2;
            splitMeans.push(mu);
            splitVars.push(v / (halfLen - 1));
          }
        }
        const W = splitVars.reduce((a, b) => a + b, 0) / splitVars.length;
        const grand = splitMeans.reduce((a, b) => a + b, 0) / splitMeans.length;
        const BoverN =
          splitMeans.reduce((a, m) => a + (m - grand) ** 2, 0) / Math.max(splitMeans.length - 1, 1);
        const varHat = ((halfLen - 1) / halfLen) * W + BoverN;
        splitRhatPair[dim] = W > 1e-15 ? Math.max(1, Math.sqrt(varHat / W)) : 1;
      }
    }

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
      const epsW = Math.max(1e-12, 1e-12 * Math.max(eigW.eigenvalues[0], 1));
      const is0 = 1 / Math.sqrt(Math.max(eigW.eigenvalues[0], epsW));
      const is1 = 1 / Math.sqrt(Math.max(eigW.eigenvalues[1], epsW));
      const [q0, q1] = eigW.eigenvectors;
      const s00 = is0 * q0[0] * q0[0] + is1 * q1[0] * q1[0];
      const s01 = is0 * q0[0] * q0[1] + is1 * q1[0] * q1[1];
      const s11 = is0 * q0[1] * q0[1] + is1 * q1[1] * q1[1];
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

    return {
      stepCount,
      totalDraws,
      acceptanceRate,
      burnin: burnStored * chainStride,
      autocorrTime: [tau0, tau1],
      ess,
      rhatMulti,
      splitRhat: splitRhatPair,
      acfCurve0: acfByDim[0]!.avg,
      meanAbsDeltaH,
    };
  };

  const getTracePlotData = (dim: 0 | 1 = 0, maxWalkers = 4, maxPts = 260): McmcTracePlotData => {
    const n = chainSteps.length;
    const wCount = Math.min(nWalkers, maxWalkers);
    if (n === 0) {
      return { x: [], series: Array.from({ length: wCount }, () => []) };
    }
    const stride = Math.max(1, Math.ceil(n / maxPts));
    const x: number[] = [];
    const series: number[][] = Array.from({ length: wCount }, () => []);
    for (let i = 0; i < n; i += stride) {
      x.push(chainSteps[i]!);
      for (let w = 0; w < wCount; w += 1) {
        series[w]!.push(chains[w]![i]![dim]);
      }
    }
    // Always include the latest step so live updates extend smoothly right to the tip
    if (chainSteps[n - 1] !== x[x.length - 1]) {
      x.push(chainSteps[n - 1]!);
      for (let w = 0; w < wCount; w += 1) {
        series[w]!.push(chains[w]![n - 1]![dim]);
      }
    }
    return { x, series };
  };

  const getPredictionBand = (tEval: Vector, confidence = 0.95): PosteriorPredictionBand => {
    if (cloud.length === 0) {
      return { tEval: [...tEval], mean: [], lower: [], upper: [], sampleCurves: [] };
    }
    return computePosteriorPredictionBand(model, cloud, tEval, confidence, 140);
  };

  return {
    sampler,
    nWalkers,
    bounds,
    advance: (nSteps: number) => {
      const count = Math.max(0, Math.floor(nSteps));
      for (let i = 0; i < count; i += 1) stepOne();
    },
    getStepCount: () => stepCount,
    getTotalDraws: () => totalDraws,
    getHistograms: () => ({ binsX: [...histX], binsY: [...histY] }),
    getCloud: () => [...cloud],
    getWalker0Trail: () => [...walker0Trail],
    getRecentRejects: () => [...recentRejects],
    getGhostRays: () => [...ghostRays],
    getGhostTrajs: () => [...ghostTrajs],
    getLastMhMove: () => lastMhMove,
    getLastEnsMove: () => lastEnsMove,
    getPrevSwarm: () => prevSwarm,
    getCurrSwarm: () => curr.map((p) => [p[0], p[1]] as const),
    getLastHmcTraj: () => lastHmcTraj,
    getDiagnostics,
    getTracePlotData,
    getPredictionBand,
  };
}

export interface ParallelTemperingStreamState {
  readonly stepCount: number;
  readonly totalColdDraws: number;
  readonly temperatures: readonly number[];
  readonly swapRates: readonly number[];
  readonly coldOnlyModeUpper: number;
  readonly rungModeUpper: readonly number[];
  readonly coldOnlyCloud: readonly (readonly [number, number])[];
  readonly ptColdCloud: readonly (readonly [number, number])[];
  readonly ptHotCloud: readonly (readonly [number, number])[];
  readonly coldOnlyHistX: readonly number[];
  readonly coldOnlyHistY: readonly number[];
  readonly ptColdHistX: readonly number[];
  readonly ptColdHistY: readonly number[];
  readonly prevColdWalkers: readonly (readonly [number, number])[];
  readonly coldWalkers: readonly (readonly [number, number])[];
  readonly prevHotWalkers: readonly (readonly [number, number])[];
  readonly hotWalkers: readonly (readonly [number, number])[];
  readonly featuredSwap: PtSwapEvent | null;
}

export interface ParallelTemperingStream {
  advance(nSteps: number): void;
  getState(): ParallelTemperingStreamState;
}

/**
 * Lockstep unlimited streaming engine comparing an untempered cold-only chain (T=1)
 * against a multi-temperature Parallel Tempering ladder with live replica swaps and marginals.
 */
export function createParallelTemperingStream(
  model: ModelDefinition,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  startCenter: readonly [number, number],
  priorMean: readonly [number, number],
  priorStd: number,
  temperatures: readonly number[],
  nWalkers = 8,
  seed = 1717,
): ParallelTemperingStream {
  const [bx, by] = bounds;
  const spanX = Math.max(bx[1] - bx[0], 1e-6);
  const spanY = Math.max(by[1] - by[0], 1e-6);
  const nTemps = temperatures.length;
  const betas = temperatures.map((T) => 1 / Math.max(0.1, T));
  const priorPrec = 1 / Math.max(priorStd * priorStd, 1e-4);
  const rngCold = createRng(seed);
  const rngPt = createRng(seed);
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

  const makeInitWalkers = (r: ReturnType<typeof createRng>): [number, number][] =>
    Array.from({ length: nWalkers }, () => [
      Math.min(bx[1] - 1e-4, Math.max(bx[0] + 1e-4, startCenter[0] + r.normal(0, 0.06 * spanX))),
      Math.min(by[1] - 1e-4, Math.max(by[0] + 1e-4, startCenter[1] + r.normal(0, 0.06 * spanY))),
    ]);

  const coldCurr = makeInitWalkers(rngCold);
  const coldLl = coldCurr.map(logLike);
  const coldLp = coldCurr.map(logPrior);

  const ptCurr: [number, number][][] = Array.from({ length: nTemps }, () => makeInitWalkers(rngPt));
  const ptLl = ptCurr.map((row) => row.map(logLike));
  const ptLp = ptCurr.map((row) => row.map(logPrior));

  let prevColdWalkers: (readonly [number, number])[] = ptCurr[0]!.map((p) => [p[0], p[1]]);
  let prevHotWalkers: (readonly [number, number])[] = ptCurr[nTemps - 1]!.map((p) => [p[0], p[1]]);
  let featuredSwap: PtSwapEvent | null = null;

  const coldOnlyHistX = new Array<number>(N_HIST_BINS).fill(0);
  const coldOnlyHistY = new Array<number>(N_HIST_BINS).fill(0);
  const ptColdHistX = new Array<number>(N_HIST_BINS).fill(0);
  const ptColdHistY = new Array<number>(N_HIST_BINS).fill(0);

  const coldOnlyCloud: [number, number][] = [];
  const ptColdCloud: [number, number][] = [];
  const ptHotCloud: [number, number][] = [];

  const swapAttempts = new Array<number>(Math.max(nTemps - 1, 0)).fill(0);
  const swapAccepts = new Array<number>(Math.max(nTemps - 1, 0)).fill(0);
  let coldOnlyUpper = 0;
  const rungUpper = new Array<number>(nTemps).fill(0);
  let stepCount = 0;
  let totalColdDraws = 0;

  const updateStretchRung = (
    walkers: [number, number][],
    lls: number[],
    lps: number[],
    beta: number,
    r: ReturnType<typeof createRng>,
  ) => {
    for (const [st, en, cSt, cLen] of [
      [0, half, half, nWalkers - half],
      [half, nWalkers, 0, half],
    ] as const) {
      for (let w = st; w < en; w += 1) {
        const partner = cSt + r.int(cLen);
        const u = r.next();
        const z = (u + 1) ** 2 / 2;
        const prop: [number, number] = [
          walkers[partner]![0] + z * (walkers[w]![0] - walkers[partner]![0]),
          walkers[partner]![1] + z * (walkers[w]![1] - walkers[partner]![1]),
        ];
        const lp = logPrior(prop);
        if (!Number.isFinite(lp)) continue;
        const ll = logLike(prop);
        const logAcc = Math.log(z) + (beta * ll + lp) - (beta * lls[w]! + lps[w]!);
        if (Math.log(Math.max(r.next(), 1e-15)) < logAcc) {
          walkers[w] = prop;
          lls[w] = ll;
          lps[w] = lp;
        }
      }
    }
  };

  const stepOne = () => {
    prevColdWalkers = ptCurr[0]!.map((p) => [p[0], p[1]]);
    prevHotWalkers = ptCurr[nTemps - 1]!.map((p) => [p[0], p[1]]);

    // 1. Advance cold-only untempered chain (T=1, no swaps)
    updateStretchRung(coldCurr, coldLl, coldLp, 1.0, rngCold);

    // 2. Advance every PT temperature rung
    for (let t = 0; t < nTemps; t += 1) {
      const beta = betas[t]!;
      const temp = temperatures[t]!;
      if (t > 0 && stepCount % 2 === 1) {
        const mhScaleX = Math.min(0.42, 0.07 * Math.sqrt(temp)) * spanX;
        const mhScaleY = Math.min(0.42, 0.07 * Math.sqrt(temp)) * spanY;
        for (let w = 0; w < nWalkers; w += 1) {
          const prop: [number, number] = [
            ptCurr[t]![w]![0] + rngPt.normal(0, mhScaleX),
            ptCurr[t]![w]![1] + rngPt.normal(0, mhScaleY),
          ];
          const lp = logPrior(prop);
          if (!Number.isFinite(lp)) continue;
          const ll = logLike(prop);
          const logAcc = beta * ll + lp - (beta * ptLl[t]![w]! + ptLp[t]![w]!);
          if (Math.log(Math.max(rngPt.next(), 1e-15)) < logAcc) {
            ptCurr[t]![w] = prop;
            ptLl[t]![w] = ll;
            ptLp[t]![w] = lp;
          }
        }
      } else {
        updateStretchRung(ptCurr[t]!, ptLl[t]!, ptLp[t]!, beta, rngPt);
      }
    }

    // 3. Replica-exchange swap attempt every 2 steps (for crisp frequent visual swaps!)
    if (nTemps > 1 && (stepCount + 1) % 2 === 0) {
      let bestSwap: PtSwapEvent | null = null;
      for (let t = 0; t < nTemps - 1; t += 1) {
        const dBeta = betas[t]! - betas[t + 1]!;
        const perm = rngPt.permutation(nWalkers);
        for (let wi = 0; wi < nWalkers; wi += 1) {
          const wj = perm[wi]!;
          swapAttempts[t] = swapAttempts[t]! + 1;
          const logR = dBeta * (ptLl[t + 1]![wj]! - ptLl[t]![wi]!);
          const accepted = Math.log(Math.max(rngPt.next(), 1e-15)) < logR;
          if (t === 0) {
            const pCold = ptCurr[0]![wi]!;
            const pHot = ptCurr[1]![wj]!;
            const crossFold = (pCold[0] < pCold[1]) !== (pHot[0] < pHot[1]);
            const candidate: PtSwapEvent = {
              fromCold: [pCold[0], pCold[1]],
              fromHot: [pHot[0], pHot[1]],
              accepted,
              rungIndex: 0,
            };
            // Favor showcasing accepted cross-fold swaps when one occurs in this round!
            if (
              bestSwap === null ||
              (accepted && crossFold) ||
              (accepted && !bestSwap.accepted)
            ) {
              bestSwap = candidate;
            }
          }
          if (accepted) {
            const tmp = ptCurr[t]![wi]!;
            ptCurr[t]![wi] = ptCurr[t + 1]![wj]!;
            ptCurr[t + 1]![wj] = tmp;
            const tmpL = ptLl[t]![wi]!;
            ptLl[t]![wi] = ptLl[t + 1]![wj]!;
            ptLl[t + 1]![wj] = tmpL;
            const tmpP = ptLp[t]![wi]!;
            ptLp[t]![wi] = ptLp[t + 1]![wj]!;
            ptLp[t + 1]![wj] = tmpP;
            swapAccepts[t] = swapAccepts[t]! + 1;
          }
        }
      }
      featuredSwap = bestSwap;
    }

    stepCount += 1;
    // Record draws into O(1) histograms & reservoir clouds
    for (let w = 0; w < nWalkers; w += 1) {
      totalColdDraws += 1;
      const cp = coldCurr[w]!;
      const pp = ptCurr[0]![w]!;
      const hp = ptCurr[nTemps - 1]![w]!;

      if (cp[0] < cp[1]) coldOnlyUpper += 1;
      for (let t = 0; t < nTemps; t += 1) {
        if (ptCurr[t]![w]![0] < ptCurr[t]![w]![1]) rungUpper[t] = rungUpper[t]! + 1;
      }

      incrementBin(coldOnlyHistX, cp[0], bx[0], bx[1]);
      incrementBin(coldOnlyHistY, cp[1], by[0], by[1]);
      incrementBin(ptColdHistX, pp[0], bx[0], bx[1]);
      incrementBin(ptColdHistY, pp[1], by[0], by[1]);

      if (coldOnlyCloud.length < 600) {
        coldOnlyCloud.push([cp[0], cp[1]]);
        ptColdCloud.push([pp[0], pp[1]]);
      } else {
        const slot = rngPt.int(totalColdDraws);
        if (slot < 600) {
          coldOnlyCloud[slot] = [cp[0], cp[1]];
          ptColdCloud[slot] = [pp[0], pp[1]];
        }
      }
      if (ptHotCloud.length < 220) {
        ptHotCloud.push([hp[0], hp[1]]);
      } else {
        const slot = rngPt.int(totalColdDraws);
        if (slot < 220) ptHotCloud[slot] = [hp[0], hp[1]];
      }
    }
  };

  return {
    advance: (nSteps: number) => {
      const count = Math.max(0, Math.floor(nSteps));
      for (let i = 0; i < count; i += 1) stepOne();
    },
    getState: () => ({
      stepCount,
      totalColdDraws,
      temperatures,
      swapRates: swapAttempts.map((att, idx) => swapAccepts[idx]! / Math.max(att, 1)),
      coldOnlyModeUpper: totalColdDraws > 0 ? coldOnlyUpper / totalColdDraws : NaN,
      rungModeUpper: rungUpper.map((u) => (totalColdDraws > 0 ? u / totalColdDraws : NaN)),
      coldOnlyCloud: [...coldOnlyCloud],
      ptColdCloud: [...ptColdCloud],
      ptHotCloud: [...ptHotCloud],
      coldOnlyHistX: [...coldOnlyHistX],
      coldOnlyHistY: [...coldOnlyHistY],
      ptColdHistX: [...ptColdHistX],
      ptColdHistY: [...ptColdHistY],
      prevColdWalkers,
      coldWalkers: ptCurr[0]!.map((p) => [p[0], p[1]] as const),
      prevHotWalkers,
      hotWalkers: ptCurr[nTemps - 1]!.map((p) => [p[0], p[1]] as const),
      featuredSwap,
    }),
  };
}
