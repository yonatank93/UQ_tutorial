import { createRng } from './prng';
import type { Vector } from './types';

export type ConformalKind = 'split' | 'adaptive';

export interface ConformalResult {
  readonly kind: ConformalKind;
  readonly alpha: number;
  readonly nCal: number;
  readonly quantileLevel: number;
  readonly qHat: number;
  readonly calScores: readonly number[];
  readonly mean: readonly number[];
  readonly halfWidths: readonly number[];
  readonly lower: readonly number[];
  readonly upper: readonly number[];
}

export function finiteSampleConformalQuantile(
  scores: Vector,
  alpha: number,
): { qHat: number; quantileLevel: number } {
  const sorted = [...scores].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return { qHat: Infinity, quantileLevel: 1 };
  const rank = Math.ceil((n + 1) * (1 - alpha));
  if (rank > n) return { qHat: Infinity, quantileLevel: 1 };
  return {
    qHat: sorted[Math.max(0, rank - 1)]!,
    quantileLevel: Math.min(1, rank / n),
  };
}

export function runSplitConformal(
  yCal: Vector,
  yPredCal: Vector,
  yPredTest: Vector,
  alpha = 0.1,
): ConformalResult {
  const scores = yCal.map((y, i) => Math.abs(y - yPredCal[i]!));
  const { qHat, quantileLevel } = finiteSampleConformalQuantile(scores, alpha);
  const halfWidths = yPredTest.map(() => qHat);
  return {
    kind: 'split',
    alpha,
    nCal: scores.length,
    quantileLevel,
    qHat,
    calScores: scores,
    mean: [...yPredTest],
    halfWidths,
    lower: yPredTest.map((m) => m - qHat),
    upper: yPredTest.map((m) => m + qHat),
  };
}

export function runAdaptiveConformal(
  yCal: Vector,
  yPredCal: Vector,
  sigmaCal: Vector,
  yPredTest: Vector,
  sigmaTest: Vector,
  alpha = 0.1,
): ConformalResult {
  const scores = yCal.map((y, i) => Math.abs(y - yPredCal[i]!) / Math.max(sigmaCal[i]!, 1e-8));
  const { qHat, quantileLevel } = finiteSampleConformalQuantile(scores, alpha);
  const halfWidths = sigmaTest.map((s) => qHat * Math.max(s, 1e-8));
  return {
    kind: 'adaptive',
    alpha,
    nCal: scores.length,
    quantileLevel,
    qHat,
    calScores: scores,
    mean: [...yPredTest],
    halfWidths,
    lower: yPredTest.map((m, i) => m - halfWidths[i]!),
    upper: yPredTest.map((m, i) => m + halfWidths[i]!),
  };
}

export function runConformalCoverageTrials(
  yPool: Vector,
  yPredPool: Vector,
  sigmaPool: Vector | null,
  alpha = 0.1,
  nTrials = 120,
  calFraction = 0.5,
  seed = 1717,
): number[] {
  const n = yPool.length;
  const nCal = Math.max(3, Math.min(n - 3, Math.round(n * calFraction)));
  const rng = createRng(seed);
  const coverages: number[] = [];

  for (let tr = 0; tr < nTrials; tr += 1) {
    const perm = rng.permutation(n);
    const calIdx = perm.slice(0, nCal);
    const testIdx = perm.slice(nCal);
    const yc = calIdx.map((i) => yPool[i]!);
    const ypc = calIdx.map((i) => yPredPool[i]!);
    const ypt = testIdx.map((i) => yPredPool[i]!);

    const res = sigmaPool
      ? runAdaptiveConformal(
          yc,
          ypc,
          calIdx.map((i) => sigmaPool[i]!),
          ypt,
          testIdx.map((i) => sigmaPool[i]!),
          alpha,
        )
      : runSplitConformal(yc, ypc, ypt, alpha);

    let hits = 0;
    for (let k = 0; k < testIdx.length; k += 1) {
      const yt = yPool[testIdx[k]!]!;
      if (yt >= res.lower[k]! && yt <= res.upper[k]!) hits += 1;
    }
    coverages.push(hits / testIdx.length);
  }
  return coverages;
}
