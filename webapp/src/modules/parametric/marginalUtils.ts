import { quantileSorted } from '../../math';
import type { Bounds, ParameterProfileResult } from '../../math';

/**
 * Peak-normalized analytical 1-D Gaussian marginal:
 *   g(x) = exp(-0.5 * ((x - mean) / std)^2) in (0, 1]
 * Inserts the exact peak [mean, 1] when mean lies inside axisBounds so narrow
 * distributions never have their apex clipped by discrete grid spacing.
 */
export function buildGaussianMarginal(
  mean: number,
  std: number,
  axisBounds: Bounds,
  nGrid = 96,
): readonly (readonly [number, number])[] {
  if (!Number.isFinite(mean) || !Number.isFinite(std) || std <= 1e-8) return [];
  const [lo, hi] = axisBounds;
  const span = Math.max(hi - lo, 1e-9);
  const pts: [number, number][] = [];
  let insertedPeak = !(mean > lo && mean < hi);
  for (let i = 0; i < nGrid; i += 1) {
    const x = lo + (span * i) / (nGrid - 1);
    if (!insertedPeak && x > mean) {
      pts.push([mean, 1]);
      insertedPeak = true;
    }
    const z = (x - mean) / std;
    pts.push([x, Math.exp(-0.5 * z * z)]);
  }
  return pts;
}

/**
 * Exact relative profile likelihood R(theta_i) = exp(-Delta L_PL(theta_i)) in (0, 1].
 * Optionally truncated to the first `maxCount` grid points for progressive sweep playback.
 */
export function buildProfileMarginal(
  prof: ParameterProfileResult,
  maxCount?: number,
): readonly (readonly [number, number])[] {
  const limit =
    maxCount !== undefined ? Math.min(prof.grid.length, Math.max(0, maxCount)) : prof.grid.length;
  const pts: [number, number][] = [];
  for (let i = 0; i < limit; i += 1) {
    const x = prof.grid[i]!;
    const dc = prof.deltaCost[i]!;
    if (Number.isFinite(x) && Number.isFinite(dc)) {
      pts.push([x, Math.exp(-Math.max(0, dc))]);
    }
  }
  return pts;
}

/**
 * Peak-normalized 1-D Gaussian KDE with Silverman boundary reflection and
 * lightweight 2-means bimodality bandwidth adaptation (preserves sharp twin modes).
 */
export function buildSampleKdeMarginal(
  rawValues: readonly number[],
  axisBounds: Bounds,
  nGrid = 96,
): readonly (readonly [number, number])[] {
  const clean = rawValues.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  const n = clean.length;
  if (n < 3) return [];

  const [lo, hi] = axisBounds;
  const span = Math.max(hi - lo, 1e-9);

  let mean = 0;
  for (let i = 0; i < n; i += 1) mean += clean[i]!;
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i += 1) {
    const d = clean[i]! - mean;
    variance += d * d;
  }
  const sd = Math.sqrt(variance / Math.max(n - 1, 1));
  const iqr = quantileSorted(clean, 0.75) - quantileSorted(clean, 0.25);
  const robustSd = iqr > 1e-9 ? Math.min(sd, iqr / 1.34) : sd;
  const hGlobal = 0.9 * robustSd * Math.pow(n, -0.2);

  // Detect well-separated bimodal samples via lightweight 1-D 2-means so twin modes stay crisp
  let h = hGlobal;
  let c0 = quantileSorted(clean, 0.15);
  let c1 = quantileSorted(clean, 0.85);
  if (c1 - c0 > 1e-6) {
    for (let iter = 0; iter < 4; iter += 1) {
      const mid = 0.5 * (c0 + c1);
      let s0 = 0;
      let n0 = 0;
      let s1 = 0;
      let n1 = 0;
      for (let i = 0; i < n; i += 1) {
        const v = clean[i]!;
        if (v <= mid) {
          s0 += v;
          n0 += 1;
        } else {
          s1 += v;
          n1 += 1;
        }
      }
      if (n0 === 0 || n1 === 0) break;
      c0 = s0 / n0;
      c1 = s1 / n1;
    }
    const mid = 0.5 * (c0 + c1);
    let n0 = 0;
    let n1 = 0;
    let var0 = 0;
    let var1 = 0;
    for (let i = 0; i < n; i += 1) {
      const v = clean[i]!;
      if (v <= mid) {
        n0 += 1;
        const d = v - c0;
        var0 += d * d;
      } else {
        n1 += 1;
        const d = v - c1;
        var1 += d * d;
      }
    }
    const minCluster = Math.max(4, Math.floor(0.1 * n));
    if (n0 >= minCluster && n1 >= minCluster) {
      const sd0 = Math.sqrt(var0 / Math.max(n0 - 1, 1));
      const sd1 = Math.sqrt(var1 / Math.max(n1 - 1, 1));
      const maxLocalSd = Math.max(sd0, sd1, 1e-6);
      if (c1 - c0 > 3.6 * maxLocalSd) {
        const hLocal = 0.9 * maxLocalSd * Math.pow(Math.min(n0, n1), -0.2);
        h = Math.min(hGlobal, hLocal);
      }
    }
  }

  h = Math.max(0.014 * span, Math.min(0.24 * span, Number.isFinite(h) && h > 0 ? h : 0.05 * span));
  const invH = 1 / h;
  const reflectDist = 3.2 * h;

  const xs = new Array<number>(nGrid);
  const dens = new Array<number>(nGrid);
  let maxDens = 0;
  for (let i = 0; i < nGrid; i += 1) {
    const x = lo + (span * i) / (nGrid - 1);
    xs[i] = x;
    let sum = 0;
    for (let j = 0; j < n; j += 1) {
      const v = clean[j]!;
      const d0 = (x - v) * invH;
      sum += Math.exp(-0.5 * d0 * d0);
      if (v - lo < reflectDist) {
        const dLo = (x - (2 * lo - v)) * invH;
        sum += Math.exp(-0.5 * dLo * dLo);
      }
      if (hi - v < reflectDist) {
        const dHi = (x - (2 * hi - v)) * invH;
        sum += Math.exp(-0.5 * dHi * dHi);
      }
    }
    dens[i] = sum;
    if (sum > maxDens) maxDens = sum;
  }

  if (maxDens <= 0) return [];
  return xs.map((x, i) => [x, dens[i]! / maxDens] as const);
}

/** Bin 2-D parameter samples into uniform 1-D marginal histograms matching CostLandscapePlot.marginals. */
export function buildMarginalHistogramBins(
  samples: readonly (readonly [number, number])[],
  bounds: readonly [Bounds, Bounds],
  nBins = 24,
): { readonly binsX: readonly number[]; readonly binsY: readonly number[] } {
  const binsX = new Array<number>(nBins).fill(0);
  const binsY = new Array<number>(nBins).fill(0);
  const [xLo, xHi] = bounds[0];
  const [yLo, yHi] = bounds[1];
  const xSpan = Math.max(xHi - xLo, 1e-9);
  const ySpan = Math.max(yHi - yLo, 1e-9);
  for (let i = 0; i < samples.length; i += 1) {
    const pt = samples[i]!;
    if (Number.isFinite(pt[0]) && pt[0] >= xLo && pt[0] <= xHi) {
      const ix = Math.min(nBins - 1, Math.max(0, Math.floor(((pt[0] - xLo) / xSpan) * nBins)));
      binsX[ix] = (binsX[ix] ?? 0) + 1;
    }
    if (Number.isFinite(pt[1]) && pt[1] >= yLo && pt[1] <= yHi) {
      const iy = Math.min(nBins - 1, Math.max(0, Math.floor(((pt[1] - yLo) / ySpan) * nBins)));
      binsY[iy] = (binsY[iy] ?? 0) + 1;
    }
  }
  return { binsX, binsY };
}
