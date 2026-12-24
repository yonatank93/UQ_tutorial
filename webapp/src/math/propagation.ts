import { extractContours, sampleCostGrid, sampleManifoldMesh } from './sampling';
import { findBestFit } from './optimizer';
import { createRng } from './prng';
import { cost, costGradient, predict, whiten } from './core';
import type {
  Bounds,
  ContourLevel,
  CostGrid,
  ManifoldMeshData,
  ModelDefinition,
  OptimumResult,
  Vector,
} from './types';

export type PredictionPresetId = 'interpolation' | 'extrapolation' | 'same-as-data';

export interface ColoredPropagationSample {
  readonly color: string;
  /** Perturbed noisy data sample in physical data coordinates (y1, y2, y3) */
  readonly dataPoint: readonly [number, number, number];
  /** Orthogonal projection onto M_data in physical data coordinates */
  readonly dataProj: readonly [number, number, number];
  /** Inferred best-fit parameters for this data sample */
  readonly paramPoint: readonly [number, number];
  /** Forward-mapped prediction on M_pred at t_pred */
  readonly predPoint: readonly [number, number, number];
  /** Prediction + independent future measurement noise off M_pred */
  readonly predNoisyPoint: readonly [number, number, number];
  /** Full input–output curve evaluated on tDense */
  readonly curve: readonly number[];
}

export interface NonlinearContourRing {
  readonly sigmaLevel: 1 | 2;
  readonly deltaCost: number;
  readonly paramPolylines: readonly (readonly (readonly [number, number])[])[];
  readonly dataManifoldPolylines: readonly (readonly (readonly [number, number, number])[])[];
  readonly predManifoldPolylines: readonly (readonly (readonly [number, number, number])[])[];
  readonly ioLower: readonly number[];
  readonly ioUpper: readonly number[];
}

export interface PropagationBaseGeometry {
  readonly optimumTheta: readonly [number, number];
  readonly dataMesh: ManifoldMeshData;
  readonly predMesh: ManifoldMeshData;
  readonly observedData: readonly [number, number, number];
  readonly bestFitData: readonly [number, number, number];
  readonly predBestFit: readonly [number, number, number];
  readonly tDense: readonly number[];
  readonly bestFitCurve: readonly number[];
}

export interface ParamViewSurface {
  readonly costGrid: CostGrid;
  readonly bgContours: readonly ContourLevel[];
  readonly oneSigmaPolylines: readonly (readonly (readonly [number, number])[])[];
}

export interface PropagationPipelineResult {
  readonly optimum: OptimumResult;
  readonly costGrid: CostGrid;
  readonly bgContours: readonly ContourLevel[];
  readonly dataMesh: ManifoldMeshData;
  readonly predMesh: ManifoldMeshData;
  readonly observedData: readonly [number, number, number];
  readonly bestFitData: readonly [number, number, number];
  readonly predBestFit: readonly [number, number, number];
  readonly tDense: readonly number[];
  readonly bestFitCurve: readonly number[];
  readonly samples: readonly ColoredPropagationSample[];
  readonly contourRings: readonly NonlinearContourRing[];
}

/** Uniform color for Monte Carlo uncertainty samples matching the 1σ uncertainty theme */
const UNIFORM_SAMPLE_COLOR = '#be185d';

export function getPredictionPresets(
  modelId: string,
  obsT: Vector,
): Readonly<Record<PredictionPresetId, readonly [number, number, number]>> {
  const same: readonly [number, number, number] = [obsT[0] ?? 0, obsT[1] ?? 1, obsT[2] ?? 2];
  if (modelId === 'linear') {
    return {
      interpolation: [-0.6, 0.25, 0.75],
      extrapolation: [0.95, 1.25, 1.5],
      'same-as-data': same,
    };
  }
  if (modelId === 'two-exponential') {
    return {
      interpolation: [0.55, 1.6, 2.6],
      extrapolation: [2.4, 3.5, 4.4],
      'same-as-data': same,
    };
  }
  // Rational default
  return {
    interpolation: [0.6, 1.35, 2.0],
    extrapolation: [1.9, 2.45, 2.95],
    'same-as-data': same,
  };
}

/**
 * Chain unordered marching-squares segments into smooth ordered polylines
 * so exact nonlinear contours map cleanly to 3-D Data and Prediction manifolds.
 */
export function chainContourSegments(
  segments: readonly (readonly [readonly [number, number], readonly [number, number]])[],
  tol = 1e-6,
): (readonly [number, number])[][] {
  if (segments.length === 0) return [];
  const used = new Uint8Array(segments.length);
  const chains: (readonly [number, number])[][] = [];

  const close = (a: readonly [number, number], b: readonly [number, number]) =>
    Math.hypot(a[0] - b[0], a[1] - b[1]) <= tol;

  for (let i = 0; i < segments.length; i += 1) {
    if (used[i]) continue;
    used[i] = 1;
    const seg = segments[i]!;
    const chain: (readonly [number, number])[] = [seg[0], seg[1]];

    // Extend forward
    let extended = true;
    while (extended) {
      extended = false;
      const tail = chain[chain.length - 1]!;
      for (let j = 0; j < segments.length; j += 1) {
        if (used[j]) continue;
        const cand = segments[j]!;
        if (close(tail, cand[0])) {
          chain.push(cand[1]);
          used[j] = 1;
          extended = true;
          break;
        }
        if (close(tail, cand[1])) {
          chain.push(cand[0]);
          used[j] = 1;
          extended = true;
          break;
        }
      }
    }

    // Extend backward
    extended = true;
    while (extended) {
      extended = false;
      const head = chain[0]!;
      for (let j = 0; j < segments.length; j += 1) {
        if (used[j]) continue;
        const cand = segments[j]!;
        if (close(head, cand[1])) {
          chain.unshift(cand[0]);
          used[j] = 1;
          extended = true;
          break;
        }
        if (close(head, cand[0])) {
          chain.unshift(cand[1]);
          used[j] = 1;
          extended = true;
          break;
        }
      }
    }

    if (chain.length >= 2) {
      chains.push(chain);
    }
  }
  return chains;
}

/**
 * Fast uniform/per-axis whitening of a precomputed physical manifold mesh into ỹ = y / σ.
 * Avoids recomputing model predictions when scrubbing noise σ.
 */
export function whitenManifoldMesh(
  mesh: ManifoldMeshData,
  sigma: readonly [number, number, number],
): ManifoldMeshData {
  const s0 = Math.max(sigma[0], 1e-9);
  const s1 = Math.max(sigma[1], 1e-9);
  const s2 = Math.max(sigma[2], 1e-9);
  const positions = new Float32Array(mesh.positions.length);
  for (let i = 0; i < mesh.positions.length; i += 3) {
    positions[i] = mesh.positions[i]! / s0;
    positions[i + 1] = mesh.positions[i + 1]! / s1;
    positions[i + 2] = mesh.positions[i + 2]! / s2;
  }
  return {
    ...mesh,
    positions,
  };
}

/**
 * Stage 1 (sigma-independent for isotropic noise):
 * Compute physical 3-D Data & Prediction manifolds, best-fit optimum theta_hat,
 * and dense input–output baseline curve.
 */
export function computePropagationBase(
  model: ModelDefinition,
  bounds: readonly [Bounds, Bounds],
  obsT: readonly [number, number, number],
  obsData: readonly [number, number, number],
  predT: readonly [number, number, number],
): PropagationBaseGeometry {
  const optimum = findBestFit(model, obsT, obsData, [1, 1, 1], bounds);
  const dataMesh = sampleManifoldMesh(model, bounds, obsT, [1, 1, 1], 36);
  const predMesh = sampleManifoldMesh(model, bounds, predT, [1, 1, 1], 36);
  const bestFitArr = predict(model, optimum.theta, obsT);
  const predBestArr = predict(model, optimum.theta, predT);

  const tMin = Math.min(model.inputDomain[0], ...obsT, ...predT);
  const tMax = Math.max(model.inputDomain[1], ...obsT, ...predT);
  const nDense = 72;
  const tDense = Array.from({ length: nDense }, (_, i) => tMin + ((tMax - tMin) * i) / (nDense - 1));
  const bestFitCurve = predict(model, optimum.theta, tDense);

  return {
    optimumTheta: optimum.theta,
    dataMesh,
    predMesh,
    observedData: [obsData[0], obsData[1], obsData[2]],
    bestFitData: [bestFitArr[0]!, bestFitArr[1]!, bestFitArr[2]!],
    predBestFit: [predBestArr[0]!, predBestArr[1]!, predBestArr[2]!],
    tDense,
    bestFitCurve,
  };
}

/**
 * Stage 2: Sample high-resolution cost surface, background contours, and exact 1σ contour
 * over any Parameter Space view window (enables razor-sharp zoom & pan without pixelation).
 */
export function computeParamViewSurface(
  model: ModelDefinition,
  viewBounds: readonly [Bounds, Bounds],
  optimumCost: number,
  obsT: readonly [number, number, number],
  obsData: readonly [number, number, number],
  sigma: readonly [number, number, number],
  resolution = 72,
): ParamViewSurface {
  const costGrid = sampleCostGrid(model, viewBounds, obsT, obsData, sigma, resolution);
  const span = Math.max(costGrid.maxCost - costGrid.minCost, 0.5);
  const bgLevels = Array.from({ length: 6 }, (_, i) => {
    const t = i / 5;
    return costGrid.minCost + 0.15 * Math.pow(Math.max(span / 0.15, 4), t);
  });
  const bgContours = extractContours(costGrid, bgLevels);
  const rawOneSigma = extractContours(costGrid, [optimumCost + 0.5])[0];
  const oneSigmaPolylines = chainContourSegments(rawOneSigma?.segments ?? [], 1e-5);
  return { costGrid, bgContours, oneSigmaPolylines };
}

/**
 * Find tight bounding box covering all points with C(theta) <= targetLevel on `grid`,
 * padded by `padCells` grid steps and clamped to `domainBounds`.
 */
function findLevelBoundingBox(
  grid: CostGrid,
  targetLevel: number,
  domainBounds: readonly [Bounds, Bounds],
  padCells = 2,
  anchor?: readonly [number, number],
): readonly [Bounds, Bounds] {
  const n = grid.resolution;
  const [gx, gy] = grid.bounds;
  const dx = (gx[1] - gx[0]) / Math.max(n - 1, 1);
  const dy = (gy[1] - gy[0]) / Math.max(n - 1, 1);
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;

  for (let row = 0; row < n; row += 1) {
    const y = gy[0] + row * dy;
    for (let col = 0; col < n; col += 1) {
      const v = grid.values[row * n + col]!;
      if (Number.isFinite(v) && v <= targetLevel) {
        const x = gx[0] + col * dx;
        if (x < xMin) xMin = x;
        if (x > xMax) xMax = x;
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    }
  }

  if (anchor) {
    if (anchor[0] < xMin) xMin = anchor[0];
    if (anchor[0] > xMax) xMax = anchor[0];
    if (anchor[1] < yMin) yMin = anchor[1];
    if (anchor[1] > yMax) yMax = anchor[1];
  }

  if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) {
    return domainBounds;
  }

  const [dx0, dx1] = domainBounds[0];
  const [dy0, dy1] = domainBounds[1];
  const padX = padCells * dx;
  const padY = padCells * dy;
  const loX = Math.max(dx0, xMin - padX);
  const hiX = Math.min(dx1, xMax + padX);
  const loY = Math.max(dy0, yMin - padY);
  const hiY = Math.min(dy1, yMax + padY);
  if (hiX - loX <= 1e-9 || hiY - loY <= 1e-9) return domainBounds;
  return [
    [loX, hiX],
    [loY, hiY],
  ];
}

/**
 * Extract a razor-smooth, exact nonlinear iso-cost contour via:
 *   1. Adaptive 2-pass tight bounding box zooming to the level set,
 *   2. High-resolution (144x144) marching squares over the tight box,
 *   3. Exact 2-step Newton projection onto C(theta) = targetLevel, and
 *   4. Minimum-spacing vertex cleanup so WebGL Line2 joins never produce miter spikes.
 */
function extractHighResIsoContour(
  model: ModelDefinition,
  domainCostGrid: CostGrid,
  targetLevel: number,
  obsT: readonly [number, number, number],
  obsData: readonly [number, number, number],
  sigma: readonly [number, number, number],
  optimumTheta?: readonly [number, number],
): (readonly [number, number])[][] {
  const domainBounds = domainCostGrid.bounds;
  // Pass 1: coarse tight box + fast probe grid to handle tiny sigma cleanly
  const box1 = findLevelBoundingBox(domainCostGrid, targetLevel, domainBounds, 2, optimumTheta);
  const probeGrid = sampleCostGrid(model, box1, obsT, obsData, sigma, 48);
  const box2 = findLevelBoundingBox(probeGrid, targetLevel, domainBounds, 3, optimumTheta);

  // Pass 2: high-resolution grid tightly fitted around the exact contour
  const hiRes = 144;
  const fineGrid = sampleCostGrid(model, box2, obsT, obsData, sigma, hiRes);
  const rawLevel = extractContours(fineGrid, [targetLevel])[0];
  const dx = (box2[0][1] - box2[0][0]) / (hiRes - 1);
  const dy = (box2[1][1] - box2[1][0]) / (hiRes - 1);
  const cellDiag = Math.hypot(dx, dy);
  const chains = chainContourSegments(rawLevel?.segments ?? [], Math.max(cellDiag * 0.08, 1e-7));

  const [bx, by] = domainBounds;
  const epsEdgeX = (bx[1] - bx[0]) * 1e-5;
  const epsEdgeY = (by[1] - by[0]) * 1e-5;
  const minVertSpacing = cellDiag * 0.42;

  const polishVertex = (pt: readonly [number, number]): readonly [number, number] => {
    let x = pt[0];
    let y = pt[1];
    // Leave domain-boundary intersection vertices pinned on the boundary
    if (
      x <= bx[0] + epsEdgeX ||
      x >= bx[1] - epsEdgeX ||
      y <= by[0] + epsEdgeY ||
      y >= by[1] - epsEdgeY
    ) {
      return [x, y];
    }
    let err = cost(model, [x, y], obsT, obsData, sigma) - targetLevel;
    for (let iter = 0; iter < 3; iter += 1) {
      if (!Number.isFinite(err) || Math.abs(err) < 1e-9) break;
      const g = costGradient(model, [x, y], obsT, obsData, sigma);
      const gx = g[0] ?? 0;
      const gy = g[1] ?? 0;
      const gSq = gx * gx + gy * gy;
      if (!Number.isFinite(gSq) || gSq < 1e-14) break;
      const stepX = (err * gx) / gSq;
      const stepY = (err * gy) / gSq;
      if (Math.hypot(stepX, stepY) > cellDiag * 1.5) break;
      const nx = Math.min(bx[1], Math.max(bx[0], x - stepX));
      const ny = Math.min(by[1], Math.max(by[0], y - stepY));
      const nextErr = cost(model, [nx, ny], obsT, obsData, sigma) - targetLevel;
      if (Number.isFinite(nextErr) && Math.abs(nextErr) < Math.abs(err)) {
        x = nx;
        y = ny;
        err = nextErr;
      } else {
        break;
      }
    }
    return [x, y];
  };

  const cleanedChains: (readonly [number, number])[][] = [];
  for (const chain of chains) {
    if (chain.length < 2) continue;
    const polished = chain.map(polishVertex);
    const first = polished[0]!;
    const last = polished[polished.length - 1]!;
    const isClosed =
      polished.length >= 4 && Math.hypot(last[0] - first[0], last[1] - first[1]) <= cellDiag * 1.8;

    // Remove near-coincident vertices that trigger WebGL Line2 miter-join spikes
    const decimated: (readonly [number, number])[] = [first];
    for (let i = 1; i < polished.length - 1; i += 1) {
      const prev = decimated[decimated.length - 1]!;
      const cur = polished[i]!;
      if (Math.hypot(cur[0] - prev[0], cur[1] - prev[1]) >= minVertSpacing) {
        decimated.push(cur);
      }
    }
    if (isClosed) {
      const tail = decimated[decimated.length - 1]!;
      if (Math.hypot(tail[0] - first[0], tail[1] - first[1]) < minVertSpacing * 0.5 && decimated.length > 3) {
        decimated.pop();
      }
      decimated.push(first);
    } else {
      const tail = decimated[decimated.length - 1]!;
      if (Math.hypot(last[0] - tail[0], last[1] - tail[1]) > 1e-10) {
        decimated.push(last);
      }
    }
    if (decimated.length >= 2) {
      cleanedChains.push(decimated);
    }
  }
  return cleanedChains;
}

/**
 * Stage 3: Compute exact nonlinear 1σ (and optional 2σ) iso-cost contours using adaptive
 * high-resolution extraction + Newton polish, and map them onto M_data, M_pred, and IO.
 */
export function computePropagationContours(
  model: ModelDefinition,
  domainCostGrid: CostGrid,
  optimumCost: number,
  obsT: readonly [number, number, number],
  obsData: readonly [number, number, number],
  sigma: readonly [number, number, number],
  predT: readonly [number, number, number],
  tDense: readonly number[],
  bestFitCurve: readonly number[],
  levels: readonly (1 | 2)[] = [1, 2],
  optimumTheta?: readonly [number, number],
): readonly NonlinearContourRing[] {
  const nDense = tDense.length;
  return levels.map((sigmaLevel) => {
    const deltaCost = 0.5 * sigmaLevel * sigmaLevel;
    const paramPolylines = extractHighResIsoContour(
      model,
      domainCostGrid,
      optimumCost + deltaCost,
      obsT,
      obsData,
      sigma,
      optimumTheta,
    );

    const dataManifoldPolylines = paramPolylines.map((poly) =>
      poly.map((th) => {
        const yw = whiten(predict(model, th, obsT), sigma);
        return [yw[0]!, yw[1]!, yw[2]!] as readonly [number, number, number];
      }),
    );
    const predManifoldPolylines = paramPolylines.map((poly) =>
      poly.map((th) => {
        const yp = predict(model, th, predT);
        return [yp[0]!, yp[1]!, yp[2]!] as readonly [number, number, number];
      }),
    );

    const ioLower = [...bestFitCurve];
    const ioUpper = [...bestFitCurve];
    for (const poly of paramPolylines) {
      const stride = Math.max(1, Math.floor(poly.length / 64));
      for (let idx = 0; idx < poly.length; idx += stride) {
        const curve = predict(model, poly[idx]!, tDense);
        for (let k = 0; k < nDense; k += 1) {
          const val = curve[k]!;
          if (val < ioLower[k]!) ioLower[k] = val;
          if (val > ioUpper[k]!) ioUpper[k] = val;
        }
      }
    }

    return {
      sigmaLevel,
      deltaCost,
      paramPolylines,
      dataManifoldPolylines,
      predManifoldPolylines,
      ioLower,
      ioUpper,
    };
  });
}

/**
 * Stage 4: Draw K noisy data realizations around `obsData` and propagate them through
 * inverse fitting and forward prediction. Sequential PRNG draw keeps the first K0 samples
 * stable as K increases.
 */
export function samplePropagationCloud(
  model: ModelDefinition,
  bounds: readonly [Bounds, Bounds],
  optimumTheta: readonly [number, number],
  obsT: readonly [number, number, number],
  obsData: readonly [number, number, number],
  sigma: readonly [number, number, number],
  predT: readonly [number, number, number],
  tDense: readonly number[],
  nSamples: number,
  seed: number,
): readonly ColoredPropagationSample[] {
  const rng = createRng(seed);
  const avgSigma = (sigma[0] + sigma[1] + sigma[2]) / 3;
  const samples: ColoredPropagationSample[] = [];
  for (let k = 0; k < nSamples; k += 1) {
    const dSamp: [number, number, number] = [
      obsData[0] + rng.normal(0, sigma[0]),
      obsData[1] + rng.normal(0, sigma[1]),
      obsData[2] + rng.normal(0, sigma[2]),
    ];
    const fitK = findBestFit(model, obsT, dSamp, sigma, bounds, optimumTheta);
    const wSamp = whiten(dSamp, sigma);
    const wProj = whiten(predict(model, fitK.theta, obsT), sigma);
    const predK = predict(model, fitK.theta, predT);
    const predNoisy: [number, number, number] = [
      predK[0]! + rng.normal(0, avgSigma),
      predK[1]! + rng.normal(0, avgSigma),
      predK[2]! + rng.normal(0, avgSigma),
    ];
    samples.push({
      color: UNIFORM_SAMPLE_COLOR,
      dataPoint: [wSamp[0]!, wSamp[1]!, wSamp[2]!],
      dataProj: [wProj[0]!, wProj[1]!, wProj[2]!],
      paramPoint: fitK.theta,
      predPoint: [predK[0]!, predK[1]!, predK[2]!],
      predNoisyPoint: predNoisy,
      curve: predict(model, fitK.theta, tDense),
    });
  }
  return samples;
}

/**
 * Compute full 4-view uncertainty propagation in one call:
 *   Data Space (t_data) -> Parameter Space -> Prediction Space (t_pred) + Input–Output.
 */
export function computePropagationPipeline(
  model: ModelDefinition,
  bounds: readonly [Bounds, Bounds],
  obsT: readonly [number, number, number],
  obsData: readonly [number, number, number],
  sigma: readonly [number, number, number],
  predT: readonly [number, number, number],
  nSamples: number,
  seed: number,
): PropagationPipelineResult {
  const optimum = findBestFit(model, obsT, obsData, sigma, bounds);
  const base = computePropagationBase(model, bounds, obsT, obsData, predT);
  const optCost = cost(model, optimum.theta, obsT, obsData, sigma);
  const paramSurface = computeParamViewSurface(model, bounds, optCost, obsT, obsData, sigma, 72);
  const contourRings = computePropagationContours(
    model,
    paramSurface.costGrid,
    optCost,
    obsT,
    obsData,
    sigma,
    predT,
    base.tDense,
    base.bestFitCurve,
    [1, 2],
    optimum.theta,
  );
  const samples = samplePropagationCloud(
    model,
    bounds,
    optimum.theta,
    obsT,
    obsData,
    sigma,
    predT,
    base.tDense,
    nSamples,
    seed,
  );

  const whitenedDataMesh = whitenManifoldMesh(base.dataMesh, sigma);
  const wObs = whiten(base.observedData, sigma);
  const wBest = whiten(base.bestFitData, sigma);

  return {
    optimum,
    costGrid: paramSurface.costGrid,
    bgContours: paramSurface.bgContours,
    dataMesh: whitenedDataMesh,
    predMesh: base.predMesh,
    observedData: [wObs[0]!, wObs[1]!, wObs[2]!],
    bestFitData: [wBest[0]!, wBest[1]!, wBest[2]!],
    predBestFit: base.predBestFit,
    tDense: base.tDense,
    bestFitCurve: base.bestFitCurve,
    samples,
    contourRings,
  };
}
