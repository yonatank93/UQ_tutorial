import { cost, whiten } from './core';
import type {
  Bounds,
  ContourLevel,
  CostGrid,
  ManifoldMeshData,
  ModelDefinition,
  Vector,
} from './types';

export function sampleCostGrid(
  model: ModelDefinition,
  bounds: readonly [Bounds, Bounds],
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  resolution = 68,
): CostGrid {
  const [bx, by] = bounds;
  const values = new Float64Array(resolution * resolution);
  let minCost = Infinity;
  let maxCost = -Infinity;

  for (let row = 0; row < resolution; row += 1) {
    const ty = by[0] + ((by[1] - by[0]) * row) / (resolution - 1);
    for (let col = 0; col < resolution; col += 1) {
      const tx = bx[0] + ((bx[1] - bx[0]) * col) / (resolution - 1);
      const val = cost(model, [tx, ty], observationPoints, data, sigma);
      values[row * resolution + col] = val;
      if (Number.isFinite(val)) {
        if (val < minCost) minCost = val;
        if (val > maxCost) maxCost = val;
      }
    }
  }
  return { resolution, bounds, values, minCost, maxCost };
}

/** Marching-squares iso-contour extractor for 2-D scalar grids */
export function extractContours(grid: CostGrid, levels: readonly number[]): ContourLevel[] {
  const { resolution: n, bounds, values } = grid;
  const [bx, by] = bounds;
  const dx = (bx[1] - bx[0]) / (n - 1);
  const dy = (by[1] - by[0]) / (n - 1);

  return levels.map((level) => {
    const segments: [readonly [number, number], readonly [number, number]][] = [];
    for (let row = 0; row < n - 1; row += 1) {
      const y0 = by[0] + row * dy;
      const y1 = y0 + dy;
      for (let col = 0; col < n - 1; col += 1) {
        const x0 = bx[0] + col * dx;
        const x1 = x0 + dx;
        const v00 = values[row * n + col]!;
        const v10 = values[row * n + col + 1]!;
        const v11 = values[(row + 1) * n + col + 1]!;
        const v01 = values[(row + 1) * n + col]!;
        if (!Number.isFinite(v00 + v10 + v11 + v01)) continue;

        const pts: [number, number][] = [];
        const interp = (va: number, vb: number, ax: number, ay: number, bx2: number, by2: number) => {
          if ((va < level && vb >= level) || (vb < level && va >= level)) {
            const t = (level - va) / (vb - va);
            pts.push([ax + t * (bx2 - ax), ay + t * (by2 - ay)]);
          }
        };
        // Edge order: 0=bottom (00-10), 1=right (10-11), 2=top (11-01), 3=left (01-00)
        interp(v00, v10, x0, y0, x1, y0);
        interp(v10, v11, x1, y0, x1, y1);
        interp(v11, v01, x1, y1, x0, y1);
        interp(v01, v00, x0, y1, x0, y0);

        const pushSeg = (p: [number, number], q: [number, number]) => {
          if (Math.hypot(q[0] - p[0], q[1] - p[1]) > 1e-12) {
            segments.push([p, q]);
          }
        };

        if (pts.length === 2) {
          pushSeg(pts[0]!, pts[1]!);
        } else if (pts.length === 4) {
          // Asymptotic decider via cell-center bilinear value prevents saddle bowties
          const vCenter = 0.25 * (v00 + v10 + v11 + v01);
          if ((v00 < level) === (vCenter < level)) {
            pushSeg(pts[0]!, pts[3]!);
            pushSeg(pts[1]!, pts[2]!);
          } else {
            pushSeg(pts[0]!, pts[1]!);
            pushSeg(pts[2]!, pts[3]!);
          }
        }
      }
    }
    return { level, segments };
  });
}

/** Generate default logarithmic delta-cost contour levels around minCost */
export function buildDefaultContourLevels(grid: CostGrid, count = 8): number[] {
  const span = Math.max(grid.maxCost - grid.minCost, 1e-4);
  const lo = Math.max(span * 0.004, 1e-4);
  const hi = span * 0.65;
  const levels: number[] = [];
  for (let i = 0; i < count; i += 1) {
    const t = i / Math.max(1, count - 1);
    levels.push(grid.minCost + lo * Math.pow(hi / lo, t));
  }
  return levels;
}

/**
 * Sample a 2-D manifold triangle mesh in 3-D whitened prediction space (M = 3).
 * Uses fundamental domain (u <= v) for exchange-symmetric models to avoid WebGL Z-fighting.
 */
export function sampleManifoldMesh(
  model: ModelDefinition,
  bounds: readonly [Bounds, Bounds],
  observationPoints: Vector,
  sigma: Vector,
  resolution = 32,
): ManifoldMeshData {
  const [bx, by] = bounds;
  const fundamentalOnly = Boolean(model.exchangeSymmetric);
  const n = resolution;
  const positions: number[] = [];
  const parameterCoords: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i < n; i += 1) {
    const u = i / (n - 1);
    for (let j = 0; j < n; j += 1) {
      const v = j / (n - 1);
      const t1 = bx[0] + u * (bx[1] - bx[0]);
      const t2 = fundamentalOnly
        ? t1 + v * (by[1] - t1)
        : by[0] + v * (by[1] - by[0]);
      const clampedT2 = Math.min(by[1], Math.max(by[0], t2));
      const yw = whiten(model.predict([t1, clampedT2], observationPoints), sigma);
      positions.push(yw[0] ?? 0, yw[1] ?? 0, yw[2] ?? 0);
      parameterCoords.push(t1, clampedT2);
    }
  }

  for (let i = 0; i < n - 1; i += 1) {
    for (let j = 0; j < n - 1; j += 1) {
      const a = i * n + j;
      const b = (i + 1) * n + j;
      const c = (i + 1) * n + (j + 1);
      const d = i * n + (j + 1);
      indices.push(a, b, c, a, c, d);
    }
  }

  const posArr = new Float32Array(positions);
  const normArr = new Float32Array(positions.length);
  for (let k = 0; k < indices.length; k += 3) {
    const i0 = indices[k]! * 3;
    const i1 = indices[k + 1]! * 3;
    const i2 = indices[k + 2]! * 3;
    const ux = posArr[i1]! - posArr[i0]!;
    const uy = posArr[i1 + 1]! - posArr[i0 + 1]!;
    const uz = posArr[i1 + 2]! - posArr[i0 + 2]!;
    const vx = posArr[i2]! - posArr[i0]!;
    const vy = posArr[i2 + 1]! - posArr[i0 + 1]!;
    const vz = posArr[i2 + 2]! - posArr[i0 + 2]!;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const idx of [i0, i1, i2]) {
      normArr[idx] = normArr[idx]! + nx;
      normArr[idx + 1] = normArr[idx + 1]! + ny;
      normArr[idx + 2] = normArr[idx + 2]! + nz;
    }
  }
  for (let i = 0; i < normArr.length; i += 3) {
    const len = Math.hypot(normArr[i]!, normArr[i + 1]!, normArr[i + 2]!) || 1;
    normArr[i] = normArr[i]! / len;
    normArr[i + 1] = normArr[i + 1]! / len;
    normArr[i + 2] = normArr[i + 2]! / len;
  }

  return {
    positions: posArr,
    normals: normArr,
    parameterCoords: new Float32Array(parameterCoords),
    indices: new Uint32Array(indices),
    vertexCount: n * n,
    triangleCount: indices.length / 3,
    fundamentalDomainOnly: fundamentalOnly,
  };
}
