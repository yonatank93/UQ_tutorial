import type {
  Bounds,
  Eigen2x2Result,
  Matrix,
  ModelDefinition,
  ParameterSpec,
  ParameterizationMode,
  Vector,
} from './types';

export const MIN_PARAMETER_BOUND_SPAN = 0.2;

export function supportsLogParameterization(model: ModelDefinition): boolean {
  if (typeof model.supportsLogParameterization === 'boolean') {
    return model.supportsLogParameterization;
  }
  return model.parameters.every((p) => (p.safeMin ?? p.min) >= 0);
}

export function reparameterizeModel(
  baseModel: ModelDefinition,
  mode: ParameterizationMode,
): ModelDefinition {
  if (mode === 'raw' || !supportsLogParameterization(baseModel)) {
    return baseModel;
  }

  const logParameters: ParameterSpec[] = baseModel.parameters.map((p) => {
    const defaultMinLog = -3;
    const defaultMaxLog = 3;
    const rawDef = Math.max(Math.exp(defaultMinLog), p.defaultValue);
    const defaultValLog = Math.min(
      defaultMaxLog,
      Math.max(defaultMinLog, Math.round(Math.log(rawDef) * 100) / 100),
    );
    return {
      ...p,
      symbol: `ln ${p.symbol}`,
      latex: `\\ln ${p.latex}`,
      min: defaultMinLog,
      max: defaultMaxLog,
      safeMin: -6,
      safeMax: 6,
      step: 0.01,
      defaultValue: defaultValLog,
    };
  });

  return {
    ...baseModel,
    parameterizationMode: 'log',
    parameters: logParameters,
    predictAt(phi: Vector, input: number): number {
      return baseModel.predictAt(
        phi.map((v) => Math.exp(v)),
        input,
      );
    },
    predict(phi: Vector, observationPoints: Vector): number[] {
      return baseModel.predict(
        phi.map((v) => Math.exp(v)),
        observationPoints,
      );
    },
    jacobian(phi: Vector, observationPoints: Vector): number[][] {
      const rawTheta = phi.map((v) => Math.exp(v));
      const rawJ = baseModel.jacobian
        ? baseModel.jacobian(rawTheta, observationPoints)
        : finiteDifferenceJacobian(baseModel, rawTheta, observationPoints);
      return rawJ.map((row) => row.map((val, j) => val * rawTheta[j]!));
    },
  };
}

export function clampToBounds(theta: Vector, bounds: readonly Bounds[]): number[] {
  return theta.map((v, i) => {
    const b = bounds[i];
    if (!b) return v;
    return Math.min(b[1], Math.max(b[0], v));
  });
}

export function getDefaultParameterBounds(model: ModelDefinition): readonly [Bounds, Bounds] {
  const p0 = model.parameters[0]!;
  const p1 = model.parameters[1]!;
  return [
    [p0.min, p0.max],
    [p1.min, p1.max],
  ];
}

export function sanitizeParameterBound(
  spec: ParameterSpec,
  rawMin: number,
  rawMax: number,
  editedEnd: 'min' | 'max' = 'max',
): Bounds {
  const safeLo = spec.safeMin ?? -100;
  const safeHi = spec.safeMax ?? 100;
  const clampSafe = (v: number, fallback: number) =>
    Number.isFinite(v) ? Math.min(safeHi, Math.max(safeLo, v)) : fallback;
  let lo = clampSafe(rawMin, spec.min);
  let hi = clampSafe(rawMax, spec.max);
  if (hi - lo < MIN_PARAMETER_BOUND_SPAN) {
    if (editedEnd === 'min') {
      hi = Math.min(safeHi, lo + MIN_PARAMETER_BOUND_SPAN);
      if (hi - lo < MIN_PARAMETER_BOUND_SPAN) lo = Math.max(safeLo, hi - MIN_PARAMETER_BOUND_SPAN);
    } else {
      lo = Math.max(safeLo, hi - MIN_PARAMETER_BOUND_SPAN);
      if (hi - lo < MIN_PARAMETER_BOUND_SPAN) hi = Math.min(safeHi, lo + MIN_PARAMETER_BOUND_SPAN);
    }
  }
  return [Math.round(lo * 100) / 100, Math.round(hi * 100) / 100];
}

export function norm(v: Vector): number {
  let s = 0;
  for (let i = 0; i < v.length; i += 1) s += v[i]! * v[i]!;
  return Math.sqrt(s);
}

export function whiten(values: Vector, sigma: Vector): number[] {
  return values.map((v, i) => v / sigma[i]!);
}

export function predict(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
): number[] {
  return model.predict(theta, observationPoints);
}

export function residual(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
): number[] {
  const y = model.predict(theta, observationPoints);
  return y.map((yi, i) => (yi - data[i]!) / sigma[i]!);
}

export function cost(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
): number {
  const r = residual(model, theta, observationPoints, data, sigma);
  let sumSq = 0;
  for (let i = 0; i < r.length; i += 1) sumSq += r[i]! * r[i]!;
  return 0.5 * sumSq;
}

export function finiteDifferenceJacobian(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
  stepScale = 1e-6,
): number[][] {
  const m = observationPoints.length;
  const p = theta.length;
  const J: number[][] = Array.from({ length: m }, () => new Array<number>(p).fill(0));
  for (let j = 0; j < p; j += 1) {
    const h = Math.max(stepScale, stepScale * Math.abs(theta[j]!));
    const plus = [...theta];
    const minus = [...theta];
    plus[j] = theta[j]! + h;
    minus[j] = theta[j]! - h;
    const yp = model.predict(plus, observationPoints);
    const ym = model.predict(minus, observationPoints);
    const inv2h = 0.5 / h;
    for (let i = 0; i < m; i += 1) J[i]![j] = (yp[i]! - ym[i]!) * inv2h;
  }
  return J;
}

export function jacobian(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
): number[][] {
  return model.jacobian
    ? model.jacobian(theta, observationPoints)
    : finiteDifferenceJacobian(model, theta, observationPoints);
}

export function whitenedJacobian(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
  sigma: Vector,
): number[][] {
  const J = jacobian(model, theta, observationPoints);
  return J.map((row, i) => {
    const invS = 1 / sigma[i]!;
    return row.map((v) => v * invS);
  });
}

export function costGradient(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
): number[] {
  const Jt = whitenedJacobian(model, theta, observationPoints, sigma);
  const r = residual(model, theta, observationPoints, data, sigma);
  const p = theta.length;
  const grad = new Array<number>(p).fill(0);
  for (let i = 0; i < r.length; i += 1) {
    const row = Jt[i]!;
    const ri = r[i]!;
    for (let j = 0; j < p; j += 1) grad[j] = grad[j]! + row[j]! * ri;
  }
  return grad;
}

export function fisherInformation(
  model: ModelDefinition,
  theta: Vector,
  observationPoints: Vector,
  sigma: Vector,
): number[][] {
  const Jt = whitenedJacobian(model, theta, observationPoints, sigma);
  const p = theta.length;
  const m = Jt.length;
  const g: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  for (let a = 0; a < p; a += 1) {
    for (let b = a; b < p; b += 1) {
      let sum = 0;
      for (let i = 0; i < m; i += 1) sum += Jt[i]![a]! * Jt[i]![b]!;
      g[a]![b] = sum;
      g[b]![a] = sum;
    }
  }
  return g;
}

export function symmetric2x2Eigen(matrix: Matrix): Eigen2x2Result {
  const a = matrix[0]![0]!;
  const b = 0.5 * (matrix[0]![1]! + matrix[1]![0]!);
  const c = matrix[1]![1]!;
  const trace = a + c;
  const determinant = a * c - b * b;
  const halfDiff = 0.5 * (a - c);
  const radius = Math.hypot(halfDiff, b);
  const halfTrace = 0.5 * trace;
  const lambda1 = halfTrace + radius;
  const lambda2 = halfTrace - radius;
  let v1: [number, number];
  if (radius < 1e-15) {
    v1 = [1, 0];
  } else {
    const angle = 0.5 * Math.atan2(2 * b, a - c);
    v1 = [Math.cos(angle), Math.sin(angle)];
  }
  const v2: [number, number] = [-v1[1], v1[0]];
  return {
    eigenvalues: [lambda1, lambda2],
    eigenvectors: [v1, v2],
    trace,
    determinant,
  };
}

/** Standard normal PDF */
export function normalPdf(z: number): number {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

/** Standard normal CDF via Abramowitz–Stegun erf approximation (max error < 1.5e-7) */
export function normalCdf(z: number): number {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
    t;
  const erfVal = 1 - poly * Math.exp(-x * x);
  return 0.5 * (1 + sign * erfVal);
}

/** Inverse standard normal CDF (Acklam's rational approximation, accuracy ~1e-9) */
export function normalQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;

  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2,
    -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1,
    -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734,
    4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416,
  ];

  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  if (p < pLow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
      ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1)
    );
  }
  if (p <= pHigh) {
    const q = p - 0.5;
    const r = q * q;
    return (
      ((((((a[0]! * r + a[1]!) * r + a[2]!) * r + a[3]!) * r + a[4]!) * r + a[5]!) * q) /
      (((((b[0]! * r + b[1]!) * r + b[2]!) * r + b[3]!) * r + b[4]!) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - p));
  return -(
    (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
    ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1)
  );
}

/** Exact chi-square quantiles for df=1 (z^2) and df=2 (-2 ln(1-p)) */
export function chi2Quantile(confidence: number, df: 1 | 2 = 1): number {
  const c = Math.max(1e-6, Math.min(1 - 1e-6, confidence));
  if (df === 1) {
    const z = normalQuantile(0.5 + 0.5 * c);
    return z * z;
  }
  return -2 * Math.log(1 - c);
}
