import type { Bounds, ModelDefinition, Vector } from '../math/types';

export const LINEAR_DEFAULTS = {
  parameterDomain: [-2.0, 2.0] as Bounds,
  observationPoints: [-1.0, 0.0, 1.0] as readonly [number, number, number],
  inputDomain: [-1.5, 1.5] as Bounds,
  dataRange: [-3.5, 3.5] as Bounds,
  outputRange: [-3.5, 3.5] as Bounds,
  observedData: [-0.85, 0.55, 1.35] as readonly [number, number, number],
  sigma: [0.35, 0.35, 0.35] as readonly [number, number, number],
} as const;

export const RATIONAL_DEFAULTS = {
  parameterDomain: [0.0, 4.0] as Bounds,
  observationPoints: [0.35, 1.0, 2.5] as readonly [number, number, number],
  inputDomain: [0.0, 3.0] as Bounds,
  dataRange: [0.0, 1.25] as Bounds,
  outputRange: [-0.2, 1.35] as Bounds,
  observedData: [0.71, 0.27, 0.19] as readonly [number, number, number],
  sigma: [0.08, 0.08, 0.08] as readonly [number, number, number],
} as const;

export const TWO_EXPONENTIAL_DEFAULTS = {
  parameterDomain: [0.0, 4.0] as Bounds,
  observationPoints: [0.25, 1.0, 3.5] as readonly [number, number, number],
  inputDomain: [0.0, 4.5] as Bounds,
  dataRange: [0.0, 2.1] as Bounds,
  outputRange: [-0.25, 2.3] as Bounds,
  observedData: [1.65, 0.65, 0.42] as readonly [number, number, number],
  sigma: [0.18, 0.18, 0.18] as readonly [number, number, number],
} as const;

export const linearModel: ModelDefinition = {
  id: 'linear',
  name: 'Linear',
  shortDescription: 'Linear in parameters — exact quadratic cost, flat manifold, FIM = Profile = exact.',
  equationLatex: 'y(t; \\theta_1, \\theta_2) = \\theta_1 t + \\theta_2',
  inputLabel: 't',
  outputLabel: 'y',
  inputDomain: LINEAR_DEFAULTS.inputDomain,
  dataRange: LINEAR_DEFAULTS.dataRange,
  outputRange: LINEAR_DEFAULTS.outputRange,
  exchangeSymmetric: false,
  supportsLogParameterization: false,
  parameters: [
    { id: 'theta1', name: 'Slope', symbol: 'θ₁', latex: '\\theta_1', min: -2, max: 2, safeMin: -10, safeMax: 10, step: 0.01, defaultValue: 1.1 },
    { id: 'theta2', name: 'Intercept', symbol: 'θ₂', latex: '\\theta_2', min: -2, max: 2, safeMin: -10, safeMax: 10, step: 0.01, defaultValue: 0.35 },
  ],
  defaultObservationPoints: LINEAR_DEFAULTS.observationPoints,
  defaultData: LINEAR_DEFAULTS.observedData,
  defaultSigma: LINEAR_DEFAULTS.sigma,
  predictAt: (theta: Vector, t: number) => theta[0]! * t + theta[1]!,
  predict: (theta: Vector, pts: Vector) => pts.map((t) => theta[0]! * t + theta[1]!),
  jacobian: (_theta: Vector, pts: Vector) => pts.map((t) => [t, 1]),
};

export const rationalModel: ModelDefinition = {
  id: 'rational',
  name: 'Rational',
  shortDescription: 'Pole-free curved nonlinear manifold with banana valleys where local FIM diverges from Profile/MCMC.',
  equationLatex: 'y(t; \\theta_1, \\theta_2) = \\dfrac{1}{\\theta_1 t^2 + \\theta_2 t + 1}',
  inputLabel: 't',
  outputLabel: 'y',
  inputDomain: RATIONAL_DEFAULTS.inputDomain,
  dataRange: RATIONAL_DEFAULTS.dataRange,
  outputRange: RATIONAL_DEFAULTS.outputRange,
  exchangeSymmetric: false,
  supportsLogParameterization: true,
  parameters: [
    { id: 'theta1', name: 'Quadratic coeff.', symbol: 'θ₁', latex: '\\theta_1', min: 0, max: 4, safeMin: 0, safeMax: 20, step: 0.01, defaultValue: 0.88 },
    { id: 'theta2', name: 'Linear coeff.', symbol: 'θ₂', latex: '\\theta_2', min: 0, max: 4, safeMin: 0, safeMax: 20, step: 0.01, defaultValue: 1.07 },
  ],
  defaultObservationPoints: RATIONAL_DEFAULTS.observationPoints,
  defaultData: RATIONAL_DEFAULTS.observedData,
  defaultSigma: RATIONAL_DEFAULTS.sigma,
  predictAt: (theta: Vector, t: number) => 1 / (theta[0]! * t * t + theta[1]! * t + 1),
  predict: (theta: Vector, pts: Vector) => pts.map((t) => 1 / (theta[0]! * t * t + theta[1]! * t + 1)),
  jacobian: (theta: Vector, pts: Vector) =>
    pts.map((t) => {
      const den = theta[0]! * t * t + theta[1]! * t + 1;
      const invSq = 1 / (den * den);
      return [-t * t * invSq, -t * invSq];
    }),
};

export const twoExponentialModel: ModelDefinition = {
  id: 'two-exponential',
  name: 'Sum of Two Exponentials',
  shortDescription: 'Exchange-symmetric sloppy decay model with twin modes and a singular fold along θ₁ = θ₂.',
  equationLatex: 'y(t; \\theta_1, \\theta_2) = e^{-\\theta_1 t} + e^{-\\theta_2 t}',
  inputLabel: 't',
  outputLabel: 'y',
  inputDomain: TWO_EXPONENTIAL_DEFAULTS.inputDomain,
  dataRange: TWO_EXPONENTIAL_DEFAULTS.dataRange,
  outputRange: TWO_EXPONENTIAL_DEFAULTS.outputRange,
  exchangeSymmetric: true,
  supportsLogParameterization: true,
  parameters: [
    { id: 'theta1', name: 'Decay rate 1', symbol: 'θ₁', latex: '\\theta_1', min: 0, max: 4, safeMin: 0, safeMax: 20, step: 0.01, defaultValue: 0.32 },
    { id: 'theta2', name: 'Decay rate 2', symbol: 'θ₂', latex: '\\theta_2', min: 0, max: 4, safeMin: 0, safeMax: 20, step: 0.01, defaultValue: 2.18 },
  ],
  defaultObservationPoints: TWO_EXPONENTIAL_DEFAULTS.observationPoints,
  defaultData: TWO_EXPONENTIAL_DEFAULTS.observedData,
  defaultSigma: TWO_EXPONENTIAL_DEFAULTS.sigma,
  predictAt: (theta: Vector, t: number) => Math.exp(-theta[0]! * t) + Math.exp(-theta[1]! * t),
  predict: (theta: Vector, pts: Vector) =>
    pts.map((t) => Math.exp(-theta[0]! * t) + Math.exp(-theta[1]! * t)),
  jacobian: (theta: Vector, pts: Vector) =>
    pts.map((t) => [-t * Math.exp(-theta[0]! * t), -t * Math.exp(-theta[1]! * t)]),
};

export const MODELS: readonly ModelDefinition[] = [
  linearModel,
  rationalModel,
  twoExponentialModel,
];

export const DEFAULT_MODEL: ModelDefinition = rationalModel;

export function getModelById(id: string): ModelDefinition {
  return MODELS.find((m) => m.id === id) ?? DEFAULT_MODEL;
}
