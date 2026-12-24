/** Immutable numeric vector */
export type Vector = readonly number[];

/** Immutable row-major matrix */
export type Matrix = readonly (readonly number[])[];

/** Closed interval [min, max] */
export type Bounds = readonly [number, number];

/** Working parameter coordinate scale: bare/raw theta vs. natural-log ln(theta) */
export type ParameterizationMode = 'raw' | 'log';

export interface ParameterSpec {
  readonly id: string;
  readonly name: string;
  readonly symbol: string;
  readonly latex: string;
  readonly min: number;
  readonly max: number;
  readonly safeMin?: number;
  readonly safeMax?: number;
  readonly step: number;
  readonly defaultValue: number;
}

export interface ModelDefinition {
  readonly id: string;
  readonly name: string;
  readonly shortDescription: string;
  readonly equationLatex: string;
  readonly inputLabel: string;
  readonly outputLabel: string;
  readonly inputDomain: Bounds;
  readonly dataRange?: Bounds;
  readonly outputRange?: Bounds;
  readonly parameters: readonly ParameterSpec[];
  readonly defaultObservationPoints: readonly number[];
  readonly defaultData: readonly number[];
  readonly defaultSigma: readonly number[];
  readonly exchangeSymmetric?: boolean;
  readonly supportsLogParameterization?: boolean;
  readonly parameterizationMode?: ParameterizationMode;
  readonly predictAt: (theta: Vector, input: number) => number;
  readonly predict: (theta: Vector, observationPoints: Vector) => number[];
  readonly jacobian?: (theta: Vector, observationPoints: Vector) => number[][];
}

export interface Eigen2x2Result {
  readonly eigenvalues: readonly [number, number];
  readonly eigenvectors: readonly [readonly [number, number], readonly [number, number]];
  readonly trace: number;
  readonly determinant: number;
}

export interface OptimumResult {
  readonly theta: [number, number];
  readonly equivalentOptima: readonly (readonly [number, number])[];
  readonly prediction: number[];
  readonly whitenedPrediction: number[];
  readonly cost: number;
  readonly gradientNorm: number;
  readonly isBoundary: boolean;
  readonly iterations: number;
}

export interface CostGrid {
  readonly resolution: number;
  readonly bounds: readonly [Bounds, Bounds];
  readonly values: Float64Array;
  readonly minCost: number;
  readonly maxCost: number;
}

export interface ContourLevel {
  readonly level: number;
  readonly segments: readonly (readonly [readonly [number, number], readonly [number, number]])[];
}

export interface ManifoldMeshData {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly parameterCoords: Float32Array;
  readonly indices: Uint32Array;
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly fundamentalDomainOnly: boolean;
}
