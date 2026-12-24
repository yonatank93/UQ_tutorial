import { createRng } from './prng';

export type BenchmarkScenario =
  | 'well-specified'
  | 'misspecified'
  | 'heteroscedastic'
  | 'heavy-tailed'
  | 'gap-extrapolation'
  | 'covariate-shift';

export interface BenchmarkDataset {
  readonly scenario: BenchmarkScenario;
  readonly label: string;
  readonly description: string;
  readonly tTrain: readonly number[];
  readonly yTrain: readonly number[];
  readonly sigmaTrain: readonly number[];
  readonly tCal: readonly number[];
  readonly yCal: readonly number[];
  readonly tTest: readonly number[];
  readonly yTest: readonly number[];
  readonly tGrid: readonly number[];
  readonly yTrueGrid: readonly number[];
  readonly trueTheta: readonly [number, number];
  readonly gapRange: readonly [number, number] | null;
  readonly extrapStart: number | null;
}

const TRUE_THETA: readonly [number, number] = [0.85, 1.1];

export function evalTrueSignal(t: number, misspecified: boolean): number {
  const base = 1 / (TRUE_THETA[0] * t * t + TRUE_THETA[1] * t + 1);
  if (!misspecified) return base;
  return base + 0.115 * Math.sin(2.4 * t) * Math.exp(-0.18 * t);
}

function trueNoiseStd(t: number, baseSigma: number, heteroscedastic: boolean): number {
  if (!heteroscedastic) return baseSigma;
  return baseSigma * (0.42 + 0.85 * Math.pow(t / 3.0, 1.3));
}

export function makeBenchmarkDataset(
  scenario: BenchmarkScenario,
  nTrain = 30,
  nCal = 50,
  nTest = 140,
  baseSigma = 0.05,
  seed = 1717,
): BenchmarkDataset {
  const rng = createRng(seed);
  const misspecified = scenario === 'misspecified';
  const heteroscedastic = scenario === 'heteroscedastic';
  const heavyTailed = scenario === 'heavy-tailed';

  const drawNoise = (t: number) => {
    const sd = trueNoiseStd(t, baseSigma, heteroscedastic);
    return heavyTailed ? sd * rng.unitStudentT3() : rng.normal(0, sd);
  };

  let tTrain: number[] = [];
  let tCal: number[] = [];
  let tTest: number[] = [];
  let tMax = 3.2;
  let gapRange: readonly [number, number] | null = null;
  let extrapStart: number | null = null;

  if (scenario === 'gap-extrapolation') {
    const nL = Math.floor(nTrain / 2);
    const nR = nTrain - nL;
    tTrain = [
      ...Array.from({ length: nL }, () => 0.05 + rng.next() * 0.8),
      ...Array.from({ length: nR }, () => 1.85 + rng.next() * 0.7),
    ].sort((a, b) => a - b);
    tCal = Array.from({ length: nCal }, () => 0.05 + rng.next() * 3.4);
    tTest = Array.from({ length: nTest }, () => 0.05 + rng.next() * 3.5);
    tMax = 3.7;
    gapRange = [0.85, 1.85];
    extrapStart = 2.55;
  } else if (scenario === 'covariate-shift') {
    tTrain = Array.from({ length: nTrain }, () => 0.05 + rng.next() * 1.75).sort((a, b) => a - b);
    tCal = Array.from({ length: nCal }, () => 0.05 + rng.next() * 1.75);
    tTest = Array.from({ length: nTest }, () => 1.6 + rng.next() * 1.8);
    tMax = 3.5;
    extrapStart = 1.8;
  } else {
    tTrain = Array.from({ length: nTrain }, () => 0.05 + rng.next() * 2.95).sort((a, b) => a - b);
    tCal = Array.from({ length: nCal }, () => 0.05 + rng.next() * 2.95);
    tTest = Array.from({ length: nTest }, () => 0.05 + rng.next() * 2.95);
  }

  const yTrain = tTrain.map((t) => evalTrueSignal(t, misspecified) + drawNoise(t));
  const yCal = tCal.map((t) => evalTrueSignal(t, misspecified) + drawNoise(t));
  const yTest = tTest.map((t) => evalTrueSignal(t, misspecified) + drawNoise(t));
  const sigmaTrain = tTrain.map(() => baseSigma);

  const nGrid = 140;
  const tGrid = Array.from({ length: nGrid }, (_, i) => (tMax * i) / (nGrid - 1));
  const yTrueGrid = tGrid.map((t) => evalTrueSignal(t, misspecified));

  const meta: Record<BenchmarkScenario, { label: string; description: string }> = {
    'well-specified': {
      label: 'Well-Specified',
      description: 'True rational curve + homoscedastic Gaussian noise (baseline where methods agree).',
    },
    misspecified: {
      label: 'Model Inadequacy',
      description: 'Missing sinusoidal physics discrepancy — tests overconfidence vs. tempering, pairs bootstrap, GP & conformal.',
    },
    heteroscedastic: {
      label: 'Heteroscedastic',
      description: 'Noise amplitude σ(t) grows with t — tests spatial adaptivity (Adaptive Conformal vs. Split Conformal).',
    },
    'heavy-tailed': {
      label: 'Heavy-Tailed',
      description: 'Student-t (df=3) noise with outliers — Gaussian assumptions break while Bootstrap & Conformal hold.',
    },
    'gap-extrapolation': {
      label: 'Gap & Extrapolation',
      description: 'Missing training window t ∈ [0.85, 1.85] + extrapolation t > 2.55 — tests epistemic awareness.',
    },
    'covariate-shift': {
      label: 'Covariate Shift',
      description: 'Train/calibration on [0.05, 1.8], test on [1.6, 3.4] — demonstrates breaking conformal exchangeability.',
    },
  };

  return {
    scenario,
    label: meta[scenario].label,
    description: meta[scenario].description,
    tTrain,
    yTrain,
    sigmaTrain,
    tCal,
    yCal,
    tTest,
    yTest,
    tGrid,
    yTrueGrid,
    trueTheta: TRUE_THETA,
    gapRange,
    extrapStart,
  };
}
