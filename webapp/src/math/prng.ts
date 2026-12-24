/**
 * Deterministic seeded PRNG (Mulberry32) + Box–Muller Normal & Student-t samplers.
 * Guarantees reproducible Bootstrap, MCMC, HMC, PTMCMC, and Conformal simulations
 * across interactive scrubbing and Vitest numerical tests.
 */
export interface SeededRng {
  /** Uniform float in [0, 1) */
  next: () => number;
  /** Standard normal N(0, 1) */
  normal: (mean?: number, std?: number) => number;
  /** Uniform integer in [0, maxExclusive) */
  int: (maxExclusive: number) => number;
  /** Student-t with df=3 scaled to unit variance */
  unitStudentT3: () => number;
  /** Fisher-Yates shuffle returning a new index permutation 0..n-1 */
  permutation: (n: number) => number[];
}

export function createRng(seed: number): SeededRng {
  let state = (seed >>> 0) || 1;
  let spareNormal: number | null = null;

  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const normal = (mean = 0, std = 1): number => {
    if (spareNormal !== null) {
      const val = spareNormal;
      spareNormal = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = next();
    v = next();
    const r = Math.sqrt(-2.0 * Math.log(u));
    const phi = 2.0 * Math.PI * v;
    spareNormal = r * Math.sin(phi);
    return mean + std * (r * Math.cos(phi));
  };

  const int = (maxExclusive: number): number => Math.floor(next() * maxExclusive);

  const unitStudentT3 = (): number => {
    const z = normal(0, 1);
    const g1 = normal(0, 1);
    const g2 = normal(0, 1);
    const g3 = normal(0, 1);
    const chi2_3 = g1 * g1 + g2 * g2 + g3 * g3;
    // t_3 has variance 3 -> divide by sqrt(3) for unit variance
    return z / Math.sqrt(Math.max(chi2_3, 1e-12));
  };

  const permutation = (n: number): number[] => {
    const arr = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i -= 1) {
      const j = int(i + 1);
      const tmp = arr[i]!;
      arr[i] = arr[j]!;
      arr[j] = tmp;
    }
    return arr;
  };

  return { next, normal, int, unitStudentT3, permutation };
}
