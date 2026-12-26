import { MathFormula } from '../../components/common/MathFormula';
import type { Bounds, ParameterizationMode } from '../../math';

/** Build a dotted 1-sigma Gaussian prior circle matching Part 1C (Laplace) */
export function buildPriorCircle(
  center: readonly [number, number],
  radius: number,
  nPoints = 84,
): readonly (readonly [number, number])[] {
  const safeR = Math.max(0.01, radius);
  const pts: [number, number][] = [];
  for (let i = 0; i <= nPoints; i += 1) {
    const phi = (2 * Math.PI * i) / nPoints;
    pts.push([center[0] + safeR * Math.cos(phi), center[1] + safeR * Math.sin(phi)]);
  }
  return pts;
}

/** Sensible default Gaussian prior center μ₀ for each model & coordinate scale */
export function defaultPriorMeanForModel(
  modelId: string,
  paramMode: ParameterizationMode,
  bounds: readonly [Bounds, Bounds],
): readonly [number, number] {
  const [bx, by] = bounds;
  if (modelId === 'two-exponential') {
    // Symmetric prior on the exchange diagonal θ₁ = θ₂ so both twin modes start balanced
    return paramMode === 'log'
      ? [0, 0]
      : [Number((0.5 * (bx[0] + bx[1])).toFixed(2)), Number((0.5 * (by[0] + by[1])).toFixed(2))];
  }
  if (paramMode === 'log') {
    return [0, 0];
  }
  return [
    Number((bx[0] + 0.56 * (bx[1] - bx[0])).toFixed(2)),
    Number((by[0] + 0.56 * (by[1] - by[0])).toFixed(2)),
  ];
}

export function clampPriorMean(
  mu: readonly [number, number],
  bounds: readonly [Bounds, Bounds],
): readonly [number, number] {
  return [
    Math.min(bounds[0][1], Math.max(bounds[0][0], mu[0])),
    Math.min(bounds[1][1], Math.max(bounds[1][0], mu[1])),
  ];
}

export function SidebarLockBadge({ label = 'Locked' }: { readonly label?: string }) {
  return (
    <span className="sidebar-lock-pill" title="Pause MCMC animation to adjust sampling parameters or resample">
      <svg width="10" height="10" viewBox="0 0 12 12" aria-hidden="true">
        <rect
          x="2"
          y="5.2"
          width="8"
          height="5.5"
          rx="1.2"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.35"
        />
        <path
          d="M3.8 5.2V3.6a2.2 2.2 0 0 1 4.4 0v1.6"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.35"
          strokeLinecap="round"
        />
      </svg>
      {label}
    </span>
  );
}

export interface PriorControlsProps {
  readonly bounds: readonly [Bounds, Bounds];
  readonly priorStd: number;
  readonly priorMu0: number;
  readonly priorMu1: number;
  readonly onSetPriorStd: (val: number) => void;
  readonly onSetPriorMu0: (val: number) => void;
  readonly onSetPriorMu1: (val: number) => void;
  readonly onPinToBestFit?: () => void;
  readonly pinLabelTex?: string;
  readonly pinTitle?: string;
  readonly minSigma?: number;
  readonly maxSigma?: number;
  readonly disabled?: boolean;
}

export function PriorControls({
  bounds,
  priorStd,
  priorMu0,
  priorMu1,
  onSetPriorStd,
  onSetPriorMu0,
  onSetPriorMu1,
  onPinToBestFit,
  pinLabelTex = String.raw`\boldsymbol{\mu}_0 = \hat{\boldsymbol{\theta}}`,
  pinTitle = 'Move Gaussian prior mean μ₀ to the current best-fit MLE θ̂',
  minSigma = 0.3,
  maxSigma = 3.2,
  disabled = false,
}: PriorControlsProps) {
  const [c0, c1] = clampPriorMean([priorMu0, priorMu1], bounds);

  return (
    <div className="sidebar-subdivider">
      <div className="sidebar-subhead">
        <span>
          Gaussian Prior <MathFormula tex="\mathcal{N}(\boldsymbol{\mu}_0,\sigma_0^2 I)" />
        </span>
        {onPinToBestFit ? (
          <button
            type="button"
            className="chip-btn"
            style={{ textTransform: 'none', whiteSpace: 'nowrap', padding: '0.14rem 0.42rem' }}
            disabled={disabled}
            onClick={onPinToBestFit}
            title={disabled ? 'Pause animation to move prior mean' : pinTitle}
          >
            <MathFormula tex={pinLabelTex} />
          </button>
        ) : null}
      </div>

      <label className={disabled ? 'slider-row is-disabled' : 'slider-row'}>
        <span>
          Prior <MathFormula tex="\sigma_0" />
        </span>
        <input
          type="range"
          min={minSigma}
          max={maxSigma}
          step={0.05}
          disabled={disabled}
          value={priorStd}
          onChange={(e) => onSetPriorStd(Number(e.target.value))}
        />
        <span className="slider-val">{priorStd.toFixed(2)}</span>
      </label>

      <label className={disabled ? 'slider-row is-disabled' : 'slider-row'}>
        <span>
          Prior <MathFormula tex="\mu_1" />
        </span>
        <input
          type="range"
          min={bounds[0][0]}
          max={bounds[0][1]}
          step={0.05}
          disabled={disabled}
          value={c0}
          onChange={(e) => onSetPriorMu0(Number(e.target.value))}
        />
        <span className="slider-val">{c0.toFixed(2)}</span>
      </label>

      <label className={disabled ? 'slider-row is-disabled' : 'slider-row'}>
        <span>
          Prior <MathFormula tex="\mu_2" />
        </span>
        <input
          type="range"
          min={bounds[1][0]}
          max={bounds[1][1]}
          step={0.05}
          disabled={disabled}
          value={c1}
          onChange={(e) => onSetPriorMu1(Number(e.target.value))}
        />
        <span className="slider-val">{c1.toFixed(2)}</span>
      </label>
    </div>
  );
}
