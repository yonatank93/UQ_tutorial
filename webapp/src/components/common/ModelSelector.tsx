import { useEffect, useState } from 'react';
import { MIN_PARAMETER_BOUND_SPAN, supportsLogParameterization } from '../../math';
import type { Bounds, ModelDefinition, ParameterizationMode } from '../../math';
import { MODELS } from '../../models/catalog';
import { MathFormula } from './MathFormula';

export interface ModelSelectorSidebarProps {
  readonly model: ModelDefinition;
  readonly parameterization: ParameterizationMode;
  readonly onSelectModel: (id: string) => void;
  readonly onSetParameterization: (mode: ParameterizationMode) => void;
  /** Toggle Raw/Log scale selector (defaults to true; set false when no Parameter Space view is shown) */
  readonly showParameterization?: boolean;
  /** Optional editable [theta1Bounds, theta2Bounds] matching Model Manifold Lab */
  readonly parameterBounds?: readonly [Bounds, Bounds];
  readonly onSetParameterBound?: (axis: 0 | 1, end: 'min' | 'max', value: number) => void;
  readonly onResetParameterBounds?: () => void;
  /** Optional inline noise scale slider used in Modules 2, 3, 5 */
  readonly sigmaScale?: number;
  readonly onSetSigmaScale?: (scale: number) => void;
  readonly onReset?: () => void;
  readonly selectId?: string;
}

function formatSafeLimitsHint(model: ModelDefinition): string {
  const [p1, p2] = model.parameters;
  if (!p1 || !p2) return '';
  const lo1 = p1.safeMin ?? -100;
  const hi1 = p1.safeMax ?? 100;
  const lo2 = p2.safeMin ?? -100;
  const hi2 = p2.safeMax ?? 100;
  if (lo1 === lo2 && hi1 === hi2) {
    return `Allowed: [${lo1}, ${hi1}]`;
  }
  return `Allowed: θ₁ [${lo1}, ${hi1}], θ₂ [${lo2}, ${hi2}]`;
}

interface BoundNumberInputProps {
  readonly id: string;
  readonly ariaLabel: string;
  readonly value: number;
  readonly end: 'min' | 'max';
  readonly otherBound: number;
  readonly safeMin: number;
  readonly safeMax: number;
  readonly onCommit: (value: number) => void;
}

function BoundNumberInput({
  id,
  ariaLabel,
  value,
  end,
  otherBound,
  safeMin,
  safeMax,
  onCommit,
}: BoundNumberInputProps) {
  const [draft, setDraft] = useState(() => String(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) setDraft(String(value));
  }, [value, focused]);

  const commitDraft = (raw: string) => {
    const trimmed = raw.trim();
    if (trimmed === '') {
      setDraft(String(value));
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    onCommit(parsed);
  };

  return (
    <input
      id={id}
      type="number"
      className="model-bound-input is-compact"
      aria-label={ariaLabel}
      min={safeMin}
      max={safeMax}
      step={0.5}
      value={draft}
      onFocus={() => setFocused(true)}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        const trimmed = raw.trim();
        if (trimmed === '' || trimmed === '-' || trimmed.endsWith('.')) return;
        const parsed = Number(trimmed);
        if (!Number.isFinite(parsed)) return;
        const withinSafe = parsed >= safeMin && parsed <= safeMax;
        const respectsSpan =
          end === 'min'
            ? parsed <= otherBound - MIN_PARAMETER_BOUND_SPAN
            : parsed >= otherBound + MIN_PARAMETER_BOUND_SPAN;
        if (withinSafe && respectsSpan) onCommit(parsed);
      }}
      onBlur={() => {
        setFocused(false);
        commitDraft(draft);
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') {
          commitDraft(draft);
          (e.currentTarget as HTMLInputElement).blur();
        }
      }}
    />
  );
}

export function ModelSelectorSidebar({
  model,
  parameterization,
  onSelectModel,
  onSetParameterization,
  showParameterization = true,
  parameterBounds,
  onSetParameterBound,
  onResetParameterBounds,
  sigmaScale,
  onSetSigmaScale,
  onReset,
  selectId = 'model-select-sidebar',
}: ModelSelectorSidebarProps) {
  const canLog = supportsLogParameterization(model);
  const showBoundsEditor = Boolean(parameterBounds && onSetParameterBound);
  const [p1, p2] = model.parameters;
  const isDefaultBounds =
    !parameterBounds ||
    (parameterBounds[0][0] === p1!.min &&
      parameterBounds[0][1] === p1!.max &&
      parameterBounds[1][0] === p2!.min &&
      parameterBounds[1][1] === p2!.max);

  return (
    <div className="sidebar-card" aria-label="Model selection">
      <div className="sidebar-card-title">
        <span>{showParameterization || showBoundsEditor ? 'Model & Parameterization' : 'Model'}</span>
        {onReset ? (
          <button type="button" className="chip-btn" onClick={onReset}>
            Reset
          </button>
        ) : null}
      </div>

      <select
        id={selectId}
        className="select-input"
        aria-label="Select canonical model"
        value={model.id}
        onChange={(e) => onSelectModel(e.target.value)}
      >
        {MODELS.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name}
          </option>
        ))}
      </select>

      <div className="model-sidebar-formula">
        <MathFormula tex={model.equationLatex} />
      </div>

      {showParameterization ? (
        <div className="model-sidebar-param-row" role="group" aria-label="Parameterization">
          <span className="model-sidebar-sublabel">Scale</span>
          <div className="param-mode-toggle">
            <button
              type="button"
              className={parameterization === 'raw' ? 'param-mode-btn is-active' : 'param-mode-btn'}
              aria-pressed={parameterization === 'raw'}
              onClick={() => onSetParameterization('raw')}
            >
              Raw (<MathFormula tex="\theta" />)
            </button>
            <button
              type="button"
              className={parameterization === 'log' ? 'param-mode-btn is-active' : 'param-mode-btn'}
              aria-pressed={parameterization === 'log'}
              disabled={!canLog}
              title={
                canLog
                  ? 'Natural-log coordinates (ln θ₁, ln θ₂)'
                  : 'Log parameterization requires non-negative parameters'
              }
              onClick={() => onSetParameterization('log')}
            >
              Log (<MathFormula tex="\ln\theta" />)
            </button>
          </div>
        </div>
      ) : null}

      {showBoundsEditor && parameterBounds && onSetParameterBound ? (
        <div className="model-sidebar-bounds" aria-label="Parameter bounds">
          <div className="model-sidebar-bounds-head">
            <span className="model-sidebar-sublabel">Bounds</span>
            <span className="model-sidebar-bounds-hint">{formatSafeLimitsHint(model)}</span>
            {onResetParameterBounds ? (
              <button
                type="button"
                className="chip-btn model-sidebar-reset-btn"
                disabled={isDefaultBounds}
                onClick={onResetParameterBounds}
                title="Reset parameter bounds to model defaults"
              >
                Reset
              </button>
            ) : null}
          </div>

          <div className="model-sidebar-bound-row">
            <span className="model-sidebar-bound-label">
              <MathFormula tex={`${p1!.latex} \\in [`} />
            </span>
            <BoundNumberInput
              id={`${selectId}-theta1-min`}
              ariaLabel={`Lower bound for ${p1!.symbol}`}
              value={parameterBounds[0][0]}
              end="min"
              otherBound={parameterBounds[0][1]}
              safeMin={p1!.safeMin ?? -100}
              safeMax={p1!.safeMax ?? 100}
              onCommit={(v) => onSetParameterBound(0, 'min', v)}
            />
            <span className="model-bound-sep">,</span>
            <BoundNumberInput
              id={`${selectId}-theta1-max`}
              ariaLabel={`Upper bound for ${p1!.symbol}`}
              value={parameterBounds[0][1]}
              end="max"
              otherBound={parameterBounds[0][0]}
              safeMin={p1!.safeMin ?? -100}
              safeMax={p1!.safeMax ?? 100}
              onCommit={(v) => onSetParameterBound(0, 'max', v)}
            />
            <span className="model-sidebar-bound-label">
              <MathFormula tex="]" />
            </span>
          </div>

          <div className="model-sidebar-bound-row">
            <span className="model-sidebar-bound-label">
              <MathFormula tex={`${p2!.latex} \\in [`} />
            </span>
            <BoundNumberInput
              id={`${selectId}-theta2-min`}
              ariaLabel={`Lower bound for ${p2!.symbol}`}
              value={parameterBounds[1][0]}
              end="min"
              otherBound={parameterBounds[1][1]}
              safeMin={p2!.safeMin ?? -100}
              safeMax={p2!.safeMax ?? 100}
              onCommit={(v) => onSetParameterBound(1, 'min', v)}
            />
            <span className="model-bound-sep">,</span>
            <BoundNumberInput
              id={`${selectId}-theta2-max`}
              ariaLabel={`Upper bound for ${p2!.symbol}`}
              value={parameterBounds[1][1]}
              end="max"
              otherBound={parameterBounds[1][0]}
              safeMin={p2!.safeMin ?? -100}
              safeMax={p2!.safeMax ?? 100}
              onCommit={(v) => onSetParameterBound(1, 'max', v)}
            />
            <span className="model-sidebar-bound-label">
              <MathFormula tex="]" />
            </span>
          </div>
        </div>
      ) : null}

      {sigmaScale !== undefined && onSetSigmaScale ? (
        <label className="slider-row" style={{ paddingTop: '0.2rem', borderTop: '1px solid var(--border)' }}>
          <span>Noise σ×</span>
          <input
            type="range"
            min={0.3}
            max={3.0}
            step={0.05}
            value={sigmaScale}
            onChange={(e) => onSetSigmaScale(Number(e.target.value))}
          />
          <span className="slider-val">{sigmaScale.toFixed(2)}×</span>
        </label>
      ) : null}
    </div>
  );
}
