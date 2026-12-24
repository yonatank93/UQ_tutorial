import type { ReactNode } from 'react';
import type { ModelDefinition } from '../../math';
import { MODELS } from '../../models/catalog';
import { MathFormula } from './MathFormula';

export interface ExplorableModelsSectionProps {
  readonly description?: ReactNode;
  readonly rawDescription?: ReactNode;
  readonly logDescription?: ReactNode;
}

const DEFAULT_DESCRIPTION: ReactNode =
  'Switch between three canonical 2-parameter models (shared with Model Manifold Lab) and toggle Raw vs. Log coordinates live inside the interactive sections.';

const DEFAULT_RAW_DESCRIPTION: ReactNode = (
  <>
    Uses bare parameters directly as written in the model. For non-negative parameters, the domain
    terminates at a finite boundary at <MathFormula tex="\theta_i = 0" />.
  </>
);

const DEFAULT_LOG_DESCRIPTION: ReactNode = (
  <>
    Applies to Rational &amp; Two-Exponential via <MathFormula tex="\theta_i = e^{\ln\theta_i}" />,
    stretching <MathFormula tex="\theta_i = 0" /> to <MathFormula tex="-\infty" /> for unconstrained
    sampling and profiles.
  </>
);

function formatDefaultRange(model: ModelDefinition): string {
  const [p1, p2] = model.parameters;
  if (!p1 || !p2) return '';
  if (p1.min === p2.min && p1.max === p2.max) return `[${p1.min}, ${p1.max}]²`;
  return `[${p1.min}, ${p1.max}] × [${p2.min}, ${p2.max}]`;
}

function formatAllowedRange(model: ModelDefinition): string {
  const [p1, p2] = model.parameters;
  if (!p1 || !p2) return '';
  const lo1 = p1.safeMin ?? -100;
  const hi1 = p1.safeMax ?? 100;
  const lo2 = p2.safeMin ?? -100;
  const hi2 = p2.safeMax ?? 100;
  if (lo1 === lo2 && hi1 === hi2) return `[${lo1}, ${hi1}]`;
  return `θ₁ [${lo1}, ${hi1}], θ₂ [${lo2}, ${hi2}]`;
}

export function ExplorableModelsSection({
  description = DEFAULT_DESCRIPTION,
  rawDescription = DEFAULT_RAW_DESCRIPTION,
  logDescription = DEFAULT_LOG_DESCRIPTION,
}: ExplorableModelsSectionProps = {}) {
  return (
    <div className="opt-overview-group">
      <div className="opt-overview-group-head">
        <h2 className="opt-overview-subhead">Models &amp; Parameterizations</h2>
        <p className="opt-overview-subdesc">{description}</p>
      </div>

      <div className="cards-grid-3" aria-label="Available models">
        {MODELS.map((m) => (
          <article key={m.id} className="info-card">
            <h3>{m.name}</h3>
            <div className="eq-pill">
              <MathFormula tex={m.equationLatex} />
            </div>
            <p>{m.shortDescription}</p>
            <p className="model-card-bounds">
              Default: <code>{formatDefaultRange(m)}</code> · Allowed:{' '}
              <code>{formatAllowedRange(m)}</code>
            </p>
          </article>
        ))}
      </div>

      <div className="overview-param-modes" aria-label="Available parameterizations">
        <div className="overview-param-card">
          <div className="overview-param-head">
            <span className="overview-param-label">Raw Parameterization</span>
            <span className="overview-param-tag">
              <MathFormula tex="\theta = (\theta_1, \theta_2)" />
            </span>
          </div>
          <p className="overview-param-desc">{rawDescription}</p>
        </div>

        <div className="overview-param-card">
          <div className="overview-param-head">
            <span className="overview-param-label">Log Parameterization</span>
            <span className="overview-param-tag">
              <MathFormula tex="\ln\theta = (\ln\theta_1, \ln\theta_2)" />
            </span>
          </div>
          <p className="overview-param-desc">{logDescription}</p>
        </div>
      </div>
    </div>
  );
}
