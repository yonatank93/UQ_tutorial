import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import { VarianceScalingPlot } from '../../components/views/VarianceScalingPlot';
import { computeSourcesAnalysis, getSourcesSliderConfig } from '../../math';
import type { Bounds, ModelDefinition, ParameterizationMode } from '../../math';

export interface ModuleOneSharedModelProps {
  readonly baseModel: ModelDefinition;
  readonly model: ModelDefinition;
  readonly paramMode: ParameterizationMode;
  readonly bounds: readonly [Bounds, Bounds];
  readonly onSelectModel: (id: string) => void;
  readonly onSetParameterization: (mode: ParameterizationMode) => void;
  readonly onSetParameterBound: (axis: 0 | 1, end: 'min' | 'max', value: number) => void;
  readonly onResetParameterBounds: () => void;
  readonly onResetModelToDefault: () => void;
}

type DerivationStep = 1 | 2 | 3;

const STEP_META: Readonly<
  Record<DerivationStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: 'y(t) = f(t; \\boldsymbol{\\theta}^*) + \\epsilon, \\qquad \\epsilon \\sim \\mathcal{N}(0, \\sigma^2)',
    copy: (
      <>
        Every measurement <MathFormula tex="y" />—training or future—equals the true noiseless curve{' '}
        <MathFormula tex="f(t;\boldsymbol{\theta}^*)" /> plus random noise{' '}
        <MathFormula tex="\epsilon" /> of spread <MathFormula tex="\sigma" />. From only{' '}
        <MathFormula tex="M" /> noisy points, we cannot pin down the true curve exactly.
      </>
    ),
  },
  2: {
    tex: '\\mathrm{Var}\\big(y_{\\mathrm{new}}(t) - \\hat{y}(t)\\big) = \\underbrace{\\sigma_{\\mathrm{epi}}^2(t)}_{\\text{true-curve error (pink)}} + \\underbrace{\\sigma^2}_{\\text{measurement noise (blue)}}',
    copy: (
      <>
        <strong>Epistemic</strong> (<MathFormula tex="\sigma_{\mathrm{epi}}^2" />, pink) measures
        uncertainty in the <em>true noiseless curve</em>—not individual noisy points. Predicting a
        noisy measurement <MathFormula tex="y_{\mathrm{new}}" /> adds <strong>aleatoric</strong>{' '}
        variance <MathFormula tex="\sigma^2" /> (blue), giving 95% width{' '}
        <MathFormula tex="\pm 1.96\sqrt{\sigma_{\mathrm{epi}}^2 + \sigma^2}" />.
      </>
    ),
  },
  3: {
    tex: 'M \\to \\infty \\implies \\sigma_{\\mathrm{epi}}(t) \\to 0, \\qquad \\sigma_{\\mathrm{pred}}(t) = \\sqrt{\\sigma_{\\mathrm{epi}}^2 + \\sigma^2} \\to \\sigma',
    copy: (
      <>
        Drag <strong>Data size <MathFormula tex="M" /></strong> from 8 to 120: on the{' '}
        <strong>left</strong>, the pink band collapses onto{' '}
        <MathFormula tex="f(t;\boldsymbol{\theta}^*)" /> while noisy training dots still scatter
        outside it. On the <strong>right</strong>, the blue band stays{' '}
        <MathFormula tex="\pm 1.96\sigma" /> wide to cover noisy <MathFormula tex="y_{\mathrm{new}}" />.
      </>
    ),
  },
};

export function SubpageAleatoricEpistemic({
  baseModel,
  paramMode,
  onSelectModel,
  onSetParameterization,
  onResetModelToDefault,
}: ModuleOneSharedModelProps) {
  const sliderCfg = useMemo(() => getSourcesSliderConfig(baseModel.id), [baseModel.id]);
  const [step, setStep] = useState<DerivationStep>(1);
  const [nTrain, setNTrain] = useState(28);
  const [noiseSigma, setNoiseSigma] = useState<number>(sliderCfg.noiseDefault);
  const [seed, setSeed] = useState(31);
  const [showTrueCurve, setShowTrueCurve] = useState(true);
  const [showPlausibleCurves, setShowPlausibleCurves] = useState(true);

  useEffect(() => {
    setNoiseSigma(sliderCfg.noiseDefault);
  }, [sliderCfg.noiseDefault]);

  const analysis = useMemo(
    () =>
      computeSourcesAnalysis({
        baseModel,
        activeModel: baseModel,
        nTrain,
        noiseSigma,
        discrepancyAmplitude: 0,
        noiseMode: 'gaussian',
        estimateSigmaFromResiduals: false,
        trainDomainFraction: 0.75,
        seed,
      }),
    [baseModel, nTrain, noiseSigma, seed],
  );

  // Shared identical Y-axis domain across Left (Epistemic) and Right (Total Predictive)
  // so the shrinking epistemic band is compared 1:1 on the exact same vertical scale.
  const sharedYDomain = useMemo<readonly [number, number]>(() => {
    let lo = Infinity;
    let hi = -Infinity;
    const consider = (v: number) => {
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    };
    analysis.predLower.forEach(consider);
    analysis.predUpper.forEach(consider);
    analysis.yTrueGrid.forEach(consider);
    analysis.yTrain.forEach(consider);
    analysis.testNewPoints.forEach((p) => consider(p.y));
    const pad = Math.max(0.08 * (hi - lo), noiseSigma * 0.4);
    return [lo - pad, hi + pad];
  }, [analysis, noiseSigma]);

  const testInBand = useMemo(() => {
    const t: number[] = [];
    const y: number[] = [];
    for (const p of analysis.testNewPoints) {
      if (p.insidePred95) {
        t.push(p.t);
        y.push(p.y);
      }
    }
    return { t, y };
  }, [analysis.testNewPoints]);

  const testOutBand = useMemo(() => {
    const t: number[] = [];
    const y: number[] = [];
    for (const p of analysis.testNewPoints) {
      if (!p.insidePred95) {
        t.push(p.t);
        y.push(p.y);
      }
    }
    return { t, y };
  }, [analysis.testNewPoints]);

  const xDomain = baseModel.inputDomain;
  const extrapZone = useMemo(
    () => [{ start: analysis.trainEnd, end: xDomain[1], color: 'rgba(245, 158, 11, 0.09)' }],
    [analysis.trainEnd, xDomain],
  );
  const extrapLine = useMemo(
    () => ({ x: analysis.trainEnd, color: '#b45309', label: 'Extrapolation →' }),
    [analysis.trainEnd],
  );
  const activeStep = STEP_META[step];

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Bottom-Anchored Metrics (left) & Uncertainty Scaling vs. M (right) */}
          <div className="m1-top-row">
            <div className="m1-narrative-card">
              <h2>2 · Aleatoric vs. Epistemic Uncertainty</h2>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="Derivation steps">
                  {(
                    [
                      [1, '1. Noise Model'],
                      [2, '2. Variance Split'],
                      [3, '3. Large-M Limit'],
                    ] as const
                  ).map(([s, label]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setStep(s)}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setStep((s) => (s === 3 ? 1 : ((s + 1) as DerivationStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeStep.tex} />
                </div>
                <p className="ws-subtitle">{activeStep.copy}</p>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">
                    Curve Unc. (<MathFormula tex="\sigma_{\mathrm{epi}}" />)
                  </span>
                  <span className="metric-value">
                    {analysis.epistemicRms.toFixed(sliderCfg.noiseDecimals)}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Noise Floor (<MathFormula tex="\sigma" />)
                  </span>
                  <span className="metric-value">
                    {noiseSigma.toFixed(sliderCfg.noiseDecimals)}
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">True Curve in Pink</span>
                  <span className="metric-value">
                    {Math.round(analysis.trueCurveCoverage95 * 100)}%
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">New Data in Blue</span>
                  <span className="metric-value">
                    {Math.round(analysis.predCoverage95 * 100)}%
                  </span>
                </div>
              </div>
            </div>

            {/* Top-right: Variance / RMS Decomposition vs. Data Size M */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  How Each Uncertainty Scales with Data Size <MathFormula tex="M" />
                </span>
              </div>
              <p className="viz-card-desc">
                Curve uncertainty <MathFormula tex="\sigma_{\mathrm{epi}}" /> (pink) drops as{' '}
                <MathFormula tex="1/\sqrt{M}" />, while measurement scatter{' '}
                <MathFormula tex="\sigma" /> (blue) stays flat—setting the floor for total error.
              </p>
              <div className="viz-plot-host" style={{ minHeight: 110 }}>
                <VarianceScalingPlot scalingCurve={analysis.scalingCurve} currentM={nTrain} />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-line" style={{ background: '#db2777' }} />
                  Epistemic <MathFormula tex="\sigma_{\mathrm{epi}}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#356ba3" />
                  Aleatoric <MathFormula tex="\sigma" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-line" style={{ background: '#172b4d' }} />
                  Total <MathFormula tex="\sqrt{\sigma_{\mathrm{epi}}^2+\sigma^2}" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Direct side-by-side contrast (shared Y-axis!) */}
          <div className="ws-grid-2 m1-bottom-row">
            {/* Panel 1: Epistemic Uncertainty — uncertainty about the true curve f(t; theta*) */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1. Epistemic — Where is the true noiseless curve <MathFormula tex="f(t;\boldsymbol{\theta}^*)" />?
                </span>
              </div>
              <p className="viz-card-desc">
                The pink 95% band (<MathFormula tex="\hat{y}\pm 1.96\,\sigma_{\mathrm{epi}}" />)
                bounds the <strong>true curve</strong> (dashed), not the noisy orange training
                dots—grow <MathFormula tex="M" /> to watch it collapse.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={xDomain}
                  yDomain={sharedYDomain}
                  shadedZones={extrapZone}
                  verticalLine={extrapLine}
                  bands={[
                    {
                      t: analysis.tGrid,
                      lower: analysis.confLower,
                      upper: analysis.confUpper,
                      color: '#db2777',
                      opacity: 0.25,
                    },
                  ]}
                  curves={[
                    ...(showPlausibleCurves
                      ? analysis.epistemicCurves.map((yVals) => ({
                          t: analysis.tGrid,
                          y: yVals,
                          color: '#db2777',
                          width: 0.9,
                          opacity: 0.24,
                        }))
                      : []),
                    ...(showTrueCurve
                      ? [
                          {
                            t: analysis.tGrid,
                            y: analysis.yTrueGrid,
                            color: '#172b4d',
                            width: 1.8,
                            dashed: true,
                          },
                        ]
                      : []),
                    { t: analysis.tGrid, y: analysis.yFitGrid, color: '#0f766e', width: 2.3 },
                  ]}
                  points={[
                    {
                      t: analysis.tTrain,
                      y: analysis.yTrain,
                      color: '#c2410c',
                      radius: 2.7,
                      opacity: 0.52,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Training (<MathFormula tex="M" />)
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#db2777' }} />
                  95% curve band
                </span>
                {showTrueCurve ? (
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#172b4d" />
                    True <MathFormula tex="f(t;\boldsymbol{\theta}^*)" />
                  </span>
                ) : null}
              </div>
            </figure>

            {/* Panel 2: Total Predictive Uncertainty — predicting new noisy measurements y_new */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  2. Epistemic + Aleatoric — Where will noisy <MathFormula tex="y_{\mathrm{new}}" /> land?
                </span>
              </div>
              <p className="viz-card-desc">
                Individual measurements always carry fresh noise <MathFormula tex="\epsilon" />. The
                blue 95% band (
                <MathFormula tex="\hat{y}\pm 1.96\sqrt{\sigma_{\mathrm{epi}}^2+\sigma^2}" />)
                bounds noisy <MathFormula tex="y_{\mathrm{new}}" /> and stays{' '}
                <MathFormula tex="\ge\pm 1.96\sigma" /> wide.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={xDomain}
                  yDomain={sharedYDomain}
                  shadedZones={extrapZone}
                  verticalLine={extrapLine}
                  bands={[
                    {
                      t: analysis.tGrid,
                      lower: analysis.predLower,
                      upper: analysis.predUpper,
                      color: '#356ba3',
                      opacity: 0.2,
                    },
                    {
                      t: analysis.tGrid,
                      lower: analysis.confLower,
                      upper: analysis.confUpper,
                      color: '#db2777',
                      opacity: 0.34,
                    },
                  ]}
                  curves={[
                    { t: analysis.tGrid, y: analysis.yFitGrid, color: '#0f766e', width: 2.3 },
                  ]}
                  points={[
                    {
                      t: testInBand.t,
                      y: testInBand.y,
                      color: '#2563eb',
                      radius: 3.0,
                      opacity: 0.8,
                    },
                    ...(testOutBand.t.length > 0
                      ? [
                          {
                            t: testOutBand.t,
                            y: testOutBand.y,
                            color: '#dc2626',
                            radius: 3.6,
                            opacity: 0.94,
                          },
                        ]
                      : []),
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#db2777' }} />
                  Epistemic
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#356ba3' }} />
                  95% pred. band
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#2563eb' }} />
                  New <MathFormula tex="y_{\mathrm{new}}" />
                </span>
                {testOutBand.t.length > 0 ? (
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#dc2626' }} />
                    Outside 95%
                  </span>
                ) : null}
              </div>
            </figure>
          </div>
        </div>

        {/* Right Sidebar: Clean Model Selector (no unused Scale/Bounds) + Data & Noise Controls */}
        <aside className="interactive-sidebar">
          <ModelSelectorSidebar
            model={baseModel}
            parameterization={paramMode}
            showParameterization={false}
            onSelectModel={onSelectModel}
            onSetParameterization={onSetParameterization}
            onReset={() => {
              onResetModelToDefault();
              setStep(1);
              setNTrain(28);
              setNoiseSigma(getSourcesSliderConfig('rational').noiseDefault);
              setShowTrueCurve(true);
              setShowPlausibleCurves(true);
            }}
            selectId="model-select-m1-s2"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Data &amp; Noise</span>
              <button type="button" className="chip-btn" onClick={() => setSeed((s) => s + 1)}>
                Resample
              </button>
            </div>
            <label className="slider-row">
              <span>
                Data size <MathFormula tex="M" />
              </span>
              <input
                type="range"
                min={8}
                max={120}
                step={2}
                value={nTrain}
                onChange={(e) => setNTrain(Number(e.target.value))}
              />
              <span className="slider-val">{nTrain}</span>
            </label>
            <label className="slider-row">
              <span>
                Noise <MathFormula tex="\sigma" />
              </span>
              <input
                type="range"
                min={sliderCfg.noiseMin}
                max={sliderCfg.noiseMax}
                step={sliderCfg.noiseStep}
                value={noiseSigma}
                onChange={(e) => setNoiseSigma(Number(e.target.value))}
              />
              <span className="slider-val">{noiseSigma.toFixed(sliderCfg.noiseDecimals)}</span>
            </label>
            <label
              className="toggle-row"
              style={{ paddingTop: '0.2rem', borderTop: '1px solid var(--border)' }}
            >
              <span>Plausible curves fan</span>
              <input
                type="checkbox"
                checked={showPlausibleCurves}
                onChange={(e) => setShowPlausibleCurves(e.target.checked)}
              />
            </label>
            <label className="toggle-row">
              <span>
                Show true <MathFormula tex="f(t;\boldsymbol{\theta}^*)" />
              </span>
              <input
                type="checkbox"
                checked={showTrueCurve}
                onChange={(e) => setShowTrueCurve(e.target.checked)}
              />
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
