import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import { VarianceScalingPlot } from '../../components/views/VarianceScalingPlot';
import { computeSourcesAnalysis, getSourcesSliderConfig } from '../../math';
import type { DiscrepancyShape } from '../../math';
import type { ModuleOneSharedModelProps } from './SubpageAleatoricEpistemic';

type InadequacyStep = 1 | 2 | 3;

const STEP_META: Readonly<
  Record<InadequacyStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: 'y(t) = f(t;\\boldsymbol{\\theta}^*) + \\delta(t) + \\epsilon, \\qquad f_{\\mathrm{true}} \\notin \\mathcal{M}',
    copy: (
      <>
        Real physics often includes unmodeled structure <MathFormula tex="\delta(t)" /> (here an
        oscillation or peak) outside the model family <MathFormula tex="\mathcal{M}" />. Fitting
        shifts <MathFormula tex="\hat{\boldsymbol{\theta}}" /> slightly, leaving an irreducible bias{' '}
        <MathFormula tex="\delta_\perp(t) = f_{\mathrm{true}} - \bar{f}" />.
      </>
    ),
  },
  2: {
    tex: '\\mathbb{E}\\big[(y_{\\mathrm{new}} - \\hat{y})^2\\big] = \\underbrace{\\delta_{\\perp}(t)^2}_{\\text{bias (orange)}} + \\underbrace{\\sigma_{\\mathrm{epi}}^2(t)}_{\\text{epistemic }\\propto\\,1/M} + \\underbrace{\\sigma^2}_{\\text{aleatoric}}',
    copy: (
      <>
        Total error splits into structural bias, epistemic curve uncertainty, and measurement noise.
        Only <MathFormula tex="\sigma_{\mathrm{epi}}" /> shrinks as <MathFormula tex="M \uparrow" />
        —naive UQ misses the shaded orange bias gap (top-right).
      </>
    ),
  },
  3: {
    tex: 'M \\to \\infty \\implies \\sigma_{\\mathrm{epi}} \\to 0, \\quad \\mathbb{E}[r(t)] = \\delta_{\\perp}(t) \\neq 0',
    copy: (
      <>
        <strong>Large-<MathFormula tex="M" /> Trap:</strong> Drag <MathFormula tex="M \uparrow" />—on
        the <strong>left</strong>, the pink 95% band tightens around the wrong fit (coverage
        crashes). On the <strong>right</strong>, structured residuals outside{' '}
        <MathFormula tex="\pm 1.96\sigma" /> expose inadequacy even without knowing{' '}
        <MathFormula tex="f_{\mathrm{true}}" />.
      </>
    ),
  },
};

export function SubpageModelInadequacy({
  baseModel,
  paramMode,
  onSelectModel,
  onSetParameterization,
  onResetModelToDefault,
}: ModuleOneSharedModelProps) {
  const sliderCfg = useMemo(() => getSourcesSliderConfig(baseModel.id), [baseModel.id]);
  const [step, setStep] = useState<InadequacyStep>(1);
  const [nTrain, setNTrain] = useState(40);
  const [noiseSigma, setNoiseSigma] = useState<number>(sliderCfg.noiseDefault);
  const [discAmp, setDiscAmp] = useState<number>(sliderCfg.discDefault);
  const [discShape, setDiscShape] = useState<DiscrepancyShape>('oscillatory');
  const [showTrueBias, setShowTrueBias] = useState(true);
  const [seed, setSeed] = useState(47);

  useEffect(() => {
    setNoiseSigma(sliderCfg.noiseDefault);
    setDiscAmp(sliderCfg.discDefault);
  }, [sliderCfg.noiseDefault, sliderCfg.discDefault]);

  const analysis = useMemo(
    () =>
      computeSourcesAnalysis({
        baseModel,
        activeModel: baseModel,
        nTrain,
        noiseSigma,
        discrepancyAmplitude: discAmp,
        discrepancyShape: discShape,
        noiseMode: 'gaussian',
        estimateSigmaFromResiduals: false,
        seed,
      }),
    [baseModel, nTrain, noiseSigma, discAmp, discShape, seed],
  );

  const maxAbsRes = Math.max(
    noiseSigma * 3.0,
    ...analysis.residuals.map((r) => Math.abs(r)),
    ...analysis.deltaPerpGrid.map((d) => Math.abs(d)),
    0.08,
  );
  const resLimit = maxAbsRes * 1.18;
  const xDomain = baseModel.inputDomain;
  const activeStep = STEP_META[step];
  const covPct = Math.round(analysis.trueCurveCoverage95 * 100);

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & 3-Way Error Scaling vs. M (right) */}
          <div className="m1-top-row">
            <div className="m1-narrative-card">
              <h2>3 · Model Inadequacy &amp; Structural Bias</h2>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="Inadequacy derivation steps">
                  {(
                    [
                      [1, '1. Discrepancy δ(t)'],
                      [2, '2. 3-Way MSPE Split'],
                      [3, '3. Large-M Trap'],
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
                    onClick={() => setStep((s) => (s === 3 ? 1 : ((s + 1) as InadequacyStep)))}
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
                    Bias Floor (<MathFormula tex="\delta_\perp" />)
                  </span>
                  <span className="metric-value">
                    {analysis.biasRms.toFixed(sliderCfg.discDecimals)}
                  </span>
                </div>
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
                    Res. RMS / <MathFormula tex="\sigma" />
                  </span>
                  <span className="metric-value">
                    {(analysis.empiricalRms / Math.max(noiseSigma, 1e-6)).toFixed(2)}×
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">True Curve in Pink</span>
                  <span
                    className="metric-value"
                    style={{ color: covPct < 70 ? '#dc2626' : covPct < 88 ? '#b45309' : undefined }}
                  >
                    {covPct}%
                  </span>
                </div>
              </div>
            </div>

            {/* Top-right: Curve Error vs. Data Size M (Bias Floor vs. Naive Epistemic) */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  True Curve Error vs. Naive Uncertainty across <MathFormula tex="M" />
                </span>
              </div>
              <p className="viz-card-desc">
                Naive <MathFormula tex="\sigma_{\mathrm{epi}}" /> (pink) drops to 0 as{' '}
                <MathFormula tex="M \uparrow" />, while true curve error (dark) stalls at the
                irreducible bias floor <MathFormula tex="\delta_\perp" /> (orange).
              </p>
              <div className="viz-plot-host" style={{ minHeight: 110 }}>
                <VarianceScalingPlot
                  scalingCurve={analysis.scalingCurve}
                  currentM={nTrain}
                  showInadequacy
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#c2410c" />
                  Bias <MathFormula tex="\delta_\perp" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-line" style={{ background: '#db2777' }} />
                  Naive <MathFormula tex="\sigma_{\mathrm{epi}}" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-line" style={{ background: '#172b4d' }} />
                  True <MathFormula tex="\sqrt{\delta_\perp^2+\sigma_{\mathrm{epi}}^2}" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Biased Fit vs. True Physics (left) & Structured Residuals (right) */}
          <div className="ws-grid-2 m1-bottom-row">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1. Biased Fit vs. True Physics <MathFormula tex="f_{\mathrm{true}}(t)" />
                </span>
              </div>
              <p className="viz-card-desc">
                Because <MathFormula tex="f_{\mathrm{true}}=f+\delta" /> lies outside{' '}
                <MathFormula tex="\mathcal{M}" />, larger <MathFormula tex="M" /> tightens the pink
                95% curve band around the wrong fit while <MathFormula tex="f_{\mathrm{true}}" />{' '}
                escapes.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={xDomain}
                  bands={[
                    {
                      t: analysis.tGrid,
                      lower: analysis.confLower,
                      upper: analysis.confUpper,
                      color: '#db2777',
                      opacity: 0.34,
                    },
                  ]}
                  curves={[
                    {
                      t: analysis.tGrid,
                      y: analysis.yTrueGrid,
                      color: '#172b4d',
                      width: 1.9,
                      dashed: true,
                    },
                    { t: analysis.tGrid, y: analysis.yFitGrid, color: '#0f766e', width: 2.3 },
                  ]}
                  points={[
                    {
                      t: analysis.tTrain,
                      y: analysis.yTrain,
                      color: '#c2410c',
                      radius: 2.7,
                      opacity: 0.58,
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
                  <LegendSwatch kind="dashed" color="#172b4d" />
                  True <MathFormula tex="f_{\mathrm{true}}" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-line" style={{ background: '#0f766e' }} />
                  Fit <MathFormula tex="\hat{y}" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#db2777' }} />
                  Naive 95% band
                </span>
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  2. Observable Check: Residuals <MathFormula tex="r_m = y_m - f(t_m; \hat{\boldsymbol{\theta}})" />
                </span>
              </div>
              <p className="viz-card-desc">
                In practice <MathFormula tex="f_{\mathrm{true}}" /> is unknown—residuals reveal
                inadequacy because they trace coherent bias <MathFormula tex="\delta_\perp(t)" />{' '}
                instead of random <MathFormula tex="\pm 1.96\sigma" /> noise.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={xDomain}
                  yDomain={[-resLimit, resLimit]}
                  bands={[
                    {
                      t: [xDomain[0], xDomain[1]],
                      lower: [-1.96 * noiseSigma, -1.96 * noiseSigma],
                      upper: [1.96 * noiseSigma, 1.96 * noiseSigma],
                      color: '#0f766e',
                      opacity: 0.12,
                    },
                  ]}
                  curves={[
                    {
                      t: [xDomain[0], xDomain[1]],
                      y: [0, 0],
                      color: '#64748b',
                      width: 1.1,
                      dashed: true,
                    },
                    ...(showTrueBias
                      ? [
                          {
                            t: analysis.tGrid,
                            y: analysis.deltaPerpGrid,
                            color: '#c2410c',
                            width: 2.2,
                          },
                        ]
                      : []),
                  ]}
                  points={[
                    {
                      t: analysis.tTrain,
                      y: analysis.residuals,
                      color: '#dc2626',
                      radius: 3.3,
                      opacity: 0.84,
                    },
                  ]}
                  yLabel="Residual"
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#dc2626' }} />
                  Residuals <MathFormula tex="r_m" />
                </span>
                {showTrueBias ? (
                  <span className="viz-legend-item">
                    <span className="swatch-line" style={{ background: '#c2410c' }} />
                    Bias <MathFormula tex="\delta_\perp(t)" />
                  </span>
                ) : null}
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#0f766e' }} />
                  Expected <MathFormula tex="\pm 1.96\sigma" />
                </span>
              </div>
            </figure>
          </div>
        </div>

        {/* Right Sidebar: Clean Model Selector + Data & Discrepancy Controls */}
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
              setNTrain(40);
              setNoiseSigma(getSourcesSliderConfig('rational').noiseDefault);
              setDiscAmp(getSourcesSliderConfig('rational').discDefault);
              setDiscShape('oscillatory');
              setShowTrueBias(true);
            }}
            selectId="model-select-m1-s3"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>
                Discrepancy (<MathFormula tex="\delta(t)" />) &amp; Data
              </span>
              <button type="button" className="chip-btn" onClick={() => setSeed((s) => s + 1)}>
                Resample
              </button>
            </div>
            <div className="chip-group">
              {(
                [
                  ['oscillatory', 'Oscillatory'],
                  ['smooth-bump', 'Localized Peak'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={discShape === id ? 'chip-btn is-accent' : 'chip-btn'}
                  onClick={() => setDiscShape(id)}
                >
                  {label}
                </button>
              ))}
            </div>
            <label className="slider-row">
              <span>
                Inadequacy <MathFormula tex="A_\delta" />
              </span>
              <input
                type="range"
                min={0}
                max={sliderCfg.discMax}
                step={sliderCfg.discStep}
                value={discAmp}
                onChange={(e) => setDiscAmp(Number(e.target.value))}
              />
              <span className="slider-val">{discAmp.toFixed(sliderCfg.discDecimals)}</span>
            </label>
            <label className="slider-row">
              <span>
                Data size <MathFormula tex="M" />
              </span>
              <input
                type="range"
                min={10}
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
              <span>
                Show bias curve <MathFormula tex="\delta_\perp(t)" />
              </span>
              <input
                type="checkbox"
                checked={showTrueBias}
                onChange={(e) => setShowTrueBias(e.target.checked)}
              />
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
