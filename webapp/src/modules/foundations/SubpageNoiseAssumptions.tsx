import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { NoiseDiagnosticPlot } from '../../components/views/NoiseDiagnosticPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import { computeSourcesAnalysis, getSourcesSliderConfig } from '../../math';
import type { NoiseAssumptionMode } from '../../math';
import type { ModuleOneSharedModelProps } from './SubpageAleatoricEpistemic';

const MODE_META: Readonly<
  Record<NoiseAssumptionMode, { readonly tex: string; readonly copy: ReactNode }>
> = {
  gaussian: {
    tex: '\\epsilon_m \\overset{\\text{i.i.d.}}{\\sim} \\mathcal{N}(0,\\, \\sigma^2) \\qquad (\\text{exact model form, } \\delta = 0)',
    copy: (
      <>
        <strong>Baseline:</strong> Unlike Section 3, the <em>model form is exact</em> (zero-mean
        residuals). Under constant Gaussian noise, one estimated <MathFormula tex="\hat{\sigma}" />{' '}
        gives calibrated 95% bands uniformly across <MathFormula tex="t" />.
      </>
    ),
  },
  heteroscedastic: {
    tex: '\\epsilon_m \\sim \\mathcal{N}\\big(0,\\, \\sigma(t_m)^2\\big), \\qquad \\sigma(t_m) \\text{ grows with } t',
    copy: (
      <>
        <strong>Heteroscedastic Noise:</strong> Residuals still have mean zero, but spread fans out
        with <MathFormula tex="t" />. A constant-<MathFormula tex="\hat{\sigma}" /> band{' '}
        <em>overcovers</em> the quiet left (~100%) and <em>undercovers</em> the noisy right—even
        when overall coverage looks near 95%.
      </>
    ),
  },
  'heavy-tailed': {
    tex: '\\epsilon_m \\sim (1-p)\\,\\mathcal{N}(0,\\sigma^2) + p\\,\\mathcal{N}\\big(0,(4.5\\sigma)^2\\big)',
    copy: (
      <>
        <strong>Heavy-Tailed Outliers:</strong> Rare extreme shocks inflate{' '}
        <MathFormula tex="\hat{\sigma}" />, tug least-squares fits off-center, and send red outliers
        far past Gaussian <MathFormula tex="\pm 1.96\hat{\sigma}" /> tails—motivating robust losses,
        bootstrapping, and conformal prediction.
      </>
    ),
  },
};

const MODE_ORDER: readonly NoiseAssumptionMode[] = ['gaussian', 'heteroscedastic', 'heavy-tailed'];

export function SubpageNoiseAssumptions({
  baseModel,
  paramMode,
  onSelectModel,
  onSetParameterization,
  onResetModelToDefault,
}: ModuleOneSharedModelProps) {
  const sliderCfg = useMemo(() => getSourcesSliderConfig(baseModel.id), [baseModel.id]);
  const [noiseMode, setNoiseMode] = useState<NoiseAssumptionMode>('gaussian');
  const [nTrain, setNTrain] = useState(56);
  const [noiseSigma, setNoiseSigma] = useState<number>(sliderCfg.noiseDefault);
  const [fanRatio, setFanRatio] = useState(4.0);
  const [outlierRate, setOutlierRate] = useState(0.12);
  const [seed, setSeed] = useState(61);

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
        noiseMode,
        fanRatio,
        outlierRate,
        estimateSigmaFromResiduals: true,
        seed,
      }),
    [baseModel, nTrain, noiseSigma, noiseMode, fanRatio, outlierRate, seed],
  );

  const xDomain = baseModel.inputDomain;
  const activeMeta = MODE_META[noiseMode];

  // Separate normal points from |z| > 1.96 tail exceedances for visual clarity
  const normalPts = useMemo(() => {
    const t: number[] = [];
    const y: number[] = [];
    const r: number[] = [];
    analysis.tTrain.forEach((tv, i) => {
      if (!analysis.outlierFlags[i]) {
        t.push(tv);
        y.push(analysis.yTrain[i]!);
        r.push(analysis.residuals[i]!);
      }
    });
    return { t, y, r };
  }, [analysis]);

  const tailPts = useMemo(() => {
    const t: number[] = [];
    const y: number[] = [];
    const r: number[] = [];
    analysis.tTrain.forEach((tv, i) => {
      if (analysis.outlierFlags[i]) {
        t.push(tv);
        y.push(analysis.yTrain[i]!);
        r.push(analysis.residuals[i]!);
      }
    });
    return { t, y, r };
  }, [analysis]);

  const maxRes = Math.max(
    analysis.assumedSigma * 3.1,
    ...analysis.residuals.map((v) => Math.abs(v)),
    ...analysis.trueSigmaGrid.map((s) => s * 2.2),
    0.08,
  );
  const resLimit = maxRes * 1.12;

  const truePredUpper = analysis.yTrueGrid.map((y, i) => y + 1.96 * analysis.trueSigmaGrid[i]!);
  const truePredLower = analysis.yTrueGrid.map((y, i) => y - 1.96 * analysis.trueSigmaGrid[i]!);
  const trueResUpper = analysis.trueSigmaGrid.map((s) => 1.96 * s);
  const trueResLower = analysis.trueSigmaGrid.map((s) => -1.96 * s);

  const advanceMode = () => {
    const idx = MODE_ORDER.indexOf(noiseMode);
    setNoiseMode(MODE_ORDER[(idx + 1) % MODE_ORDER.length]!);
  };

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Noise Model Derivation & Metrics (left) & Diagnostic Plot (right) */}
          <div className="m1-top-row">
            <div className="m1-narrative-card">
              <h2>4 · Broken Noise Assumptions: Heteroscedastic &amp; Heavy-Tailed</h2>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="Noise assumption modes">
                  <button
                    type="button"
                    className={noiseMode === 'gaussian' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setNoiseMode('gaussian')}
                  >
                    1. Gaussian Baseline
                  </button>
                  <button
                    type="button"
                    className={noiseMode === 'heteroscedastic' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setNoiseMode('heteroscedastic')}
                  >
                    2. Heteroscedastic <MathFormula tex="\sigma(t)" />
                  </button>
                  <button
                    type="button"
                    className={noiseMode === 'heavy-tailed' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setNoiseMode('heavy-tailed')}
                  >
                    3. Heavy-Tailed
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={advanceMode}
                    title="Cycle noise assumption regime"
                  >
                    Step →
                  </button>
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeMeta.tex} />
                </div>
                <p className="ws-subtitle">{activeMeta.copy}</p>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">
                    Naive Est. (<MathFormula tex="\hat{\sigma}" />)
                  </span>
                  <span className="metric-value">
                    {analysis.assumedSigma.toFixed(sliderCfg.noiseDecimals)}
                  </span>
                </div>
                {noiseMode === 'heavy-tailed' ? (
                  <>
                    <div className="metric-box">
                      <span className="metric-label">
                        Beyond <MathFormula tex="\pm 1.96\hat{\sigma}" />
                      </span>
                      <span className="metric-value">
                        {Math.round(analysis.outlierFraction * 100)}%
                      </span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">
                        Max <MathFormula tex="|z|" />-Score
                      </span>
                      <span
                        className="metric-value"
                        style={{ color: analysis.maxAbsZ > 3.2 ? '#dc2626' : undefined }}
                      >
                        {analysis.maxAbsZ.toFixed(2)}
                      </span>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="metric-box">
                      <span className="metric-label">Left-Third Cov.</span>
                      <span className="metric-value">
                        {Math.round(analysis.leftCoverage95 * 100)}%
                      </span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">Right-Third Cov.</span>
                      <span
                        className="metric-value"
                        style={{
                          color: analysis.rightCoverage95 < 0.88 ? '#dc2626' : undefined,
                        }}
                      >
                        {Math.round(analysis.rightCoverage95 * 100)}%
                      </span>
                    </div>
                  </>
                )}
                <div className="metric-box">
                  <span className="metric-label">Overall 95% Cov.</span>
                  <span className="metric-value">
                    {Math.round(analysis.predCoverage95 * 100)}%
                  </span>
                </div>
              </div>
            </div>

            {/* Top-right: Tail / Local-Spread Diagnostic */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  {noiseMode === 'heteroscedastic' ? (
                    <>
                      Local Spread <MathFormula tex="|r_m|" /> vs. Constant{' '}
                      <MathFormula tex="\hat{\sigma}" />
                    </>
                  ) : (
                    <>
                      Standardized Residuals <MathFormula tex="z_m = r_m/\hat{\sigma}" /> vs.{' '}
                      <MathFormula tex="\mathcal{N}(0,1)" />
                    </>
                  )}
                </span>
              </div>
              <p className="viz-card-desc">
                {noiseMode === 'heteroscedastic' ? (
                  <>
                    Residual magnitudes <MathFormula tex="|r_m|" /> grow along true{' '}
                    <MathFormula tex="\sigma(t)" /> (orange), while naive OLS assumes one flat{' '}
                    <MathFormula tex="\hat{\sigma}" /> (blue).
                  </>
                ) : noiseMode === 'heavy-tailed' ? (
                  <>
                    Outliers inflate <MathFormula tex="\hat{\sigma}" />, leaving a sharp central
                    peak plus red tail bars past <MathFormula tex="\pm 1.96" /> vs.{' '}
                    <MathFormula tex="\mathcal{N}(0,1)" />.
                  </>
                ) : (
                  <>
                    Under constant Gaussian noise, standardized residuals match the{' '}
                    <MathFormula tex="\mathcal{N}(0,1)" /> bell curve with ~5% beyond{' '}
                    <MathFormula tex="\pm 1.96" />.
                  </>
                )}
              </p>
              <div className="viz-plot-host" style={{ minHeight: 110 }}>
                <NoiseDiagnosticPlot analysis={analysis} noiseMode={noiseMode} xDomain={xDomain} />
              </div>
              <div className="viz-legend">
                {noiseMode === 'heteroscedastic' ? (
                  <>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#db2777' }} />
                      <MathFormula tex="|r_m|" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-line" style={{ background: '#c2410c' }} />
                      True <MathFormula tex="\sigma(t)" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-line is-dashed" style={{ borderColor: '#356ba3' }} />
                      Naive <MathFormula tex="\hat{\sigma}" />
                    </span>
                  </>
                ) : (
                  <>
                    <span className="viz-legend-item">
                      <span className="swatch-band" style={{ background: '#356ba3' }} />
                      Central <MathFormula tex="z_m" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-band" style={{ background: '#dc2626' }} />
                      Tail (<MathFormula tex="|z|>1.96" />)
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-line" style={{ background: '#172b4d' }} />
                      <MathFormula tex="\mathcal{N}(0,1)" />
                    </span>
                  </>
                )}
              </div>
            </figure>
          </div>

          {/* Bottom row: Naive Constant-sigma Band vs. Data (left) & Residual Diagnostic (right) */}
          <div className="ws-grid-2 m1-bottom-row">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1. Naive Constant-<MathFormula tex="\hat{\sigma}" /> 95% Predictive Band vs. Data
                </span>
              </div>
              <p className="viz-card-desc">
                {noiseMode === 'heteroscedastic' ? (
                  <>
                    The flat blue <MathFormula tex="\pm 1.96\hat{\sigma}" /> band is too wide on the
                    quiet left and too narrow on the noisy right vs. true{' '}
                    <MathFormula tex="\pm 1.96\,\sigma(t)" /> (dashed).
                  </>
                ) : noiseMode === 'heavy-tailed' ? (
                  <>
                    Extreme red outliers break far past the blue Gaussian{' '}
                    <MathFormula tex="\pm 1.96\hat{\sigma}" /> band while inflating{' '}
                    <MathFormula tex="\hat{\sigma}" /> for normal points.
                  </>
                ) : (
                  <>
                    With constant Gaussian noise, the blue <MathFormula tex="\pm 1.96\hat{\sigma}" />{' '}
                    prediction band matches the data scatter uniformly (~95% of dots inside).
                  </>
                )}
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={xDomain}
                  bands={[
                    {
                      t: analysis.tGrid,
                      lower: analysis.predLower,
                      upper: analysis.predUpper,
                      color: '#356ba3',
                      opacity: 0.22,
                    },
                  ]}
                  curves={[
                    { t: analysis.tGrid, y: analysis.yFitGrid, color: '#0f766e', width: 2.3 },
                    ...(noiseMode === 'heteroscedastic'
                      ? [
                          {
                            t: analysis.tGrid,
                            y: truePredUpper,
                            color: '#c2410c',
                            width: 1.5,
                            dashed: true,
                          },
                          {
                            t: analysis.tGrid,
                            y: truePredLower,
                            color: '#c2410c',
                            width: 1.5,
                            dashed: true,
                          },
                        ]
                      : []),
                  ]}
                  points={[
                    {
                      t: normalPts.t,
                      y: normalPts.y,
                      color: '#c2410c',
                      radius: 3.1,
                      opacity: 0.8,
                    },
                    ...(tailPts.t.length > 0
                      ? [
                          {
                            t: tailPts.t,
                            y: tailPts.y,
                            color: '#dc2626',
                            radius: 4.3,
                            opacity: 0.96,
                          },
                        ]
                      : []),
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Data
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-line" style={{ background: '#0f766e' }} />
                  Fit <MathFormula tex="\hat{y}" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#356ba3' }} />
                  Naive 95% band
                </span>
                {noiseMode === 'heteroscedastic' ? (
                  <span className="viz-legend-item">
                    <span className="swatch-line is-dashed" style={{ borderColor: '#c2410c' }} />
                    True <MathFormula tex="\pm 1.96\,\sigma(t)" />
                  </span>
                ) : (
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#dc2626' }} />
                    Outside 95%
                  </span>
                )}
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  2. Observable Check: Residuals <MathFormula tex="r_m = y_m - f(t_m; \hat{\boldsymbol{\theta}})" />
                </span>
              </div>
              <p className="viz-card-desc">
                {noiseMode === 'heteroscedastic' ? (
                  <>
                    Residuals stay zero-mean but fan outward in a trumpet along true{' '}
                    <MathFormula tex="\pm 1.96\,\sigma(t)" /> instead of filling the flat band.
                  </>
                ) : noiseMode === 'heavy-tailed' ? (
                  <>
                    Residuals stay zero-mean overall, but sharp red outlier spikes jump far outside
                    the flat Gaussian <MathFormula tex="\pm 1.96\hat{\sigma}" /> envelope.
                  </>
                ) : (
                  <>
                    Zero-mean, uniform scatter inside <MathFormula tex="\pm 1.96\hat{\sigma}" />{' '}
                    confirms constant-variance Gaussian noise across <MathFormula tex="t" />.
                  </>
                )}
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={xDomain}
                  yDomain={[-resLimit, resLimit]}
                  bands={[
                    {
                      t: [xDomain[0], xDomain[1]],
                      lower: [-1.96 * analysis.assumedSigma, -1.96 * analysis.assumedSigma],
                      upper: [1.96 * analysis.assumedSigma, 1.96 * analysis.assumedSigma],
                      color: '#356ba3',
                      opacity: 0.14,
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
                    ...(noiseMode === 'heteroscedastic'
                      ? [
                          {
                            t: analysis.tGrid,
                            y: trueResUpper,
                            color: '#c2410c',
                            width: 1.6,
                            dashed: true,
                          },
                          {
                            t: analysis.tGrid,
                            y: trueResLower,
                            color: '#c2410c',
                            width: 1.6,
                            dashed: true,
                          },
                        ]
                      : []),
                  ]}
                  points={[
                    {
                      t: normalPts.t,
                      y: normalPts.r,
                      color: '#c2410c',
                      radius: 3.1,
                      opacity: 0.8,
                    },
                    ...(tailPts.t.length > 0
                      ? [
                          {
                            t: tailPts.t,
                            y: tailPts.r,
                            color: '#dc2626',
                            radius: 4.3,
                            opacity: 0.96,
                          },
                        ]
                      : []),
                  ]}
                  yLabel="Residual"
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Residuals <MathFormula tex="r_m" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#356ba3' }} />
                  Naive <MathFormula tex="\pm 1.96\hat{\sigma}" />
                </span>
                {noiseMode === 'heteroscedastic' ? (
                  <span className="viz-legend-item">
                    <span className="swatch-line is-dashed" style={{ borderColor: '#c2410c' }} />
                    True <MathFormula tex="\pm 1.96\,\sigma(t)" />
                  </span>
                ) : (
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#dc2626' }} />
                    Outside 95%
                  </span>
                )}
              </div>
            </figure>
          </div>
        </div>

        {/* Right Sidebar: Clean Model Selector + Noise Violation Controls */}
        <aside className="interactive-sidebar">
          <ModelSelectorSidebar
            model={baseModel}
            parameterization={paramMode}
            showParameterization={false}
            onSelectModel={onSelectModel}
            onSetParameterization={onSetParameterization}
            onReset={() => {
              onResetModelToDefault();
              setNoiseMode('gaussian');
              setNTrain(56);
              setNoiseSigma(getSourcesSliderConfig('rational').noiseDefault);
              setFanRatio(4.0);
              setOutlierRate(0.12);
            }}
            selectId="model-select-m1-s4"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Noise Structure</span>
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
                min={16}
                max={120}
                step={4}
                value={nTrain}
                onChange={(e) => setNTrain(Number(e.target.value))}
              />
              <span className="slider-val">{nTrain}</span>
            </label>
            <label className="slider-row">
              <span>
                Base <MathFormula tex="\sigma" />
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
            {noiseMode === 'heteroscedastic' ? (
              <label className="slider-row">
                <span>
                  Ratio <MathFormula tex="\sigma_{\max}/\sigma_{\min}" />
                </span>
                <input
                  type="range"
                  min={1.5}
                  max={6.5}
                  step={0.25}
                  value={fanRatio}
                  onChange={(e) => setFanRatio(Number(e.target.value))}
                />
                <span className="slider-val">{fanRatio.toFixed(1)}×</span>
              </label>
            ) : null}
            {noiseMode === 'heavy-tailed' ? (
              <label className="slider-row">
                <span>
                  Outlier rate <MathFormula tex="p" />
                </span>
                <input
                  type="range"
                  min={0.02}
                  max={0.25}
                  step={0.01}
                  value={outlierRate}
                  onChange={(e) => setOutlierRate(Number(e.target.value))}
                />
                <span className="slider-val">{Math.round(outlierRate * 100)}%</span>
              </label>
            ) : null}
          </div>
        </aside>
      </div>
    </section>
  );
}
