import type { NoiseAssumptionMode, SourcesAnalysisResult } from '../../math';

export interface NoiseDiagnosticPlotProps {
  readonly analysis: SourcesAnalysisResult;
  readonly noiseMode: NoiseAssumptionMode;
  readonly xDomain: readonly [number, number];
}

const W = 480;
const H = 260;
const PAD = { left: 50, right: 16, top: 14, bottom: 36 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function NoiseDiagnosticPlot({
  analysis,
  noiseMode,
  xDomain,
}: NoiseDiagnosticPlotProps) {
  if (noiseMode === 'heteroscedastic') {
    // Plot |r_m| vs. t alongside true local sigma(t) and naive constant sigma_hat
    const absRes = analysis.residuals.map((r) => Math.abs(r));
    const maxY = Math.max(
      analysis.assumedSigma * 2.2,
      ...analysis.trueSigmaGrid.map((s) => s * 2.1),
      ...absRes,
      0.05,
    ) * 1.1;

    const toX = (t: number) => PAD.left + ((t - xDomain[0]) / Math.max(xDomain[1] - xDomain[0], 1e-9)) * PW;
    const toY = (v: number) => PAD.top + PH - (v / Math.max(maxY, 1e-6)) * PH;

    const trueSigPath = analysis.tGrid
      .map((t, i) => `${i === 0 ? 'M' : 'L'} ${toX(t).toFixed(1)} ${toY(analysis.trueSigmaGrid[i]!).toFixed(1)}`)
      .join(' ');
    const xTicks = Array.from({ length: 5 }, (_, i) => xDomain[0] + ((xDomain[1] - xDomain[0]) * i) / 4);
    const yTicks = Array.from({ length: 4 }, (_, i) => (maxY * i) / 3);

    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="viz-svg">
        <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="#ffffff" />
        {yTicks.map((v, i) => (
          <line key={`hy-${i}`} x1={PAD.left} y1={toY(v)} x2={PAD.left + PW} y2={toY(v)} stroke="#e2e8f0" strokeWidth={0.8} />
        ))}

        {/* Constant assumed sigma_hat */}
        <line
          x1={PAD.left}
          y1={toY(analysis.assumedSigma)}
          x2={PAD.left + PW}
          y2={toY(analysis.assumedSigma)}
          stroke="#356ba3"
          strokeWidth={2}
          strokeDasharray="6 4"
        />
        {/* True varying sigma(t) */}
        <path d={trueSigPath} fill="none" stroke="#c2410c" strokeWidth={2.3} />

        {/* |r_m| points */}
        {analysis.tTrain.map((t, i) => (
          <circle
            key={`ar-${i}`}
            cx={toX(t)}
            cy={toY(absRes[i]!)}
            r={3.2}
            fill="#db2777"
            fillOpacity={0.72}
            stroke="#ffffff"
            strokeWidth={0.6}
          />
        ))}

        <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
        {xTicks.map((v, i) => (
          <text key={`hx-${i}`} x={toX(v)} y={PAD.top + PH + 15} textAnchor="middle" fontSize={10} fill="#334155">
            {v.toFixed(1)}
          </text>
        ))}
        {yTicks.map((v, i) => (
          <text key={`hyv-${i}`} x={PAD.left - 7} y={toY(v) + 3.5} textAnchor="end" fontSize={10} fill="#334155">
            {maxY >= 0.5 ? v.toFixed(2) : v.toFixed(3)}
          </text>
        ))}
        <text
          x={PAD.left + PW / 2}
          y={H - 4}
          textAnchor="middle"
          fontSize={13}
          fontWeight={600}
          fill="#172b4d"
          fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif'
          fontStyle="italic"
        >
          t
        </text>
        <text
          x={14}
          y={PAD.top + PH / 2}
          textAnchor="middle"
          fontSize={11.5}
          fontWeight={600}
          fill="#172b4d"
          transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
        >
          Local Spread |r|
        </text>
      </svg>
    );
  }

  // Standardized residual histogram z_m = r_m / sigma_hat vs. standard Normal N(0, 1) bell curve
  const zMin = -4.2;
  const zMax = 4.2;
  const bins = analysis.histogramBins;
  const maxDens = Math.max(0.46, ...bins.map((b) => b.density)) * 1.12;

  const toX = (z: number) => PAD.left + ((z - zMin) / (zMax - zMin)) * PW;
  const toY = (d: number) => PAD.top + PH - (d / maxDens) * PH;

  const normPts = Array.from({ length: 85 }, (_, i) => {
    const z = zMin + ((zMax - zMin) * i) / 84;
    const dens = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
    return `${i === 0 ? 'M' : 'L'} ${toX(z).toFixed(1)} ${toY(dens).toFixed(1)}`;
  }).join(' ');

  const xTicks = [-4, -2, 0, 2, 4];
  const yTicks = [0, 0.2, 0.4];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="viz-svg">
      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="#ffffff" />
      {yTicks.map((v, i) => (
        <line key={`ny-${i}`} x1={PAD.left} y1={toY(v)} x2={PAD.left + PW} y2={toY(v)} stroke="#e2e8f0" strokeWidth={0.8} />
      ))}

      {/* Histogram bars (red for tail bins |z| > 1.96, teal-blue for central bins) */}
      {bins.map((b, i) => {
        const x0 = toX(b.lo) + 1;
        const x1 = toX(b.hi) - 1;
        const y0 = toY(b.density);
        const h = Math.max(0, PAD.top + PH - y0);
        return (
          <rect
            key={`bar-${i}`}
            x={x0}
            y={y0}
            width={Math.max(1, x1 - x0)}
            height={h}
            fill={b.isTail ? '#dc2626' : '#356ba3'}
            fillOpacity={b.isTail ? 0.55 : 0.35}
            stroke={b.isTail ? '#dc2626' : '#356ba3'}
            strokeWidth={0.9}
          />
        );
      })}

      {/* +-1.96 Gaussian 95% cutoff lines */}
      {[-1.96, 1.96].map((z) => (
        <line
          key={`cut-${z}`}
          x1={toX(z)}
          y1={PAD.top}
          x2={toX(z)}
          y2={PAD.top + PH}
          stroke="#dc2626"
          strokeWidth={1.2}
          strokeDasharray="4 3"
          strokeOpacity={0.75}
        />
      ))}

      {/* Standard Normal N(0, 1) reference curve */}
      <path d={normPts} fill="none" stroke="#172b4d" strokeWidth={2.2} />

      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
      {xTicks.map((z) => (
        <text key={`zx-${z}`} x={toX(z)} y={PAD.top + PH + 15} textAnchor="middle" fontSize={10} fill="#334155">
          {z}
        </text>
      ))}
      {yTicks.map((v) => (
        <text key={`zy-${v}`} x={PAD.left - 7} y={toY(v) + 3.5} textAnchor="end" fontSize={10} fill="#334155">
          {v.toFixed(1)}
        </text>
      ))}
      <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize={12.5} fontWeight={600} fill="#172b4d">
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>Standardized residual </tspan>
        <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
          z
        </tspan>
      </text>
      <text
        x={14}
        y={PAD.top + PH / 2}
        textAnchor="middle"
        fontSize={11.5}
        fontWeight={600}
        fill="#172b4d"
        transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
      >
        Density
      </text>
    </svg>
  );
}
