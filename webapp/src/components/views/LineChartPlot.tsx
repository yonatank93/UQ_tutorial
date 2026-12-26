import { useId, useMemo } from 'react';

export interface SimpleLineSeries {
  readonly x: readonly number[];
  readonly y: readonly number[];
  readonly color: string;
  readonly width?: number;
  readonly dashed?: boolean;
  readonly opacity?: number;
}

export interface SimpleScatterSeries {
  readonly x: readonly number[];
  readonly y: readonly number[];
  readonly color: string;
  readonly radius?: number;
  readonly opacity?: number;
}

export interface LineChartPlotProps {
  readonly lines?: readonly SimpleLineSeries[];
  readonly scatters?: readonly SimpleScatterSeries[];
  readonly xDomain?: readonly [number, number];
  readonly yDomain?: readonly [number, number];
  readonly hLines?: readonly { readonly y: number; readonly color: string; readonly dashed?: boolean; readonly label?: string }[];
  readonly vLines?: readonly { readonly x: number; readonly color: string; readonly dashed?: boolean; readonly label?: string }[];
  readonly xSpan?: { readonly start: number; readonly end: number; readonly color: string } | null;
  readonly xLabel?: string;
  readonly yLabel?: string;
  readonly height?: number;
}

const W = 480;
const PAD = { left: 48, right: 16, top: 14, bottom: 36 };

export function LineChartPlot({
  lines,
  scatters,
  xDomain,
  yDomain,
  hLines,
  vLines,
  xSpan,
  xLabel = 'x',
  yLabel = 'y',
  height = 250,
}: LineChartPlotProps) {
  const clipId = useId();
  const PW = W - PAD.left - PAD.right;
  const PH = height - PAD.top - PAD.bottom;

  const [dx, dy] = useMemo(() => {
    let xLo = Infinity;
    let xHi = -Infinity;
    let yLo = Infinity;
    let yHi = -Infinity;
    const add = (xv: number, yv: number) => {
      if (Number.isFinite(xv)) {
        if (xv < xLo) xLo = xv;
        if (xv > xHi) xHi = xv;
      }
      if (Number.isFinite(yv)) {
        if (yv < yLo) yLo = yv;
        if (yv > yHi) yHi = yv;
      }
    };
    lines?.forEach((s) => s.x.forEach((xv, i) => add(xv, s.y[i]!)));
    scatters?.forEach((s) => s.x.forEach((xv, i) => add(xv, s.y[i]!)));
    const fx: [number, number] = xDomain
      ? [xDomain[0], xDomain[1]]
      : Number.isFinite(xLo) && xHi > xLo
        ? [xLo, xHi]
        : [0, 1];
    const fy: [number, number] = yDomain
      ? [yDomain[0], yDomain[1]]
      : Number.isFinite(yLo) && yHi > yLo
        ? [yLo - 0.06 * (yHi - yLo), yHi + 0.08 * (yHi - yLo)]
        : [0, 1];
    return [fx, fy] as const;
  }, [lines, scatters, xDomain, yDomain]);

  const toX = (v: number) => PAD.left + ((v - dx[0]) / Math.max(dx[1] - dx[0], 1e-9)) * PW;
  const toY = (v: number) => PAD.top + PH - ((v - dy[0]) / Math.max(dy[1] - dy[0], 1e-9)) * PH;

  const xTicks = Array.from({ length: 5 }, (_, i) => dx[0] + ((dx[1] - dx[0]) * i) / 4);
  const yTicks = Array.from({ length: 5 }, (_, i) => dy[0] + ((dy[1] - dy[0]) * i) / 4);

  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="viz-svg">
      <defs>
        <clipPath id={clipId}>
          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
        </clipPath>
      </defs>

      <g stroke="#e2e8f0" strokeWidth={0.8}>
        {xTicks.map((x, i) => (
          <line key={i} x1={toX(x)} y1={PAD.top} x2={toX(x)} y2={PAD.top + PH} />
        ))}
        {yTicks.map((y, i) => (
          <line key={i} x1={PAD.left} y1={toY(y)} x2={PAD.left + PW} y2={toY(y)} />
        ))}
      </g>

      <g clipPath={`url(#${clipId})`}>
        {xSpan ? (
          <rect
            x={toX(xSpan.start)}
            y={PAD.top}
            width={Math.max(0, toX(xSpan.end) - toX(xSpan.start))}
            height={PH}
            fill={xSpan.color}
            fillOpacity={0.14}
          />
        ) : null}

        {hLines?.map((hl, i) => (
          <g key={i}>
            <line
              x1={PAD.left}
              y1={toY(hl.y)}
              x2={PAD.left + PW}
              y2={toY(hl.y)}
              stroke={hl.color}
              strokeWidth={1.4}
              strokeDasharray={hl.dashed ? '5 4' : undefined}
            />
            {hl.label ? (
              <text x={PAD.left + PW - 6} y={toY(hl.y) - 4} textAnchor="end" fontSize={9.5} fontWeight={650} fill={hl.color}>
                {hl.label}
              </text>
            ) : null}
          </g>
        ))}

        {vLines?.map((vl, i) => (
          <g key={i}>
            <line
              x1={toX(vl.x)}
              y1={PAD.top}
              x2={toX(vl.x)}
              y2={PAD.top + PH}
              stroke={vl.color}
              strokeWidth={1.5}
              strokeDasharray={vl.dashed ? '4 3' : undefined}
            />
            {vl.label ? (
              <text x={toX(vl.x) + 4} y={PAD.top + 13} fontSize={9.5} fontWeight={650} fill={vl.color}>
                {vl.label}
              </text>
            ) : null}
          </g>
        ))}

        {scatters?.map((sc, si) => (
          <g key={si} fill={sc.color} fillOpacity={sc.opacity ?? 0.65}>
            {sc.x.map((xv, i) => {
              const yv = sc.y[i]!;
              if (!Number.isFinite(xv) || !Number.isFinite(yv)) return null;
              return <circle key={i} cx={toX(xv)} cy={toY(yv)} r={sc.radius ?? 2.8} />;
            })}
          </g>
        ))}

        {lines?.map((ln, li) => {
          let d = '';
          let started = false;
          for (let i = 0; i < ln.x.length; i += 1) {
            const xv = ln.x[i]!;
            const yv = ln.y[i]!;
            if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
              started = false;
              continue;
            }
            d += `${started ? 'L' : 'M'} ${toX(xv).toFixed(1)} ${toY(yv).toFixed(1)} `;
            started = true;
          }
          return (
            <path
              key={li}
              d={d}
              fill="none"
              stroke={ln.color}
              strokeWidth={ln.width ?? 2.1}
              strokeOpacity={ln.opacity ?? 1}
              strokeDasharray={ln.dashed ? '5 4' : undefined}
            />
          );
        })}
      </g>

      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
      {xTicks.map((v, i) => (
        <text key={i} x={toX(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize={9.5} fill="#334155">
          {Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2)}
        </text>
      ))}
      {yTicks.map((v, i) => (
        <text key={i} x={PAD.left - 6} y={toY(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#334155">
          {Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2)}
        </text>
      ))}
      <text x={PAD.left + PW / 2} y={height - 4} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#172b4d">
        {xLabel}
      </text>
      <text
        x={13}
        y={PAD.top + PH / 2}
        textAnchor="middle"
        fontSize={10.5}
        fontWeight={600}
        fill="#172b4d"
        transform={`rotate(-90 13 ${PAD.top + PH / 2})`}
      >
        {yLabel}
      </text>
    </svg>
  );
}
