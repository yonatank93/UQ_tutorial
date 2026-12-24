import { useMemo } from 'react';

export interface HistogramPlotProps {
  readonly values: readonly number[];
  readonly color?: string;
  readonly bins?: number;
  readonly vLines?: readonly { readonly x: number; readonly color: string; readonly dashed?: boolean; readonly label?: string }[];
  readonly xLabel?: string;
  readonly xDomain?: readonly [number, number];
}

const W = 400;
const H = 220;
const PAD = { left: 42, right: 14, top: 14, bottom: 34 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function HistogramPlot({
  values,
  color = '#356ba3',
  bins = 18,
  vLines,
  xLabel = 'Value',
  xDomain,
}: HistogramPlotProps) {
  const { counts, lo, hi, maxCount } = useMemo(() => {
    const finite = values.filter((v) => Number.isFinite(v));
    if (finite.length === 0) {
      return { counts: new Array<number>(bins).fill(0), lo: 0, hi: 1, maxCount: 1 };
    }
    const minV = xDomain ? xDomain[0] : Math.min(...finite);
    const maxV = xDomain ? xDomain[1] : Math.max(...finite);
    const span = Math.max(maxV - minV, 1e-6);
    const c = new Array<number>(bins).fill(0);
    for (const v of finite) {
      const idx = Math.min(bins - 1, Math.max(0, Math.floor(((v - minV) / span) * bins)));
      c[idx] = c[idx]! + 1;
    }
    return { counts: c, lo: minV, hi: maxV, maxCount: Math.max(1, ...c) };
  }, [values, bins, xDomain]);

  const toX = (v: number) => PAD.left + ((v - lo) / Math.max(hi - lo, 1e-9)) * PW;
  const barW = PW / bins;
  const xTicks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="viz-svg">
      <g>
        {counts.map((cnt, i) => {
          const bh = (cnt / maxCount) * PH;
          return (
            <rect
              key={i}
              x={PAD.left + i * barW + 0.6}
              y={PAD.top + PH - bh}
              width={Math.max(1, barW - 1.2)}
              height={bh}
              fill={color}
              fillOpacity={0.72}
              rx={1}
            />
          );
        })}
        {vLines?.map((vl, i) => (
          <g key={i}>
            <line
              x1={toX(vl.x)}
              y1={PAD.top}
              x2={toX(vl.x)}
              y2={PAD.top + PH}
              stroke={vl.color}
              strokeWidth={1.8}
              strokeDasharray={vl.dashed ? '4 3' : undefined}
            />
            {vl.label ? (
              <text x={toX(vl.x) + 4} y={PAD.top + 13 + i * 12} fontSize={9.5} fontWeight={700} fill={vl.color}>
                {vl.label}
              </text>
            ) : null}
          </g>
        ))}
      </g>
      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
      {xTicks.map((v, i) => (
        <text key={i} x={toX(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize={9.5} fill="#334155">
          {v.toFixed(2)}
        </text>
      ))}
      <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#172b4d">
        {xLabel}
      </text>
    </svg>
  );
}
