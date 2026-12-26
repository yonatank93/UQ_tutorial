export interface FimWidthComparePlotProps {
  readonly paramLabels: readonly [string, string];
  readonly conditionalStd: readonly [number, number];
  readonly marginalStd: readonly [number, number];
  readonly principalStd: readonly [number, number];
  readonly isSingular: boolean;
}

const W = 480;
const H = 220;
const PAD = { left: 102, right: 56, top: 14, bottom: 32 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

function formatVal(v: number): string {
  if (!Number.isFinite(v)) return '∞';
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

export function FimWidthComparePlot({
  paramLabels,
  conditionalStd,
  marginalStd,
  principalStd,
  isSingular,
}: FimWidthComparePlotProps) {
  const finiteVals = [
    conditionalStd[0],
    conditionalStd[1],
    marginalStd[0],
    marginalStd[1],
    principalStd[0],
    principalStd[1],
  ].filter((v) => Number.isFinite(v) && v >= 0);

  const rawMax = finiteVals.length > 0 ? Math.max(...finiteVals) : 1;
  const xMax = Math.max(0.05, rawMax * 1.15);

  const toX = (v: number) => {
    if (!Number.isFinite(v)) return PAD.left + PW;
    return PAD.left + (Math.min(v, xMax) / xMax) * PW;
  };

  const rows: readonly {
    readonly group: string;
    readonly bars: readonly { readonly value: number; readonly color: string; readonly tag: string }[];
  }[] = [
    {
      group: paramLabels[0],
      bars: [
        { value: conditionalStd[0], color: '#8b5cf6', tag: 'cond.' },
        { value: marginalStd[0], color: '#d97706', tag: 'marg.' },
      ],
    },
    {
      group: paramLabels[1],
      bars: [
        { value: conditionalStd[1], color: '#8b5cf6', tag: 'cond.' },
        { value: marginalStd[1], color: '#d97706', tag: 'marg.' },
      ],
    },
    {
      group: 'Principal',
      bars: [
        { value: principalStd[0], color: '#0f172a', tag: 'stiff v₁' },
        { value: principalStd[1], color: '#2563eb', tag: 'sloppy v₂' },
      ],
    },
  ];

  const groupH = PH / rows.length;
  const barH = 14;
  const barGap = 5;
  const xTicks = Array.from({ length: 4 }, (_, i) => (xMax * i) / 3);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="viz-svg">
      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="#ffffff" />

      {xTicks.map((v, i) => (
        <line
          key={`xg-${i}`}
          x1={toX(v)}
          y1={PAD.top}
          x2={toX(v)}
          y2={PAD.top + PH}
          stroke="#e2e8f0"
          strokeWidth={0.85}
        />
      ))}

      {/* Subtle separator before Principal axes row */}
      <line
        x1={PAD.left}
        y1={PAD.top + 2 * groupH}
        x2={PAD.left + PW}
        y2={PAD.top + 2 * groupH}
        stroke="#cbd5e1"
        strokeWidth={1}
        strokeDasharray="4 3"
      />

      {rows.map((row, rIdx) => {
        const yCenter = PAD.top + (rIdx + 0.5) * groupH;
        const yTopBar = yCenter - barH - barGap / 2;
        return (
          <g key={row.group}>
            <text
              x={PAD.left - 10}
              y={yCenter + 4}
              textAnchor="end"
              fontSize={12}
              fontWeight={650}
              fill="#172b4d"
              fontFamily={
                rIdx < 2
                  ? '"KaTeX_Math", "Times New Roman", Georgia, serif'
                  : 'inherit'
              }
            >
              {row.group}
            </text>

            {row.bars.map((bar, bIdx) => {
              const by = yTopBar + bIdx * (barH + barGap);
              const bw = Math.max(2, toX(bar.value) - PAD.left);
              const inf = !Number.isFinite(bar.value) || (isSingular && bIdx === 1);
              return (
                <g key={bar.tag}>
                  <rect
                    x={PAD.left}
                    y={by}
                    width={bw}
                    height={barH}
                    rx={3}
                    fill={bar.color}
                    fillOpacity={inf ? 0.25 : 0.85}
                    stroke={bar.color}
                    strokeWidth={inf ? 1.3 : 0}
                    strokeDasharray={inf ? '4 3' : undefined}
                  />
                  <text
                    x={PAD.left + bw + 6}
                    y={by + barH - 3}
                    fontSize={10.2}
                    fontWeight={650}
                    fill="#334155"
                    fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                  >
                    {formatVal(bar.value)}
                  </text>
                </g>
              );
            })}
          </g>
        );
      })}

      <rect
        x={PAD.left}
        y={PAD.top}
        width={PW}
        height={PH}
        fill="none"
        stroke="#94a3b8"
        strokeWidth={1}
      />

      {xTicks.map((v, i) => (
        <text
          key={`xt-${i}`}
          x={toX(v)}
          y={PAD.top + PH + 14}
          textAnchor="middle"
          fontSize={9.5}
          fill="#334155"
        >
          {formatVal(v)}
        </text>
      ))}

      <text
        x={PAD.left + PW / 2}
        y={H - 4}
        textAnchor="middle"
        fontSize={11.5}
        fontWeight={600}
        fill="#172b4d"
      >
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>Local </tspan>
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>1</tspan>
        <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
          σ
        </tspan>
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>
          {' '}
          Parameter Standard Deviation
        </tspan>
      </text>
    </svg>
  );
}
