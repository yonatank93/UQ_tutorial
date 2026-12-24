import { useEffect, useMemo, useRef } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { Line } from '@react-three/drei/core/Line';
import { OrbitControls } from '@react-three/drei/core/OrbitControls';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import type { ManifoldMeshData } from '../../math';
import { BillboardLabel } from './BillboardLabel';
import type { MathAxisSpec } from './BillboardLabel';

export interface AxisLabelConfig {
  readonly text: string;
  readonly mathAxis?: MathAxisSpec;
}

export interface ColoredPoint3D {
  readonly point: readonly [number, number, number];
  readonly connectorTo?: readonly [number, number, number];
  readonly color: string;
  readonly connectorColor?: string;
}

export interface ContourCurve3D {
  readonly points: readonly (readonly [number, number, number])[];
  readonly color: string;
  readonly dashed?: boolean;
  readonly width?: number;
}

export interface SphereSpec3D {
  readonly radius: number;
  readonly color: string;
  readonly opacity: number;
}

export interface Manifold3DViewProps {
  readonly mesh: ManifoldMeshData;
  readonly surfaceColor?: string;
  /** Highlighted anchor on the manifold (e.g. best-fit projection f(theta_hat)) */
  readonly manifoldAnchor: readonly [number, number, number];
  /** Optional off-manifold point (e.g. observed data y) with residual dashed connector */
  readonly offManifoldAnchor?: readonly [number, number, number] | null;
  /** Optional translucent spheres centered at offManifoldAnchor (or manifoldAnchor) */
  readonly spheres?: readonly SphereSpec3D[];
  /** Exact nonlinear 3-D contour curves lying on the manifold */
  readonly contourCurves?: readonly ContourCurve3D[];
  /** Primary 3-D sample point cloud */
  readonly coloredPoints?: readonly ColoredPoint3D[];
  /** Secondary 3-D sample cloud (e.g. blue projected samples on M_data or future-noise dots off M_pred) */
  readonly secondaryPoints?: readonly ColoredPoint3D[];
  readonly showConnectors?: boolean;
  readonly dimNonEssential?: boolean;
  /** Optional 3-axis labels in math coordinates (y1, y2, y3); defaults to y₁, y₂, y₃ */
  readonly axisLabels?: readonly [AxisLabelConfig, AxisLabelConfig, AxisLabelConfig];
  /**
   * Camera only resets to default framing when this key changes (e.g. model switch or manual Reset).
   * Changing noise, sample count, or overlays preserves the user's current orbit & zoom.
   */
  readonly cameraResetKey?: string;
  /**
   * When true, coordinate axes, floor grid, and marker scale also stay locked across updates
   * until `cameraResetKey` changes — letting a whitened manifold visibly shrink/expand around
   * a fixed-size unit 1σ sphere as noise σ changes.
   */
  readonly lockFrameToResetKey?: boolean;
}

const DEFAULT_AXIS_LABELS: readonly [AxisLabelConfig, AxisLabelConfig, AxisLabelConfig] = [
  { text: 'y₁', mathAxis: { base: 'y', sub: '1' } },
  { text: 'y₂', mathAxis: { base: 'y', sub: '2' } },
  { text: 'y₃', mathAxis: { base: 'y', sub: '3' } },
];

function formatAxisTick(value: number, span: number): string {
  const cleaned = Math.abs(value) < 1e-9 ? 0 : value;
  if (span >= 10) return cleaned.toFixed(0);
  if (span >= 1) return cleaned.toFixed(1);
  return cleaned.toFixed(2);
}

/** Proper rigid SO(3) rotation mapping (y1, y2, y3) -> (y1, y3, -y2) matching Model Manifold Lab */
function toScene(p: readonly [number, number, number]): [number, number, number] {
  return [p[0], p[2], -p[1]];
}

interface CameraRigProps {
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly radius: number;
  readonly resetKey: string;
}

function CameraRig({ cx, cy, cz, radius, resetKey }: CameraRigProps) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const lastResetKeyRef = useRef<string | null>(null);
  const { camera } = useThree();

  // Keep clipping planes scaled to scene extent without touching orbit position
  useEffect(() => {
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.near = Math.max(1e-3, radius * 0.008);
      camera.far = Math.max(300, radius * 60);
      camera.updateProjectionMatrix();
    }
  }, [camera, radius]);

  // Only reposition camera & target on initial mount or explicit resetKey change
  useEffect(() => {
    if (lastResetKeyRef.current === resetKey) return;
    lastResetKeyRef.current = resetKey;
    const dist = Math.max(radius * 2.85, 1.2);
    camera.position.set(cx + dist * 0.7, cy + dist * 0.56, cz + dist * 0.84);
    if (controlsRef.current) {
      controlsRef.current.target.set(cx, cy, cz);
      controlsRef.current.update();
    } else {
      camera.lookAt(cx, cy, cz);
    }
  }, [camera, cx, cy, cz, radius, resetKey]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
    />
  );
}

function ManifoldScene({
  mesh,
  surfaceColor = '#0f766e',
  manifoldAnchor,
  offManifoldAnchor,
  spheres,
  contourCurves,
  coloredPoints,
  secondaryPoints,
  showConnectors = true,
  dimNonEssential = false,
  axisLabels = DEFAULT_AXIS_LABELS,
  cameraResetKey = 'default',
  lockFrameToResetKey = false,
}: Manifold3DViewProps) {
  // Always keep BufferGeometry live with the current mesh (e.g., whitened M_data scaling with 1/sigma)
  const { geometry, liveBounds } = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const pos = new Float32Array(mesh.positions.length);
    const nrm = new Float32Array(mesh.normals.length);

    let y1Min = Infinity;
    let y1Max = -Infinity;
    let y2Min = Infinity;
    let y2Max = -Infinity;
    let y3Min = Infinity;
    let y3Max = -Infinity;

    const considerMath = (p: readonly [number, number, number]) => {
      if (p[0] < y1Min) y1Min = p[0];
      if (p[0] > y1Max) y1Max = p[0];
      if (p[1] < y2Min) y2Min = p[1];
      if (p[1] > y2Max) y2Max = p[1];
      if (p[2] < y3Min) y3Min = p[2];
      if (p[2] > y3Max) y3Max = p[2];
    };

    for (let i = 0; i < mesh.positions.length; i += 3) {
      const mp: readonly [number, number, number] = [
        mesh.positions[i]!,
        mesh.positions[i + 1]!,
        mesh.positions[i + 2]!,
      ];
      considerMath(mp);
      const sp = toScene(mp);
      pos[i] = sp[0];
      pos[i + 1] = sp[1];
      pos[i + 2] = sp[2];

      const sn = toScene([mesh.normals[i]!, mesh.normals[i + 1]!, mesh.normals[i + 2]!]);
      nrm[i] = sn[0];
      nrm[i + 1] = sn[1];
      nrm[i + 2] = sn[2];
    }

    considerMath(manifoldAnchor);
    if (offManifoldAnchor) {
      considerMath(offManifoldAnchor);
    }

    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    geom.setIndex(new THREE.BufferAttribute(mesh.indices, 1));

    return {
      geometry: geom,
      liveBounds: { y1Min, y1Max, y2Min, y2Max, y3Min, y3Max },
    };
  }, [mesh, manifoldAnchor, offManifoldAnchor]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  // Freeze axis frame & scale across sigma changes when lockFrameToResetKey is enabled
  const lockedFrameRef = useRef<{
    key: string;
    bounds: typeof liveBounds;
  } | null>(null);
  if (!lockFrameToResetKey || lockedFrameRef.current?.key !== cameraResetKey) {
    lockedFrameRef.current = { key: cameraResetKey, bounds: liveBounds };
  }
  const activeBounds = lockedFrameRef.current.bounds;

  const { center, radius, frame } = useMemo(() => {
    const { y1Min, y1Max, y2Min, y2Max, y3Min, y3Max } = activeBounds;
    const rawSpan = Math.max(y1Max - y1Min, y2Max - y2Min, y3Max - y3Min, 0.4);
    const padAxis = (lo: number, hi: number): [number, number] => {
      let a = lo >= -0.04 * rawSpan && lo <= 0.35 * rawSpan ? 0 : lo - 0.1 * rawSpan;
      let b = hi + 0.12 * rawSpan;
      const minSpan = 0.42 * rawSpan;
      if (b - a < minSpan) {
        const extra = 0.5 * (minSpan - (b - a));
        a = a === 0 ? 0 : a - extra;
        b += a === 0 ? 2 * extra : extra;
      }
      return [a, b];
    };

    const [a1Min, a1Max] = padAxis(y1Min, y1Max);
    const [a2Min, a2Max] = padAxis(y2Min, y2Max);
    const [a3Min, a3Max] = padAxis(y3Min, y3Max);

    const span1 = a1Max - a1Min;
    const span2 = a2Max - a2Min;
    const span3 = a3Max - a3Min;
    const maxSpan = Math.max(span1, span2, span3);

    const originS = toScene([a1Min, a2Min, a3Min]);
    const end1S = toScene([a1Max, a2Min, a3Min]);
    const end2S = toScene([a1Min, a2Max, a3Min]);
    const end3S = toScene([a1Min, a2Min, a3Max]);

    const gridSteps = 4;
    const floorGrid: Array<readonly [[number, number, number], [number, number, number]]> = [];
    for (let k = 1; k <= gridSteps; k += 1) {
      const f = k / gridSteps;
      const g1 = a1Min + f * span1;
      const g2 = a2Min + f * span2;
      floorGrid.push([toScene([g1, a2Min, a3Min]), toScene([g1, a2Max, a3Min])]);
      floorGrid.push([toScene([a1Min, g2, a3Min]), toScene([a1Max, g2, a3Min])]);
    }

    const cScene = toScene([
      0.5 * (a1Min + a1Max),
      0.5 * (a2Min + a2Max),
      0.5 * (a3Min + a3Max),
    ]);
    const r = Math.max(0.42, 0.56 * Math.hypot(span1, span2, span3));
    const labelPad = maxSpan * 0.19;
    const tickDrop = maxSpan * 0.14;

    return {
      center: cScene as readonly [number, number, number],
      radius: r,
      frame: {
        originS,
        end1S,
        end2S,
        end3S,
        floorGrid,
        a1Max,
        a2Max,
        a3Max,
        maxSpan,
        label1Pos: toScene([a1Max + labelPad, a2Min, a3Min]),
        label2Pos: toScene([a1Min, a2Max + labelPad, a3Min]),
        label3Pos: toScene([a1Min, a2Min, a3Max + labelPad]),
        tickOriginPos: [
          originS[0] - tickDrop * 0.7,
          originS[1] - tickDrop * 0.7,
          originS[2] + tickDrop * 0.7,
        ] as readonly [number, number, number],
        tick1Pos: [
          end1S[0] - span1 * 0.05,
          end1S[1] - tickDrop,
          end1S[2] + tickDrop * 0.35,
        ] as readonly [number, number, number],
        tick2Pos: [
          end2S[0] - tickDrop * 0.9,
          end2S[1] - tickDrop * 0.65,
          end2S[2] + span2 * 0.05,
        ] as readonly [number, number, number],
        tick3Pos: [
          end3S[0] - tickDrop * 1.05,
          end3S[1] - span3 * 0.04,
          end3S[2],
        ] as readonly [number, number, number],
        isZeroOrigin: a1Min === 0 && a2Min === 0 && a3Min === 0,
      },
    };
  }, [activeBounds]);

  const optPt = toScene(manifoldAnchor);
  const offPt = offManifoldAnchor ? toScene(offManifoldAnchor) : null;
  const sphereCenter = offPt ?? optPt;
  const minSphereR = spheres?.length ? Math.min(...spheres.map((s) => s.radius)) : null;
  const ptScale =
    minSphereR !== null
      ? Math.max(0.022, Math.min(radius * 0.024, minSphereR * 0.19))
      : Math.max(0.022, radius * 0.032);
  const arrowR = Math.max(0.016, radius * 0.03);
  const arrowH = arrowR * 2.9;
  const axisLabelH = radius * 0.19;
  const tickLabelH = radius * 0.12;

  return (
    <>
      <color attach="background" args={['#ffffff']} />
      <CameraRig
        cx={center[0]}
        cy={center[1]}
        cz={center[2]}
        radius={radius}
        resetKey={cameraResetKey}
      />
      <ambientLight intensity={0.82} />
      <directionalLight
        position={[center[0] + radius * 2.2, center[1] + radius * 3, center[2] + radius * 2]}
        intensity={0.85}
      />
      <directionalLight
        position={[center[0] - radius * 2, center[1] - radius, center[2] - radius * 2]}
        intensity={0.38}
      />

      {/* Subtle floor grid on bottom plane */}
      {frame.floorGrid.map((seg, i) => (
        <Line key={`grid-${i}`} points={[seg[0], seg[1]]} color="#dde4ee" lineWidth={0.85} />
      ))}

      {/* High-contrast 3-D coordinate axes + directional arrowheads */}
      <Line points={[frame.originS, frame.end1S]} color="#334155" lineWidth={2.0} />
      <Line points={[frame.originS, frame.end2S]} color="#334155" lineWidth={2.0} />
      <Line points={[frame.originS, frame.end3S]} color="#334155" lineWidth={2.0} />

      <mesh position={frame.end1S} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[arrowR, arrowH, 12]} />
        <meshBasicMaterial color="#334155" />
      </mesh>
      <mesh position={frame.end2S} rotation={[-Math.PI / 2, 0, 0]}>
        <coneGeometry args={[arrowR, arrowH, 12]} />
        <meshBasicMaterial color="#334155" />
      </mesh>
      <mesh position={frame.end3S}>
        <coneGeometry args={[arrowR, arrowH, 12]} />
        <meshBasicMaterial color="#334155" />
      </mesh>

      {/* High-visibility WebGL billboard axis badges (never clipped or occluded) */}
      <BillboardLabel
        position={frame.label1Pos}
        text={axisLabels[0].text}
        mathAxis={axisLabels[0].mathAxis}
        variant="axis"
        worldHeight={axisLabelH}
      />
      <BillboardLabel
        position={frame.label2Pos}
        text={axisLabels[1].text}
        mathAxis={axisLabels[1].mathAxis}
        variant="axis"
        worldHeight={axisLabelH}
      />
      <BillboardLabel
        position={frame.label3Pos}
        text={axisLabels[2].text}
        mathAxis={axisLabels[2].mathAxis}
        variant="axis"
        worldHeight={axisLabelH}
      />

      {/* Clean scale tick anchors */}
      {frame.isZeroOrigin ? (
        <BillboardLabel
          position={frame.tickOriginPos}
          text="0"
          variant="tick"
          worldHeight={tickLabelH}
        />
      ) : null}
      <BillboardLabel
        position={frame.tick1Pos}
        text={formatAxisTick(frame.a1Max, frame.maxSpan)}
        variant="tick"
        worldHeight={tickLabelH}
      />
      <BillboardLabel
        position={frame.tick2Pos}
        text={formatAxisTick(frame.a2Max, frame.maxSpan)}
        variant="tick"
        worldHeight={tickLabelH}
      />
      <BillboardLabel
        position={frame.tick3Pos}
        text={formatAxisTick(frame.a3Max, frame.maxSpan)}
        variant="tick"
        worldHeight={tickLabelH}
      />

      {/* Smooth shaded manifold surface (no distracting wireframe grid) */}
      <mesh geometry={geometry}>
        <meshStandardMaterial
          color={surfaceColor}
          transparent
          opacity={dimNonEssential ? 0.26 : 0.46}
          roughness={0.55}
          metalness={0.04}
          side={THREE.DoubleSide}
          polygonOffset
          polygonOffsetFactor={1}
          polygonOffsetUnits={1}
          depthWrite={false}
        />
      </mesh>

      {/* Smooth translucent 1σ sphere centered at off-manifold data (no equatorial rings) */}
      {spheres?.map((sp, idx) => (
        <mesh key={`sp-${idx}`} position={sphereCenter}>
          <sphereGeometry args={[sp.radius, 36, 28]} />
          <meshStandardMaterial
            color={sp.color}
            transparent
            opacity={sp.opacity}
            roughness={0.42}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      ))}

      {/* Exact nonlinear contour curves lying directly on the manifold */}
      {contourCurves?.map((curve, ci) =>
        curve.points.length >= 2 ? (
          <Line
            key={`cc-${ci}`}
            points={curve.points.map((p) => toScene(p))}
            color={curve.color}
            lineWidth={curve.width ?? 2.4}
            dashed={Boolean(curve.dashed)}
            dashSize={ptScale * 2.4}
            gapSize={ptScale * 1.5}
            renderOrder={3}
          />
        ) : null,
      )}

      {/* Best-fit anchor & optional off-manifold data point + residual */}
      <mesh position={optPt}>
        <sphereGeometry args={[ptScale * 1.32, 16, 16]} />
        <meshStandardMaterial color="#f59e0b" />
      </mesh>
      {offPt ? (
        <>
          <mesh position={offPt}>
            <sphereGeometry args={[ptScale * 1.48, 16, 16]} />
            <meshStandardMaterial color="#c2410c" />
          </mesh>
          <Line
            points={[offPt, optPt]}
            color="#dc2626"
            lineWidth={2.0}
            dashed
            dashSize={ptScale * 2.2}
            gapSize={ptScale * 1.4}
          />
        </>
      ) : null}

      {/* Primary 3-D uncertainty sample cloud (fine translucent dots distinct from data & best-fit) */}
      {coloredPoints?.map((item, i) => {
        const sp = toScene(item.point);
        const conn = item.connectorTo ? toScene(item.connectorTo) : null;
        return (
          <group key={`cp-${i}`}>
            <mesh position={sp}>
              <sphereGeometry args={[ptScale * 0.22, 10, 10]} />
              <meshStandardMaterial color={item.color} transparent opacity={0.62} />
            </mesh>
            {showConnectors && conn ? (
              <Line
                points={[sp, conn]}
                color={item.connectorColor ?? item.color}
                lineWidth={0.65}
                transparent
                opacity={0.22}
              />
            ) : null}
          </group>
        );
      })}

      {/* Secondary sample cloud (e.g. blue projected samples on M_data or future-noise dots off M_pred) */}
      {secondaryPoints?.map((item, i) => {
        const sp = toScene(item.point);
        const conn = item.connectorTo ? toScene(item.connectorTo) : null;
        return (
          <group key={`sp2-${i}`}>
            <mesh position={sp}>
              <sphereGeometry args={[ptScale * 0.2, 9, 9]} />
              <meshStandardMaterial color={item.color} transparent opacity={0.58} />
            </mesh>
            {showConnectors && conn ? (
              <Line
                points={[sp, conn]}
                color={item.connectorColor ?? '#dc2626'}
                lineWidth={0.65}
                dashed
                dashSize={ptScale * 1.4}
                gapSize={ptScale * 1.1}
                transparent
                opacity={0.34}
              />
            ) : null}
          </group>
        );
      })}
    </>
  );
}

export function Manifold3DView(props: Manifold3DViewProps) {
  if (typeof window === 'undefined') {
    return (
      <div className="viz-plot-host" style={{ fontSize: '0.82rem', color: '#56616c' }}>
        Interactive 3-D Model Manifold (WebGL)
      </div>
    );
  }
  return (
    <div className="viz-plot-host zoom-capture-surface" style={{ minHeight: 0, width: '100%', height: '100%' }}>
      <Canvas camera={{ position: [8, 6, 8], fov: 36 }} dpr={[1, 2]}>
        <ManifoldScene {...props} />
      </Canvas>
    </div>
  );
}
