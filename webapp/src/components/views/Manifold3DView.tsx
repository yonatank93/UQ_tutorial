import { Component, Fragment, Suspense, lazy, useState } from 'react';
import type { ErrorInfo, ReactNode } from 'react';
import type { ManifoldMeshData } from '../../math';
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

const LazyManifold3DCanvas = lazy(() => import('./Manifold3DCanvas'));

let cachedWebGLSupport: boolean | null = null;

export function detectWebGLSupport(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return false;
  }
  if (cachedWebGLSupport !== null) {
    return cachedWebGLSupport;
  }
  try {
    const canvas = document.createElement('canvas');
    const gl =
      canvas.getContext('webgl2') ??
      canvas.getContext('webgl') ??
      canvas.getContext('experimental-webgl');
    if (gl && 'getExtension' in gl && typeof gl.getExtension === 'function') {
      const loseCtx = gl.getExtension('WEBGL_lose_context') as { loseContext?: () => void } | null;
      loseCtx?.loseContext?.();
    }
    cachedWebGLSupport = Boolean(gl);
  } catch {
    cachedWebGLSupport = false;
  }
  return cachedWebGLSupport;
}

interface Manifold3DErrorBoundaryProps {
  readonly children: ReactNode;
  readonly resetKey?: string;
}

interface Manifold3DErrorBoundaryState {
  readonly hasError: boolean;
  readonly retryCount: number;
}

export class Manifold3DErrorBoundary extends Component<
  Manifold3DErrorBoundaryProps,
  Manifold3DErrorBoundaryState
> {
  override state: Manifold3DErrorBoundaryState = { hasError: false, retryCount: 0 };

  static getDerivedStateFromError(): Partial<Manifold3DErrorBoundaryState> {
    return { hasError: true };
  }

  override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Fallback UI handles WebGL initialization or lazy-chunk load errors gracefully.
  }

  override componentDidUpdate(prevProps: Manifold3DErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false });
    }
  }

  private readonly handleRetry = () => {
    this.setState((prev) => ({ hasError: false, retryCount: prev.retryCount + 1 }));
  };

  override render() {
    if (this.state.hasError) {
      return (
        <div className="viz-plot-host viz-fallback" role="alert">
          <span className="viz-fallback-title">3-D WebGL view unavailable</span>
          <span className="viz-fallback-text">
            Unable to initialize WebGL or load the 3-D manifold module. Parameter Space and
            Input–Output views remain interactive.
          </span>
          <button type="button" className="viz-fallback-btn" onClick={this.handleRetry}>
            Retry 3-D view
          </button>
        </div>
      );
    }
    return <Fragment key={this.state.retryCount}>{this.props.children}</Fragment>;
  }
}

export function Manifold3DView(props: Manifold3DViewProps) {
  const [webglSupported] = useState<boolean>(() => detectWebGLSupport());

  if (typeof window === 'undefined') {
    return (
      <div className="viz-plot-host viz-fallback">
        <span className="viz-fallback-text">Interactive 3-D Model Manifold (WebGL)</span>
      </div>
    );
  }

  if (!webglSupported) {
    return (
      <div className="viz-plot-host viz-fallback" role="status">
        <span className="viz-fallback-title">WebGL unavailable in this browser</span>
        <span className="viz-fallback-text">
          Enable hardware acceleration / WebGL to orbit the 3-D manifold. The 2-D Parameter Space
          and Input–Output plots remain fully interactive.
        </span>
      </div>
    );
  }

  return (
    <Manifold3DErrorBoundary resetKey={props.cameraResetKey}>
      <Suspense
        fallback={
          <div className="viz-plot-host viz-fallback" role="status" aria-live="polite">
            <span className="viz-fallback-title">Loading 3-D manifold…</span>
            <span className="viz-fallback-text">Preparing interactive WebGL scene</span>
          </div>
        }
      >
        <LazyManifold3DCanvas {...props} />
      </Suspense>
    </Manifold3DErrorBoundary>
  );
}
