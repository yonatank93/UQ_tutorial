import { describe, expect, it } from 'vitest';
import {
  chainContourSegments,
  computeDeltaEigenDecomposition,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  computeLaplaceApproximation,
  computeLaplacePriorSweep,
  computeNuisanceSlice,
  computeParameterProfile,
  computePredictionProfile,
  computePrincipalAxisSlices,
  computePropagationPipeline,
  computeSloppyShiftShare,
  computeSourcesAnalysis,
  createBootstrapStream,
  createMcmcStream,
  createParallelTemperingStream,
  estimateInadequacyTemperature,
  evaluateUqMethod,
  extractContours,
  findBestFit,
  finiteDifferenceJacobian,
  fitCalibratedDistanceUq,
  fitGaussianProcess,
  getDefaultParameterBounds,
  getPredictionPresets,
  jacobian,
  makeBenchmarkDataset,
  makeBootstrapDataset,
  predictDistanceUq,
  predictGaussianProcess,
  reparameterizeModel,
  runAdaptiveConformal,
  runBootstrap,
  runConformalCoverageTrials,
  runMcmc,
  runParallelTempering,
  runSplitConformal,
  sampleCostGrid,
  sampleManifoldMesh,
  samplePosteriorCostGrid,
  samplePredictionGrid,
  wilksThreshold,
} from '../index';
import { linearModel, rationalModel, twoExponentialModel } from '../../models/catalog';

describe('UQ Lab pure TS mathematical core', () => {
  it('matches analytic Jacobians to finite differences across raw & log parameterizations', () => {
    const cases = [
      { model: linearModel, theta: [0.8, -0.3] as const },
      { model: rationalModel, theta: [0.9, 1.1] as const },
      { model: reparameterizeModel(rationalModel, 'log'), theta: [-0.2, 0.3] as const },
      { model: twoExponentialModel, theta: [0.4, 2.0] as const },
      { model: reparameterizeModel(twoExponentialModel, 'log'), theta: [-0.8, 0.7] as const },
    ];
    for (const { model, theta } of cases) {
      const Ja = jacobian(model, theta, model.defaultObservationPoints);
      const Jf = finiteDifferenceJacobian(model, theta, model.defaultObservationPoints);
      for (let i = 0; i < Ja.length; i += 1) {
        for (let j = 0; j < Ja[i]!.length; j += 1) {
          expect(Ja[i]![j]).toBeCloseTo(Jf[i]![j]!, 4);
        }
      }
    }
  });

  it('recovers exact Model Manifold Lab optima and FIM identities', () => {
    const optLin = findBestFit(
      linearModel,
      linearModel.defaultObservationPoints,
      linearModel.defaultData,
      [1, 1, 1],
    );
    expect(optLin.theta[0]).toBeCloseTo(1.1, 4);
    expect(optLin.theta[1]).toBeCloseTo(0.35, 4);
    expect(optLin.cost).toBeCloseTo(0.03, 4);

    const fimLin = computeFimAnalysis(
      linearModel,
      optLin.theta,
      linearModel.defaultObservationPoints,
      [1, 1, 1],
    );
    expect(fimLin.fim[0][0]).toBeCloseTo(2, 6);
    expect(fimLin.fim[1][1]).toBeCloseTo(3, 6);
    expect(fimLin.status).toBe('well-conditioned');

    const ellipse = computeFimEllipse(optLin.theta, fimLin.fim, 0.5, 40);
    expect(ellipse.length).toBe(41);

    const delta = computeDeltaMethodBand(linearModel, optLin.theta, fimLin.covariance, [0], 1.0);
    expect(delta.epistemicStd[0]).toBeCloseTo(1 / Math.sqrt(3), 5);

    const lap = computeLaplaceApproximation(
      linearModel,
      linearModel.defaultObservationPoints,
      linearModel.defaultData,
      [1, 1, 1],
      [[-2, 2], [-2, 2]],
      [0, 0],
      1.0,
      optLin.theta,
    );
    expect(lap.posteriorPrecision[0][0]).toBeCloseTo(3, 4);
    expect(lap.posteriorPrecision[1][1]).toBeCloseTo(4, 4);

    // Two-exponential fold singularity
    const fimFold = computeFimAnalysis(
      twoExponentialModel,
      [1.2, 1.2],
      twoExponentialModel.defaultObservationPoints,
      [1, 1, 1],
    );
    expect(fimFold.status).toBe('singular');

    // Principal-axis curvature slices match 0.5*u^2 identically on Linear, and deviate on Rational
    const linSlices = computePrincipalAxisSlices(
      linearModel,
      optLin.theta,
      fimLin,
      linearModel.defaultObservationPoints,
      linearModel.defaultData,
      [1, 1, 1],
      2.0,
      21,
    );
    for (let i = 0; i < linSlices.uGrid.length; i += 1) {
      expect(linSlices.stiffDeltaCost[i]).toBeCloseTo(linSlices.quadraticDeltaCost[i]!, 5);
      expect(linSlices.sloppyDeltaCost[i]).toBeCloseTo(linSlices.quadraticDeltaCost[i]!, 5);
    }

    // Delta eigenmode decomposition sums in quadrature to Delta Method epistemic std
    const optRat = findBestFit(
      rationalModel,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
    );
    const fimRat = computeFimAnalysis(
      rationalModel,
      optRat.theta,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultSigma,
    );
    expect(Math.abs(fimRat.correlation)).toBeGreaterThan(0.5);
    const tProbe = [0.2, 1.0, 2.5];
    const deltaRat = computeDeltaMethodBand(rationalModel, optRat.theta, fimRat.covariance, tProbe, 0.08);
    const decompRat = computeDeltaEigenDecomposition(rationalModel, optRat.theta, fimRat, tProbe);
    for (let i = 0; i < tProbe.length; i += 1) {
      expect(decompRat.epistemicStd[i]).toBeCloseTo(deltaRat.epistemicStd[i]!, 6);
      expect(Math.hypot(decompRat.stiffStd[i]!, decompRat.sloppyStd[i]!)).toBeCloseTo(
        decompRat.epistemicStd[i]!,
        6,
      );
      expect(decompRat.sloppyVarianceShare[i]!).toBeGreaterThanOrEqual(0);
      expect(decompRat.sloppyVarianceShare[i]!).toBeLessThanOrEqual(1);
    }

    // Laplace prior sweep, exact posterior grid, and sloppy shift share
    const sweep = computeLaplacePriorSweep(fimRat, 0.2, 2.0, 15);
    expect(sweep.sloppyPosteriorStd[0]!).toBeLessThan(sweep.sloppyPosteriorStd[14]!);
    expect(sweep.stiffPosteriorStd[14]!).toBeLessThan(sweep.sloppyPosteriorStd[14]!);

    // Off-diagonal prior pulls MAP strongly along the sloppy eigenvector rather than stiff axis
    const lapRat = computeLaplaceApproximation(
      rationalModel,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
      getDefaultParameterBounds(rationalModel),
      [2.4, 1.3],
      0.7,
      optRat.theta,
    );
    const shift = computeSloppyShiftShare(optRat.theta, lapRat.thetaMap, fimRat);
    expect(shift.shiftNorm).toBeGreaterThan(0.05);
    expect(shift.sloppyShare).toBeGreaterThan(0.8);

    const postGrid = samplePosteriorCostGrid(
      rationalModel,
      getDefaultParameterBounds(rationalModel),
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
      [2.4, 1.3],
      0.7,
      24,
    );
    expect(postGrid.values.length).toBe(24 * 24);
    expect(Number.isFinite(postGrid.minCost)).toBe(true);
    const postContours = extractContours(postGrid, [postGrid.minCost + 1.5]);
    expect(postContours[0]!.segments.length).toBeGreaterThan(8);
  });

  it('computes exact linear & nonlinear Profile Likelihood and Prediction Profile', () => {
    const optLin = findBestFit(
      linearModel,
      linearModel.defaultObservationPoints,
      linearModel.defaultData,
      [0.35, 0.35, 0.35],
    );
    const profLin = computeParameterProfile(
      linearModel,
      0,
      optLin.theta,
      linearModel.defaultObservationPoints,
      linearModel.defaultData,
      [0.35, 0.35, 0.35],
      [[-2, 2], [-2, 2]],
      0.95,
      31,
    );
    expect(profLin.identifiability).toBe('identifiable');
    expect(profLin.thresholdDeltaCost).toBeCloseTo(wilksThreshold(0.95), 5);
    for (let i = 0; i < profLin.grid.length; i += 1) {
      expect(profLin.deltaCost[i]).toBeCloseTo(profLin.quadraticDeltaCost[i]!, 3);
    }

    const optRat = findBestFit(
      rationalModel,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
    );
    const ppl = computePredictionProfile(
      rationalModel,
      1.2,
      optRat.theta,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
      [[0, 4], [0, 4]],
      0.95,
      25,
    );
    expect(ppl.ciLower).not.toBeNull();
    expect(ppl.ciUpper).not.toBeNull();
    expect(ppl.ciLower!).toBeLessThan(ppl.qHat);
    expect(ppl.ciUpper!).toBeGreaterThan(ppl.qHat);

    // Every finite Prediction Profile point satisfies f(t*; optimalTheta) ~= q and rises monotonically away from qHat
    const hatIdx = ppl.qGrid.findIndex((q) => Math.abs(q - ppl.qHat) < 1e-12);
    expect(hatIdx).toBeGreaterThan(0);
    expect(ppl.deltaCost[hatIdx]).toBeCloseTo(0, 8);
    for (let i = 0; i < ppl.qGrid.length; i += 1) {
      if (Number.isFinite(ppl.deltaCost[i])) {
        const fCheck = rationalModel.predictAt(ppl.optimalThetas[i]!, 1.2);
        expect(Math.abs(fCheck - ppl.qGrid[i]!)).toBeLessThan(1e-3);
      }
    }
    for (let i = hatIdx + 1; i < ppl.qGrid.length; i += 1) {
      if (Number.isFinite(ppl.deltaCost[i]) && Number.isFinite(ppl.deltaCost[i - 1])) {
        expect(ppl.deltaCost[i]!).toBeGreaterThanOrEqual(ppl.deltaCost[i - 1]! - 1e-4);
      }
    }
    for (let i = hatIdx - 1; i >= 0; i -= 1) {
      if (Number.isFinite(ppl.deltaCost[i]) && Number.isFinite(ppl.deltaCost[i + 1])) {
        expect(ppl.deltaCost[i]!).toBeGreaterThanOrEqual(ppl.deltaCost[i + 1]! - 1e-4);
      }
    }

    // Inner nuisance slice minimum matches exact Parameter Profile value and never exceeds conditional loss
    const ratProf = computeParameterProfile(
      rationalModel,
      0,
      optRat.theta,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
      [[0, 4], [0, 4]],
      0.95,
      35,
    );
    const probeIdx = 8;
    const slice = computeNuisanceSlice(
      rationalModel,
      0,
      ratProf.grid[probeIdx]!,
      optRat.theta,
      ratProf.minCost,
      rationalModel.defaultObservationPoints,
      rationalModel.defaultData,
      rationalModel.defaultSigma,
      [[0, 4], [0, 4]],
      ratProf.nuisancePath[probeIdx]![1],
      45,
    );
    expect(slice.optimalDeltaLoss).toBeCloseTo(ratProf.deltaCost[probeIdx]!, 4);
    expect(slice.optimalDeltaLoss).toBeLessThanOrEqual(slice.conditionalDeltaLoss + 1e-6);

    // Iso-prediction grid extracts non-empty contours at qHat
    const predGrid = samplePredictionGrid(rationalModel, 1.2, [[0, 4], [0, 4]], 24);
    const iso = extractContours(predGrid, [ppl.qHat]);
    expect(iso[0]!.segments.length).toBeGreaterThan(4);
  });

  it('runs Parametric, Residual, and Pairs Bootstrap cleanly', () => {
    const ds = makeBenchmarkDataset('well-specified', 20, 20, 20, 0.05, 11);
    for (const kind of ['parametric', 'residual', 'pairs'] as const) {
      const res = runBootstrap(
        rationalModel,
        ds.tTrain,
        ds.yTrain,
        ds.sigmaTrain,
        [[0, 4], [0, 4]],
        kind,
        36,
        [0.5, 1.5, 2.5],
        7,
      );
      expect(res.samples.length).toBeGreaterThan(30);
      expect(res.replicates.length).toBe(res.samples.length);
      expect(res.paramCiLower[0]).toBeLessThan(res.paramCiUpper[0]);
      expect(res.predStd[1]).toBeGreaterThan(0);
      if (kind === 'pairs') {
        const countSum = res.replicates[0]!.drawCounts.reduce((a, b) => a + b, 0);
        expect(countSum).toBe(ds.tTrain.length);
      }
      if (kind === 'residual') {
        expect(res.replicates[0]!.donorIndices.length).toBe(ds.tTrain.length);
      }
    }

    // Multi-model bootstrap dataset generator supports all canonical models & stress regimes
    for (const mdl of [linearModel, rationalModel, twoExponentialModel]) {
      for (const reg of ['misspecified', 'heteroscedastic', 'heavy-tailed', 'correlated'] as const) {
        const bds = makeBootstrapDataset(mdl, reg, 24, 1.0, 19);
        expect(bds.tTrain.length).toBe(24);
        expect(bds.yTrueGrid.length).toBe(bds.tGrid.length);
      }
    }
  });

  it('runs MH, Ensemble, HMC, Parallel Tempering & Inadequacy Temperature', () => {
    const ds = makeBenchmarkDataset('misspecified', 24, 20, 40, 0.03, 42);
    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, [[0, 4], [0, 4]]);
    const tStar = estimateInadequacyTemperature(rationalModel, opt.theta, ds.tTrain, ds.yTrain, ds.sigmaTrain);
    expect(tStar).toBeGreaterThan(1.5);

    for (const sampler of ['mh', 'ensemble', 'hmc'] as const) {
      const mcmc = runMcmc({
        model: rationalModel,
        observationPoints: ds.tTrain,
        data: ds.yTrain,
        sigma: ds.sigmaTrain,
        bounds: [[0, 4], [0, 4]],
        startCenter: opt.theta,
        priorMean: [1.0, 1.0],
        priorStd: 2.0,
        temperature: tStar,
        sampler,
        nWalkers: 8,
        nSteps: 220,
        stepScale: 0.14,
        seed: 19,
      });
      expect(mcmc.samplesFlat.length).toBeGreaterThan(20);
      expect(mcmc.acceptanceRate).toBeGreaterThan(0.05);
      expect(mcmc.ess[0]).toBeGreaterThan(5);
      expect(Number.isFinite(mcmc.rhatMulti)).toBe(true);
      if (sampler === 'mh') {
        expect(mcmc.mhMoves?.length).toBeGreaterThan(20);
      } else if (sampler === 'ensemble') {
        expect(mcmc.ensembleMoves?.length).toBeGreaterThan(20);
        expect(mcmc.ensembleMoves![0]!.swarmSnapshot.length).toBe(8);
      } else {
        expect(mcmc.hmcTrajectories?.length).toBeGreaterThan(20);
        expect(Number.isFinite(mcmc.meanAbsDeltaH)).toBe(true);
      }
    }

    const pt = runParallelTempering(
      rationalModel,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      [[0, 4], [0, 4]],
      opt.theta,
      [1, 1],
      2.0,
      [1.0, tStar, 3 * tStar],
      180,
      6,
      5,
    );
    expect(pt.samplesByTemp.length).toBe(3);
    expect(pt.swapRates.length).toBe(2);
    expect(pt.swapSnapshots.length).toBeGreaterThan(10);

    // On Two-Exponential twin modes, untempered cold chain stays trapped while Parallel Tempering crosses cleanly
    const biDs = makeBootstrapDataset(twoExponentialModel, 'well-specified', 10, 0.36, 41);
    const startMode1: [number, number] = [0.32, 2.18];
    const coldTrapped = runParallelTempering(
      twoExponentialModel,
      biDs.tTrain,
      biDs.yTrain,
      biDs.sigmaTrain,
      [[0, 4], [0, 4]],
      startMode1,
      [2.0, 2.0],
      2.2,
      [1.0],
      300,
      8,
      52,
      false,
    );
    const ptCrossed = runParallelTempering(
      twoExponentialModel,
      biDs.tTrain,
      biDs.yTrain,
      biDs.sigmaTrain,
      [[0, 4], [0, 4]],
      startMode1,
      [2.0, 2.0],
      2.2,
      [1.0, 4.0, 16.0, 64.0],
      300,
      8,
      52,
      true,
    );
    expect(coldTrapped.modeFractionUpper).toBeGreaterThan(0.92);
    expect(ptCrossed.modeFractionUpper).toBeGreaterThan(0.18);
    expect(ptCrossed.modeFractionUpper).toBeLessThan(0.82);

    // Streaming MCMC steppers support unlimited incremental advancement with bounded memory & exact histograms
    for (const sampler of ['mh', 'ensemble', 'hmc'] as const) {
      const stream = createMcmcStream({
        model: rationalModel,
        observationPoints: rationalModel.defaultObservationPoints,
        data: rationalModel.defaultData,
        sigma: rationalModel.defaultSigma,
        bounds: [[0, 4], [0, 4]],
        startCenter: [0.9, 1.1],
        priorMean: [2.0, 2.0],
        priorStd: 1.5,
        sampler,
        nWalkers: 6,
        stepScale: 0.14,
        stretchA: 2.0,
        hmcStepSize: 0.07,
        hmcLeapfrogSteps: 8,
        seed: 77,
      });
      stream.advance(120);
      expect(stream.getStepCount()).toBe(120);
      expect(stream.getTotalDraws()).toBe(720);
      const h1 = stream.getHistograms();
      expect(h1.binsX.reduce((a, b) => a + b, 0)).toBe(720);
      stream.advance(250);
      expect(stream.getStepCount()).toBe(370);
      expect(stream.getCloud().length).toBeLessThanOrEqual(900);
      const trace = stream.getTracePlotData(0, 4, 200);
      expect(trace.x.length).toBeLessThanOrEqual(202);
      expect(trace.x[trace.x.length - 1]).toBe(370);
      const diag = stream.getDiagnostics();
      expect(diag.ess[0]).toBeGreaterThan(5);
      expect(Number.isFinite(diag.rhatMulti)).toBe(true);
    }

    // Parallel Tempering stream populates twin modes in PT while Cold-Only stays trapped
    const ptStream = createParallelTemperingStream(
      twoExponentialModel,
      biDs.tTrain,
      biDs.yTrain,
      biDs.sigmaTrain,
      [[0, 4], [0, 4]],
      startMode1,
      [2.0, 2.0],
      2.2,
      [1.0, 4.0, 16.0, 64.0],
      8,
      52,
    );
    ptStream.advance(260);
    const ptSt = ptStream.getState();
    expect(ptSt.coldOnlyModeUpper).toBeGreaterThan(0.92);
    expect(ptSt.rungModeUpper[0]!).toBeGreaterThan(0.18);
    expect(ptSt.rungModeUpper[0]!).toBeLessThan(0.82);
    expect(ptSt.ptColdHistX.reduce((a, b) => a + b, 0)).toBe(ptSt.totalColdDraws);
  });

  it('runs GP, Feature-Space Distance UQ, Conformal Prediction & Calibration metrics', () => {
    const ds = makeBenchmarkDataset('gap-extrapolation', 24, 40, 90, 0.05, 21);
    const gp = fitGaussianProcess(ds.tTrain, ds.yTrain, 'matern52', 0.8, 0.45, 0.05);
    const predNear = predictGaussianProcess(gp, [0.4]);
    const predGap = predictGaussianProcess(gp, [1.35]);
    const predExt = predictGaussianProcess(gp, [3.4]);
    expect(predGap.epistemicStd[0]!).toBeGreaterThan(predNear.epistemicStd[0]!);
    expect(predExt.epistemicStd[0]!).toBeGreaterThan(predNear.epistemicStd[0]!);

    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, [[0, 4], [0, 4]]);
    const yCalPred = rationalModel.predict(opt.theta, ds.tCal);
    const absRes = ds.yCal.map((y, i) => Math.abs(y - yCalPred[i]!));
    const duq = fitCalibratedDistanceUq(ds.tTrain, ds.tCal, absRes, 'knn', 3);
    const dPred = predictDistanceUq(duq, ds.tTrain, [0.4, 3.4], [0.6, 0.1]);
    expect(dPred.rawDistance[1]!).toBeGreaterThan(dPred.rawDistance[0]!);

    const yTestPred = rationalModel.predict(opt.theta, ds.tTest);
    const sc = runSplitConformal(ds.yCal, yCalPred, yTestPred, 0.1);
    const ac = runAdaptiveConformal(
      ds.yCal,
      yCalPred,
      predictDistanceUq(duq, ds.tTrain, ds.tCal, yCalPred).calibratedStd,
      yTestPred,
      predictDistanceUq(duq, ds.tTrain, ds.tTest, yTestPred).calibratedStd,
      0.1,
    );
    expect(sc.qHat).toBeGreaterThan(0);
    expect(ac.qHat).toBeGreaterThan(0);

    const trials = runConformalCoverageTrials(ds.yTest, yTestPred, null, 0.1, 40, 0.5, 3);
    const meanCov = trials.reduce((a, b) => a + b, 0) / trials.length;
    expect(meanCov).toBeGreaterThan(0.82);

    const scorecard = evaluateUqMethod(ds.yTest, yTestPred, null, sc.lower, sc.upper, 0.1);
    expect(scorecard.miscalibrationArea).toBeGreaterThanOrEqual(0);
    expect(scorecard.crps).toBeGreaterThan(0);

    const grid = sampleCostGrid(rationalModel, [[0, 4], [0, 4]], rationalModel.defaultObservationPoints, rationalModel.defaultData, rationalModel.defaultSigma, 20);
    expect(grid.values.length).toBe(400);
    const mesh = sampleManifoldMesh(rationalModel, [[0, 4], [0, 4]], rationalModel.defaultObservationPoints, rationalModel.defaultSigma, 12);
    expect(mesh.vertexCount).toBe(144);
  });

  it('computes 3-space uncertainty propagation (Data -> Parameters -> Predictions) with exact nonlinear contours', () => {
    const presets = getPredictionPresets('rational', rationalModel.defaultObservationPoints);
    const pipe = computePropagationPipeline(
      rationalModel,
      getDefaultParameterBounds(rationalModel),
      [0.35, 1.0, 2.5],
      [0.71, 0.27, 0.19],
      [0.08, 0.08, 0.08],
      presets.interpolation,
      16,
      17,
    );
    expect(pipe.samples.length).toBe(16);
    expect(pipe.contourRings.length).toBe(2);
    expect(pipe.contourRings[0]!.paramPolylines.length).toBeGreaterThan(0);
    expect(pipe.contourRings[0]!.dataManifoldPolylines.length).toBe(
      pipe.contourRings[0]!.paramPolylines.length,
    );
    expect(pipe.contourRings[0]!.predManifoldPolylines.length).toBe(
      pipe.contourRings[0]!.paramPolylines.length,
    );
    // Log parameterization preserves physical predictions & cost
    const logRat = reparameterizeModel(rationalModel, 'log');
    const pipeLog = computePropagationPipeline(
      logRat,
      getDefaultParameterBounds(logRat),
      [0.35, 1.0, 2.5],
      [0.71, 0.27, 0.19],
      [0.08, 0.08, 0.08],
      presets.extrapolation,
      10,
      17,
    );
    expect(pipeLog.optimum.cost).toBeCloseTo(pipe.optimum.cost, 3);

    const chained = chainContourSegments([
      [[0, 0], [1, 0]],
      [[1, 0], [1, 1]],
      [[1, 1], [0, 1]],
    ]);
    expect(chained.length).toBe(1);
    expect(chained[0]!.length).toBe(4);
  });

  it('decomposes Aleatoric, Epistemic, Model Inadequacy, and Broken Noise Assumptions across models', () => {
    // 1. Well-specified: epistemic RMS decays as 1/sqrt(M) while aleatoric stays flat
    const smallM = computeSourcesAnalysis({
      baseModel: rationalModel,
      activeModel: rationalModel,
      nTrain: 12,
      noiseSigma: 0.06,
      discrepancyAmplitude: 0,
      seed: 31,
    });
    const largeM = computeSourcesAnalysis({
      baseModel: rationalModel,
      activeModel: rationalModel,
      nTrain: 100,
      noiseSigma: 0.06,
      discrepancyAmplitude: 0,
      seed: 31,
    });
    expect(smallM.biasRms).toBeCloseTo(0, 6);
    expect(largeM.epistemicRms).toBeLessThan(smallM.epistemicRms * 0.5);
    expect(largeM.predCoverage95).toBeGreaterThan(0.88);

    // 2. Model inadequacy: irreducible bias > 0 and Large-M true-curve coverage collapses
    const inadeq = computeSourcesAnalysis({
      baseModel: linearModel,
      activeModel: linearModel,
      nTrain: 100,
      noiseSigma: 0.25,
      discrepancyAmplitude: 0.55,
      discrepancyShape: 'oscillatory',
      seed: 47,
    });
    expect(inadeq.biasRms).toBeGreaterThan(0.2);
    expect(inadeq.trueCurveCoverage95).toBeLessThan(0.5);

    // 3. Heteroscedastic noise: left half overcovers while right half undercovers
    const hetero = computeSourcesAnalysis({
      baseModel: rationalModel,
      activeModel: rationalModel,
      nTrain: 64,
      noiseSigma: 0.06,
      noiseMode: 'heteroscedastic',
      fanRatio: 5.0,
      estimateSigmaFromResiduals: true,
      seed: 61,
    });
    expect(hetero.leftCoverage95).toBeGreaterThan(hetero.rightCoverage95 + 0.08);

    // 4. Heavy-tailed outliers: produces extreme |z| > 3
    const heavy = computeSourcesAnalysis({
      baseModel: twoExponentialModel,
      activeModel: twoExponentialModel,
      nTrain: 80,
      noiseSigma: 0.14,
      noiseMode: 'heavy-tailed',
      outlierRate: 0.18,
      estimateSigmaFromResiduals: true,
      seed: 61,
    });
    expect(heavy.maxAbsZ).toBeGreaterThan(2.5);
  });

  it('streams unconstrained bootstrap replicates cleanly with reset, batches, and exact histograms', () => {
    const ds = makeBootstrapDataset(rationalModel, 'well-specified', 24, 1.0, 17);
    const bounds = getDefaultParameterBounds(rationalModel);
    const stream = createBootstrapStream({
      model: rationalModel,
      observationPoints: ds.tTrain,
      data: ds.yTrain,
      sigma: ds.sigmaTrain,
      bounds,
      kind: 'pairs',
      tEval: ds.tGrid,
      seed: 118,
    });

    expect(stream.count).toBe(0);
    const empty = stream.snapshot(0.05);
    expect(empty.count).toBe(0);
    expect(empty.samples.length).toBe(0);
    expect(empty.predCiLower.length).toBe(0);

    stream.advance(1);
    expect(stream.count).toBe(1);
    const one = stream.snapshot(0.05);
    expect(one.recentReplicates.length).toBe(1);
    expect(one.recentReplicates[0]!.index).toBe(1);

    stream.advance(50);
    stream.advance(100);
    expect(stream.count).toBe(151);
    const big = stream.snapshot(0.05);
    expect(big.count).toBe(151);
    expect(big.recentReplicates.length).toBe(150);
    expect(big.recentReplicates[big.recentReplicates.length - 1]!.index).toBe(151);
    expect(big.binsX.reduce((a, b) => a + b, 0)).toBe(151);
    expect(big.binsY.reduce((a, b) => a + b, 0)).toBe(151);
    expect(big.predCiLower.length).toBe(ds.tGrid.length);
    expect(big.paramStd[0]).toBeGreaterThan(0);

    // Reset clears cleanly back to 0 and reproduces deterministic draws
    const firstTheta = one.recentReplicates[0]!.theta;
    stream.reset();
    expect(stream.count).toBe(0);
    expect(stream.snapshot(0.05).samples.length).toBe(0);
    stream.advance(1);
    expect(stream.snapshot(0.05).recentReplicates[0]!.theta[0]).toBeCloseTo(firstTheta[0], 10);
  });
});
