import type { ActiveModuleId } from '../../modules/types';

export interface GuideBullet {
  readonly lead: string;
  readonly text: string;
}

export interface SubpageGuideEntry {
  readonly badge: string;
  readonly title: string;
  readonly summary: string;
  readonly howToUse: readonly GuideBullet[];
  readonly thingsToTry: readonly GuideBullet[];
}

export const MODULE_GUIDES: Readonly<Record<ActiveModuleId, readonly SubpageGuideEntry[]>> = {
  'module-1': [
    {
      badge: 'Module 1 · Overview',
      title: 'Uncertainty Propagation & Sources of Uncertainty',
      summary: 'Connect geometric uncertainty propagation on model manifolds with aleatoric noise, epistemic curve uncertainty, model inadequacy, and broken noise assumptions.',
      howToUse: [
        { lead: 'Pick a starting section:', text: 'Click any of the four numbered section links or the primary launch button below.' },
        { lead: 'Review canonical models:', text: 'Linear, Rational, and Two-Exponential are shared directly with Model Manifold Lab across all sections.' },
        { lead: 'Navigate smoothly:', text: 'Use the top section menu, right-edge numbered rail, or ↑/↓ arrow keys.' },
      ],
      thingsToTry: [
        { lead: 'Section 1 (Propagation):', text: 'Orbit whitened Data Space and physical Prediction Space while scrubbing σ or zooming Parameter Space.' },
        { lead: 'Sections 2 & 3 (Scaling & Bias):', text: 'Contrast well-specified 1/√M shrinkage against the Large-M Trap under model inadequacy.' },
        { lead: 'Section 4 (Noise Failures):', text: 'Compare homoscedastic Gaussian residuals against heteroscedastic fanning and heavy-tailed outliers.' },
      ],
    },
    {
      badge: 'Module 1 · Section 1',
      title: 'Uncertainty Propagation: Data → Parameters → Predictions',
      summary: 'Trace the 1σ data sphere, exact nonlinear 1σ contour, and sample cloud from Data Space through Parameter Space onto Prediction Space.',
      howToUse: [
        { lead: 'Step through stages:', text: 'Use 1. Data → 2. Parameters → 3. Predictions → All Linked to follow the propagation chain.' },
        { lead: 'Toggle representations:', text: 'Switch between Points, 1σ Sphere & Contour, or Both, and toggle projected samples onto M_data.' },
        { lead: 'Inspect & customize:', text: 'Scroll/drag to zoom Parameter Space, adjust noise σ and samples K without resetting views, and edit model, Raw/Log scale, bounds, and t_pred.' },
      ],
      thingsToTry: [
        { lead: 'Interpolation vs. Extrapolation:', text: 'Switch t_pred presets to see prediction patches compress on M_pred or fan out.' },
        { lead: 'Scrub noise σ directly:', text: 'Watch the whitened manifold M̃_data shrink or expand around the fixed unit 1σ sphere while Parameter and Prediction uncertainty changes.' },
        { lead: 'Toggle Raw vs. Log & bounds:', text: 'Reshape Parameter Space without altering the physical data or prediction manifolds.' },
      ],
    },
    {
      badge: 'Module 1 · Section 2',
      title: 'Aleatoric vs. Epistemic Uncertainty',
      summary: 'Contrast reducible uncertainty in the true noiseless curve (epistemic, left) against irreducible measurement scatter in individual observations (aleatoric, right) on the exact same vertical scale.',
      howToUse: [
        { lead: 'Step through the derivation:', text: 'Follow 1. Noise Model → 2. Variance Split → 3. Large-M Limit using the buttons directly below the title.' },
        { lead: 'Compare the two bottom panels:', text: 'Left bounds the true noiseless curve f(t; θ*)—even training dots scatter outside it; Right adds aleatoric noise σ² so the blue band bounds individual noisy measurements y_new.' },
        { lead: 'Scrub M and σ:', text: 'Track the vertical marker on Uncertainty Scaling vs. M while comparing Linear, Rational, and Two-Exponential models.' },
      ],
      thingsToTry: [
        { lead: 'Grow M from 8 to 120:', text: 'Watch the left panel’s pink band collapse onto f(t; θ*) (while noisy orange training dots stay scattered outside) and see the right panel’s blue band hit its irreducible ±1.96σ floor.' },
        { lead: 'Inspect the Extrapolation zone:', text: 'Notice how epistemic curve uncertainty flares out in the shaded right region where training data are absent.' },
        { lead: 'Click Resample at small vs. large M:', text: 'See how much the fitted curve jumps between small datasets compared to large datasets.' },
      ],
    },
    {
      badge: 'Module 1 · Section 3',
      title: 'Model Inadequacy & Structural Bias',
      summary: 'Add a structural discrepancy δ(t) so the true physics lies off the model manifold M, exposing the Large-M Trap.',
      howToUse: [
        { lead: 'Step through the derivation:', text: 'Walk through 1. Discrepancy δ(t) → 2. 3-Way MSPE Split → 3. Large-M Trap.' },
        { lead: 'Dial inadequacy A_δ:', text: 'Smoothly increase A_δ from 0 upward or switch between Oscillatory and Localized Peak discrepancies.' },
        { lead: 'Inspect the scaling gap:', text: 'Compare naive estimated RMSE against true total RMSE as M increases.' },
      ],
      thingsToTry: [
        { lead: 'Trigger the Large-M Trap:', text: 'Set A_δ > 0 and drag M from 10 to 120—watch 95% True-Curve coverage crash!' },
        { lead: 'Read structured residuals:', text: 'Notice residuals trace the coherent irreducible bias curve δ⊥(t) instead of white noise.' },
        { lead: 'Dial A_δ back to 0:', text: 'Verify the bias floor disappears and coverage recovers to ~95%.' },
      ],
    },
    {
      badge: 'Module 1 · Section 4',
      title: 'Broken Noise Assumptions: Heteroscedastic & Heavy-Tailed',
      summary: 'See how constant-σ Gaussian intervals fail even under an exact model form when noise variance varies with t or has heavy tails.',
      howToUse: [
        { lead: 'Switch noise regimes:', text: 'Compare 1. Gaussian Baseline, 2. Heteroscedastic σ(t), and 3. Heavy-Tailed outliers.' },
        { lead: 'Read the top-right diagnostic:', text: 'Inspect local spread |r_m| vs. σ̂ (heteroscedastic) or standardized z-histogram vs. N(0,1) (heavy-tailed).' },
        { lead: 'Tune violation strength:', text: 'Adjust σ_max/σ_min fanning ratio or outlier rate p across any canonical model.' },
      ],
      thingsToTry: [
        { lead: 'Check Left vs. Right coverage:', text: 'Under Heteroscedastic σ(t), overall coverage can look ~95% while Left overcovers (~100%) and Right undercovers!' },
        { lead: 'Increase outlier rate p:', text: 'Watch extreme red spikes push max |z| past 4 and distort the naive OLS band.' },
        { lead: 'Compare with Baseline:', text: 'Return to Gaussian Baseline to verify z_m closely follows the N(0,1) bell curve.' },
      ],
    },
  ],
  'module-2': [
    {
      badge: 'Module 2 · Overview',
      title: 'Parametric Uncertainty Quantification',
      summary: 'Climb a five-part assumption ladder on mechanistic models—covering Local Analytical UQ (Part 1), Profile Likelihood (Part 2), Bootstrapping (Part 3), Bayesian Sampling (Part 4), and Head-to-Head Comparison (Part 5).',
      howToUse: [
        { lead: 'Navigate by Part:', text: 'Use the top section menu (grouped by Part), the right-edge Part rail (hover any Part pill 1–4 for its subpages), or ↑/↓ arrow keys.' },
        { lead: 'Compare canonical models:', text: 'Test flat Linear vs. curved Rational vs. folded Two-Exponential in both Raw (θ) and Log (ln θ) coordinates with editable bounds.' },
        { lead: 'Follow the duality:', text: 'Each part pairs parameter-space geometry with its forward impact on predictions.' },
      ],
      thingsToTry: [
        { lead: 'Parts 1–2 (Local & Profile):', text: 'Contrast quadratic FIM/Delta/Laplace approximations against exact nonlinear Parameter & Prediction Profile sweeps.' },
        { lead: 'Parts 3–4 (Bootstrap & Bayesian MCMC):', text: 'Watch empirical resampling replicates, animated MH/Ensemble/HMC samplers, and Parallel Tempering across twin modes and misspecified models.' },
        { lead: 'Part 5 (Head-to-Head Comparison):', text: 'Superimpose all five method families on identical data to see where they agree and where assumptions break.' },
      ],
    },
    {
      badge: 'Module 2 · Part 1A',
      title: 'Fisher Information & Local Curvature',
      summary: 'Approximate the loss landscape L(θ) quadratically via the FIM, compare conditional vs. marginalized widths, and test exact ΔL(u) vs. ½u² along stiff and sloppy axes.',
      howToUse: [
        { lead: 'Step through the derivation:', text: 'Walk from 1. Loss & ΔL → 2. Quadratic Bowl → 3. Stiff vs. Sloppy → 4. Cond. vs. Marginal.' },
        { lead: 'Read all three panels:', text: 'Top-right compares 1σ conditional/marginal/principal bars; bottom-left shows 2-D parameter space (scroll/drag to zoom); bottom-right tests exact ΔL(u) vs. ½u².' },
        { lead: 'Toggle geometry overlays:', text: 'Turn on Conditional / marginal box to see purple cross-chords inside the amber tangent box.' },
      ],
      thingsToTry: [
        { lead: 'Raise Noise σ× on Rational:', text: 'Watch the exact dashed ΔL contour peel away from the pink FIM ellipse while the sloppy slice turns asymmetric.' },
        { lead: 'Switch to Linear:', text: 'Verify exact contours overlap the FIM ellipse and both 1-D slices sit directly on ½u².' },
        { lead: 'Toggle Raw vs. Log:', text: 'Observe how FIM ellipses deform under reparameterization and improve symmetry in ln θ space.' },
      ],
    },
    {
      badge: 'Module 2 · Part 1B',
      title: 'Delta Method: Forward Uncertainty Propagation',
      summary: 'Turn Part 1A’s parameter covariance I⁻¹ into prediction error bars by linearizing f(t*; θ) around θ̂—projecting the FIM ellipse onto the sensitivity gradient j(t*).',
      howToUse: [
        { lead: 'Step through the derivation:', text: 'Follow 1. Why Linearize? → 2. Link to FIM → 3. Stiff vs. Sloppy → 4. Conf. vs. Pred.' },
        { lead: 'Scrub query t*:', text: 'Slide t* (or click Anchor / Interp. / Extrap.) to rotate j(t*) and watch the dashed tangent lines project the FIM ellipse.' },
        { lead: 'Compare bands:', text: 'Contrast the pink epistemic confidence band against the blue total prediction band (+σ).' },
      ],
      thingsToTry: [
        { lead: 'Jump Anchor → Extrap.:', text: 'Watch j(t*) tilt toward the sloppy axis so the ellipse projection widens and Sloppy Mode Share surges.' },
        { lead: 'Check Linear hourglass:', text: 'Switch to Linear and verify epistemic variance pinches tightly at the data centroid t = 0.' },
        { lead: 'Toggle Total prediction band:', text: 'Isolate pure epistemic curve uncertainty vs. irreducible measurement scatter.' },
      ],
    },
    {
      badge: 'Module 2 · Part 1C',
      title: 'Laplace Approximation: Priors & Local Bayesian Posterior',
      summary: 'Approximate an intractable Bayesian posterior p(θ|y) as a single Gaussian at θ_MAP by adding prior curvature σ₀⁻²I directly to Part 1A’s FIM, then propagate it via Part 1B’s Delta Method.',
      howToUse: [
        { lead: 'Step through the derivation:', text: 'Walk from 1. Why Laplace? → 2. Link to FIM → 3. Sloppy Prior → 4. Band & Limits.' },
        { lead: 'Move prior mean μ₀:', text: 'Drag the blue triangle directly on Parameter Space, use the μ₁/μ₂ sliders, or click Set μ₀ = θ̂ to isolate pure covariance shrinkage.' },
        { lead: 'Check exact posterior:', text: 'Compare the purple Laplace Gaussian ellipse against the dashed teal exact nonlinear posterior contour.' },
      ],
      thingsToTry: [
        { lead: 'Widen σ₀ to 3.0:', text: 'Watch purple Laplace collapse directly onto pink FIM (showing FIM is the flat-prior limit of Laplace!).' },
        { lead: 'Tighten σ₀ to 0.35:', text: 'Watch Sloppy-Axis Share hit >80% as MAP glides along the sloppy valley while staying near the data fit.' },
        { lead: 'Raise Noise σ× to 2.0×:', text: 'Observe the exact teal posterior contour curving outside the purple Laplace ellipse—motivating Part 4 MCMC.' },
      ],
    },
    {
      badge: 'Module 2 · Part 2A',
      title: 'Parameter Profile Likelihood & Identifiability',
      summary: 'Visualize the exact nuisance-minimization sweep that builds ΔL_PL(θᵢ) along curved nonlinear valleys, yielding exact asymmetric Wilks CIs and identifiability classes.',
      howToUse: [
        { lead: 'Watch the algorithm live:', text: 'Click ▶ Sweep (or drag anywhere on Parameter Space) to move the indigo slice and watch the top-right 1-D inner minimization find the teal valley floor.' },
        { lead: 'Read the 1-D slice:', text: 'As the top-right slice bowl rises and falls, its teal minimum height traces out ΔL_PL(θᵢ) in the bottom-right plot.' },
        { lead: 'Switch profiled axis:', text: 'Toggle between θ₁ and θ₂ in the right sidebar, and compare the exact teal profile against the dashed pink 1A FIM parabola.' },
      ],
      thingsToTry: [
        { lead: 'Test Raw ↔ Log invariance:', text: 'Switch Rational between Raw and Log and note that exp(CI_log) matches CI_raw identically—unlike 1A FIM ellipses!' },
        { lead: 'Trigger practical unidentifiability:', text: 'Raise Noise σ× toward 2.5× on Rational or Two-Exponential until ΔL_PL stays below the amber Wilks line on one side.' },
        { lead: 'Verify Linear exactness:', text: 'Switch to Linear to confirm the teal profile coincides with the dashed pink FIM parabola everywhere.' },
      ],
    },
    {
      badge: 'Module 2 · Part 2B',
      title: 'Prediction Profile Likelihood',
      summary: 'Minimize exact loss along curved iso-prediction contours f(t*; θ) = q to obtain exact nonlinear prediction intervals—even when bare parameters are unidentifiable.',
      howToUse: [
        { lead: 'Animate the constrained sweep:', text: 'Click ▶ Sweep q (or drag the Probe q slider) to move the curved indigo contour f(t*; θ) = q across Parameter Space.' },
        { lead: 'Compare top-right vs. bottom-right:', text: 'See how the exact capped teal bar at t* (top-right) matches the Wilks crossings of ΔL_PPL(q) (bottom-right) against 1B’s symmetric pink Delta parabola.' },
        { lead: 'Probe query times t*:', text: 'Use Anchor / Interp. / Extrap. presets to test interpolation vs. extrapolation skewness.' },
      ],
      thingsToTry: [
        { lead: 'Sloppy parameters, sharp predictions:', text: 'Raise Noise σ× to 2.5× on Rational—parameters turn unidentifiable in 2A yet the prediction CI respects y > 0 cleanly (while Delta crosses below zero!).' },
        { lead: 'Inspect Two-Exponential:', text: 'Predictions stay tightly bounded even across the exchange-symmetry fold.' },
        { lead: 'Verify Linear exactness:', text: 'On Linear, the teal Prediction Profile overlaps the dashed pink Delta parabola exactly.' },
      ],
    },
    {
      badge: 'Module 2 · Part 3A',
      title: 'Bootstrap Ensembles: Parametric, Residual & Pairs',
      summary: 'Generate parameter clouds and spaghetti prediction bands empirically by resampling datasets and refitting—watching individual replicates build the ensemble.',
      howToUse: [
        { lead: 'Watch resampling live:', text: 'Click ▶ Draw Replicates or Next b → to inspect single resampled datasets D⁽ᵇ⁾ (top-right) and watch their refits populate Parameter Space and Prediction Space.' },
        { lead: 'Compare the three recipes:', text: 'Parametric adds N(0, σ²) around the initial fit ŷ; Residual adds resampled observed residuals around ŷ; Pairs draws original (t_m, y_m) points directly with replacement.' },
        { lead: 'Tune B and resample:', text: 'Adjust Replicates B or click Resample to test Monte Carlo interval stability.' },
      ],
      thingsToTry: [
        { lead: 'Inspect Pairs multiplicity:', text: 'On Pairs Bootstrap, notice gray skipped points (0×) and enlarged indigo points drawn 2× or 3× in D⁽ᵇ⁾.' },
        { lead: 'Compare against 1A FIM:', text: 'Raise Noise σ× on Rational to watch the teal bootstrap cloud curve along the banana valley beyond the dashed pink FIM ellipse.' },
        { lead: 'Check small vs. large B:', text: 'Set B = 30 and click Resample repeatedly to see why B ≥ 100 stabilizes empirical tail quantiles.' },
      ],
    },
    {
      badge: 'Module 2 · Part 3B',
      title: 'Stress-Testing Bootstrap Assumptions',
      summary: 'Directly test FIM/Delta, Parametric, Residual, and Pairs Bootstrap against Model Inadequacy, Heteroscedastic σ(t), Heavy-Tailed outliers, and Correlated AR(1) noise on shared vertical scales.',
      howToUse: [
        { lead: 'Switch stress regimes:', text: 'Compare 1. Well-Specified, 2. Inadequacy, 3. Heteroscedastic, 4. Heavy-Tailed, and 5. Correlated (AR(1)).' },
        { lead: 'Swap Left / Right methods:', text: 'Defaults to Parametric vs. Pairs, and lets you switch either panel to Resid. on the identical Y-axis scale.' },
        { lead: 'Vary data size M:', text: 'Drag M from 16 to 48 under Inadequacy to see even Pairs shrink around the biased best-fit projection.' },
      ],
      thingsToTry: [
        { lead: 'Pick 3. Heteroscedastic:', text: 'Switch the Left plot to Resid. to see Residual Bootstrap smear noisy right-side errors onto the quiet left, while Pairs stays tight left and wide right.' },
        { lead: 'Pick 4. Heavy-Tailed:', text: 'Notice both Residual and Pairs capture outlier-driven fit volatility that Gaussian Parametric Bootstrap misses.' },
        { lead: 'Pick 5. Correlated:', text: 'Watch Parametric, Residual, AND Pairs all turn overconfident when serial correlation breaks the i.i.d. independence assumption!' },
      ],
    },
    {
      badge: 'Module 2 · Part 4A',
      title: 'Metropolis–Hastings (Random-Walk MCMC) & Diagnostics',
      summary: 'Animate isotropic Gaussian proposals and Metropolis accept/reject decisions over the exact posterior potential U(θ), and diagnose convergence via MSER burn-in, ACF/ESS, and R̂ᵖ.',
      howToUse: [
        { lead: 'Animate MH steps:', text: 'Click ▶ Animate (or Next → to animate 1 step, +250 Steps for instant draws, ↺ Reset to clear) and adjust Speed (0.5×–15×) to watch marginal histograms converge against dashed pink 1C Laplace Gaussians.' },
        { lead: 'Switch Trace vs. ACF:', text: 'Use the top-right diagnostic toggle to inspect multi-walker traces with MSER burn-in alongside autocorrelation decay c(τ).' },
        { lead: 'Test step presets & prior:', text: 'Click Small / Tuned / Large, drag the blue prior triangle μ₀ directly on Parameter Space (or use Prior σ₀, μ₁, μ₂), and note that model, prior, and sampler controls lock while the animation plays (pause to edit).' },
      ],
      thingsToTry: [
        { lead: 'Click Small vs. Large:', text: 'Small steps give high acceptance but huge τ_int; Large steps slam into stiff canyon walls and stall.' },
        { lead: 'Compare with 1C Laplace:', text: 'Raise Noise σ× on Rational to watch the teal MH cloud curve along the banana valley far beyond the dashed pink Laplace ellipse.' },
        { lead: 'Verify convergence gates:', text: 'Check MSER burn-in, Min ESS, and R̂ᵖ < 1.1 before trusting the posterior prediction band.' },
      ],
    },
    {
      badge: 'Module 2 · Part 4B',
      title: 'Affine-Invariant Ensemble Sampling',
      summary: 'Animate Goodman–Weare (2010) stretch moves along partner-walker rays and benchmark autocorrelation & ESS head-to-head against isotropic Random-Walk MH.',
      howToUse: [
        { lead: 'Animate stretch moves:', text: 'Click ▶ Animate, Next → (1 animated move), +250 Steps, or ↺ Reset to watch stretch moves, marginal histograms, and comparative traces grow in lockstep against MH.' },
        { lead: 'Compare ACF & Trace:', text: 'Inspect Ensemble (solid teal) vs. isotropic MH (dashed amber) on the exact same posterior and step budget.' },
        { lead: 'Tune stretch scale & prior:', text: 'Adjust stretch scale a, walker count K, and the draggable Gaussian prior (σ₀, μ₁, μ₂); sidebar controls lock while animating so your running chains stay intact.' },
      ],
      thingsToTry: [
        { lead: 'Watch rays align with canyons:', text: 'Notice how partner-walker rays automatically aim straight down Rational’s diagonal valley with zero gradient information.' },
        { lead: 'Compare traces:', text: 'On the Trace vs. MH tab, contrast the ensemble sampler’s rapid fuzzy mixing (“hairy caterpillar”) against MH’s sluggish drift.' },
        { lead: 'Try Two-Exponential:', text: 'Note how stretch moves still struggle to cross empty barriers between separated modes—setting up 4D Parallel Tempering.' },
      ],
    },
    {
      badge: 'Module 2 · Part 4C',
      title: 'Hamiltonian Monte Carlo (HMC)',
      summary: 'Watch symplectic leapfrog trajectories glide smoothly along curved valleys using gradients −∇U(θ), while monitoring Hamiltonian energy conservation H = U + K.',
      howToUse: [
        { lead: 'Animate leapfrog flight:', text: 'Click ▶ Animate, Next → (1 animated leapfrog roll), +250 Steps, or ↺ Reset to watch fading ghost arcs, marginal histograms, and live trace/ACF converge.' },
        { lead: 'Test HMC presets & prior:', text: 'Click Tuned, Big ε, and U-Turn or drag the blue prior triangle μ₀ on Parameter Space (pause animation first to edit locked parameters).' },
        { lead: 'Flip Raw ↔ Log:', text: 'Switch parameterization to see how Log coordinates eliminate hard positivity wall rejections.' },
      ],
      thingsToTry: [
        { lead: 'Click Big ε:', text: 'Watch total energy H = U + K jump violently instead of staying flat, causing ΔH rejections.' },
        { lead: 'Click U-Turn (L=24):', text: 'Watch long trajectories loop back near their starting point—directly illustrating why NUTS stops before U-turning.' },
        { lead: 'Check ACF vs. MH tab:', text: 'See HMC drop lag-1 autocorrelation close to zero compared against random-walk MH.' },
      ],
    },
    {
      badge: 'Module 2 · Part 4D',
      title: 'Parallel Tempering & Model Inadequacy (T*)',
      summary: 'Distinguish the two distinct uses of temperature T in p_T ∝ exp(−L/T)p(θ): algorithmic replica-exchange mixing across twin modes (exact T=1) vs. inadequacy temperature T* for misspecified models.',
      howToUse: [
        { lead: 'Twin Modes (Steps 1–2):', text: 'Load Two-Exponential and click ▶ Animate, Next →, +250 Steps, or ↺ Reset to watch Cold-Only marginals pile into one peak while Parallel Tempering builds symmetric twin peaks at exact T=1.' },
        { lead: 'Inadequacy T* (Steps 3–4):', text: 'Switch to Inadequacy T* and click ▶ Sweep T, Set T = χ²/dof, or Set T = T* (Sethna) to compare T=1 vs. tempered bands on the same vertical scale.' },
        { lead: 'Move the Gaussian prior:', text: 'Drag the blue prior triangle μ₀ off the diagonal θ₁ = θ₂ (pause first) to see how an asymmetric prior breaks symmetry between the twin modes, or adjust σ₀, μ₁, μ₂ under Inadequacy T*.' },
      ],
      thingsToTry: [
        { lead: 'Compare Cold-Only vs. PT:', text: 'On Two-Exponential, verify the untempered cold chain stays trapped ~100%/0% in one mode while PT achieves balanced twin-mode sampling at exact T=1.' },
        { lead: 'Compare χ²/dof vs. Sethna T*:', text: 'Notice why χ²/dof still narrows as M grows while T* = χ²/P preserves coverage on misspecified data.' },
      ],
    },
    {
      badge: 'Module 2 · Part 5',
      title: 'Head-to-Head Parametric UQ Comparison',
      summary: 'Superimpose FIM/Delta, Laplace, Profile Likelihood, Bootstrap, and MCMC (HMC or Parallel Tempering) on the exact same model, dataset, and query point t*.',
      howToUse: [
        { lead: 'Step through the synthesis:', text: 'Walk from 1. Linear Limit → 2. Curvature → 3. Priors → 4. Multimodality, using the contextual preset button whenever you want to load a textbook example.' },
        { lead: 'Isolate any method pair:', text: 'Click method chips in the top bar (or rows in the Head-to-Head Scorecard) to toggle overlays on both Parameter Space and Input–Output Space.' },
        { lead: 'Probe any query time t*:', text: 'Click directly on the Input–Output plot (or scrub Query t*) to compare all five predictive intervals against the exact capped teal PPL bracket.' },
      ],
      thingsToTry: [
        { lead: 'Verify the Linear limit:', text: 'Switch to Linear with σ₀ ≥ 2.5 and see Width Spread @ t* drop near 1.0× as all five methods coincide.' },
        { lead: 'Expose curvature on Rational:', text: 'Raise Noise σ× to 1.8× on Rational to watch Profile, Bootstrap, and MCMC peel away from symmetric FIM & Laplace ellipses.' },
        { lead: 'Test Priors vs. Likelihood:', text: 'Drag the blue prior triangle μ₀ directly on Parameter Space (or tighten Prior σ₀ to 0.45 and slide μ₁, μ₂) and watch Laplace & MCMC pull toward μ₀ while FIM, Profile, and Bootstrap stay fixed.' },
        { lead: 'Unlock twin modes on Two-Exponential:', text: 'Load Two-Exponential and switch MCMC Engine from HMC to Parallel Temp. to recover both parameter modes while verifying prediction symmetry.' },
      ],
    },
  ],
  'module-3': [
    {
      badge: 'Module 3 · Overview',
      title: 'Profile Likelihood & Identifiability',
      summary: 'Compute exact non-local frequentist confidence intervals and diagnose structural vs. practical unidentifiability.',
      howToUse: [
        { lead: 'Parameter Profile (Sec. 1):', text: 'Re-optimize nuisance parameters to trace the exact nonlinear valley ridge.' },
        { lead: 'Prediction Profile (Sec. 2):', text: 'Directly bound an unobserved prediction q = f(θ; t*) under sloppiness.' },
        { lead: 'Read Wilks threshold:', text: 'Crossings at ΔC = ½χ²₁ define exact asymmetric confidence intervals.' },
      ],
      thingsToTry: [
        { lead: 'Contrast with FIM:', text: 'See where exact profile curves bend asymmetrically away from the FIM parabola.' },
        { lead: 'Trigger unidentifiability:', text: 'Raise Noise σ× until the profile fails to cross the 95% threshold.' },
        { lead: 'Check Prediction Profile:', text: 'Observe sharp predictions even when bare parameters are poorly constrained.' },
      ],
    },
    {
      badge: 'Module 3 · Section 1',
      title: 'Parameter Profile & Nuisance Valley Path',
      summary: 'Fix one parameter and re-optimize the other to trace the exact nonlinear valley ridge.',
      howToUse: [
        { lead: 'Scrub Profile cursor:', text: 'Walk along the valley simultaneously in 2-D parameter space and the 1-D profile.' },
        { lead: 'Switch profiled axis:', text: 'Toggle between θ₁ and θ₂ in the right sidebar.' },
        { lead: 'Check status pill:', text: 'Watch the badge update between Identifiable and Practically Unidentifiable.' },
      ],
      thingsToTry: [
        { lead: 'Linear verification:', text: 'Switch to Linear and verify the exact profile overlaps the dashed FIM parabola.' },
        { lead: 'Rational asymmetry:', text: 'Notice the steep left wall and shallow right tail on Rational.' },
        { lead: 'Raise Noise σ× to 2.5×:', text: 'Watch the profile stay below ΔC = 1.92, revealing practical unidentifiability.' },
      ],
    },
    {
      badge: 'Module 3 · Section 2',
      title: 'Prediction Profile Likelihood',
      summary: 'Directly constrain an unobserved prediction q = f(θ; t*) even when individual parameters are sloppy.',
      howToUse: [
        { lead: 'Move query t*:', text: 'Scrub t* to recompute the exact constrained profile ΔC_PPL(q).' },
        { lead: 'Compare intervals:', text: 'Contrast the shaded teal Prediction Profile CI against dashed magenta Delta CI.' },
        { lead: 'Change confidence:', text: 'Test 68%, 90%, and 95% Wilks thresholds.' },
      ],
      thingsToTry: [
        { lead: 'Crank Noise σ× to 2.5×:', text: 'Parameters turn practically unidentifiable yet q stays physically bounded.' },
        { lead: 'Probe small vs. large t*:', text: 'Notice nonlinear skewness when predictions approach physical positivity limits.' },
        { lead: 'Switch to Two-Exponential:', text: 'Predictions remain well-behaved across the exchange-symmetry fold.' },
      ],
    },
  ],
  'module-4': [
    {
      badge: 'Module 4 · Overview',
      title: 'Bootstrapping & Resampling UQ',
      summary: 'Generate parameter and prediction ensembles by resampling data without local quadraticity or priors.',
      howToUse: [
        { lead: 'Section 1:', text: 'Explore Parametric, Residual, and Pairs Bootstrap clouds against the 95% FIM ellipse.' },
        { lead: 'Section 2:', text: 'Stress-test all three variants under model inadequacy, heteroscedasticity, and heavy tails.' },
        { lead: 'Compare assumptions:', text: 'Note how each variant relaxes stronger distributional assumptions.' },
      ],
      thingsToTry: [
        { lead: 'Compare replicate clouds:', text: 'Watch bootstrap refits follow curved nonlinear valleys naturally.' },
        { lead: 'Break Gaussianity:', text: 'Switch to Model Inadequacy in Section 2 to see Pairs Bootstrap outshine Parametric.' },
        { lead: 'Check small vs. large B:', text: 'Observe Monte Carlo interval stability as replicates B increase.' },
      ],
    },
    {
      badge: 'Module 4 · Section 1',
      title: 'Parametric vs. Residual vs. Pairs Ensembles',
      summary: 'Compare bootstrap clouds on the cost surface and their propagated spaghetti prediction bands.',
      howToUse: [
        { lead: 'Select variant:', text: 'Switch between Parametric, Residual, and Pairs Bootstrap in the sidebar.' },
        { lead: 'Tune replicates B:', text: 'Adjust B from 20 to 140 and click New Seed to test sampling variance.' },
        { lead: 'Compare against FIM:', text: 'Check bootstrap parameter std vs. local FIM std in the metrics strip.' },
      ],
      thingsToTry: [
        { lead: 'Compare clouds on Rational:', text: 'Notice all three variants agree closely on well-specified Gaussian data.' },
        { lead: 'Inspect spaghetti curves:', text: 'See how individual refitted curves weave the empirical 95% band.' },
        { lead: 'Try low B = 20:', text: 'Click New Seed repeatedly to see why B ≥ 100 is recommended for stable tails.' },
      ],
    },
    {
      badge: 'Module 4 · Section 2',
      title: 'Stress-Testing Bootstrap Assumptions',
      summary: 'Pit Parametric vs. Residual vs. Pairs Bootstrap against model inadequacy, heteroscedasticity, and heavy tails.',
      howToUse: [
        { lead: 'Switch stress regime:', text: 'Pick Well-Specified, Inadequacy, Heteroscedastic, or Heavy-Tailed.' },
        { lead: 'Compare side-by-side:', text: 'Contrast Parametric (left) vs. Pairs Bootstrap (right) prediction bands.' },
        { lead: 'Read scorecard table:', text: 'Compare parameter stds and average epistemic band widths across all four methods.' },
      ],
      thingsToTry: [
        { lead: 'Pick Model Inadequacy:', text: 'Parametric Bootstrap & FIM stay dangerously narrow while Pairs Bootstrap widens!' },
        { lead: 'Pick Heavy-Tailed:', text: 'Observe how empirical residual/pairs resampling reflects outlier scatter.' },
        { lead: 'Return to Well-Specified:', text: 'Confirm all methods converge when nominal assumptions hold.' },
      ],
    },
  ],
  'module-5': [
    {
      badge: 'Module 5 · Overview',
      title: 'Bayesian MCMC, HMC & Tempering',
      summary: 'Sample full non-Gaussian posteriors, verify convergence rigorously, and temper posteriors for model inadequacy.',
      howToUse: [
        { lead: 'Section 1 (Samplers):', text: 'Compare Random-Walk MH, Affine-Invariant Ensemble, and HMC with live diagnostics.' },
        { lead: 'Section 2 (Tempering):', text: 'Explore Parallel Tempering ladders and reduced-χ² inadequacy temperature T*.' },
        { lead: 'Check every diagnostic:', text: 'Always verify MSER burn-in, ACF/ESS, and R-hat before trusting samples.' },
      ],
      thingsToTry: [
        { lead: 'Contrast HMC vs. MH:', text: 'See gradient-guided leapfrog dynamics cut autocorrelation dramatically.' },
        { lead: 'Tune temperature T:', text: 'Watch T = T* recover coverage on misspecified data where T = 1 fails.' },
        { lead: 'Toggle Raw vs. Log:', text: 'Log coordinates remove hard positivity walls for smoother HMC trajectories.' },
      ],
    },
    {
      badge: 'Module 5 · Section 1',
      title: 'MCMC Samplers & Post-Processing Diagnostics',
      summary: 'Contrast Random-Walk MH, Affine-Invariant Ensemble, and gradient-guided HMC on the exact same posterior.',
      howToUse: [
        { lead: 'Pick sampler:', text: 'Switch between Random-Walk MH, Ensemble (emcee), and HMC (Leapfrog).' },
        { lead: 'Tune step & prior:', text: 'Adjust Step scale and Prior σ₀ while watching acceptance rate and R-hat.' },
        { lead: 'Inspect all 4 plots:', text: 'Read posterior scatter, walker traces + MSER, ACF c(τ), and marginal histogram.' },
      ],
      thingsToTry: [
        { lead: 'Compare ACF decay:', text: 'Switch MH → Ensemble → HMC and watch τ shrink and ESS jump.' },
        { lead: 'Shrink step scale to 0.04:', text: 'Observe sticky walkers, slow ACF decay, and elevated R-hat warnings!' },
        { lead: 'Tighten Prior σ₀ to 0.4:', text: 'Watch the posterior shift cleanly away from the MLE marker.' },
      ],
    },
    {
      badge: 'Module 5 · Section 2',
      title: 'Parallel Tempering & Model Inadequacy',
      summary: 'Use sampling temperature T both to sample multimodal posteriors and to account for model-form error.',
      howToUse: [
        { lead: 'Scrub Temperature T:', text: 'Move Temp T or click Set T = T* to apply the reduced-χ² inadequacy scale.' },
        { lead: 'Inspect swap rates:', text: 'Read replica-exchange swap acceptance between adjacent ladder rungs.' },
        { lead: 'Compare bands:', text: 'Contrast cold T = 1.0 (magenta) against tempered T (purple) in prediction space.' },
      ],
      thingsToTry: [
        { lead: 'Click Set T = T*:', text: 'Watch the tempered band expand to bracket the true oscillating physics curve.' },
        { lead: 'Check T = 1.0 overconfidence:', text: 'Notice how standard Bayesian inference misses the true signal repeatedly.' },
        { lead: 'Push T = 6.0:', text: 'Observe how overly high temperatures yield conservative, overly wide bands.' },
      ],
    },
  ],
  'module-6': [
    {
      badge: 'Module 6 · Overview',
      title: 'Gaussian Processes & Feature-Space Distance UQ',
      summary: 'Quantify predictive uncertainty across data gaps and extrapolation zones without fixing a rigid parametric form.',
      howToUse: [
        { lead: 'Section 1 (GP):', text: 'Click directly on the plot canvas to add training points and tune kernel hyperparameters.' },
        { lead: 'Section 2 (Distance UQ):', text: 'Compare k-NN, Mahalanobis, and RBF feature distances with NLL error calibration.' },
        { lead: 'Watch data gaps:', text: 'Both panels highlight the interior gap t ∈ [0.85, 1.85] and extrapolation zone.' },
      ],
      thingsToTry: [
        { lead: 'Drop points in the gap:', text: 'Click inside the gray gap in Section 1 to watch GP epistemic variance collapse.' },
        { lead: 'Contrast k-NN vs. Mahalanobis:', text: 'Notice Mahalanobis misses interior holes while k-NN detects them clearly.' },
        { lead: 'Inspect calibration fit:', text: 'See how σ̂(d) converts raw distance units into real predictive error bars.' },
      ],
    },
    {
      badge: 'Module 6 · Section 1',
      title: 'Interactive Gaussian Process Regression',
      summary: 'Separate epistemic data-gap variance from aleatoric observation noise across RBF and Matérn kernels.',
      howToUse: [
        { lead: 'Click anywhere on plot:', text: 'Drop new observations directly onto the canvas (Clear Clicks resets).' },
        { lead: 'Choose kernel family:', text: 'Switch between smooth RBF, Matérn 3/2, and Matérn 5/2.' },
        { lead: 'Tune hyperparameters:', text: 'Scrub length scale ℓ, output σ_f, and noise σ_n while watching Log Marginal Likelihood.' },
      ],
      thingsToTry: [
        { lead: 'Click near t = 1.35:', text: 'Watch both the posterior draws and epistemic band pinch down immediately.' },
        { lead: 'Shrink ℓ to 0.25:', text: 'See uncertainty revert rapidly to the prior between neighboring points.' },
        { lead: 'Compare RBF vs. Matérn 3/2:', text: 'Notice rougher sample draws and slightly wider gap uncertainty for Matérn 3/2.' },
      ],
    },
    {
      badge: 'Module 6 · Section 2',
      title: 'Feature-Space Distance UQ & Calibration',
      summary: 'Compute standardized input-space distances (k-NN, Mahalanobis, RBF) and calibrate them into error bars.',
      howToUse: [
        { lead: 'Switch distance metrics:', text: 'Compare k-NN Euclidean, Mahalanobis, and RBF Kernel distance.' },
        { lead: 'Read 3 linked panels:', text: 'Raw distance d(t) → Calibration scatter σ̂(d) → Final 95% prediction band.' },
        { lead: 'Adjust k or RBF scale:', text: 'Observe how neighborhood size smooths local distance spikes.' },
      ],
      thingsToTry: [
        { lead: 'Switch k-NN → Mahalanobis:', text: 'Watch the interior gap bump vanish because Mahalanobis measures centroid distance!' },
        { lead: 'Switch to RBF Kernel:', text: 'Observe smooth saturation d → 1 in far extrapolation.' },
        { lead: 'Check calibration slope s:', text: 'See how NLL calibration learns baseline noise σ₀ plus distance growth s.' },
      ],
    },
  ],
  'module-7': [
    {
      badge: 'Module 7 · Overview',
      title: 'Conformal Prediction & Calibration Arena',
      summary: 'Construct distribution-free finite-sample intervals and benchmark all UQ methods quantitatively.',
      howToUse: [
        { lead: 'Section 1 (Conformal):', text: 'Compare Split vs. Adaptive Conformal across regimes and verify 100-split coverage.' },
        { lead: 'Section 2 (Arena):', text: 'Pit 6 UQ methods head-to-head with reliability curves, NLL, and CRPS.' },
        { lead: 'Interpret proper scores:', text: 'Seek curves near the diagonal with low Miscalibration, NLL, and CRPS.' },
      ],
      thingsToTry: [
        { lead: 'Test Heavy-Tailed noise:', text: 'Confirm Conformal maintains ≥ 1 − α coverage with zero Gaussian assumptions.' },
        { lead: 'Break exchangeability:', text: 'Select Covariate Shift in Section 1 to watch coverage drop!' },
        { lead: 'Compare in Arena:', text: 'Switch Well-Specified → Model Inadequacy to see every method’s tradeoff.' },
      ],
    },
    {
      badge: 'Module 7 · Section 1',
      title: 'Split vs. Adaptive Conformal Prediction',
      summary: 'Guarantee 1 − α finite-sample coverage under exchangeability, and watch what happens under covariate shift.',
      howToUse: [
        { lead: 'Toggle Split vs. Adaptive:', text: 'Compare constant-width Split Conformal with distance-weighted Adaptive Conformal.' },
        { lead: 'Adjust miscoverage α:', text: 'Slide α from 0.05 (95% target) to 0.25 (75% target).' },
        { lead: 'Switch stress regimes:', text: 'Test Well-Specified, Heteroscedastic, Heavy-Tailed, and Covariate Shift.' },
      ],
      thingsToTry: [
        { lead: 'Pick Heteroscedastic:', text: 'Watch Adaptive Conformal tighten on the left and widen on the right!' },
        { lead: 'Inspect 100-split histogram:', text: 'Verify the empirical coverage distribution concentrates tightly above 1 − α.' },
        { lead: 'Pick Covariate Shift:', text: 'See why exchangeability is essential—OOD test coverage drops below target.' },
      ],
    },
    {
      badge: 'Module 7 · Section 2',
      title: 'UQ Calibration & Head-to-Head Arena',
      summary: 'Score FIM/Delta, Pairs Bootstrap, MCMC (T=1), Tempered MCMC (T*), GP, and Adaptive Conformal side-by-side.',
      howToUse: [
        { lead: 'Pick a stress regime:', text: 'Switch between all five regimes in the right sidebar.' },
        { lead: 'Read reliability diagram:', text: 'Curves below the dashed diagonal are overconfident; above are conservative.' },
        { lead: 'Compare the scorecard:', text: 'Weigh 95% Coverage, Width, Miscalibration Area, NLL, CRPS, and RMSE together.' },
      ],
      thingsToTry: [
        { lead: 'Select Model Inadequacy:', text: 'Watch FIM & T=1 MCMC drop below the diagonal while Tempered MCMC, GP & Conformal recover!' },
        { lead: 'Select Gap & Extrap.:', text: 'Compare nonparametric GP and Conformal against parametric extrapolation.' },
        { lead: 'Select Well-Specified:', text: 'Confirm all six methods align tightly along the ideal calibration diagonal.' },
      ],
    },
  ],
};

export function getModuleSubpageGuide(moduleId: ActiveModuleId, subpage: number): SubpageGuideEntry {
  const entries = MODULE_GUIDES[moduleId];
  return entries[subpage] ?? entries[0]!;
}
