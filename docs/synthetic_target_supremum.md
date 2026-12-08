# Main-text synthetic experiment plan

## Completed deliverables

All 200 paired repetitions and collector/audit 32128708 completed successfully.
The current result root contains the three final vector figures, numerical
panel data, paired comparisons, and `verification.json`. All three million
optimization actions have saved global-gap upper bounds at most 1e-6, with no
unresolved checks or covered regret-bound failures. At kappa=1.5, WLS reduces
mean regret by 66.8% when high variance aligns with high leverage; regret
increases by 8.6% under homoskedastic noise and 11.4% with random high variance.
OLS/WLS coverage is respectively 96.5%/96.5%, 94.5%/94.0%, and 94.5%/97.0%.
The paired coverage-difference interval includes zero in the aligned setting.

The final writeup replaces the synthetic section of
`MEng-Thesis/chapters/12-01-generali-experiments.tex`, with matching details in
`appendices/experimental-details.tex`. Its three regenerated figures and
source/data hashes are under the thesis's
`figures/12-01-generali-experiments/synthetic-target-supremum/`.
The chapter, full thesis and appendix build; the existing four unresolved
theory-appendix references in the full thesis are unrelated to this edit.
All numerical sources and original experiment contracts remain unchanged.

The superseded first-100 interim report is archived with checksums at shared
`scratch-results/synthetic-target-supremum-interim-20261207/index.json`.
The older quadratic draft text and thesis figure copies are archived at
`scratch-results/synthetic-target-supremum-thesis-replacement-20261207/index.json`.
Its original result folder remains intact.

## Question and design

At a fixed calibration design, does leverage weighting preserve simultaneous coverage on the optimization covariates, and does it reduce true decision regret when high-variance observations also have high leverage? Use one fully synthetic experiment with three noise assignments. The main comparison is between the two heteroskedastic assignments, which have identical noise scales on different rows.

| Quantity | Specification |
|---|---|
| Calibration data | 5,000 fixed covariate–action pairs, one response per pair per repetition |
| Optimization data | 1,000 independently drawn, fixed covariates, one free scalar action per covariate |
| Action domain | $\mathcal A=\mathbb R$ |
| Outer repetitions | $R=200$ independent response repetitions on the same design |
| Wild bootstrap | $B=999$ Rademacher draws per fit, $\delta=0.05$, 950th ordered statistic |
| Thresholds | $\tau=\kappa p/5{,}000$, $\kappa\in\{1,1.5,2,3\}$, plus OLS |
| Solver | First-order lower-envelope maximization, numerical global objective-gap tolerance $10^{-6}$ |

The calibration size is comparable to Generali’s 4,999 eligible rows. The separate synthetic optimization cohort keeps continuous-action checks feasible. At 95% coverage, 200 repetitions give a Monte Carlo standard error of about 1.54 percentage points.

## Data-generating process

Independently draw calibration and optimization covariates from $N(0,I_3)$. For each calibration row $j$, draw $a_j\mid x_j\sim N(x_{j1},0.2^2)$. Freeze both cohorts and the logged actions. Use a single Gaussian logging distribution. High leverage is determined from the realized feature matrix.

Define the true mean reward and the fixed predictor by
$$
f(x,a)=-(a-x_1)^2-6.25(a-x_1)^4,\qquad
\widehat f(x,a)=f(x,a-0.2)+0.05.
$$
The oracle action is $x_1$ and the nominal action is $x_1+0.2$. Both functions are 2-strongly concave in the action. The model places its peak one logging standard deviation too high and agrees with the truth at the oracle. At a distance of one logging standard deviation, the quartic contributes one-quarter as much as the quadratic to true regret.

### Residual features to state in the main text

The mean residual is exactly cubic:
$$
g(x,a)=f(x,a)-\widehat f(x,a)
=-0.6(a-x_1)+1.5(a-x_1)^2-5(a-x_1)^3.
$$
Use *every* monomial of total degree at most three in $(x_1,x_2,x_3,a)$, including the intercept, squares, cubes and interactions. In the main text, the full map can be written in one line as
$$
\phi(x,a)=\bigl(x_1^{k_1}x_2^{k_2}x_3^{k_3}a^{k_4}\bigr)_{
 k_1,k_2,k_3,k_4\geq 0,\ k_1+k_2+k_3+k_4\leq3},
 \qquad k_1,k_2,k_3,k_4\in\mathbb Z.
$$
There are $1+4+10+20=35$ coefficients. Fit all 35 to $Y_j-\widehat f(x_j,a_j)$ under both OLS and WLS. Only $x_1$ enters the truth, but the fitted coefficients can use all three covariates. QR and an invertible rescaling of the polynomial basis are suitable for numerical stability.

### Three noise assignments

Let $\Phi$ contain the 5,000 calibration feature rows and compute $h_j=\phi_j^\top(\Phi^\top\Phi)^{-1}\phi_j$. Generate $Y_j=f(x_j,a_j)+s_j Z_j$ with independent $Z_j\sim N(0,1)$.

| Column in every main comparison | Calibration observation SD |
|---|---|
| Homoskedastic | All 5,000 rows have $s_j=\sqrt{0.95(0.1)^2+0.05(1)^2}=\sqrt{0.0595}$. |
| Heteroskedastic 1, randomly located high variance | Choose 250 rows uniformly without replacement, independently of leverage. Assign them $s_j=1$ and all other rows $s_j=0.1$. Freeze the assignment. |
| Heteroskedastic 2, high variance at high leverage | Assign $s_j=1$ to the 250 highest-leverage calibration rows and $s_j=0.1$ elsewhere. Freeze the group across all thresholds. Break any ties by row index. |

Average observation variance is exactly 0.0595 in every column. Give the theorem justification in the main text. Conditional on the design and assignments, the errors are independent and centered, their variances are at least 0.01, and their moment-generating functions satisfy $\mathbb E[\exp(t s_j Z_j)]=\exp(t^2s_j^2/2)\leq\exp(t^2/2)$. The same sub-Gaussian constant $K=1$ works throughout.

## Fitting, bootstrap and evaluation

1. Compare OLS with WLS weights $w_j=\min(1,\tau/h_j)$, with weight one for zero leverage. The four thresholds are 0.007, 0.0105, 0.014 and 0.021. Compute the weights once from the calibration design. Record rank, fraction clipped and minimum information retention $c_n$ at each threshold.
2. In each repetition, use the same Gaussian innovations across noise settings and the same bootstrap multiplier draws across settings and methods. Refresh both independently between repetitions. Within each bootstrap draw, multiply raw fitted calibration residuals by independent Rademacher signs and refit using the same weights.
3. Calibrate the supremum in the theorem on the **1,000 optimization covariates and all real actions**. With $G_W=\Phi^\top W\Phi$, $s_W(x,a)=\sqrt{\phi(x,a)^\top G_W^{-1}\phi(x,a)}$ and $\widetilde g_W$ the fitted residual mean, use
   $$
   T_b^*=\max_{i\in D_{\rm opt}}\sup_{a\in\mathbb R}
   \frac{|\widetilde g_{W,b}^*(x_i,a)-\widetilde g_W(x_i,a)|}{s_W(x_i,a)}.
   $$
   Let $b_W(x,a)=T^*_{(950)}s_W(x,a)$. Use the asymmetric transferred band with lower endpoint $L_W=\widehat f+\min(0,\widetilde g_W-b_W)$ and upper endpoint $U_W=\widehat f+\max(0,\widetilde g_W+b_W)$.
4. For each optimization covariate maximize $L_W(x_i,\cdot)$ by first-order optimization. Check the global objective gap on the actual piecewise-smooth lower envelope. Modify the pilot’s quadratic tail bound for the new quartic predictor: $L_W\leq\widehat f$ gives a bounded interval in which any improvement over a returned value could occur. For the bootstrap supremum at one covariate, the numerator is $|P(a)|$ for a cubic polynomial and the squared denominator is a positive polynomial $D(a)$ of degree at most six. Finite nonzero extrema satisfy $2P'(a)D(a)-P(a)D'(a)=0$. Include the limits at both tails and handle constant ratios. Reuse the pilot's polynomial sign checks for continuous-action coverage. A display grid is only for rendering.
5. For each method and repetition, save the single joint coverage indicator, cohort-mean true regret, full widths at the oracle actions and certified solver gaps. On covered repetitions verify the pointwise regret inequality for every customer using $U_W(x_i,x_{i1})-L_W(x_i,x_{i1})$ plus the customer’s certified gap bound. Report unresolved numerical checks explicitly.

## Main-text figures in order

**Figure 1. Simultaneous coverage versus leverage threshold.** Three side-by-side panels in the noise order above. Use $\kappa=\tau/(p/n_{\rm cal})$ on the horizontal axis and empirical simultaneous coverage on the vertical axis. Each WLS point is the fraction of repetitions in which $L_W(x_i,a)\leq f(x_i,a)\leq U_W(x_i,a)$ holds for *every* optimization covariate and *every* real action. Add pointwise 95% Wilson Monte Carlo intervals, the OLS reference with its interval, and a distinct horizontal 95% nominal target. One repetition contributes one indicator. Coverage is assessed separately at each prespecified threshold.

**Figure 2. True regret versus leverage threshold.** Same columns, thresholds and WLS/OLS styling. For each returned action $\widehat a_i$, true regret is
$$
f(x_i,x_{i1})-f(x_i,\widehat a_i)
=(\widehat a_i-x_{i1})^2+6.25(\widehat a_i-x_{i1})^4.
$$
Average across the 1,000 optimization customers first, then across repetitions. Show 95% Monte Carlo intervals computed from the 200 repetition means and an OLS reference in each panel. Nominal regret is exactly **0.05** and oracle regret is **0** in every panel. Label the nominal value above the panels if a line at 0.05 would obscure the calibrated methods. Report the paired WLS-minus-OLS regret difference at $\kappa=1.5$ and the global-gap check in the accompanying text.

**Figure 3. Representative bands.** Use repetition 0 of heteroskedastic setting 2 and $\kappa=1.5$. Before generating outcomes, select the logged calibration rows nearest the median and 99th percentile of calibration leverage. At each selected covariate show $f$, $\widehat f$ and the transferred OLS/WLS bands against $a-x_1$. Mark the logged action, oracle, nominal action and lower-envelope maximizers. These two calibration examples illustrate what the weights do. Figures 1 and 2 evaluate the independently drawn optimization cohort.

Produce vector PDFs and the numerical panel data. Reuse the existing polynomial residual runner and numerical checks as appropriate, with a new run configuration. The pilot uses shifted-quadratic functions, injected action offsets, two noise settings and a coefficient-ellipsoid bootstrap critical value. The new run uses the quartic pair, single Gaussian logging rule, all three assignments and the target supremum above. Time one full repetition before scheduling production, since the target-supremum bootstrap is the main computational change.

[Existing simulation manifest](https://github.com/anakhag07/generali-pricing-simulation/blob/main/manifests/synthetic-manuscript-weighting.json) · [Simultaneous-band construction](https://github.com/anakhag07/MEng-Thesis/blob/main/chapters/simultaneous-confidence-bands.tex) · [Pessimistic regret guarantee](https://github.com/anakhag07/MEng-Thesis/blob/main/chapters/pessimistic-optimization.tex)

## Execution contract (December 7 revision)

The user confirmed the coverage target is the 1,000 independent, fixed
optimization covariates crossed with all real actions. Condition on both
cohorts and the variance assignments. Residual correctness holds globally
for this explicit cubic. The full 35-dimensional feature space is retained;
centering on x1 and rescaling the action coordinate changes only its basis.
No observed optimization responses are generated or used. The noise exists
only at the 5,000 observed calibration pairs; every off-grid function query
uses the stated deterministic polynomial. Plot samples only render curves.

Extend `wild_bootstrap_envelopes` / `polynomial_residual` with
`protocol: thesis_target_supremum`. Keep the old protocol and completed
contracts intact. Use the existing repository first-order solver for every
reported oracle, nominal and lower-envelope action. Root calculations
calibrate statistics, certify gaps, or initialize repository solves.

Seeds retain the pilot's named roots: contexts 202612021 (with the named
independent-optimization child), actions 202612022, profile 202612023
(frozen random high-variance assignment), observations 202612024, and
method 202612025 (paired Rademacher signs). Response and multiplier children
are indexed by repetition. High-leverage assignment is deterministic.

At 200 repetitions near 95% coverage, Monte Carlo standard error is
1.54 percentage points. One joint indicator per repetition is evaluated
separately for each noise/method combination. Unknown checks keep their
place in the denominator; report success/total and (success+unknown)/total
bounds and their conservative Wilson envelope. Do not select thresholds
or seeds from coverage or pricing outcomes.

Keep the compact Generali Matplotlib style: white background, regular fonts,
automatic constrained layout, 16/14/12/10-point title/axes/labels/ticks,
OLS blue and WLS in the existing optimized-allocation color. Save only
vector PDFs plus numerical panel data. Figure 3's calibration examples are
illustrative and are not added to the coverage target.

Implementation checks: exact residual recovery with all 35 features;
bootstrap refit and continuous-supremum parity including tails/constant
ratios; independent polynomial-sign coverage and global-gap checks;
finite-difference derivatives and repository oracle/nominal recovery.
Time one full repetition on a compute node before submitting the remaining
199. Record per-stage runtime, numerical fallback counts, memory and
projected elapsed time at the actual array concurrency.

## Measured timing and launch

Numerical sources are frozen at `65c2c69`. Full-size pilot job 32127601
completed repetition 0 in 132.1 numerical seconds (175 seconds Slurm elapsed,
600636 KiB peak memory). All 15,000 selected actions have certified gaps at
most 1e-6, with no unresolved coverage/gap checks. The independent audit
matched 6,000 exhaustive bootstrap fibers; safe upper-bound pruning skipped
97.3% of fiber root calculations on average. The pilot remains repetition 0.

Array 32128621 runs repetitions 1--199 with eight concurrent one-CPU workers,
4 GiB memory and a 15-minute scheduler limit per repetition. The pilot projects
55 minutes of scientific work at full concurrency, or about 73 minutes using
its full job elapsed time; plan for 1--1.5 hours plus queue/preemption delays.
Collector/audit job 32128708 follows successful completion of the array.
The current result folder is `results/synthetic-manuscript-target-supremum/`;
`execution.json` records the measured estimate and scheduler settings.

The completed code checks comprise 33 focused tests, the repository CPU demo,
an end-to-end small smoke and its three visually checked vector PDFs, plus
the full-sized pilot audit. Reporting and validation companions do not alter
the frozen numerical source contract. The initial Generali stack is separately
published as PRs #204--#208 for user review and merge.

## Interim review and scheduler recovery

The December 7 interim report uses the fixed first 100 repetitions (indices
0--99), rather than whichever jobs finish fastest. Reproduce with
`python scratch/report_synthetic_target_interim.py <project> --repetitions 100`.
It writes a separate `interim-report/` containing the three main figures,
an additional paired WLS-minus-OLS regret figure, and their numerical data.
Archive an existing interim report before refreshing it. The original contract
and planned 200 repetitions remain unchanged. Monte Carlo intervals at this
interim inspection are exploratory and are not adjusted for repeated looks.

At kappa=1.5, the first 100 repetitions give 67.3% lower mean true regret for
WLS when high variance aligns with high leverage; regret is 8.8% higher under
homoskedastic noise and 16.3% higher with randomly located high variance.
The aligned setting has OLS/WLS simultaneous coverage 97%/99%; this does not
establish a coverage improvement. All 1.5 million selected interim actions
have saved global-gap upper bounds at most 1e-6, with no unresolved checks or
covered regret-bound failures. The representative calibration slices are
illustrative; coverage and regret use the independent optimization cohort.

Original array task 121 timed out without an experiment output; Slurm recorded
0.104 CPU seconds and 16,688 KiB peak memory. Retry array 32140866 repeats only
that missing index, preserving the frozen numerical source and random streams,
with a 30-minute limit and node1330 excluded. It completed in 2m33s. Collector
32128708 now depends on `afterany:32128621,afterok:32140866`, so the original
timeout cannot permanently block collection. Its strict 200-repetition checks
still reject missing or incompatible results. Scheduler history and status are
recorded in the result folder's mutable `execution.json` companion.
