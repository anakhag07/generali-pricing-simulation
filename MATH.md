# Mathematical Reference

This file records the mathematics implemented by the repository. It documents
verified behavior; it does not override the implementation.

## Outline

1. [Purpose, precedence, and conventions](#1-purpose-precedence-and-conventions)
2. [Real-data inputs and feature processing](#2-real-data-inputs-and-feature-processing)
3. [Policies and feature maps](#3-policies-and-feature-maps)
4. [Pricing objectives](#4-pricing-objectives)
5. [Objective composition and constraints](#5-objective-composition-and-constraints)
6. [Real-data analysis quantities](#6-real-data-analysis-quantities)
7. [Uncertainty and lower bounds](#7-uncertainty-and-lower-bounds)
8. [Gradients and estimators](#8-gradients-and-estimators)
9. [Optimization rules](#9-optimization-rules)
10. [Implementation and verification index](#10-implementation-and-verification-index)

## 1. Purpose, Precedence, and Conventions

Resolve disagreements in this order:

1. current implementation in the relevant source module;
2. tests;
3. this file;
4. `README.md`;
5. `AGENTS.md`.

A mismatch is a maintenance bug: reconcile the lower-priority source in the
same change. The repository minimizes objectives. For customer $i$, $x_i$ is
state, $u_i=\pi_\theta(x_i)$ is the relative price change, and $\theta$ is the
policy parameter. Reported profit is the negative of pricing cost. Population
averages use $n^{-1}\sum_i$ unless stated otherwise.

The stable sigmoid is defined separately on the two numerical branches:

$$
\sigma(z)=(1+e^{-z})^{-1},\qquad z\geq 0,
$$

$$
\sigma(z)=e^{z}(1+e^{z})^{-1},\qquad z<0.
$$

Its derivative is $\sigma'(z)=\sigma(z)(1-\sigma(z))$.

Source: `src/objective/_math.py::_sigmoid`.

## 2. Real-Data Inputs and Feature Processing

### 2.1 Immutable rows and column roles

`src/data/dataset-train-test.csv` is the canonical semicolon-separated source. Loaders
never modify it. They select columns and stable zero-based CSV row positions,
then transform copies in memory.

This is the legacy training/test population, not a decision about the next
optimization cohort. `dataset-calibration-split.csv` supplies only `split=held_out`
rows for calibration, subject to the existing feature and training-ID exclusions.
`dataset-heldout-prev-year.csv` is reserved for fitting phi. The latter contains
2022 policy starts (mostly 2023 ends); its loss field requires decimal-comma parsing
and its observed-versus-predicted origin is unverified. See
`docs/calibration_inputs_eda.md`. No new optimization cohort or phi fit is selected here.

A row is eligible when every `REQUIRED_DATASET_COLUMNS` value is present.
Seeded cohorts are sorted samples without replacement from eligible positions.
Saved row positions plus their digest identify a replayable cohort.

- Acceptance state is the 19 `ACCEPTANCE_STATE_COLS`, including premium.
- Loss state is the 18 `LOSS_FEATURE_COLS`, excluding premium.
- `X_policy_premium` is also read separately for revenue.
- Policy-generated `U` is appended only to acceptance-model input.
- Historical `U`, `is_churn`, `Y_G_Loss`, IDs, dates, and
  `X_upcoming_premium` are diagnostic or lookup fields, not objective state.

An `id` may be retained only as a spline-curve lookup key.

Sources: `src/data/dataset_metadata.py`, `src/data/loader.py`.

### 2.2 Saved artifact transform

Let $r\in\mathbb{R}^{d}$ be numeric source columns, $\mu$ the saved training mean,
and

$$
\Sigma=Q\mathrm{diag}(\lambda_1,\ldots,\lambda_d)Q^{\top},
\qquad \tilde\lambda_j=\max(\lambda_j,\varepsilon).
$$

Without PCA,

$$
z_{\rm num}=(r-\mu)Q\mathrm{diag}(\tilde\lambda_j^{-1/2})Q^{\top}.
$$

With $k$ PCA components,

$$
z_{\rm num}=(r-\mu)Q_{[:,1:k]}
\mathrm{diag}(\tilde\lambda_1^{-1/2},\ldots,\tilde\lambda_k^{-1/2}).
$$

For categorical column $c$, training-order categories define mapping $m_c$.
Missing values become `__MISSING__`; unseen values receive code $|m_c|$. The
encoded value is

$$
z_c=\frac{m_c(c)}{\max(|m_c|,1)}.
$$

Numeric outputs precede categorical outputs. Estimator input is reindexed to
`feature_names_in_` when present.

Source: `src/data/feature_processor.py::FeatureProcessor`.

### 2.3 Model and policy frames

Acceptance follows

$$
x_{\rm raw,acc}\longrightarrow z_{\rm acc}
\longrightarrow[z_{\rm acc},U]\longrightarrow\widehat{a}(x,U).
$$

Loss follows

$$
x_{\rm raw,loss}\longrightarrow z_{\rm loss}\longrightarrow\widehat{L}(x)
$$

and never receives `U`. Class 1 is interpreted using the artifact's recorded
acceptance/churn target orientation.

By default the policy reuses acceptance-side processed state. Optional policy
preprocessing applies a second fitted transform
$z_{\rm acc}\mapsto z_{\rm policy}$ without changing black-box model input.
Saved policies record both preprocessing stages and the feature map separately.

Sources: `src/data/loader.py::ModelArtifactBundle.model_frame`,
`src/objective/objectives/generali/model_based.py`,
`src/objective/policy_preprocessing.py`, `src/experiments/policy_artifacts.py`.

## 3. Policies and Feature Maps

Feature maps return $\varphi(x)$; linear and bounded heads prepend an intercept:

$$
\phi(x)=[1,\varphi(x)].
$$

Identity uses $\varphi(x)=x$. For total degree $D$,

$$
\mathcal{A}_D=\lbrace \alpha\in\mathbb{N}_{0}^{d}:1\leq|\alpha|_1\leq D\rbrace,
\qquad \varphi_D(x)=[x^{\alpha}:\alpha\in\mathcal{A}_D],
$$

giving $\binom{d+D}{D}$ head parameters including the intercept.

The additive Chebyshev map uses

$$
t_j=\mathrm{clip}(x_j/s,-1,1),\quad
T_0=1,\quad T_1=t,\quad T_k=2tT_{k-1}-T_{k-2},
$$

and concatenates $T_1(t_1),\ldots,T_D(t_d)$ by degree. It has $dD$ mapped
features and no interactions.

Policy heads are

$$
u_{\rm constant}=\theta_0,
\qquad
u_{\rm linear}=\theta^{\top}\phi(x),
$$

$$
u_{\rm bounded}=l+(h-l)\sigma(\theta^{\top}\phi(x)),
$$

with

$$
\nabla_\theta u_{\rm bounded}
=(h-l)\sigma(z)(1-\sigma(z))\phi(x).
$$

The MLP policy is

$$
h_1=\tanh(W_1\varphi(x)+b_1),\quad
h_2=\tanh(W_2h_1+b_2),\quad
u=0.5-\sigma(W_3h_2+b_3).
$$

Source: `src/objective/policy.py`.

## 4. Pricing Objectives

### 4.1 Fixed regression benchmark

$$
a=\sigma(\beta_1^{\top}x+\beta_2u),\quad
L=\beta_3^{\top}x,\quad R=\beta_4u,
$$

$$
f(u;x)=a(L-R),
\qquad
\frac{\partial f}{\partial u}=\beta_2a(1-a)(L-R)-a\beta_4.
$$

Source: `src/objective/objectives/synthetic/fixed_regression.py`.

### 4.2 Planted logistic benchmark

Let $z=\alpha u+\beta^{\top}x+b$ and
$p^{\star}(x)=\sigma(\alpha u^{\star}+\beta^{\top}x+b)$. Then

$$
f(u;x)=\log(1+e^{z})-p^{\star}(x)z,
\qquad
\frac{\partial f}{\partial u}=\alpha(\sigma(z)-p^{\star}(x)).
$$

The unique action optimum is $u^{\star}$.

Source: `src/objective/objectives/synthetic/planted_logistic.py`.

### 4.3 Real-data model objective

For premium $p(x)$, acceptance $a(x,u)$, and predicted or observed loss $L(x)$,

$$
f(u;x)=a(x,u)[L(x)-(1+u)p(x)].
$$

The optimizer minimizes $J(\theta)=n^{-1}\sum_i f(\pi_\theta(x_i);x_i)$.
Displayed customer profit is

$$
P_i(u)=-f(u;x_i)=a(x_i,u)[(1+u)p(x_i)-L(x_i)].
$$

For GLM logit $g(x)+\beta_u u$,

$$
\frac{\partial a}{\partial u}=\beta_u a(1-a),
\qquad
\frac{\partial f}{\partial u}
=\frac{\partial a}{\partial u}[L-(1+u)p]-ap.
$$

Spline acceptance is one minus monotone churn. Exact analysis splines use
constant-left and clipped-linear-right behavior outside $[0,0.16]$.

Sources: `src/objective/objectives/generali/model_based.py`,
`src/data/monotone_spline_xgb.py`, `src/reporting/real_data.py`.

### 4.4 Synthetic ladder and proof benchmark

The strongly convex rung is

$$
f(w)=\frac{1}{2}(w-w^{\star})^{\top}A(w-w^{\star}),
\qquad \nabla f(w)=A(w-w^{\star}),
$$

where $A=Q\mathrm{diag}(\lambda)Q^{\top}$ has eigenvalues in
$[\mu,\mu\kappa]$.

The smoothed nonconvex rung is

$$
f(w)=\frac{1}{2}\Vert w-w^{\star}\Vert ^{2}
-a_0e^{-\Vert w-w^{\star}\Vert ^{2}/(2s_0^{2})}
-\sum_j a_j\psi\!\left(\frac{\Vert w-c_j\Vert ^{2}}{\rho_j^{2}}\right),
$$

where $\psi(s)=e^{1-1/(1-s)}$ for $0\leq s<1$ and zero otherwise. Disjoint
supports, positive clearance from $w^{\star}$, and
$a_j<\frac{1}{2}(\Vert c_j-w^{\star}\Vert -\rho_j)^{2}$ preserve the unique global minimum.
Piecewise convex and double-well rungs remain explicit structural stubs.

The proof-validation objective is

$$
f(x)=x^{2}+\frac{1}{2}(\sin x-x),
$$

with $f''(x)\in[1.5,2.5]$, $x^{\star}=0$, and $|f'''(x)|\leq0.5$.

Sources: `src/objective/objectives/synthetic/ladder.py` and
`proof_validation.py`.

## 5. Objective Composition and Constraints

Manifest modifications are applied in listed order. `base_value` methods expose
the wrapped unmodified objective for reporting.

An action bias gives $\widehat{M}(x,u)=M(x,u)+b(x,u)$. Implemented fields include

$$
b_{\rm linear}(u)=-\lambda u,
\qquad
b_{\rm hinge}(u)=-\lambda(u-h)_+.
$$

For knots $(v_j,b_j)$, `NaturalCubicActionBias` uses natural cubic spline $S_b$:

$$
b(u)=\lambda S_b(\mathrm{clip}(u,v_1,v_m)).
$$

Its derivative is $\lambda S_b'(u)$ inside $(v_1,v_m)$ and zero outside.

Noise gives $\widehat{M}=M+\delta$. Homoskedastic noise has scale $\sigma_0$;
heteroskedastic noise scales the same query-keyed unit-normal field by
$\sigma_0+\gamma|u-u_c|$. Noisy objectives intentionally have no analytical
gradient.

For mean acceptance $\bar a(\theta)$ and floor $a_{\min}$, the smooth penalty is

$$
s=\tau\log(1+e^{(a_{\min}-\bar a)/\tau}),
\qquad
J_{\rm pen}=J+\lambda s^{2}.
$$

The Lagrangian form is

$$
J_{\rm lag}=J+\lambda(a_{\min}-\bar a).
$$

Direct trust-constr enforcement instead solves

$$
\min_\theta J(\theta)
\quad\text{subject to}\quad
\bar{a}(\theta)\geq a_{\min}.
$$

Sources: `src/objective/modifications/`.

## 6. Real-Data Analysis Quantities

For descriptive residual diagnostics at each historical action $a_i=U_i$, let
$c_i$, $p_i$, $v_i$, and $\ell_i$ denote row $i$ of `is_churn`,
`X_policy_premium`, `X_upcoming_premium`, and `Y_G_Loss`, respectively.
Check $v_i=(1+a_i)p_i$ before computing

$$
Y_i=(1-c_i)(v_i-\ell_i),\qquad
\widehat Y_{i,m}=\widehat q_m(X_i,a_i)[(1+a_i)p_i-\widehat L_m(X_i)],
\qquad r_{i,m}=Y_i-\widehat Y_{i,m}.
$$

Here $\widehat q_m$ is predicted acceptance. The two comparisons use logistic
acceptance with Ridge loss (GLM), and exact monotone-spline XGBoost acceptance
with XGBoost loss. $Y_i$ uses the dataset loss target and the established
historical-profit convention; it is not the unknown conditional mean function.
These descriptive saved-model residuals contain outcome variation and model
error, and are not claimed to be out-of-sample. No residual basis is fitted.
Optional central plot views select the inclusive empirical 2.5th--97.5th
residual percentiles separately for each model. With action trimming, intersect
these rows with the same marginal action percentiles from the original cohort;
the intersection generally retains less than 95%. Report the exact bounds and
counts. Vector density views count all selected observations without smoothing
or subsampling. These display selections do not change the saved residuals.
Source: `scratch/plot_generali_profit_residuals.py`.

Representative Generali slices reuse the wild-report `_slice_indices` rule:
stable sort by Euclidean context norm and take ranks $0$, $\lfloor(n-1)/2\rfloor$,
and $n-1$. The common context for both predictors is the un-clipped numeric block
of the frozen GLM acceptance preprocessor (centered and whitened using its saved
parameters). Action, outcomes, and arbitrary categorical label codes are excluded
from this distance; the predictors still receive all their original features.
Only $Y_i$ at the logged $a_i$ is observed. Lines across actions are model
predictions, not true curves or observed residual functions.

Elasticity-selected saved-band slices instead reuse
`experiments.sensitivity_buckets.glm_price_derivative_matrix` and
`split_sensitivity_tertiles`. For logistic acceptance $q_i(u)$ with action-logit
coefficient $b_u$, the ranking score is
$s_i=|\partial q_i(u_{ref})/\partial u|=|b_u|q_i(u_{ref})(1-q_i(u_{ref}))$.
This is local price sensitivity, not dimensionless economic elasticity. The
default $u_{ref}$ is the median logged action of the unchanged saved cohort.
Stable-sort the scores, split them into three equally sized rank groups (up to
one row), and take rank $\lfloor(m-1)/2\rfloor$ within each group of size $m$.
The same selected source rows appear under both predictors. This selection
does not optimize an action or alter the saved band. Source:
`scratch/generali_wild_slices.py`, through `--explore-wild --wild-elasticity`.

The slide report's observed-profit capture statistic is
$N^{-1}\sum_{i\in I}\mathbf{1}_{\{L_i(a_i)\leq Y_i\leq U_i(a_i)\}}$,
where $N=|I|$ and $I$ is explicitly the full saved cohort, a logged-action
subset, an elasticity tertile, an observed-churn group, or the three illustrated
records. Every comparison uses that record's logged action and unchanged
transferred endpoints. This is an in-sample description of realized outcomes;
it is not coverage of the unknown conditional mean. Residual-interval capture
uses $|R_i-\widetilde g_i|\leq w_i$ and is retained separately. Signed transfer
contains this residual interval, so residual capture implies profit-envelope
capture; the report checks this inclusion for every row.

Residual shape diagnostics use empirical quantiles and SciPy's skewness and
excess kurtosis (normal reference: both zero). Q-Q coordinates standardize each
displayed distribution by its own population mean and standard deviation. The
central-95% view is deliberately truncated, not a normality test. Action-bin
means/medians and 10th--90th percentiles describe pooled logged outcomes;
percentile ribbons are not confidence bands or fixed-customer uncertainty.

Observed-outcome splits use the original binary `is_churn` labels: 0 for renewed,
1 for churned. Under the stated profit convention, churned residuals equal
$-\widehat Y_i$. Each full group is retained in summary statistics; the optional
central-95% histograms trim residual quantiles separately within each group and
model and normalize each displayed histogram to unit area. Conditioning on the
realized outcome need not preserve zero-mean residuals even for a correct
expected-profit model. These diagnostic groups do not supply a pre-decision
feature for $\phi$, and mean-response wild bands do not establish coverage of
individual realized outcomes in both groups.

The first Generali wild baseline fits a separate affine residual correction for
each frozen predictor, using $\phi(z,a)=(1,z^{\mathsf{T}},a)^{\mathsf{T}}$ with the
same 11 saved whitened numeric coordinates (13 coefficients). An 80/20 split of
unique customer IDs assesses this correction; repeated IDs stay together.
Full-data refits use every eligible row. This is not a holdout claim for the
original frozen predictor or its saved preprocessing. Residual $R^2$ compares
post-fit squared error with squared deviations from the evaluated subset's
residual mean; RMSE/MAE also compare against the original zero correction.

For the full design $\Phi=QR$, the existing `WildLinearDesign` fits
$\widetilde g=\phi^{\mathsf{T}}\widehat\beta$ to $Y-\widehat f$ and bootstraps
the raw post-fit errors with paired Rademacher signs. Its established statistic
takes the standardized error supremum over observed contexts and all real
actions, analytically including action-tail limits. With its empirical
$(1-\delta)$ order statistic $c$, the residual half-width is
$w(z,a)=c\|R^{-\mathsf{T}}\phi(z,a)\|_2$ and the residual band is
$[\widetilde g-w,\widetilde g+w]$. The transferred profit envelope is
$[\widehat f-[w-\widetilde g]_+,\widehat f+[w+\widetilde g]_+]$.
This uses the unchanged constructions in §7.9, with no model-based truth curve.

Nominal 95% calibration on these data is exploratory: adequacy of the affine
conditional-mean model, error independence and wild-bootstrap regularity are
unverified. Report leverage and holdout error, and retain unknown coverage.
The inherited row-wise multipliers do not address possible dependence within
repeated customer IDs. Residual-mean uncertainty is distinct from predictive
coverage of individual renewal/churn outcomes. Larger bases may improve fit
while increasing variance and leverage; better fit does not imply a narrower
or better-calibrated band. Source: `scratch/generali_residual_wild.py`, invoked
through the existing residual comparison driver.

The downstream Generali replay averages the existing customer endpoints at a
common action only for visualization: $\overline{L}(a)=n^{-1}\sum_i L_i(a)$,
$\overline{U}(a)=n^{-1}\sum_i U_i(a)$. Transfer and clipping precede averaging.
The optimizer instead maximizes $n_{opt}^{-1}\sum_{i\in I_{opt}}L_i(\pi_\theta(x_i))$
with each customer's own fitted residual and QR width. It never optimizes the
averaged curve or evaluates that curve at a mean personalized action.

For exact cached affine evaluations, let
$v_i=R^{-\mathsf{T}}(1,z_i^{\mathsf{T}},0)^{\mathsf{T}}$ and
$t=R^{-\mathsf{T}}e_a$. Then $w_i(a)=c\sqrt{\|v_i\|^2+2a v_i^{\mathsf{T}}t+a^2\|t\|^2}$
and $w_i'(a)=c(v_i^{\mathsf{T}}t+a\|t\|^2)/\sqrt{\|v_i\|^2+2a v_i^{\mathsf{T}}t+a^2\|t\|^2}$.
Together with $g_i'(a)=\widehat\beta_a$, this gives
$L_i'(a)=\widehat f_i'(a)-\mathbf{1}\{w_i(a)>g_i(a)\}(w_i'(a)-\widehat\beta_a)$,
using the established zero derivative at the positive-part kink. Values and
derivatives are checked against the existing saved-band replay implementation.

The presentation's downstream policy is
$\pi_\theta(x)=-0.1+0.3\mathrm{sigmoid}(\theta_0+\theta_x^{\mathsf{T}}\psi(x))$,
where $\psi$ replays the saved 19-feature policy preprocessing; it is distinct
from residual basis $\phi$. The saved 20,000-row cohort and acceptance floor
0.8787745289312372 are retained. Repository first-order trust-constr maximizes
the sample mean customer-specific LCB subject to that mean predicted acceptance
floor, starting at a constant 0.08. A matched nominal-profit policy provides a
reference. Full-cohort profit summaries evaluate each policy's personalized
actions, without asserting observed counterfactual profit or global optimality.

For profit matrix $P_{ij}=P_i(u_j)$,

$$
\mu_j=\frac{1}{n}\sum_iP_{ij},
\qquad
s_j=\sqrt{\frac{1}{n}\sum_i(P_{ij}-\mu_j)^{2}},
$$

$$
m_j=\mathrm{median}_iP_{ij},
\qquad
\mathrm{MAD}_j=\mathrm{median}_i|P_{ij}-m_j|.
$$

MAD is raw unless a displayed quantity explicitly multiplies it by $1.4826$.

Customer/action support uses clipped saved-whitened numeric coordinates and
one-hot categorical coordinates divided by $\sqrt{2}$. For neighbors $N_i$,
state weights $q_{ik}$, action bandwidth $b$, and historical action $U_k$,

$$
S_i(u)=\sum_{k\in N_i}q_{ik}
\exp\left[-\frac{1}{2}\left(\frac{U_k-u}{b}\right)^{2}\right].
$$

The normalized coverage penalty is

$$
W_i(u)=c\left(1-\frac{S_i(u)}{\max_vS_i(v)}\right).
$$

Marginal action support uses

$$
n_{\rm eff}(u)=\frac{(\sum_iw_i(u))^{2}}{\sum_iw_i(u)^{2}},
\qquad
w_i(u)=\exp\left[-\frac{1}{2}\left(\frac{U_i-u}{b}\right)^{2}\right].
$$

Customer response grids use piecewise-linear interpolation; the derivative is
the slope of the containing interval. A grid may render or interpolate an
objective but never selects a reported optimum.

Sources: `src/reporting/profit_dispersion.py`, `src/reporting/real_data.py`,
`src/data/coverage.py`, `src/objective/gridded.py`.

### Manuscript calibration-XGB naive policy

The `--naive-optimization` revision uses only rows labeled `held_out` in
`dataset-calibration-split.csv`, optionally excluding IDs present in `train`.
It evaluates the two frozen `calibration-xgb` models directly, without fitting
an acceptance model, loss model, residual model, or uncertainty band. With
baseline premium $P_i$, predicted loss $\widehat L_i$, and acceptance
$\widehat q_i(u)$, its objective and policy are

$$
\widehat f_i(u)=\widehat q_i(u)((1+u)P_i-\widehat L_i),\qquad
\pi_\theta(x_i)=-0.1+0.3\,\mathrm{sigmoid}(\theta^\top[1,z_i]),\qquad
\min_\theta-\frac{1}{n}\sum_i\widehat f_i(\pi_\theta(x_i)).
$$

Here $z_i$ uses the supplied artifact's context transform followed by
held-out-only standardization and whitening, with covariance eigenvalues
floored at $10^{-6}$ and no PCA truncation. If enabled, the acceptance constraint
uses the exact frozen-model historical mean, $n^{-1}\sum_i\widehat q_i(U_i)$.
Both objective and constraint Jacobians use repository scalar-action
Stein difference (section 8), with independent Gaussian streams and exact
sigmoid policy Jacobians. Policy outputs are bounded; Gaussian model probes
are not clipped or truncated and use the original trees at every queried action.
The numerical objective and constraint values remain unsmoothed; a smoothed
gradient surrogate is not a global or stationary-point certificate for trees.

The explicitly authorized `training_covariates` revision instead optimizes over
labeled training covariates, excluding policy IDs present in the reserved
held-out split. It loads no observed outcomes or OOF columns. The supplied
predictors remain fixed; policy whitening and the historical predicted-acceptance
floor are computed on the training cohort. The original held-out contracts are
unchanged. Two sigmas, .05 and .005, share the same 300-step budget and m=50.

For fixed covariates, tree acceptance is constant between consecutive native
action split thresholds. Let the distinct float32 thresholds be $t_1<\cdots<t_K$
and let $a_{32}$ be the same float32 action passed to XGBoost. Cache the original
model probability $Q_{ki}$ for each interval and context. Then evaluate

$$
k(a)=\sum_{j=1}^K \mathbf{1}[a_{32}\geq t_j],\qquad
\widehat q_i(a)=Q_{k(a),i},\qquad
\widehat f_i(a)=Q_{k(a),i}((1+a)P_i-\widehat L_i).
$$

The native tree comparator is strict on the left, so equality enters the right
interval. Include both outer intervals; do not clip perturbations to policy
bounds. Cache probabilities by calling the supplied model, preserving its
floating-point tree aggregation and link function. Profit arithmetic uses the
original float64 action as before. This is exact model memoization, not a fitted
surrogate or an optimization grid. Validate values at and adjacent to thresholds
and equality of repository Stein gradients/optimizer trajectories.

At the common reference $u_0=\mathrm{median}_i U_i$, descriptive sensitivity is
$d_i=[\widehat q_i(u_0+h)-\widehat q_i(u_0-h)]/(2h)$ with $h=0.01$.
Sort $|d_i|$ stably by source-row order and split into equal-count tertiles;
the middle-ranked row represents each group. This is finite-scale acceptance
sensitivity, not a classical derivative of the stepwise trees or dimensionless
elasticity. It never selects an optimizer action.

Curves average individual predictions at each common price; policy performance
averages predictions at the individual policy prices and is a horizontal
reference, not the value of the common-price curve at the mean policy action.
Historical observed profit uses $(1-c_i)((1+U_i)P_i-L_i)$ only at the logged
price. Historical actions outside the policy interval are retained in all
metrics. Histogram density divides by the full cohort size and bin width,
so a cropped historical display need not integrate to one. No counterfactual
outcomes, fresh policy-test scores, or global optima are claimed.

Sources: `scratch/generali_naive_optimization.py`,
`scratch/generali_naive_optimization.json`.

## 7. Uncertainty and Lower Bounds

For finite policy class $\Pi$, simultaneous error widths $\mathcal{E}^{\pi}$ give

$$
V_{\mathrm{LCB}}^{\pi}=\widehat{V}^{\pi}-\frac{1}{2}\mathcal{E}^{\pi}.
$$

On the simultaneous coverage event, an $\varepsilon$-optimal LCB policy obeys

$$
V^{\widehat{\pi}}\geq
V^{\widetilde{\pi}}-\mathcal{E}^{\widetilde{\pi}}-\varepsilon
$$

for every comparator $\widetilde{\pi}\in\Pi$. The finite Gaussian validation uses
$V^{\pi}=\pi$, $\widehat{V}^{\pi}=\pi+\pi Z^{\pi}$, and Bonferroni quantile
$q=\Phi^{-1}(1-\delta/(2|\Pi|))$.

The continuous rank-one validation uses

$$
V(\pi)=5\pi-5\pi^{2},
\qquad
\widehat{V}_s(\pi)=V(\pi)+\pi Z_s,
$$

so $\sup_{\pi>0}|\widehat{V}_s(\pi)-V(\pi)|/\pi=|Z_s|$ and
$q=\Phi^{-1}(1-\delta/2)$ needs no finite-class factor.

Finite-Fourier GP experiments define one analytic path

$$
G_s(x)=\frac{1}{\sqrt{J}}\sum_{j=1}^{J}
[A_{s,j}\cos(\omega_jx)+B_{s,j}\sin(\omega_jx)].
$$

Its covariance is

$$
k_J(x,x')=\frac{1}{J}\sum_j\cos(\omega_j(x-x')).
$$

Optimizer queries evaluate this formula directly; plotted connections are not
an off-grid definition. The spline/XGBoost support cloud is explicitly a
support-risk proxy, not a calibrated confidence interval.

Sources: `src/experiments/policy_lcb/`,
`src/objective/modifications/regularization.py`.

### 7.1 Quadratic OLS bootstrap band on a finite grid

The bootstrap construction uses independent training inputs $x_i\sim N(0,1)$
and errors $\varepsilon_i\sim N(0,\sigma^2)$, with

$$
y_i=5x_i-5x_i^2+\varepsilon_i,\qquad
p(a)=(1,a,a^2)^\top,\qquad P_{i,:}=p(x_i)^\top.
$$

Quadratic OLS fits all three coefficients, including the intercept. With
full column rank and $n>3$,

$$
\widehat\beta=(P^\top P)^{-1}P^\top y,\qquad
\widehat\sigma^2=\frac{\Vert y-P\widehat\beta\Vert ^2}{n-3},\qquad
\widehat s(a)=\widehat\sigma\sqrt{p(a)^\top(P^\top P)^{-1}p(a)}.
$$

The original fit uses reduced QR solves. Conditional on the observed dataset,
each pairs-bootstrap replicate samples $n$ row indices independently and
uniformly with replacement. Both the input and response use the same indices:

$$
I_{bi}\sim\mathrm{Uniform}\lbrace 1,\ldots,n\rbrace,\qquad
P^{\star}_{b,i,:}=P_{I_{bi},:},\qquad y^{\star}_{b,i}=y_{I_{bi}},\qquad
\widehat\beta_b^{\star}=(P_b^{*\top}P_b^{\star})^{-1}P_b^{*\top}y_b^{\star}.
$$

Refits use numerical least squares without normal equations. Rank-deficient
resamples fail explicitly rather than being redrawn or discarded. No Gaussian
noise is generated inside the bootstrap. The calibration statistic is:

$$
T_b^{\ast}=\max_{a\in\mathcal{G}}
\frac{|p(a)^\top(\widehat\beta_b^{\ast}-\widehat\beta)|}{\widehat s(a)}.
$$

Here $\mathcal{G}$ is the manifest's inclusive equally spaced grid in $[0,1]$.
The original fit's $\widehat s$ stays fixed in all bootstrap denominators.
Let $\widehat c$ be the empirical $(1-\delta)$ quantile using NumPy's
`method="higher"` (zero-based sorted index `ceil((B-1)*(1-delta))`). Then

$$
r_\delta(a)=\widehat c\,\widehat s(a),\qquad
C=\mathbf{1}\left[
\max_{a\in\mathcal{G}}\frac{|\widehat f(a)-f(a)|}{\widehat s(a)}
\leq\widehat c\right].
$$

Calibration takes only observations and bootstrap randomness; truth is used
only to generate data and evaluate coverage. Stage 1 reports one Boolean $C$.
Stage 2 redraws inputs and errors independently, reconstructs each band, and
reports the fraction of $R$ covered datasets with a 95% Wilson interval.
The target is approximate bootstrap coverage on the grid, not a finite-sample
proof or a continuous-domain guarantee. In particular this fixed-denominator
bootstrap does not reproduce the sampling variation of the residual variance
estimate in the observed statistic. Polynomial evaluations exist off-grid,
but grid calibration does not certify between-grid coverage. No coefficient
ellipsoid or optimizer/action selection is involved.

Sources: `src/experiments/bootstrap_band.py`,
`src/experiments/bootstrap_band_reporting.py`.

### 7.2 Analytical replay on the entire real line

The all-real replay reads exactly the observations, OLS coefficients, residual
scale estimates, and bootstrap coefficients saved by section 7.1. It does not
draw new data. Write $V=(P^\top P)^{-1}$ and $v(a)=p(a)^\top Vp(a)$. Then

$$
e(a)=p(a)^\top(\widehat\beta-\beta_0)
=p(a)^\top\left(\sum_i p_i p_i^\top\right)^{-1}\sum_i p_i\varepsilon_i.
$$

For every coefficient difference $d$, replace the grid statistic by

$$
T(d)=\sup_{a\in\mathbb{R}}\frac{|p(a)^\top d|}{\widehat\sigma\sqrt{v(a)}}.
$$

For $h(a)=p(a)^\top d$ and $q(a)=\widehat\sigma^2v(a)$, finite nonzero
stationary values of $h(a)^2/q(a)$ satisfy $2h'(a)q(a)-h(a)q'(a)=0$.
The nominal degree-five term cancels, leaving degree at most four. Both tails
have the limit $d_2^2/(\widehat\sigma^2 V_{22})$. Numerical polynomial roots
and this tail limit propose the statistic; exact rational polynomial sign
tests certify lower and upper bounds. The final saved interval has width at
most twice the configured tolerance times $\max(1,T)$, apart from rounding.
No grid selects or checks the statistic. These are user-requested analytical
coverage statistics, not optimizer actions or pricing optima.

Specifically, for every tested threshold $t\geq0$,

$$
T(d)\leq t\quad\Longleftrightarrow\quad
H_{t,d}(a)=t^2q(a)-h(a)^2\geq0\quad\forall a\in\mathbb{R}.
$$

The exact sign test handles zero and constant polynomials, checks leading sign
and degree, and counts real roots of the odd-multiplicity square-free factors.
A positive-leading even-degree polynomial is nonnegative on the real line
exactly when all its real roots have even multiplicity. Saved binary floating
point inputs are interpreted as exact rationals for these sign decisions;
OLS itself remains a floating-point fit. Ambiguous numerical proposals are
refined until the certificate succeeds, or fail explicitly.

Calibration uses $T(\widehat\beta_b^{\ast}-\widehat\beta)$ only. Its empirical
quantile uses certified upper bounds (a conservatively rounded approximation
within the stored quantile bracket), retaining `method="higher"` and the
original fit's standard error in all denominators. Truth is used afterward:

$$
C_r=\mathbf{1}\left[
\widehat c^2\widehat\sigma^2v(a)-e_r(a)^2\geq0
\quad\forall a\in\mathbb{R}\right],\qquad
\widehat{\mathrm{Coverage}}=\frac{1}{R}\sum_{r=1}^{R}C_r.
$$

Each realized containment decision is algebraic over the whole real line.
The repeated-dataset coverage rate remains empirical validation of approximate
bootstrap coverage, not a theorem of exact 95% sampling coverage. Figures show
finite display windows only. The observed fitting error is checked against
the known observation-error identity; residuals are not substituted for
$\varepsilon_i$ in that identity.

Source: `src/experiments/bootstrap_band_continuous.py`.

### 7.3 Controlled all-real bootstrap sweeps and LCB regret

The controlled experiment keeps $a_i\sim N(0,1)$ and
$f(a)=5a-5a^2$ on all of $\mathbb{R}$. Independent seed streams generate
training actions, standardized observation errors, and bootstrap row-selection
uniforms. Original dataset seeds are unchanged from the parametric experiment.
Training samples are nested across $N$. For shared iid $U_{bi}\sim U[0,1)$,
zero-based indices $I_{bi}^{(N)}=\lfloor N U_{bi}\rfloor$ select the same
observed input/response row. The first $N$ columns are used at size $N$, and
bootstrap samples use prefixes across $B$. Noise settings reuse these indices.

For each design, first fit and resample its actual responses at noise scale one.
With $V=(P^\top P)^{-1}$, define standardized pairs-refit perturbations

$$
d_b=\frac{\widehat\beta_b^{\star}-\widehat\beta}{\widehat\sigma},\qquad
T_b^{\star}=\sup_{a\in\mathbb{R}}
\frac{|p(a)^\top d_b|}{\sqrt{p(a)^\top Vp(a)}}.
$$

This is an actual refit on observed pairs, not an independent perturbation
of the fitted model. Calibration receives only observed inputs, responses and
row indices. Section 7.2 certifies its all-real suprema and containment.
For full-rank resamples of the correctly specified quadratic model and paired
positive noise scales, OLS equivariance gives
$\widehat\beta_{b,\sigma}^{\star}=\widehat\beta_\sigma+\widehat\sigma_\sigma d_b$.
Thus $e_\sigma=\sigma e_1$ and $r_{\delta,\sigma}=\sigma r_{\delta,1}$ (up to
rounding), allowing cached standardized refits/certificates across sigma.
Coverage indicators are identical across paired sigma settings.

Increasing $B$ estimates the same empirical-bootstrap quantile more precisely;
it need not decrease regret or width. Increasing $N$ supplies more information.
Under iid sampling, finite moments, a nonsingular population design and a
continuous limiting supremum distribution, as both $N,B\to\infty$,

$$
\Pr\lbrace  |\widehat f(a)-f(a)|\leq r_\delta(a)\ \forall a\in\mathbb{R}\rbrace
\longrightarrow 1-\delta.
$$

For this fixed-dimensional quadratic family the normalized basis has finite
tail limits, so coefficient-bootstrap consistency extends to the whole-line
standardized supremum. Unstandardized root-N uniform error/width rates apply
only on compact intervals, or pointwise; the whole-line maximum width is
infinite. Finite-N/B coverage remains approximate, distinct from exact
polynomial verification of each represented band's containment.

The repository optimizer minimizes $-L(a)$ without action bounds, initialized
at the manifest's starts in $[0,1]$, where

$$
L(a)=p(a)^\top\widehat\beta-k\sqrt{v(a)},\quad
k=\widehat c\widehat\sigma,\quad v(a)=p(a)^\top Vp(a),
$$

$$
L'(a)=p'(a)^\top\widehat\beta-k\frac{p'(a)^\top Vp(a)}{\sqrt{v(a)}}.
$$

The leading tail coefficient is $\widehat\beta_2-k\sqrt{V_{22}}$.
A positive value means the LCB is unbounded above, a negative value means
both tails tend to minus infinity, and the exactly zero case is explicitly
flagged as degenerate rather than silently treated as coercive.

Optimizer actions and the true reference action both come from
`src/optimization/`. Global verification never selects an alternative action:
for a proposed level $u$, let $g(a)=p(a)^\top\widehat\beta-u$ and
$S(a)=k^2v(a)-g(a)^2$. Then

$$
L(a)\leq u\ \forall a\quad\Longleftrightarrow\quad
\left[g(a)\leq 0\ \mathrm{or}\ S(a)\geq 0\right]\ \forall a.
$$

Exact rational real-root isolation of $gS$ determines the signs on every
open sign cell, including both tails. Strict simultaneous violations are
open, so root points require no separate test. A candidate from the repository
optimizer is accepted only if its certified lower value plus the manifest
gap tolerance is an all-real upper bound. Floating coefficients are treated
as exact rationals, as in section 7.2. Unbounded, degenerate, or uncertified
optimization cases are counted and never silently pooled as successful regret.

The three metrics are $C_r$ from section 7.2,
$W_r=r_{\delta,r}(a^\star)$, and
$R_{\mathrm{LCB},r}=f(a^\star)-f(\widehat a_r)$.
Whole-line maximum width is infinite, hence the explicitly local width $W_r$.
On the coverage event, an LCB solution with objective gap at most $\eta$ obeys
$R_{\mathrm{LCB},r}\leq 2W_r+\eta$ (plus the certified true-reference tolerance).
The plotted $2W_r$ is a bound benchmark, not an unconditional mean theorem.
Coverage uses Wilson intervals; width/regret means use standard errors across
independent datasets. Regret summaries state their successful-case denominator.
The finite-$B$, fixed-denominator bootstrap remains approximate sampling
coverage, not an exact finite-sample confidence theorem.

The dense sample-size follow-up uses the same definitions with
$\sigma=1$, $B=2000$, and
$N\in\lbrace 20,25,30,50,75,100,150,200,300,500,750,1000,1500,2000,3000,5000\rbrace$.
For each dataset index, all conditions use prefixes of the same length-5000
training-action and observation-error streams, while each design receives 2000
pairs-bootstrap refits. It therefore isolates the effect of training sample size and
writes a distinct result tree without changing the original three-axis sweep.

Source: `src/experiments/bootstrap_band_sweep.py`.

### 7.4 Fixed-bandwidth Gaussian-support envelope

This separate, non-bootstrap experiment uses the same quadratic truth,
$p(a)=(1,a,a^2)^\top$, iid $a_j\sim N(0,1)$, and
$y_j=p(a_j)^\top\beta_0+\sigma_\varepsilon\epsilon_j$ with iid
$\epsilon_j\sim N(0,1)$ as section 7.3. It fixes $\sigma_\varepsilon=1$ and
reuses the same named design/observation seed streams and nested training
prefixes across the dense $N$ axis. One OLS coefficient vector is shared by
all action queries; the estimation errors at different actions are therefore
dependent, with covariance $\sigma_\varepsilon^2p(a)^\top Vp(a')$.

The action and coverage domain is the entire real line. The fixed Gaussian
bandwidth is $b=0.1$, with no $N$-dependent bandwidth or kernel-density
normalization. Direct off-grid evaluation is

$$
C_N(a)=\sum_{j=1}^{N}\exp\!\left[-\frac{(a_j-a)^2}{2b^2}\right],\qquad
r_N(a)=\frac{q_{1-\alpha/2}\widehat\sigma}{\sqrt{C_N(a)}},\qquad
\widehat f_{\mathrm{LCB},N}(a)=p(a)^\top\widehat\beta-r_N(a),
$$

where $\alpha=0.05$, $q_{0.975}=\Phi^{-1}(0.975)$, and
$\widehat\sigma^2=\Vert y-P\widehat\beta\Vert ^2/(N-3)$. Log-sum-exp is only a
numerically stable evaluation of this same finite Gaussian sum. The repository
first-order optimizer minimizes $-\widehat f_{\mathrm{LCB},N}$ without action
bounds; starts are initializations, not a finite candidate grid. Both the
true-reference and lower-envelope reported actions come from that optimizer.
The support penalty tends to infinity in either tail, so the lower envelope
tends to minus infinity. A conservative numerical interval-bound check may
verify the optimizer's global objective gap; unlike the polynomial bootstrap
certificate, it is not exact-arithmetic proof. Uncertified results are labeled.

The two-sided simultaneous coverage event for each dataset is

$$
C_r=\mathbf{1}\left\lbrace
  [p(a)^\top(\widehat\beta-\beta_0)]^2C_N(a)
  \leq q_{0.975}^2\widehat\sigma^2\quad\forall a\in\mathbb{R}
\right\rbrace.
$$

An adaptive interval upper bound checks the complete finite line; an
analytical Gaussian-tail bound covers both infinite tails. A point violating
the inequality proves noncoverage; if numerical bounds cannot resolve a case,
it remains indeterminate rather than being classified by a display grid.
Plots sample a finite display only and do not define the objective or coverage.
Coverage rates use resolved datasets with explicit unresolved counts and Wilson
intervals. Width is $r_N(a^\star)$ and regret is
$f(a^\star)-f(\widehat a_{\mathrm{LCB},N})$. The pointwise Gaussian quantile
and kernel-support heuristic do **not** imply 95% simultaneous coverage; the
sweep empirically evaluates that claim.

Source: `src/experiments/coverage_kernel_sweep.py`.

The paired $q$ follow-up replays the exact saved actions, observations, OLS
coefficients, residual scales, and repository-optimizer true reference from
the dense $N$ sweep. It changes only the standardized envelope coefficient
$q>0$ in $\lambda_{r,N}(q)=q\widehat\sigma_{r,N}$, using the same support
$C_{r,N}(a)$ and the same two-sided, all-real coverage event. The original
$q=\Phi^{-1}(0.975)$ row is replayed verbatim from its saved optimizer output.
For each fixed dataset and $N$, the width at $a^\star$ is linear in $q$ and
the coverage indicator is nondecreasing in $q$; true regret need not be
monotone because the optimizing action can change. Coverage and regret remain
empirical evaluations on the same datasets used to display this sweep, not
an independently validated choice of $q$ that guarantees coverage.

Source: `src/experiments/coverage_kernel_parameter_sweep.py`.

The paired $b$ follow-up holds $q=\Phi^{-1}(0.975)$ and changes only the
Gaussian bandwidth in the same **unnormalized** support sum. For fixed
$a,a_j$, each kernel term increases with $b$; hence $C_{r,N,b}(a)$ is
nondecreasing, the radius is nonincreasing, and the two-sided coverage event
is nonincreasing in $b$. The smoothing shape and overall support scale change
together: this sweep does not isolate a normalized kernel-density bandwidth.
Regret need not be monotone. The original $b=0.1$ rows are likewise replayed
verbatim with optimizer and artifact provenance.

Source: `src/experiments/coverage_kernel_parameter_sweep.py`.
### 7.4 Empirical coverage Pareto replay

At fixed $\sigma=1$, the saved 2000 bootstrap supremum brackets at each $N$
allow reconstruction of every manifest $B$ using its prefix and the same
`higher` quantile of the certified upper endpoints. The observed statistic's
certified bracket determines containment whenever it lies strictly to one
side of the threshold; ambiguous cases use the exact polynomial test in §7.2.
All original N/B sweep containment indicators must match this reconstruction.
No bootstrap draw, model fit, or optimizer action is generated by this replay.

Write $\widehat C(N,B)=R^{-1}\sum_{r=1}^R C_r(N,B)$. The descriptive empirical
Pareto objectives, all minimized, are

$$
\left(N,\ B,\ |\widehat C(N,B)-(1-\delta)|\right).
$$

A measured configuration is dominated when another has no larger value in any
component and a strictly smaller value in at least one. Thus overcoverage and
undercoverage are penalized symmetrically. This is a comparison among measured
configurations, not optimization of an action objective. Integer covered counts
and an exact rational target preserve ties above and below the target.
The highlighted frontier depends on the 100-dataset coverage estimates; it is
exploratory, not a certified population frontier. Wilson intervals are pointwise
and do not account for selecting configurations from the full grid. Connected
or interpolated continuous coverage surfaces are not assumed.

Source: `scratch/plot_bootstrap_coverage_frontier.py`.

### 7.5 Dedicated joint N/B coverage sweep

The dedicated experiment applies the unchanged construction of §7.3 to
explicit pairs $(N_j,B_j)$, with both coordinates increasing. The default path
has $N_j=B_j\in\lbrace 20,50,100,200,500,1000,2000,3000,5000\rbrace$, $\sigma=1$,
$\delta=0.05$, and $R=2000$ independent outer datasets. It reports only

$$
\widehat C_j=\frac{1}{R}\sum_{r=1}^R
\mathbf{1}\lbrace  |\widehat f_{r,N_j}(a)-f(a)|\leq
\widehat c_{r,N_j,B_j}\widehat s_{r,N_j}(a)\quad\forall a\in\mathbb{R}\rbrace.
$$

Each bootstrap quantile uses the same certified upper endpoints and `higher`
order-statistic convention as §7.3. Confidence intervals for $\widehat C_j$
are pointwise Wilson intervals over independent outer datasets. Settings share
nested observations and bootstrap uniform prefixes, so comparisons across
settings are paired. Neither $\widehat C_j$ nor its population counterpart is
constrained to be monotone. No ranking or additional minimization objective is
introduced. Fixed confidence level targets asymptotic coverage $1-\delta$.

Source: `src/experiments/bootstrap_joint_coverage.py`.

### 7.6 Cartesian N/B coverage replay and extension

The Cartesian extension evaluates the same $C_r(N,B)$ in §7.5 at all 81
combinations of the nine N and B values. Original fitted coefficients and
standard errors are retained. For each N, reuse the longest compatible saved
bootstrap sequence of length $K_N$. Compute only replicates $K_N+1,\ldots,5000$
from the original uniform stream, then calibrate each B using the first B
certified supremum brackets and the unchanged `higher` quantile. Reusing
prefixes introduces no new statistical approximation. Exact saved containment
outcomes on the diagonal must agree with replay. No optimizer action is chosen.

Every cell reports $\widehat C(N,B)=R^{-1}\sum_r C_r(N,B)$ with $R=2000$ and
pointwise Wilson intervals. Heatmap cells are discrete settings, not samples of
an interpolated coverage surface. Lower/upper interval bounds and half-widths
quantify Monte Carlo uncertainty; they are not simultaneous across grid cells.

Source: `src/experiments/bootstrap_cartesian_coverage.py`.

### 7.7 Fixed offline pairs bootstrap, transferred envelope, and regret

This experiment loads a checksummed archive of observations and a separately
saved quadratic predictor. No population observations are drawn during fitting
or bootstrap calibration. N takes nested prefixes of the archived rows; B takes
prefixes of row resamples; sigma changes only explicitly saved synthetic response
variants. The three axes vary separately around one baseline. Historical results
are preserved. The predictor is fixed across every condition.

Preparation alone may use synthetic truth to derive paired response snapshots:
$$
y_i^{(\sigma,h)}=p(a_i)^\top\beta_0+\sigma h(a_i)z_i,
$$
where actions and standardized errors are replayed from the archive. For a
baseline archive at sigma0, z_i=(y_i-p(a_i)'beta0)/sigma0. The homoskedastic profile
is h=1. The heteroskedastic profile is h(a)=exp(eta G(a))/C, with the exact
finite-Fourier GP of the existing GP core. A dedicated GP seed generates its
coefficients once. C is the root mean square of exp(eta G) over the entire saved
action reservoir, so the two profiles have the same average variance there;
this is explicitly empirical normalization, not a population integral. Values
off the logged actions use the same analytic formula and fixed C. Conditional
on the saved action design and profile, original Gaussian errors are independent.
The GP defines a variance profile, not a shared additive observation error.
Because C uses the complete archived action reservoir, hypothetical observation
pairs are not iid unconditionally. The independent-error covariance statement
conditions on that complete design and the GP draw. An iid pairs-bootstrap
theorem cannot be applied without accounting for this normalization dependence.

Calibration has only x, y, and independent row-selection randomness as inputs.
Each replicate resamples N complete observed pairs with replacement, then refits
quadratic OLS. Rank-deficient resamples are redrawn from that same dataset using
a separate rejection stream; attempts and accepted indices are saved. A finite
retry limit fails explicitly. Thus the specified bootstrap law is conditioned
on full column rank, and any bootstrap validity theorem must cover that law.
N-specific seed derivation preserves B prefixes and reuses indices across sigma
and noise profiles. No fresh observation noise is added by bootstrap resampling.

The original auxiliary fit supplies beta_tilde, V=(P'P)^(-1), and the fixed
weight s(a)=sigma_hat sqrt(p(a)'V p(a)). Bootstrap calibration uses
$$
T_b^{\star}=\sup_{a\in\mathbb{R}}|p(a)^\top(\widetilde\beta_b^{\star}-\widetilde\beta)|/s(a),
\quad w(a)=c s(a),\quad r(a)=|\widehat f(a)-\widetilde f(a)|+w(a).
$$
Under heteroskedasticity s is a positive weighting function, not a consistent
heteroskedastic standard error. The exact sampling covariance benchmark is
$$
V_{\rm oracle}=(P^\top P)^{-1}P^\top\mathrm{diag}(\sigma^2h(a_i)^2)P(P^\top P)^{-1}.
$$
It is used only after calibration for diagnostics, never to set the radius.

The empirical higher quantile is available. The default conservative quantile
uses the smallest k<=B satisfying Pr(Binomial(B,1-delta)<=k-1)>=1-eta_mc.
Using the kth order statistic of certified upper supremum bounds then contains
at least 1-delta of the specified conditional bootstrap law with Monte Carlo
confidence at least 1-eta_mc (ties are conservative). Insufficient B is rejected.
This is NOT a probability guarantee for unknown truth. Such a guarantee still
requires a finite-N bootstrap approximation bound. No outer-data coverage rate
or numerical value for that unproved error term is reported.

All functions and containment certificates cover R, including both tails;
plots on [0,1] are visualization only. Let b1=beta_tilde and
b2=2 beta_hat-beta_tilde, and q(a)=c^2 s(a)^2. Then
$$
L(a)=\min\lbrace p(a)'b_1,p(a)'b_2\rbrace-\sqrt{q(a)},\qquad
U(a)=\max\lbrace p(a)'b_1,p(a)'b_2\rbrace+\sqrt{q(a)}.
$$
L>t is equivalent to the four strict polynomial inequalities
p'b_j-t>0 and (p'b_j-t)^2-q>0, j=1,2. Exact rational sign cells therefore verify
global LCB levels without selecting actions. Substituting t=f(a), and similarly
testing f>U, certifies final-envelope containment. Auxiliary containment uses
q-[p'(beta_tilde-beta0)]^2>=0. Certificates apply to represented coefficients;
they do not enclose OLS roundoff relative to an ideal exact-arithmetic fit.

Repository solvers supply the true-reference, fixed-predictor and LCB actions;
all-real sign tests verify a global objective gap <=1e-7. No action grid, roots,
or direct optimizer substitutes select a reported action. The bootstrap
supremum brackets use tolerance 1e-8. The LCB has an absolute-value kink;
unsuccessful or uncertified solves retain status/attempts rather than masquerade
as certified optima. On simultaneous coverage, for any comparator a,
$$
f(a)-f(a_{\rm LCB})\leq 2r(a)+\epsilon_{\rm LCB}.
$$
For an approximate repository truth reference a_ref with gap epsilon_ref,
$$
R_{\rm LCB}\leq 2r(a_{\rm ref})+\epsilon_{\rm LCB}+\epsilon_{\rm ref}.
$$
Reported regret is bracketed by the value difference to a_ref and that difference
plus epsilon_ref. The plug-in bound is r(a_ref)+r(a_plugin)+epsilon_plugin
+epsilon_ref. These certificates are conditional on containment; a failed
containment check is not repaired by an optimizer success flag. Pure positive
sigma scaling preserves the auxiliary coverage event and scales w linearly;
the fixed predictor's discrepancy means neither total r nor regret need scale
linearly or monotonically. Increasing N need not remove the discrepancy floor.

Sources: `src/experiments/offline_bootstrap.py`,
`src/experiments/offline_bootstrap_math.py` and their reporting companion.

### 7.8 Uncertainty-envelopes: interchangeable construction and evaluation

The `uncertainty_envelopes` manifest separates truth, a frozen predictor,
envelope construction, containment checking, and probability evaluation.
For any nonnegative finite radius, the common diagnostics are
$$
b(x,a)=|\widehat f(x,a)-f(x,a)|,\qquad s(x,a)=r(x,a)-b(x,a).
$$
Signed excess s is never clipped. Means and quantiles use explicitly saved
finite diagnostic locations and weights, not an implicit uniform law on R.
Finite diagnostic locations do not determine the continuous coverage domain.

The initial adapter has phi(x,a)=(1,x',a)', p=d+2, full-column-rank
P with rows phi(x_i,a_i)', and Q=P'P. Conditional on the frozen logged
design Z, errors have zero means, zero cross-covariances, and variances at
most the known sigma_bound squared. The truth equals phi'beta0 on the target.
QR solves produce the auxiliary OLS fit beta_tilde; no residual variance is
substituted for the known variance bound. The construction is
$$
w(x,a)^2=\sigma_{bound}^2(p/\delta)\phi(x,a)'Q^{-1}\phi(x,a),
\qquad r(x,a)=|\widehat f(x,a)-\widetilde f(x,a)|+w(x,a).
$$
With e=beta_tilde-beta0, E[e'Qe|Z]<=p sigma_bound^2. Markov and
Cauchy--Schwarz imply simultaneous auxiliary containment with probability
at least 1-delta, hence transferred-envelope containment. This is a lower
bound, not an exact probability. On auxiliary containment,
$$
0\leq r-|\widehat f-f|\leq 2w.
$$
At logged rows, sum_i phi_i'Q^{-1}phi_i=p, providing a normalization check.
Context dimension enters p and leverage, without an additional union bound.

The one-off linear dimension sweep keeps sigma and delta fixed and adds
zero-coefficient standard-normal covariates to both truth and predictor.
The explicit square-root-p factor does not describe all dimension dependence:
leverage is typically of order p/n, giving auxiliary width of order
p/sqrt(n). Thus fixed n and n proportional to p have different scaling.
On the logged design rows the exact identity is
$$
\sqrt{\frac{1}{n}\sum_i w_\delta(X_i,A_i)^2}
  =\frac{\sigma p}{\sqrt{n\delta}}.
$$
This RMS identity is a numerical check, not an equality for arithmetic mean
width on the context-by-action plotting grid. That mean is computed directly
using the repository's fitted envelope. The total radius also contains the
absolute predictor/auxiliary discrepancy. Square-root-p reference curves
are anchored at p=5 rather than fitted to the sweep. The sweep uses
n=12p with p=5,10,...,100; p=d+2. The original three-dimensional
signal is retained, and all added coefficients are zero.

The built-in optional width_multiplier multiplies w, not the discrepancy.
Multipliers at least one retain this bound; smaller multipliers are allowed
only without claiming this analytical guarantee. A constant-radius adapter
and user-provided builders support evaluation without inheriting the theorem.

For a literal constant radius c>=0 and affine truth/predictor, write their
difference on each fixed context as h_i(a)=u_i+v a. All-real containment
holds exactly when v=0 and |u_i|<=c for every context; if v!=0, the absolute
error eventually exceeds every finite c. For a declared bounded interval
[L,U], checking |h_i(L)|<=c and |h_i(U)|<=c certifies the entire interval,
because absolute affine error is convex. These are containment decisions,
not optimizer actions or choices of an optimal radius. In the supplied
synthetic example the slopes are 1.7 and 2.0, so literal c=3 fails on R even
when it covers a plotted bounded window. A fixed constant radius does not
depend on the calibration responses: conditional on fixed truth, predictor,
and design, its coverage probability is zero or one on the declared domain.
Truth-based verification of that event is separate from the writeup's
distributional lower bound of 1-delta for its data-dependent construction.

For the paired coverage display, decompose the additive contextual truth as
$$
f(x,a)=g(x)+h(a),\qquad
g(x)=\beta_0+\beta_x'x,\qquad h(a)=\beta_a a.
$$
At every saved diagnostic action, subtract the known synthetic context term
g(x_i) from each context's saved truth, predictor, and envelope endpoints.
The adjusted intervals and their intersection across all target contexts are
$$
I_i(a)=[\widehat f(x_i,a)-g(x_i)-r(x_i,a),\,
          \widehat f(x_i,a)-g(x_i)+r(x_i,a)],
$$
$$
L(a)=\max_i\lbrace \widehat f(x_i,a)-g(x_i)-r(x_i,a)\rbrace,\qquad
  U(a)=\min_i\lbrace \widehat f(x_i,a)-g(x_i)+r(x_i,a)\rbrace.
$$
The common interval is empty when L(a)>U(a). Otherwise the common true response
h(a) lies inside [L(a),U(a)] if and only if every context's original envelope
covers its truth at that action. Taking endpoint maxima/minima here is set
intersection across contexts, not action optimization or radius selection.
The shaded intersection is not an individual context's radius or envelope,
and its width must not be interpreted as twice a representative radius.
The mean adjusted frozen predictor
$$
\overline{m}(a)=\frac{1}{n}\sum_{i=1}^n[\widehat f(x_i,a)-g(x_i)]
$$
provides orientation only; neither coverage nor the intersection endpoints are
defined relative to that mean. The g adjustment uses truth only in evaluation,
never in fitting or construction. In the supplied example g(x)=x_1-0.5x_2+0.25x_3
and h(a)=2a. Its frozen predictor is hand specified; the auxiliary OLS model is
the fitted object. This view reuses saved responses, fits, radii, and diagnostic
locations without refitting. Connected finite diagnostic values visualize the
intersection; continuum guarantees still come from the separate certificates.

The paired `02_radius_excess.pdf` uses that same context collapse. For the
nonempty common interval, its midpoint and half-width are
$$
M(a)=(L(a)+U(a))/2,\qquad H(a)=(U(a)-L(a))/2.
$$
The collapsed signed excess is
$$
S(a)=\min\lbrace h(a)-L(a),\ U(a)-h(a)\rbrace
      =\min_i\lbrace r(x_i,a)-|\widehat f(x_i,a)-f(x_i,a)|\rbrace.
$$
For nonempty intervals, S=H-|M-h|; for empty intervals the endpoint-margin
formula still gives negative S, while H is masked rather than shown as a
negative radius. Zero S includes boundary coverage. Thus S>=0 exactly when
every context is covered at that diagnostic action. Neither curve averages
over contexts; H is the common band's half-width, not an individual radius.
Original pointwise radius/excess summaries remain unchanged. Endpoint and
margin reductions aggregate contexts only and do not select an action optimum.

The optional `04_simple_comparison.pdf` uses the original saved pointwise
diagnostics directly, without context adjustment or interval intersection:
$$
C(a)=\min_{1\leq i\leq n}s(x_i,a),\qquad
  \overline{r}(a)=\frac{1}{n}\sum_{i=1}^n r(x_i,a).
$$
Here C equals S above, but its definition does not require an additive truth.
C>=0 means all saved contexts are covered at that diagnostic action; negative
C means at least one is missed. The mean radius uses equal context weights
and equals 3 for the constant-3 construction. These are diagnostic curves for
one saved realization, not estimates of coverage probability or a replacement
for continuum certificates. Lines connecting their samples are visualization.

Analytical runs use one saved calibration realization and a separately typed
probability statement. Empirical runs freeze Z and the predictor and redraw
independent response vectors; each repetition refits the entire construction.
Any method randomness is independent of response randomness. Inner bootstrap
resamples, when supplied by an adapter, are not outer coverage repetitions.
Unknown containment and failed fits remain in counts; no empirical point
estimate is emitted unless all requested repetitions are decisively evaluated.

All-real linear containment is decided from polynomial signs on each observed
context fiber. It certifies the mathematical polynomial defined by stored
floating-point fit coefficients/covariance interpreted as exact rationals;
it does not enclose floating-point OLS or evaluation error. Failure of the
coefficient sufficient event does not imply failed envelope containment.
Finite-target checking makes only a finite-set floating-point claim.

Sources: `src/experiments/envelopes/`; usage: `docs/uncertainty_envelopes.md`.

For the calibration action-support display, plot the same common-overlap
band above, with observed responses adjusted as Y_i-g(x_i). These are noisy
observations, not the truth values tested by mean-response coverage. All axes
share the existing [-2,2] diagnostic window; counts explicitly record the
calibration actions outside it. Histogram bins count logged actions only and
do not affect fitting or radius evaluation. At each saved diagnostic action,
plot arithmetic means across all target contexts of r_i(a), w_i(a), and
D_i(a)=|fhat_i(a)-ftilde_i(a)|, so mean(r)=mean(w)+mean(D). The common-overlap
band is an intersection and its half-width is not mean(r).

The analytical width uses global joint-design leverage, not inverse local
histogram density. Write B=[1,X], b=(1,x')', gamma=(B'B)^(-1)B'a_logged,
and S=||a_logged-B gamma||^2. Block inversion of Q gives
$$
phi(x,a)'Q^{-1}phi(x,a)
 = b'(B'B)^{-1}b + (a-b'gamma)^2/S.
$$
This explains wider uncertainty away from the design's fitted action trend;
the histogram alone cannot determine leverage. Display averages replay saved
width/discrepancy/radius arrays without new observations, model fits, or PCA.

The reusable per-experiment diagnostic reports replay the original coordinates
without subtracting context effects or intersecting intervals. For repetition
j and target context x_i, define simultaneous action coverage on the declared
coverage domain A by
$$
c_{ji}=\mathbf{1}\lbrace \forall a\in A:\;
 |\widehat f_j(x_i,a)-f(x_i,a)|\leq r_{\delta,j}(x_i,a)\rbrace,\qquad
 \overline{c}=\frac{1}{Jn}\sum_{j=1}^{J}\sum_{i=1}^{n}c_{ji}.
$$
The coverage bar uses saved containment certificates, or all declared locations
for a finite target, rather than checking only the diagnostic action window.
Unknown, failed, and missing evaluations remain in the requested denominator;
an exact value is shown only when every c_ji is known. This is the average
fraction of contexts whose entire action domain is covered, not the joint
all-context event $\prod_i c_{ji}$. A single saved realization is not a coverage
probability estimate. Any repeated-response interpretation retains the original
fixed-design sampling contract and is distinct from an analytical lower bound.

By default, mean and slice curves use one saved successful repetition (the first,
or an explicit repetition index). For that repetition, arithmetic context means
at each saved diagnostic action are
$$
\overline{f}(a)=\frac{1}{n}\sum_i f(x_i,a),\qquad
 \overline{\widehat f}(a)=\frac{1}{n}\sum_i\widehat f(x_i,a),\qquad
 \overline{r}_\delta(a)=\frac{1}{n}\sum_i r_\delta(x_i,a).
$$
The mean envelope is $[\overline{\widehat f}-\overline{r}_\delta,
\overline{\widehat f}+\overline{r}_\delta]$. Its containment of $\overline{f}$
does not imply containment at every context. These means use equal context
weights, not the flattened context/action diagnostic weights and not averages
across response repetitions. Where native transfer components are saved,
$$
\overline{D}(a)=\frac{1}{n}\sum_i
 |\widehat f(x_i,a)-\widetilde f(x_i,a)|,\qquad
 \overline{w}_\delta(a)=\frac{1}{n}\sum_i w_\delta(x_i,a),\qquad
 \overline{r}_\delta(a)=\overline{D}(a)+\overline{w}_\delta(a).
$$
The absolute discrepancy is averaged before summing with the auxiliary width;
it is not the absolute difference of the mean fitted functions. A directly
specified constant radius c has no native auxiliary fit or such decomposition.
An optional matched analytical project's auxiliary fit may be shown as an
explicit external reference in its slices, but must not be used to decompose c.
Matching requires identical saved contexts, diagnostic actions, truth, center,
and calibration data; it consumes no randomness and fits no additional model.

With `average_repetitions=True`, complete repeated-response studies instead use
equal averages across every requested realization, retaining the fixed design:
$$
\overline{r}_\delta(a)=\frac{1}{Mn}\sum_{j=1}^{M}\sum_{i=1}^{n}r_{\delta,j}(x_i,a).
$$
The absolute discrepancy is evaluated within each realization before averaging;
it is not reconstructed from the mean auxiliary prediction. Slice bands also
average their radii across all M realizations at the same selected context.
The paired mean minimum-margin curve is
$$
\overline{m}(a)=\frac{1}{M}\sum_{j=1}^{M}\min_i\lbrace r_{\delta,j}(x_i,a)
-|\widehat f(x_i,a)-f(x_i,a)|\rbrace.
$$
Its positive value does not certify coverage. Joint empirical coverage remains
the average of the saved whole-domain containment indicators, not a containment
test of the averaged bands. Missing, failed, or unknown repetitions suppress
the repeated comparison instead of being dropped.

Context slices select the lowest, lower-median, and highest ranks of
$\Vert x_i\Vert_2$ with stable ties resolved by the original row index. The zero-based
median rank is $\lfloor(n-1)/2\rfloor$; duplicate selected indices are removed
for small n. For standard-normal contexts, this is a centrality display, not a
claim that radius or coverage difficulty is monotone in the norm. Each slice
shows unadjusted truth, predictor, available auxiliary fit, and predictor plus
or minus its own radius. Connected saved action samples are visualization only;
all-real or other continuous-domain claims still use the saved checker. The
reports introduce no stochastic process, optimizer, interpolation rule, or
new confidence guarantee. Saved report data records source provenance,
repetition selection, action window, selected rows, and the plotted arrays.

### 7.9a Supplied held-out affine OLS on a bounded action interval

The Generali held-out revision uses ordinary OLS, W=I, on all 4,999 eligible
held-out observations, including 115 logged actions outside [-0.1,0.2]. The
observed design and target query interval are different objects. The residual
response is R=Y-fhat, where Y=(1-is_churn)((1+a)P-Y_G_Loss), and fhat is
the supplied frozen acceptance probability times ((1+a)P-predicted_loss).
The twelve basis terms are intercept, ten saved-preprocessor numerical context
features, and action. QR fitting uses no weights, ridge term or HC adjustment.

For coefficient error e, write the numerator on context i as c_i+d a and the
squared QR norm as A_i+2 B_i a+C a². On [l,h], the absolute standardized
error attains its maximum at an endpoint or at the nonzero stationary point
$$
a_i=(c_i B_i-d A_i)/(d B_i-c_i C).
$$
Evaluate this point only if its denominator is nonzero and it belongs to [l,h].
Zeros of the numerator are minima (or the whole fiber is zero). Constant-ratio
cases are already represented by the endpoints. Evaluate the geometric norm
as a sum of squares in QR coordinates, never clamp negative quadratic values.
The supremum is the largest of these continuous fiber statistics across all
4,999 contexts. This statistical calibration is not policy optimization.
Use B=1999 independent raw-residual Rademacher draws and q=T_(1900), then
b=q s, r_lower=[b-gtilde]_+, r_upper=[b+gtilde]_+. Transfer each context's
endpoints before averaging. This is the pessimistic-optimization chapter's
asymmetric transfer; the confidence-band chapter states the symmetric alternative.

The shared policy is softmax-linear over all nineteen artifact-processed state
features, with the existing no-PCA policy standardization/sphering fitted only
on these held-out contexts. Bounds are [-0.1,0.2] and initial action is .08.
Minimize negative mean nominal profit or asymmetric lower profit under the
unchanged predicted-acceptance floor 0.8837987691265365. The start's acceptance
is 0.8808195087451366 and is infeasible. Both the objective and constraint
Jacobians use the repository's two-sided parameter-space Stein estimator
(sigma=.05, 50 directions) with independent streams derived from root 20261129.
The two runs reset corresponding streams, use identical preprocessing and
contexts, and run trust-constr for at most 1000 iterations with gtol=1e-6 and
initial constraint penalty 1. No global-optimality or pointwise-regret claim is
made for this constrained shared-policy extension. Frozen trees and exact affine
bands are queried directly off-grid; display curves are visualization only.
The conditional nominal 95% interpretation assumes the residual/noise model;
there is no empirical coverage estimate or separate validation cohort. The
supplied model/OOF provenance discrepancy remains unresolved.

### 7.9 Fixed-design wild bootstrap with a bounded GP variance profile

The `wild_bootstrap_envelopes` study compares thesis sections 1.2 and 1.3
using the same contextual affine truth, frozen predictor, and auxiliary OLS
fit. Hold p=d+2 fixed, draw the largest design once, and use row prefixes
across n. All coverage events include every calibration context and every
real action. The diagnostic action window [-2,2] only defines displays and
equal-weight mean widths, never calibration or containment.

The independently seeded environment is one exact finite-rank Gaussian
process on t=a+c'x:
$$
G(t)=m^{-1/2}\sum_{k=1}^m[A_k\cos(\omega_k t)+B_k\sin(\omega_k t)],
\quad A_k,B_k\overset{iid}{\sim}N(0,1),
$$
with deterministic frequencies from `FiniteFourierGPSpec`. Its covariance is
$m^{-1}\sum_k\cos(\omega_k(t-s))$; it is not an interpolated squared-exponential
GP. At every real query use this same Fourier formula and
$$
\sigma(x,a)=\sigma_{\min}+(\sigma_{\max}-\sigma_{\min})
\mathrm{expit}(\eta G(a+c'x)),\qquad
Y_i=\phi_i'\beta_0+\sigma(x_i,a_i)z_i,\quad z_i\overset{iid}{\sim}N(0,1).
$$
Condition on the entire saved design and GP profile. Responses are independent
under that conditioning, with zero-mean errors and variances bounded globally
by sigma_max squared. The known cap does not come from a sampled grid maximum.
The environment, contexts, actions, observations, and wild multipliers have
distinct seed streams; n prefixes pair observations, B prefixes pair
multipliers, and all delta values and methods share the same fitted data.

An optional `noise.moved_observation_sigma=s_j` overrides only the observation
SD of row j=`design.action_override.index`. For moved action A,
$$
Y_j(A)=\phi(x_j,A)'\beta_0+s_j z_j,\qquad 0<s_j\leq\sigma_{\max}.
$$
Every other row retains its GP-based scale. The same z vector is paired across
locations, with fresh independent vectors across response repetitions. This is
a row-level observation override, not a change to the continuous GP profile or
its off-grid evaluation. The fixed-noise leverage experiment takes s_j from
that row's original pre-move saved scale (see `docs/residual_leverage_fixed_noise.md`).

For new runs, set R=Y-fhat at the logged rows and target g=f-fhat.
Let Q=P'P, V=Q^{-1}, beta_tilde=Q^{-1}P'R, e_tilde=R-P beta_tilde, and
ell_P(x,a)=sqrt(phi'V phi). Section 1.3 uses raw residuals (no HC2/HC3
adjustment) and independent Rademacher multipliers:
$$
\beta_b^{\star}-\widetilde\beta=Q^{-1}P'(\widetilde\epsilon\odot\xi_b),
\qquad T_b^{\star}=\sup_{i,a\in\mathbb{R}}
\frac{|\phi(x_i,a)'(\beta_b^{\star}-\widetilde\beta)|}{\ell_P(x_i,a)}.
$$
Take order statistic ceil(B*(1-delta)) of the first B statistics, with no
additional Monte Carlo inflation (the historical NumPy higher rule differs
for some B and delta). The width is q_hat ell_P; the analytical
width is sigma_max sqrt(p/delta) ell_P. No noise standard error is estimated.
Both use residual radii r_lower=[w-g_tilde]_+, r_upper=[w+g_tilde]_+.
The residual-band event is |g_tilde-g|<=w everywhere; the transferred event
is -r_lower<=g<=r_upper everywhere. Save and measure both separately.
Historical artifacts without band_target=residual retain their function-target
fit and symmetric transfer; they cannot be resumed under the new source contract.

The all-real statistic is the norm of coefficient projections: with
H_i=[(1,x_i',0)',e_a], M_i=H_i' V H_i and h_i=H_i'e,
$$
T(e)^2=\max_i h_i'M_i^{-1}h_i.
$$
Equivalently its threshold event is that q^2 M_i-h_i h_i' is positive
semidefinite for every i. This includes both action tails; no sampled action
grid defines the statistic. These are coefficient-norm/containment calculations,
not selection of a downstream optimizer action. This study reports no pricing
optimum, optimizer shift, or regret. Numerical boundary checks must not turn
an ambiguous floating-point decision into a claimed exact certificate.

One outer repetition supplies one joint auxiliary-coverage indicator and one
joint transferred-envelope indicator. Report binomial Wilson intervals across
independent response/multiplier repetitions at the frozen environment; never
substitute context-averaged coverage. Increasing B reduces quantile Monte Carlo
error only. Increasing n at fixed p can improve bootstrap approximation under
regularity (including vanishing maximum leverage); neither finite-n coverage
nor monotone convergence is guaranteed. The analytical method retains the
finite-sample lower bound 1-delta, while bootstrap validity remains asymptotic
and conditional on the required approximation. Simulated performance is not
a proof of that approximation. The saved first repetition supplies slices;
it is not selected for favorable coverage.

Sources: `src/experiments/envelopes/wild.py`,
`src/experiments/envelopes/wild_study.py`, and its reporting companion.

### 7.10 Truncated-normal leverage and wild-bootstrap coverage

The fixed-n leverage diagnostic specializes section 7.9 to no contexts,
$$
\phi(a)=(1,a)^\mathsf{T},\quad f(a)=1+a,\quad
\widehat f(a)=1.2+0.8a,\quad Y_i=f(a_i)+0.5Z_i,
$$
where the $Z_i$ are independent standard normal observation errors. For each
bound $c\in\lbrace 0.5,1,3,10\rbrace$, generate $n=300$ logged actions by
$$
a_i^{(c)}=F_{[-c,c]}^{-1}(U_i),\qquad U_i\overset{\mathrm{iid}}{\sim} U(0,1),
$$
where $F_{[-c,c]}$ is the standard-normal CDF conditioned on $[-c,c]$.
The actions seed supplies one shared vector of uniforms across bounds. Freeze
each design; reuse observation innovations and independent Rademacher draws
across bounds, with independent seeds for each outer repetition. No centering
or standardization is applied. Context and profile seeds are unused in this
special case, retained only for compatibility with the existing seed schema.

The wide-bound extension uses $c\in\lbrace 0.5,1,10,100,1000,\infty\rbrace$.
An explicit JSON `null` bound represents $c=\infty$, with
$F_{[-\infty,\infty]}^{-1}=\Phi^{-1}$. It uses the same uniforms and seed
streams as finite bounds. Normal location and scale remain 0 and 1;
increasing the truncation bound does not rescale the underlying distribution.
Existing finite-bound artifacts may be replayed with their original provenance.
The original standard-normal RNG path is unchanged for other studies.

With $S_{aa}=\sum_i(a_i-\bar a)^2$, observed leverage is
$$
h_i=1/n+(a_i-\bar a)^2/S_{aa},\qquad h_n=\max_i h_i.
$$
Each response dataset contributes one simultaneous auxiliary coverage event
$$
\mathbf{1}\lbrace T(\widetilde\beta-\beta^\star)\leq\widehat q_{0.95}\rbrace,
$$
using the existing all-real-action statistic and raw-residual bootstrap.
For $B=1999$, NumPy's higher empirical quantile at 0.95 selects order
statistic 1900, equal to $\lceil B(1-\delta)\rceil$ for $\delta=0.05$.
The diagnostic uses 2000 response/bootstrap repetitions per fixed design and
pointwise 95% Wilson intervals for each coverage frequency. Coverage concerns
all $a\in\mathbb{R}$, not a plotting grid; exact affine functions define all
off-grid queries. Numerical coefficient statistics retain section 7.9's
floating-point limitations. There is no stochastic objective surface,
downstream optimization, or reported optimizer action in this diagnostic.

The plot compares the four realized designs, not a universal coverage function
of $h_n$. Maximum leverage bounds bootstrap approximation error; it does not
determine that error or guarantee monotonic empirical coverage. Constant noise,
sample size, feature count, bootstrap count, and confidence level remove those
sources of variation. The target action domain remains the same across bounds.

### 7.11 One moved observation with a fixed truncated-normal bulk

Use the same 300 inverse-CDF draws from $N(0,1)$ conditioned on [-3,3]
and replace the preselected row 0 action with
$$
t\in\lbrace 3,10,20,40,100,1000\rbrace.
$$
All other 299 actions stay exactly fixed. This is a deterministic design
modification, so it introduces no new random process or seed stream. The
truth, frozen predictor, independent constant-variance Gaussian observation
errors, bootstrap scheme, 2000 repetitions, and all-real coverage event remain
as in section 7.10. Every condition shares observation innovations and wild
multipliers; the moved row retains its own response noise and its response mean
is recomputed from the same true linear model. It is a high-leverage design
row, not a response contamination or model misspecification.

Let $m=n-1$, let $\mu$ be the fixed bulk mean, and let
$S=\sum_{i\ne0}(a_i-\mu)^2>0$ be its centered sum of squares. Define
$u=t-\mu$. The full design's centered sum of squares and moved-row leverage are
$$
S_{aa}=S+\frac{m}{n}u^2,\qquad
h_0(t)=\frac{1}{n}+\frac{(m/n)^2u^2}{S+(m/n)u^2}.
$$
Therefore $h_0(t)\to1$ as $|t|\to\infty$. All observed leverages are diagonal
entries of the orthogonal projection $H=X(X^\mathsf{T}X)^{-1}X^\mathsf{T}$,
so $0\leq h_i\leq1$ and $h_n=\max_i h_i\leq1$. Values 2 or 10 are impossible
for the document's definition. The observed maximum is computed over all rows;
the moved row is not assumed to be the largest before checking.

The primary diagnostic remains simultaneous auxiliary-band coverage against
the actual $h_n$, with pointwise 95% Wilson intervals. The full transferred
envelope coverage is retained separately. Under constant noise variance,
$$
\mathbb{E}[\widetilde\varepsilon_i^2\mid X]=\sigma^2(1-h_i),
$$
which explains why a highly influential row has a suppressed raw bootstrap
residual. No leverage adjustment, target-grid approximation, or downstream
optimizer is introduced. The supplied outlier locations are prescribed design
conditions, not optimized actions. This experiment conditions on one bulk
realization; it does not establish a universal coverage curve determined only
by maximum leverage.

### 7.12 Quadratic residual bands

`wild_bootstrap_envelopes` accepts `design.action_degree=2` for zero-context
quadratic fits, alongside the existing contextual affine basis. The supplied
predictor remains fixed; subtract its values before fitting or bootstrapping.
The quadratic manifest fixes f(u)=5u-5u² and the saved independent predictor
coefficients [0.10142434006958467, 4.824476863339917, -5.127996631955374].
The residual coefficients are truth minus predictor coefficients.

Use QR OLS, phi=(1,u,u²), and the existing QuadraticErrorCertificate with
sigma_hat=1: the denominator is sqrt(phi'V phi), without a second noise scale.
Each bootstrap statistic uses the certified upper endpoint of a supremum
bracket with hi-lo <= 2*tol*max(1,hi), tol=1e-8. Calibration and containment
cover the entire real line including both tails. Values at off-grid inputs
use the exact polynomial formulas, never interpolation. This is a coefficient
statistic, not a downstream optimizer action or an optimization reference.

For g_tilde=phi'beta, the signed residual g, and w²=q² phi'V phi, write
 d=g_tilde-g. Auxiliary containment is w²-d²>=0 for every real u.
Transferred containment fails exactly when either strict conjunction is feasible:
(-g>0, d>0, d²-w²>0) or (g>0, -d>0, d²-w²>0).
Use the existing exact rational polynomial sign-cell checker for these events;
do not use grid coverage or the old symmetric-radius containment checker.
The affine case uses the same signed inequalities on each context fiber.

Saved artifacts include residual coefficients, residual and transferred coverage,
both radii and signed margins, the fixed predictor, and target metadata. The
asymmetric function band is [fhat-r_lower,fhat+r_upper]. Reporting preserves
historical function-target artifacts based on their saved target metadata.

Representation/implementation checklist:
- [x] Retain the existing data, multiplier, profile, and repetition seed streams;
  subtracting predictor values and changing features introduces no random process.
  Designs are fixed per condition; n and B use shared prefixes; delta and moved
  positions reuse the same draws. Observation noise is independent conditional
  on the frozen design/profile. Fits share coefficients across queried inputs.
- [x] Reuse wild.py geometry, wild_study.py launch/provenance, polynomial
  certificates, and wild_reporting.py rather than adding another runner.
- [x] Keep old symmetric helpers for explicitly historical replay. New residual
  runs use a distinct source contract and result names, never relabel old fits.
- [x] Check residual refits against independent least squares, signed all-real
  containment including tail/equality cases, and a quadratic manifest/replay.
- [x] Update public API docs and verify saved plots show the asymmetric bounds.

Theoretical coverage is the thesis's conditional bootstrap-approximation bound,
not an unconditional finite-sample 95% assertion. High leverage can suppress
raw fitted residuals; increasing B does not repair that design failure.

### 7.13 Paired calibration-size and bootstrap-count sweep

The heteroskedastic residual experiment can use `sweep_mode: paired` to run
only the zipped `(n_values, B_values)` conditions. The approved schedule is
(30,99), (60,199), (120,499), (300,999), (600,1999), (1200,3999), with 2,000
response repetitions and delta in {0.10,0.05,0.01}. Both axes strictly increase;
the baseline (300,999,0.05) is one of those conditions. This measures their
combined effect, without identifying separate effects of n and B.

Retain §7.9's d=3 normal design, contextual affine f and fixed predictor,
shared finite-Fourier variance profile, and residual target g=f-fhat. All
queries use their exact formulas, with no interpolation. Random inputs at
different actions share the same fitted coefficients and frozen variance profile;
observation innovations are independent conditional on that profile. Existing
seed roots 1101–1105 remain unchanged. Every n uses a prefix of one maximum
size design and innovation vector; every B uses the matching prefix of the
same maximum-shape Rademacher matrix. No new stochastic process is introduced.

The analytical OLS comparator is sigma_max sqrt(p/delta) ell, which remains
valid under the known heteroskedastic variance cap. Both methods fit OLS to R;
they differ in calibration of w. Coverage remains simultaneous over all n
calibration contexts and every real action, checked by the existing coefficient
and polynomial calculations, with their existing roundoff qualifications.
Increasing n also enlarges this target set. Neither coverage nor interval
width is required to change monotonically, and larger B reduces quantile
Monte Carlo error rather than repairing finite-n bootstrap bias.

For interpretation, save the first response repetition at every pair and
select the central, median-norm, and outer context from the smallest-n prefix,
using the existing deterministic selector. Hold these exact contexts fixed
across pairs, without selecting on fit or coverage. Show residual bands and
transferred function envelopes separately. A 101-action grid on [-2,2] renders
these slices and width summaries; it never determines coverage or an optimizer
action. There are no optimizer queries or reported optima in this experiment.

Implementation/validation checklist:
- [x] Reuse the manifest runner, Slurm launcher, seed streams, and certificates;
  omit off-pair conditions and mark uncomputed array slots explicitly.
- [x] Keep grid mode compatible; test paired-prefix replay and reject mismatched
  axis lengths/baselines before sampling.
- [x] Save shared-context slices and show OLS versus wild bootstrap for each
  pair; verify plot inputs against saved bounds and regenerate PDF reports.
- [x] Regenerate public docs, run the paired sweep, and analyze saved summaries.

For the context-averaged display, retain response repetition 0 and average
over all n calibration contexts at each pair. Writing $\langle h\rangle_n(a)
=n^{-1}\sum_{i=1}^n h(x_i,a)$, the residual band is
$$
[\langle\widetilde g-w\rangle_n(a),
   \langle\widetilde g+w\rangle_n(a)],
$$
and the transferred envelope is
$$
[\langle\widehat f-[w-\widetilde g]_+\rangle_n(a),
   \langle\widehat f+[w+\widetilde g]_+\rangle_n(a)].
$$
Transfer each context's band before averaging: positive-part clipping does not
commute with averaging. These empirical-context averages inherit containment
on the original simultaneous-coverage event; no new calibration is performed.
They are neither bands evaluated at the mean context nor averages over response
repetitions. Replay saved coefficients and critical values on the existing
action grid, introducing no random draws or optimizer queries.

### 7.14 Finite-sample wild-bootstrap coverage reference

Replay the same paired residual sweep and its existing joint coverage counts.
The thesis `uncertainty-envelope.tex`, equations
`wild-bootstrap-main-coverage` and `wild-bootstrap-rho-tau`, gives
$$
L_{n,B,\delta}=1-\delta-\rho_n-\tau_n-\frac{1-\delta}{B+1},
\qquad L_{n,B,\delta}^{\mathrm{order}}
=\frac{\lceil B(1-\delta)\rceil}{B+1}-\rho_n-\tau_n\geq L_{n,B,\delta}.
$$
Both the residual band and transferred envelope have this same lower bound;
transfer preserves the residual-containment event. Use the expanded $L$ for
the requested plotted reference and retain both versions in the numeric table.
For the existing independent Gaussian observation errors,
$E[\varepsilon_i^4\mid\mathcal{Z}]=3\sigma_i^4$; thus the manifest's global
scale bounds give $K=3^{1/4}\sigma_{\max}$ and
$\underline{\sigma}=\sigma_{\min}$ (equal to $\sigma_{\max}$ for constant noise).
These are known model bounds, not estimated residual moments. With feature
dimension $p$ and observed-design maximum leverage $h_n$,
$$
\kappa=K/\underline{\sigma},\quad c_p=42p^{1/4}+16,\quad
d_p=\sqrt{p}+(2\cdot3^{1/4}+\sqrt{3})p,\quad
C_{p,\kappa}=7c_pp\kappa^3+2d_p\kappa^2,
$$
$$
\rho_n=2^{1/3}C_{p,\kappa}^{2/3}h_n^{1/3},\qquad
\tau_n=2^{-2/3}C_{p,\kappa}^{2/3}h_n^{1/3}.
$$
Verify saved $h_n$ against the frozen design's QR leverage. Preserve raw terms
even when they exceed one; plot $\max(0,L)$ as the probability lower bound.
For the completed sweep, $p=5$, $\sigma_{\min}=0.15$, $\sigma_{\max}=1$ and
$C_{p,\kappa}\approx1.867\times10^6$: every raw bound is negative. This is a
vacuous guarantee, not evidence of a finite-sample violation or a numerical
coverage estimate. No new draws, fitting, optimization, or coverage checks are
needed. Keep the same three deltas, paired sizes, and 95% Wilson intervals;
omit the analytical comparator from these two replayed coverage figures.

### 7.15 Paired distribution perturbations

Keep $g=f-\widehat f$, the affine features, raw-residual Rademacher bootstrap,
and paired $(n,B)$ schedule unchanged. Transform the original independent
standard-normal streams $Z$ (CDF $\Phi$) deterministically:

* Noise variant: $\xi=-\log\Phi(-Z)-1\sim\mathrm{Exp}(1)-1$ and
  $\epsilon_i=\sigma(X_i,A_i)\xi_i$. Mean, variance, third and fourth central
  moments are $0,1,2,9$, so $K=9^{1/4}\sigma_{\max}$ in Section 7.14,
  replacing the Gaussian $3^{1/4}\sigma_{\max}$.
* Design variant: independently transform every context coordinate and logged
  action to $F_{t_3}^{-1}(\Phi(Z))/\sqrt{3}$. Mean zero, variance one, infinite
  fourth moment. Observation innovations stay normal. The fixed-design theorem
  requires full column rank and controls leverage; it needs no fourth moment
  for the design distribution.

No clipping or empirical normalization is used. Evaluate t quantiles using the
smaller Gaussian tail and symmetry, and exponential innovations with
`log_ndtr(-Z)`. Existing context, action, observation, profile and multiplier
seed streams retain their roles; no additional random process is introduced.
The variants reuse normal ranks, prefixes and multipliers. Each law freezes one
design; 2,000 repetitions vary responses and bootstrap draws. The same frozen
Fourier GP scale function is evaluated analytically at the new design points;
observation errors remain conditionally independent.

Coverage is joint over calibration contexts and every real action, determined
by coefficient checks. The window $[-2,2]$ is only for rendering/width summaries,
with no interpolation in the proof. No objective optimization is involved.
Use $\max\lbrace 0,1-\delta-\rho_n-\tau_n-(1-\delta)/(B+1)\rbrace$ with the appropriate
$K$, recording the untruncated bound too. No Gaussian-only refinement is used
for the exponential noise.

Implementation plan: extend the existing manifest runner's distribution choices;
verify unchanged Gaussian replay, paired transforms and moment constants with
small complete local studies. A post-collection replay compares Gaussian and
perturbed wild coverage with Wilson intervals and law-specific finite bounds.
Radius, context-slice and context-averaged figures contain the perturbed study
only, retaining OLS and wild overlays. Submit the two production arrays and
dependent report jobs after validation.

### 7.16 Distribution and mean-width diagnostics from saved repetitions

Replay the artifacts from Section 7.15 without generating observations or
bootstrap draws. Show the normal density against $e^{-(z+1)}1\lbrace z\geq-1\rbrace$
for standardized noise, and histogram the saved heteroskedastic errors
$\epsilon_i=\sigma_i\xi_i$ from response repetition 0. For the design variant,
the univariate source density is $\sqrt{3}\,p_{t_3}(\sqrt{3} v)$. Compare its
density with the normal density and plot the empirical two-sided tail frequency
of all saved context coordinates and logged actions. The density window is a
visualization only; the empirical tail panel includes every saved observation.

For repetition $r$, pair $j=(n_j,B_j)$ and confidence parameter $\delta$,
reconstruct the original mean residual-band half-width exactly as
$$
W_{r,j,\delta}=q^{\star}_{r,j,\delta}\,\overline{\ell}_j,\qquad
\overline{\ell}_j=\frac{1}{n_j|G|}\sum_{i=1}^{n_j}\sum_{a\in G}
\sqrt{\phi(X_i,a)^\top(\Phi_j^\top\Phi_j)^{-1}\phi(X_i,a)},
$$
where $G$ is the original 101-point action grid on $[-2,2]$, and both $q^{\star}$
and $\overline{\ell}_j$ are saved artifacts. Average $W$ over the $R=2000$
repetitions; verify this reproduces `summary.metrics.mean_width`. These are
residual half-widths, not the asymmetric transferred radii.

Use the shared repetition seeds to form $D_r=W_r^{\mathrm{variant}}-
W_r^{\mathrm{Gaussian}}$. Report $\overline{D}$, relative change
$100\overline{D}/\overline{W}^{\mathrm{Gaussian}}$, and Monte Carlo standard
error $s_D/\sqrt{R}$. Pointwise approximate 95% intervals use
$\overline{D}\pm t_{R-1,.975}s_D/\sqrt{R}$. Also report Bonferroni-adjusted
intervals with quantile $t_{R-1,1-.05/(2m)}$, where $m$ counts all displayed
variant/pair/delta comparisons (36 for these two sweeps). Width curves use
pointwise mean intervals; paired-difference panels use the adjusted intervals.
These describe Monte Carlo precision conditional on the frozen designs and
profile; they are not the finite-sample band-coverage guarantee, nor uncertainty
over newly drawn designs. No optimizer is used.

### 7.17 Wild-bootstrap data-location illustration

The standalone driver `scratch/run_wild_data_location.py` uses
$f(a)=5a-5a^2$ on $\mathcal{A}=\mathbb{R}$. The two designs are
$a_i=\mu+\sqrt{0.45}Z_i$, with $\mu\in\lbrace 0.5,10\rbrace$, $n=300$, and
$y_i=f(a_i)+\varepsilon_i$, where the independent $Z_i,\varepsilon_i$ are
standard normal. Named streams derived from run seed 20261021 control design,
noise, wild multipliers, and optimizer directions. Innovations and multipliers
are paired across locations; each design is frozen after generation. This
follow-up changes only the second mean from 2.5 to 10, retaining the earlier
seed streams and optimizer settings. Its artifacts use the `-mean10` suffix;
the earlier run remains available for comparison.

With $p(a)=(1,a,a^2)^\top$, $P_{i,:}=p(a_i)^\top$, fit quadratic OLS
$\widehat\beta$ by QR. For $B=1999$ independent Rademacher multiplier vectors,

$$
e=y-P\widehat\beta,\qquad
y_b^{\star}=P\widehat\beta+e\odot\xi_b,\qquad
d_b=(P^\top P)^{-1}P^\top(e\odot\xi_b).
$$

Use raw residuals (no leverage adjustment), $V=(P^\top P)^{-1}$,
$\ell(a)=\sqrt{p(a)^\top Vp(a)}$, and the all-real statistic
$T_b=\sup_{a\in\mathbb{R}}|p(a)^\top d_b|/\ell(a)$.
Section 7.2's polynomial certificate with scale 1 brackets each statistic
to relative/absolute tolerance $10^{-8}$. The critical value is order statistic
$k=\lceil B(1-0.05)\rceil$ of the certified upper bounds. This sorts bootstrap
statistics only; it never selects an action. The frozen band is
$\widehat f(a)\pm r(a)$, with $\widehat f(a)=p(a)^\top\widehat\beta$ and
$r(a)=T_{(k)}\ell(a)$. It targets simultaneous conditional-mean coverage on
the entire real line. Nominal 95% bootstrap coverage is approximate at this
sample size; a realized exact containment check is not a sampling guarantee.
The bootstrap error covariance between queries is
$p(a)^\top V P^\top\mathrm{diag}(e_i^2)PVp(b)$.

The repository Stein-difference solver queries $-(\widehat f-r)$ directly,
with no interpolation, resampling, clipping, or action constraints. Starts are
$-0.5,1.5,4$, Gaussian perturbation SD is 0.01, directions per estimate are 64,
constant step size is 0.05, gradient stopping tolerance is $10^{-5}$, and the
cap is 1000 updates. Only returned endpoints compete for the largest lower-bound
value. Repository first-order optimization supplies the truth marker. Existing
polynomial threshold checks certify the reported endpoints' all-real objective
gaps against $10^{-6}$ without supplying replacement actions. Plot grids only
render these continuous functions. The complete experiment and results are
documented in the sibling thesis's `chapters/10-21-update.tex`.

#### Paired steepness and sample-size sweeps (2026-10-27)

The same driver accepts `--sweep-config scratch/wild_data_location_sweeps.json`.
The steepness axis is $f_s(a)=s(5a-5a^2)$, with fixed observation-noise SD 1,
logging means 0.5 and 10, and variance 0.45. It changes curvature and slope
magnitudes while leaving the peak location fixed. The separate sample-size
axis changes only $n$. Each repetition shares design/noise innovations and
wild multipliers across locations and steepness values, and uses nested
prefixes across sample sizes. Repetition zero retains run seed 20261021;
later run seeds use `derive_seed(20261021, "repetition:<index>")`. Existing
data, noise, optimizer and bootstrap stream ownership is unchanged. The first
300 columns of the multiplier matrix are drawn in the original `(1999, 300)`
shape, then additional columns are appended from that same bootstrap stream.
Thus the original baseline's innovations and multipliers are retained exactly.

The continuous domain, joint bootstrap covariance, off-grid polynomial/QR
evaluation, approximate all-real confidence interpretation and exact global
gap certificates remain those above. No plotted grid selects an action.
The query-only repository Stein solver retains its three starts and settings,
with step size $0.05/\max(1,s)$ to preserve stability as curvature increases.
Repository first-order solves supply both truth and unpenalized fitted
references; an upward-opening fitted quadratic has no finite reference and
is recorded as such. Every reported finite endpoint is gap-certified at
$10^{-6}$; failed certificates remain visible and prevent a completed report.

Reported displacement decomposes as
$\hat\theta-\theta^\star=(\hat\theta-\theta_{\rm fit})+
(\theta_{\rm fit}-\theta^\star)$, separating band-induced movement from
estimation error. Mean full width is the trapezoidal integral of $2r(a)$
divided by interval length on the fixed original display window
$[-0.25,1.25]$, with a separate observed-design mean width and width at truth.
Extrapolation distance is $|\hat\theta-\mu|/\sqrt{0.45}$; it measures distance
from the logging center, not distance outside Gaussian support (which is all
real). Aggregate error bars are 95% Student-t Monte Carlo intervals over
independent repetitions, not band-coverage guarantees. All reported curves
connect tested sweep settings only. At fixed data/noise, adding a quadratic
signal changes OLS coefficients but leaves residuals, bootstrap errors and
absolute radius unchanged up to floating-point error; the sweep checks this
identity without assuming an optimizer displacement.

### 7.18 Flat contextual wild-bootstrap illustration

`scratch/run_contextual_wild_data_location.py` uses $n=300$ fixed contexts
$x_i\sim N(0,I_3)$, an independent context seed derived from run seed 20261021,
and

$$
f(x,a)=x_1-0.5x_2+0.25x_3+0.5a-0.5a^2,\qquad
\phi(x,a)=(1,x_1,x_2,x_3,a,a^2)^\top.
$$

Logging means remain 0.5 and 10, with action variance 0.45 and observation
noise variance 1. The action innovations, observation errors, wild multipliers,
and optimizer streams are retained from §7.17 and paired across settings.
Contexts are also paired. Fit all six coefficients by QR, $P=QR$;
raw-residual wild coefficient errors are
$d_b=R^{-1}Q^\top(e\odot\xi_b)$ for the same $B=1999$ draws.

The approved contextual calibration uses the coefficient statistic
$T_b=\Vert R d_b\Vert_2$, rather than the scalar experiment's action supremum.
Take order statistic $k=\lceil0.95B\rceil$ and set
$r(x,a)=T_{(k)}\Vert R^{-\top}\phi(x,a)\Vert_2$.
On $\Vert R(\widehat\beta-\beta_0)\Vert_2\leq T_{(k)}$, Cauchy--Schwarz gives
$|\widehat f(x,a)-f(x,a)|\leq r(x,a)$ for every feature vector, hence jointly
for every observed $x_i$ and every real $a$. This is a conservative joint band
calibrated by the wild bootstrap, not an exact finite-sample 95% theorem.
Its coefficient-ball bootstrap approximation has the same fixed-design
moment/rank/leverage requirements. Exact per-context quartic nonnegativity
checks additionally test the realized band on all real actions. The covariance
of bootstrap errors at inputs $z,z'$ is
$\phi(z)^\top V P^\top\mathrm{diag}(e_i^2)PV\phi(z')$, $V=(P^\top P)^{-1}$.
The same saved coefficients and analytic radius formula answer every off-grid
query; grids only render curves.

There is one free action $\theta_i$ per observed context. The repository's
Stein-difference solver optimizes their separable mean negative LCB in a single
vectorized full-batch call, using its existing action-space estimator. The
known policy Jacobian is the identity; model derivatives are unavailable.
The solver step size is $n\times0.05$, which cancels the mean-gradient factor
$1/n$ and retains a per-context ascent step of 0.05. Its gradient tolerance is
$10^{-5}/\sqrt{n}$, corresponding to RMS action-gradient tolerance $10^{-5}$.
All other settings match §7.17. Gaussian perturbations are shared across contexts
by the existing action-space estimator and paired across settings. All actions
are unrestricted. Three starts give three actual solver endpoints per context;
each context selects the largest returned LCB value.

For each context, collapsing its fixed features gives a quadratic fitted curve
and positive quartic squared radius. Section 7.7's exact polynomial threshold
test certifies every returned endpoint's objective gap against $10^{-6}$,
without choosing an action. Thus if every selected endpoint is certified, the
average personalized value is also within $10^{-6}$ of the separable global
maximum. Repository first-order optimization supplies all true reference actions.
Since context effects are additive, true reference actions coincide, while
lower-bound actions may differ. Plots show context-averaged curves and mean
actions; the plotted mean endpoint height is the mean *personalized* LCB value,
which need not lie on the curve evaluated at the mean action. Density shares
the horizontal action axis and uses a separate vertical axis.

### 7.19 Reusable band evaluation and optimizer composition

The shared fitted-band interface preserves the constructions in sections
7.8–7.11 and the existing support objectives. Residual transfer returns the
frozen predictor minus its lower radius and plus its upper radius; the two
radii remain distinct. It does not replace them with a symmetric half-width.
OLS transfer retains its absolute predictor/auxiliary discrepancy and known
variance width. Wild calibration retains raw residuals, explicit Rademacher
multipliers, and order index `ceil(B * (1 - delta)) - 1`.

For first-order composition, differentiate the same saved polynomial feature
formula and triangular-factor norm used for values, then apply the existing
policy weighted-gradient operation and divide by the batch size. The derivative
of an absolute value or positive part uses zero for that operation at its kink;
away from kinks this is the exact chain rule. These piecewise derivatives do not
assert global smoothness or optimizer convergence. The objective's explicit
minimize/maximize direction sets the sign of both values and derivatives.

Customer-local support retains `normalized_coverage_widths` and linear
interpolation of customer curves. Absolute action-only widths retain a natural
cubic spline, as in `SplineSupportLowerBoundObjective`. These are descriptive
penalties, with no added confidence claim. Queries must remain inside the saved
action interval and match the saved customer rows. Stored acceptance curves
retain their separate role in optimizer constraints.

### 7.20 Wild coefficient ellipsoids for frozen residual features

Condition on a fixed feature map $\phi(x,a)\in\mathbb{R}^{p}$ and the
coefficient-fitting design $P\in\mathbb{R}^{n\times p}$, with $n>p$ and full
column rank. In the Generali basis study, representation learning and beta
fitting use disjoint customer pools; the learned representation is frozen
before beta fitting and every bootstrap draw. The thin QR factorization gives

$$
P=QR,\qquad Q^{\top}Q=I_p,\qquad
\widehat\beta=R^{-1}Q^{\top}y,\qquad e=y-P\widehat\beta.
$$

For independent row-wise Rademacher multipliers within each draw, define

$$
y_b^{\star}=P\widehat\beta+e\odot\xi_b,\qquad
d_b=\widehat\beta_b^{\star}-\widehat\beta
   =R^{-1}Q^{\top}(e\odot\xi_b),\qquad
T_b=\Vert Rd_b\Vert_2=\Vert Q^{\top}(e\odot\xi_b)\Vert_2.
$$

Use the order statistic $c=T_{(k)}$, where $k=\lceil B(1-\delta)\rceil$,
without interpolation. All query inputs share each coefficient draw; queries
are not independent bootstrap samples. Conditional bootstrap covariance is

$$
\mathrm{Cov}^{\star}(d_b)
 =R^{-1}Q^{\top}\mathrm{diag}(e_i^2)QR^{-\top}.
$$

At any query, set

$$
g(x,a)=\phi(x,a)^{\top}\widehat\beta,\qquad
v(x,a)=R^{-\top}\phi(x,a),\qquad
w(x,a)=c\Vert v(x,a)\Vert_2.
$$

If the conditional residual mean is $g_0(x,a)=\phi(x,a)^{\top}\beta_0$,
then on the single coefficient event
$\Vert R(\widehat\beta-\beta_0)\Vert_2\leq c$,
Cauchy--Schwarz gives

$$
|g(x,a)-g_0(x,a)|
 =|v(x,a)^{\top}R(\widehat\beta-\beta_0)|
 \leq c\Vert v(x,a)\Vert_2=w(x,a)
$$

simultaneously for every feature vector. The study's query domain is the saved
customer contexts crossed with all real actions; policy decisions remain in
the configured bounded action interval. Polynomial and frozen tanh features
use their exact formulas off grid. Plot samples are visualization only.
The coefficient-event implication is deterministic; wild-bootstrap calibration
does not establish exact finite-sample coverage, cover representation/model
approximation bias, or remove repeated-customer dependence and leverage concerns.
This general frozen-feature construction extends the specific contextual
illustration in section 7.18; it differs from action-supremum calibration.

For a frozen predictor $\widehat f$ and residual target
$g_0=f-\widehat f$, the existing `residual_radii` transfer is

$$
r_{\mathrm{lower}}=\max(w-g,0),\qquad
r_{\mathrm{upper}}=\max(w+g,0),\qquad
L=\widehat f-r_{\mathrm{lower}},\qquad
U=\widehat f+r_{\mathrm{upper}}.
$$

It contains the shifted residual interval
$[\widehat f+g-w,\widehat f+g+w]$ and retains the original predictor.
Transfer precedes averaging over contexts.

With the fitted coefficients, $R$, and $c$ fixed, write
$\dot\phi=\partial\phi/\partial a$ and $\dot v=R^{-\top}\dot\phi$.
For $\Vert v\Vert_2>0$, the exact action derivatives are

$$
\dot g=\dot\phi^{\top}\widehat\beta,\qquad
\dot w=c\frac{v^{\top}\dot v}{\Vert v\Vert_2},\qquad
\dot L=\dot{\widehat f}+\mathbf{1}_{\{w>g\}}(\dot g-\dot w),\qquad
\dot U=\dot{\widehat f}+\mathbf{1}_{\{w+g>0\}}(\dot w+\dot g).
$$

At a positive-part kink, the implementation assigns zero to that adjustment's
derivative. The study includes an intercept, so invertible $R$ gives nonzero
query norm; derivative evaluation rejects nonpositive norms. Polynomial caches
evaluate the same action-polynomial coefficients and squared norms exactly;
they do not interpolate a query grid or select an optimizer action.

Implementation: `src/experiments/envelopes/feature_wild.py`,
`src/experiments/envelopes/wild.py`, and `_FeatureFibers` in
`scratch/generali_residual_basis_study.py`. Independent OLS refits,
coefficient-ball inequalities, direct/cache parity, and finite-difference
derivatives are checked by `tests/experiments/test_feature_wild.py`.

The interaction-only revision uses the same construction with
$$
\phi_{xa}(x,a)=(1,z_1,\ldots,z_d,a,z_1a,\ldots,z_da),\qquad
\phi_{xa,2}=(\phi_{xa},a^2),\qquad
\phi_{xa,2,4}=(\phi_{xa},a^2,a^4),
$$
where $z_j$ are the representation-pool standardized saved customer
coordinates. Non-intercept columns are subsequently centered and scaled on
the beta pool. These invertible transforms preserve the indicated function
spaces. Powers use raw action: replacing $a^4$ by a centered fourth power
would introduce a cubic term and change this restricted model. Before final
column scaling, the action derivatives are $(0,0_d,1,z)$, with appended
$2a$ and $4a^3$. With $d=11$, there are 24, 25 and 26 coefficients.
The fitted residual's action slope can vary with customer coordinates; the
additional quadratic and quartic coefficients are shared across customers.
Exact polynomial caches use raw action for these bases. Tests check explicit
columns, finite-difference derivatives, and direct/cache band agreement.
This band-only revision reuses the original split and multiplier coordinates;
it evaluates the cached MLP on the identical saved grids and does not select
an optimum or retrain the MLP.

### 7.20a Previous-year neural representation comparison

This predictive study uses only the 2022 previous-year dataset. The user
confirmed that `Y_G_Loss` is observed loss. At the logged action $u_i$, set
$R_i=(1+u_i)p_i$, observed profit $Y_i=(1-C_i)(R_i-L_i)$, and the fixed
supplied-XGB prediction $\widehat f_i=\widehat A(x_i,u_i)(R_i-\widehat L(x_i))$.
The target is $r_i=Y_i-\widehat f_i$. Neither base model is fitted here;
the 2023 calibration/training CSVs and historical MLP artifacts are not used.
Predictive accuracy for these noisy logged residuals is distinct from
conditional-mean coverage and counterfactual policy performance.

Preserve the saved 80/20 memberships before complete-case eligibility. Within
the training portion, reserve 10% for internal validation with a separately
named seed. Numerical standardization and categorical dictionaries are learned
only on the remaining neural-fit rows $F$. Standardize the target as
$t_i=(r_i-\mu_F)/s_F$, using its fit-pool mean and population standard deviation.
Each hidden layer is $h_{j}=\tanh(h_{j-1}W_j+b_j)$, starting from the numeric
standardization/one-hot input, including action. The scalar training output is
$q_\theta=h_K w+b$. Fit all weights and biases by minimizing

$$
J(\theta)=\frac{1}{2|F|}\sum_{i\in F}(q_\theta(x_i,u_i)-t_i)^2
  +\frac{\lambda}{2}\left(\sum_{j=1}^{K}\Vert W_j\Vert_F^2+\Vert w\Vert_2^2\right).
$$

Biases are unpenalized. JAX float64 supplies exact automatic derivatives on
the GPU to `optimization.solvers.run_first_order_minimize` (L-BFGS-B).
There is no alternate optimizer or hand-written training loop. Full-batch
training introduces no minibatch stream. Each architecture/replicate has a
named Glorot-initialization seed. Select only accepted repository iterates by
unpenalized internal-validation MSE, using the configured patience and budget;
test responses never enter initialization, preprocessing, fitting or checkpoints.
All architectures end in sixteen hidden coordinates; with the intercept,
the frozen representation has seventeen columns. Exact tanh expressions apply
at new actions; no interpolation grid defines the feature function.

After freezing the network, normalize its features using the outer training
partition and refit OLS/full-design WLS heads with the QR method of section
7.20 and weights of section 7.24a, kappa 1.5. These training-only readouts
reuse representation-training responses and are predictive fits, not an
independent inference experiment. No bands or coverage claims are constructed.
Report the original neural head as well. The 2023 calibration head is deferred.

For each held-out prediction, error is $e_i=\widehat r_i-r_i$. Report
RMSE $\sqrt{\mathrm{mean}(e_i^2)}$, MAE $\mathrm{mean}|e_i|$,
bias $\mathrm{mean}(e_i)$, and
$R^2=1-\sum e_i^2/\sum(r_i-\overline{r}_{test})^2$. Rank architectures by mean
test OLS RMSE over the three fixed initialization replicates; retain the
individual runs and WLS/network comparisons. Initialization SD is not a
confidence interval. Paired row-level MSE differences and their descriptive
standard errors do not account for model selection or unobserved clustering.
The user requested selecting the best observed test performer: the resulting
test ranking is descriptive, not fresh post-selection evaluation of the winner.

### 7.21 Generali action-power residual comparison

The `action-powers` revision of `glm-spline-profit-dispersion` keeps the eleven
context covariates additive and compares the nested spaces
$$
\phi_1=(1,z(x),a),\qquad \phi_2=(1,z(x),a,a^2),\qquad
\phi_4=(1,z(x),a,a^2,a^4).
$$
Powers are of the original action, not a centered action: without a cubic term,
centering before the fourth power changes the space. After forming these
columns, non-intercept columns may be centered/scaled by beta-fitting moments;
this invertible change of basis preserves the regression and coefficient-ball
geometry. The action derivatives of the added columns are $2a$ and $4a^3$,
with the same subsequent column scaling. No context products are introduced.

Use the saved customer-disjoint representation/beta/validation split, original
full-coordinate multiplier seeds, ten-row exclusion, and frozen GLM/spline
responses. Refit each linear head and its 1,999 raw-residual wild draws; no new
random process is introduced. For $P=QR$, use section 7.20's coefficient
statistic and query formulas $g=\phi^T\widehat\beta$ and
$w=c\Vert R^{-T}\phi\Vert_2$. All real actions have exact polynomial evaluations,
coupled by the same bootstrap coefficient errors; grids only display queries.
The coefficient-ball implication is simultaneous over the saved contexts and
all actions, conditional on the represented linear model. Real-data coverage
and residual approximation bias remain unknown.

At each common action, average over all $N=715013$ retained contexts:
$$
\overline{w}(a)=N^{-1}\sum_i w(x_i,a),\quad
\overline{G}(a)=\overline{w}(a)/c,\quad
\overline{w}'(a)=N^{-1}\sum_i
c\frac{v_i(a)^Tv_i'(a)}{\Vert v_i(a)\Vert_2},\qquad v_i=R^{-T}\phi(x_i,a).
$$
The reported signed change per percentage point is $0.01\overline{w}'(a)$.
Compute query values before averaging, not at the average context. The residual
full width is $2\overline{w}$; the transferred profit-envelope full width is
$N^{-1}\sum_i[\max(w_i-g_i,0)+\max(w_i+g_i,0)]$ and is reported separately.
Exact polynomial caches represent $g$ and $\Vert v\Vert_2^2$ (degree at most eight for
the fourth-power variant), including derivatives. Verify against direct QR
queries on both the policy and extended display intervals.

Optimize the signed transferred lower endpoint with the unchanged repository
first-order trust-constr setup on the exact saved 20k cohort, softmax-linear
policy, [-0.1,0.2] action bounds, 0.08 initialization and original acceptance
floor. All reported policy actions come from that solver; no grid selects or
certifies an optimum. Global optimality is unknown. Compare full-cohort
personalized policies and evaluate every band at the same saved nominal policy.

Define the historical action distribution using the unchanged beta-fitting
rows. Report its mean, median and central 90% interval, each policy's mean
absolute distance from those two centers, and the paired fraction of customers
moving closer/farther versus the new affine policy. These are descriptive
marginal support diagnostics, not conditional-overlap or coverage certificates.

### 7.22 Fixed polynomial residual and feature-degree comparison

Use the contextual quadratic of section 7.18 and a fixed residual

$$
g_4(x,a)=0.2+0.1x_1+0.25a+0.15a^2-0.08a^3+0.04a^4,
$$

with $\widehat f=f-g_4$. Draw $n=300$ independent contexts from $N(0,I_3)$
and actions from $N(0.5,0.45)$ (second parameter is variance). At these saved
inputs draw $H\sim N(0,K)$, where

$$
K_{ij}=\exp(-\|x_i-x_j\|^2/2-(a_i-a_j)^2/(2\cdot0.45)).
$$

Freeze $\sigma_i=0.15+0.85\mathrm{expit}(2H_i)$ and the design;
each repetition has $Y_i=f(x_i,a_i)+\sigma_iZ_i$ with independent standard
normal $Z_i$. This is an exact finite restriction of the specified GP, not a
finite-Fourier replacement or an interpolated continuous realization.

For $k=1,\ldots,6$, fit $Y-\widehat f$ on
$\phi_k=(1,x_1,x_2,x_3,a,\ldots,a^k)$ using the section 7.20 QR procedure.
Use $B=1999$, $\delta=0.05$, raw residuals, Rademacher multipliers, and
the empirical order statistic $\lceil B(1-\delta)\rceil$.
Write $h=\phi_k^T\widehat\beta$, $V=R^{-1}$ and
$w=c\|V^T\phi_k\|_2$. Retain the asymmetric transfer

$$
r_l=[w-h]_+,\quad r_u=[w+h]_+,\quad
L=\widehat f-r_l,\quad U=\widehat f+r_u.
$$

Stored $V$ defines the replayed norm. Exact-rational coefficient containment
uses $t=V^{-1}(\widehat\beta-\beta_0)$ and $t^Tt\leq c^2$, avoiding an
unjustified shortcut caused by numerical inverse/QR disagreement.

For each context, let $q(a)=c^2\|V^T\phi_k(x_i,a)\|^2$ and $d=g_4-h$.
Auxiliary coverage is polynomial nonnegativity of $q-d^2$ on R. Transferred
coverage fails exactly if either strict polynomial system has a solution:

$$
g_4>0,\ d>0,\ d^2-q>0;\qquad -g_4>0,\ -d>0,\ d^2-q>0.
$$

Use exact real-root/sign certificates, including unbounded tails and equality
cases. For $k<4$, quartic residual growth exceeds either radius and coverage
fails deterministically. The coefficient event is sufficient, not necessary;
its failure never substitutes for testing the actual coverage event.

With Gaussian moments $m_0=1$, $m_1=\mu$,
$m_j=\mu m_{j-1}+(j-1)v m_{j-2}$, compute squared polynomial errors through
degree 12 exactly up to floating arithmetic. The R2 denominator uses the grand
mean residual over contexts and actions, and the numerator averages squared
errors before averaging contexts. Gaussian-weighted adaptive integration over
R yields $Ew$, $E|h|$, $Er_l$, $Er_u$ and full width $E(r_l+r_u)$; numerical
integration errors and a tighter replay are recorded. Display windows do not
enter either moments or coverage.

Pairwise summary plots use the mean transferred radius
$\bar r=\frac{1}{2} E(r_l+r_u)$, the arithmetic mean of the two asymmetric
radii. This is half the transferred full width, not the auxiliary residual
half-width $Ew$. R2, radius and regret in each scatter point come from the
same saved headline repetition; repeated-noise model-selection scores are
not substituted for that point's R2.

The minimized lower-band loss for personalized Stein optimization is

$$
J_{\mathrm{LCB}}(\theta)=n^{-1}\sum_i[-\widehat f(x_i,\theta_i)+r_l(x_i,\theta_i)].
$$

Its exact off-grid values are supplied to the existing u-space Stein solver;
the policy Jacobian is the identity. The per-action step is obtained by
multiplying the mean-gradient step size by n. Solver smoothing, starts,
budget, termination and seeds are explicit in the manifest and saved traces.
No grid selects an action. Regret uses the true-objective value

$$
J(\theta)=n^{-1}\sum_i f(x_i,\theta_i).
$$

For any saved endpoint, compute the two objective values directly and subtract:

$$
\mathcal{R}_k=J(\theta^{\star})-J(\widehat\theta_k)
=(2n)^{-1}\sum_i(\widehat a_{i,k}-0.5)^2
=\frac{1}{2}D_k^2,\qquad
D_k=\sqrt{n^{-1}\sum_i(\widehat a_{i,k}-0.5)^2}.
$$

A repository first-order solve supplies the truth reference and is checked
against 0.5. Save both objective values alongside their difference. The
quadratic action-error identity is an independent numerical check, not the
reported calculation. Global-gap certification checks the actual unsmoothed LCB against
the returned value plus a declared tolerance, without selecting another action.
Since $L=\min(\widehat f,\widehat f+h-w)$, an upper-level violation requires
$\widehat f-t>0$, $\widehat f+h-t>0$, and
$(\widehat f+h-t)^2-q>0$ simultaneously.

Implementation: `src/experiments/envelopes/polynomial.py`,
`polynomial_study.py`, and `polynomial_reporting.py`; see
`docs/synthetic_polynomial_residual.md` for execution and provenance.

The supplementary observation figure uses the original repetition-zero data.
Write $c=(1,-0.5,0.25)^T$ and $\bar x=n^{-1}\sum_i x_i$. Align the additive
context contribution to the empirical mean context:

$$
Y_i^{\mathrm{aligned}}=Y_i-c^T(x_i-\bar x)
=f(\bar x,a_i)+\varepsilon_i.
$$

Plot these aligned observations beside $f(\bar x,a)$ and
$\widehat f(\bar x,a)$. The retained noise is still the original
$\varepsilon_i=\sigma(x_i,a_i)Z_i$, with its original context-dependent scale;
these are not new observations sampled at $\bar x$. Point colors encode
the saved $\sigma_i$. Conditional noise means are zero; the realized sample
mean is not forced to zero. No GP evaluation off the saved design is needed.

The reported R2 uses $I$ uniform over the saved contexts and an independent
$A\sim N(0.5,0.45)$:

$$
R_k^2=1-\frac{E_{I,A}[(g_4(x_I,A)-\widetilde g_k(x_I,A))^2]}
{E_{I,A}[(g_4(x_I,A)-E_{I,A}[g_4(x_I,A)])^2]}.
$$

Gaussian weighting includes all real actions but gives tails low probability.
This measures a reduction in weighted squared error relative to a constant
predictor; it is not the fraction of actions covered. A supplementary replay
splits the same squared-error integral inside/outside the original three-SD
display window and verifies its sum against the saved Gaussian-moment MSE.

The full polynomial continuation retains the quartic result and adds

$$
g_1(x,a)=0.2+0.1x_1+0.25a,\qquad
g_2(x,a)=g_1(x,a)+0.15a^2,\qquad
g_6(x,a)=g_4(x,a)-0.012a^5+0.006a^6.
$$

For each $d\in\{1,2,4,6\}$ use $\widehat f_d=f-g_d$ and replace $g_4$
by $g_d$ throughout the fitting, coverage and evaluation formulas above.
The same design, GP restriction, observation innovations, bootstrap multipliers
and optimizer perturbation seeds are paired across residual degrees.
No polynomial runtime or optimizer changes are needed. Each residual is in
the feature span exactly when $k\geq d$. If $k<d$, its leading action power
eventually outgrows both radii, giving zero all-real coverage. For $k\geq d$,
statistical coefficient error and finite bootstrap calibration remain; correct
specification does not imply 100% empirical coverage.

### 7.23 Interactions and frozen-MLP-head calibration

The interaction continuation uses

$$
g_{\mathrm{int}}=g_4+0.35x_1a+0.20x_2a^2,\qquad
\phi_{6,q}=(1,x_1,x_2,x_3,a,\ldots,a^6,
\{x_ja^\ell\}_{\ell=1,\ldots,q;\ j=1,2,3}),\quad q=0,1,2.
$$

Order columns by action power then context, preserving nested prefixes.
The dimensions are 10, 13 and 16. Representability checks all coefficients,
including omitted interactions; action degree alone is insufficient.
At each fixed context all queries remain univariate polynomials, so section
7.22's Gaussian moments and exact all-real coverage/gap certificates apply.
Misspecified interaction models need not have zero whole-line coverage.

The nonlinear continuation uses

$$
g_{\mathrm{NL}}=0.2+0.1x_1+0.25a+0.35x_1a+
0.8\tanh(x_2)\exp(-(a-0.5)^2/(2\cdot0.4^2)).
$$

Rows 0 through 149 fit each predictor; rows 150 through 299 calibrate its
head and define evaluation contexts. Polynomial heads use OLS on the training
rows. The MLP uses standardized four-dimensional inputs, two width-32 SiLU
layers and an unbounded linear output. With $s(t)=t\,\mathrm{expit}(t)$,
its derivative is $s'(t)=u+t u(1-u)$, where $u=\mathrm{expit}(t)$.
Fit all weights with the repository first-order solver to half mean squared
error plus $(\lambda/2)\sum W^2$, excluding biases from the penalty.
Input scaling uses training inputs only. The initial version fixes
$\lambda=0.001$, a 1000-step budget and deterministic initialization.

Freeze the fitted hidden layers and the original head $b_0$. Let $P=QR$
contain calibration-row features, including an intercept, and let
$e=r-Pb_0$. The bootstrap is

$$
r_b^*=Pb_0+\xi_b\odot e,\qquad
\Delta b_b=R^{-1}Q^T(\xi_b\odot e),\qquad b_b^*=b_0+\Delta b_b.
$$

No fit to the observed calibration targets replaces $b_0$. Let $c$ be the
same empirical 95-percent order statistic of $\|R\Delta b_b\|_2$ as before.
At a query z, use

$$
h_0(z)=\phi(z)^Tb_0,\quad w(z)=c\|R^{-T}\phi(z)\|_2,\quad
r_l=[w-h_0]_+,\quad r_u=[w+h_0]_+.
$$

The nonlinear polynomial controls use the same split and frozen-center
calibration. This is an empirical calibration procedure, not the ordinary
OLS bootstrap theorem for a head fitted on the calibration rows. Numerical
rank deficiency fails explicitly. All head perturbations and the original
training head are saved, along with network fitting status.

Nonlinear containment is checked jointly on the calibration contexts and
401 action points over the original three-SD display interval. A nested
1601-point check keeps the band fixed. Neither check certifies the continuum
or tails. Gaussian-weighted true-residual errors and widths still integrate
over all real actions, with numerical refinement. Policy actions still come
from the repository Stein solver; nonlinear global gaps are unassessed.
Regret remains the direct true-objective difference from section 7.22.

The capacity continuation permits a positive hidden width $h$, with
$h^2+7h+1$ trained parameters and $h+1$ frozen head features. Calibration sample
size must exceed the head dimension, and the feature design must have full rank.
For any fixed observed-pair set $T$ with noisy residual targets $r_i$,

$$
\mathrm{MSE}_T=\frac{1}{|T|}\sum_{i\in T}(r_i-h_0(x_i,a_i))^2,\qquad
R_T^2=1-\frac{\sum_{i\in T}(r_i-h_0(x_i,a_i))^2}
{\sum_{i\in T}(r_i-\bar r_T)^2}.
$$

Report this separately for training and calibration rows. Replacing $r_i$ by
the known $g(x_i,a_i)$ gives a distinct observed-pair noiseless score. These
finite-pair scores do not replace the full-Gaussian $R^2$ of section 7.22.
A negative score means squared prediction error exceeds the constant-mean
baseline under that score's evaluation measure. Calibration responses are
diagnostics only for fitting: they never select an iterate or replace the head.

In the capacity comparison, a numerically rank-deficient calibration design
leaves the trained predictor unchanged but makes its bootstrap band unavailable.
No pseudoinverse or ridge replaces the declared full-rank construction. Report
prediction scores for every fit. If $V$ of $S$ repetitions have available bands
and $C$ cover, report $C/V$ explicitly conditional on availability, together
with the unavailable count $S-V$ and the full-run coverage range
$[C/S,(C+S-V)/S]$ implied by treating unavailable outcomes as unknown.
The same unknown-outcome accounting applies when numerical band evaluation
encounters a nonpositive or nonfinite query norm. Preserve the fitted head
and calibration state; do not clamp the norm or impute a coverage decision.
An unavailable headline query cannot provide a policy or a complete regret
comparison, even if its fitted prediction scores remain finite.

### 7.24 Design-weighted linear residual bands

The one-moved-observation comparison assumes the mean residual
$g=f-\widehat f=\phi^{\top}\beta^{\star}$ is linear in fixed features, with
independent heteroskedastic Gaussian observation errors. It does not require
linearity of $f$ or $\widehat f$. The 299 unchanged rows form a fixed trusted
design; every trusted weight remains one. With its Gram matrix $G_C$, define

$$
b_i=\phi_i^{\top}G_C^{-1}\phi_i,\qquad
\tau_0=\max_{i\in C} b_i,\qquad
w_i=\min(1,\tau/b_i),\qquad \tau\in\{\tau_0,2\tau_0,4\tau_0\}.
$$

Use weight one for zero $b_i$. Require full central rank, more central rows than
features, and $0<\tau<1$. Since $G_W=P^{\top}WP\succeq G_C$,
$h_i^W=w_i\phi_i^{\top}G_W^{-1}\phi_i\leq w_i b_i\leq\tau$.
The numerical implementation uses QR of $W^{1/2}P$ for weighted fitting and
queries; the unweighted path is exactly the unit-weight special case.

For observed residual vector $y_{\rm res}=Y-\widehat f$, the fitted coefficient,
wild-bootstrap perturbation, and coefficient covariance are

$$
\widetilde\beta_W=G_W^{-1}P^{\top}Wy_{\rm res},\qquad
d_b=G_W^{-1}P^{\top}W\,\mathrm{diag}(e)\xi_b,\qquad
V_W=G_W^{-1}P^{\top}W\Sigma WP G_W^{-1}.
$$

Here $e=y_{\rm res}-P\widetilde\beta_W$ is the unscaled fitted residual.
Weights and the trusted set are frozen across response and multiplier repeats.
The normalization $\ell_W(z)=\sqrt{\phi(z)^{\top}G_W^{-1}\phi(z)}$ is not a
standard error. The existing affine all-real statistic calibrates its multiplier
quantile over all saved context fibers. Use the same symmetric transfer for
OLS and WLS: $r_W=|\widetilde g_W|+q_W\ell_W$, with full width $2r_W$.
The historical asymmetric transferred results remain distinct.

Replay the original six designs, observation innovations and exact Rademacher
arrays; validate saved hashes and OLS parity. Central-width grids are descriptive
only. Coverage is evaluated against the known conditional mean, both at the moved
logged observation and jointly over all contexts and real actions. Bootstrap
coverage is empirical; the leverage inequality alone does not prove it.

A separately labeled quadratic companion uses
$f_Q=x_1-.5x_2+.25x_3+.5a-.5a^2$ and $\widehat f_Q=f_Q-g$, preserving the exact
residual experiment. Common-reference optimum widths use every response repeat;
own-policy metrics use repetition zero. All actions come from repository solvers.
For a scalar negative lower envelope with strong-convexity constant $\mu=1$,
choose any $s\in[-1,1]$ and let $v$ be the smooth derivative plus $s$ times the
fitted residual slope. Its global gap at a returned action is bounded by

$$
\frac{v^2}{2\mu}+|\widetilde g_W|-s\widetilde g_W.
$$

This epsilon-subgradient certificate handles kinks without changing the
objective. Selecting the dual certificate never selects or replaces the action.
Repository scalar refinements target bounds above $10^{-5}$; retain both solver
status and the final certificate. See `docs/design_weighted_leverage.md` and
`tests/experiments/test_design_weighted.py`.

### 7.25. Outside-noise continuation and weighted Generali feature bands

The paired outside-noise continuation changes only the moved row's scale:
$$
R_i=\phi_i^\top\beta^\star+\sigma_i\kappa_i Z_i,\qquad
\kappa_i=1\ (i\ne0),\quad\kappa_0\in\{1,2,5,10\}.
$$
The saved innovations, bootstrap signs, central design, linear residual truth,
and quadratic companion are unchanged. This is heteroskedasticity, not mean
misspecification. Each scale is a named condition in the existing study.

For the Generali coefficient ellipsoid, factor $W^{1/2}P=QR$ and use
$$
\widehat\beta_W=R^{-1}Q^\top W^{1/2}r,\qquad
d_b=R^{-1}Q^\top W^{1/2}\mathrm{diag}(e)\xi_b,\qquad
T_b=\|R d_b\|_2.
$$
Keep raw fitted residuals $e=r-P\widehat\beta_W$. The query half-width is
$q\|R^{-\top}\phi\|_2$; the saved asymmetric transfer is unchanged.
This extends `feature_wild.py` with fixed positive weights, without changing
the unit-weight arithmetic. It does not assume weights equal inverse variances.

The real-data trusted region is a design-only ellipsoid proxy for central
support. Compute coordinate medians and interquartile ranges on the saved
representation split (standard-deviation fallback for zero IQR; unit scale for
constant coordinates). The central region contains points whose squared
standardized distance is at most the representation split's 90th percentile.
On the beta split use this region in the existing central-design leverage cap,
with $\tau_0=\max_{i\in C}\phi_i^\top G_C^{-1}\phi_i$ and multipliers 1, 2, 4.
The region is frozen before using responses and is not an estimated density or
evidence of larger outside noise. All saved customer splits and multiplier
coordinates are retained. Widths are evaluated at common action grids and exact
saved repository policy actions; no new policy optimization occurs. True-mean
coverage on observed Generali data remains unknown.

## 8. Gradients and Estimators

For a differentiable action objective and policy, the population chain rule is

$$
\nabla_\theta J(\theta)=\frac{1}{n}\sum_i
\frac{\partial f}{\partial u}(u_i;x_i)
\nabla_\theta\pi_\theta(x_i).
$$

The first-order method uses the objective's exact gradient. With coordinate
vector $e_k$ and smoothing scale $\sigma$, central finite differences use

$$
\widehat{g}_k=
\frac{J(\theta+\sigma e_k)-J(\theta-\sigma e_k)}{2\sigma}.
$$

For $m$ independent standard Gaussian vectors $\varepsilon_j$, the one-sided
Gaussian Stein estimator is

$$
\widehat{g}_{\rm GS}=
\frac{1}{m\sigma}\sum_{j=1}^{m}
J(\theta+\sigma\varepsilon_j)\varepsilon_j.
$$

For independent Rademacher vectors $\Delta_j\in\lbrace -1,1\rbrace^{d}$, SPSA uses

$$
\widehat{g}_{\rm SPSA}=
\frac{1}{m}\sum_{j=1}^{m}
\frac{J(\theta+\sigma\Delta_j)-J(\theta-\sigma\Delta_j)}{2\sigma}
\Delta_j.
$$

The Stein-difference estimator replaces $\Delta_j$ by standard Gaussian
$\varepsilon_j$ in the same two-sided expression. In `u` perturbation space,
these scalar-action estimators are evaluated customer by customer and mapped
back through $\nabla_\theta\pi_\theta(x_i)$. Random estimators use explicitly
seeded generators; batch and perturbation streams can be separated.

Sources: `src/optimization/gradients/methods.py`,
`src/objective/utils.py`.

## 9. Optimization Rules

For constant-step descent,

$$
\theta_{t+1}=\theta_t-\alpha\widehat{g}_t.
$$

Armijo backtracking chooses $\alpha=\alpha_0\rho^{k}$ until

$$
J(\theta_t-\alpha\widehat{g}_t)
\leq J(\theta_t)-c\alpha\Vert \widehat{g}_t\Vert ^{2}.
$$

`l-bfgs-b` delegates unconstrained or box-constrained minimization to the
repository solver wrapper. `trust-constr` is the repository path for nonlinear
constraints such as the mean-acceptance floor. Optax SGD and Adam use the same
configured gradient method in the repository update loop.

Every optimum, optimizer action, or optimizer shift reported by a script,
notebook, or analysis must come from `src/optimization/`, or replay an exact
saved optimizer artifact with provenance. A plot grid may evaluate and display
an objective, but `argmin`, `argmax`, sorting, or an equivalent grid scan may
not select the reported solution.

Sources: `src/optimization/base.py`, `src/optimization/solvers.py`,
`src/optimization/steps.py`, `src/optimization/optax_loop.py`.

## 10. Implementation and Verification Index

This index is navigational. When a formula disagrees with code or a test, use
the precedence in Section 1 and update this document.

| Topic | Primary implementation | Representative verification |
|---|---|---|
| Dataset columns and cohorts | `src/data/dataset_metadata.py`, `src/data/loader.py` | `tests/data/test_data_loader.py`, `tests/data/test_dataset_metadata.py` |
| Saved feature transforms | `src/data/feature_processor.py` | `tests/data/test_feature_processor.py` |
| Policy preprocessing and maps | `src/objective/policy_preprocessing.py`, `src/objective/policy.py` | `tests/objective/test_policy_preprocessing.py`, `tests/objective/test_feature_maps.py`, `tests/objective/test_policy_batch.py` |
| Real-data objective | `src/objective/objectives/generali/model_based.py` | `tests/objective/test_model_based_objective.py` |
| Synthetic objectives | `src/objective/objectives/synthetic/` | `tests/objective/` |
| Bias, noise, and constraints | `src/objective/modifications/` | `tests/objective/test_objective_modifications.py`, `tests/objective/test_biased_objective.py` |
| Coverage and grid interpolation | `src/data/coverage.py`, `src/objective/gridded.py` | `tests/data/test_coverage.py`, `tests/objective/test_gridded.py` |
| Reusable real-data reports | `src/reporting/real_data.py`, `src/reporting/profit_dispersion.py` | `tests/reporting/test_real_data_reporting.py` |
| Gradient methods | `src/optimization/gradients/methods.py` | `tests/optimization/test_gradient_methods_math.py` |
| Solvers and step rules | `src/optimization/` | `tests/optimization/` |
| Manifest and report dispatch | `src/experiments/manifest.py`, `src/experiments/reporting/recipes.py` | `tests/experiments/test_manifest.py`, `tests/experiments/test_reporting_recipes.py` |
| Provenance and exact-spline cache | `src/experiments/provenance.py`, `src/reporting/exact_spline_cache.py` | `tests/reporting/test_exact_spline_cache.py` |

The implementation and tests above are authoritative. This file is the single
mathematical reference for maintainers, not a second implementation.

### 7.24b Contextual synthetic manuscript protocol

Use $x\sim N(0,I_3)$, $\mu=.1+.2x_1-.15x_2+.1x_3$,
$b=.8+.15x_1+.1x_2x_3$, $r=a-\mu$, $f=-r^2$, and
$\widehat f=-.8r^2+br$. Thus $g=f-\widehat f=-.2r^2-br$,
and regret is $r^2$. Analytical actions $\mu$ and $\mu+b/1.6$ validate,
but never replace, repository first-order solver endpoints. The total-degree
space in $(x,a)$ equals that in any invertible affine transform of $(x,r)$.
The degree-k dimension is $\binom{k+4}{4}$; reject $p\geq n$ or deficient rank.

For the full-design weights and QR bootstrap use §7.24a, with B=999 and order
$\lceil .95B\rceil=950$. At a fixed evaluation context let fitted residual
$H(r)$ and squared half-width $V(r)=q^2\|R_W^{-T}\phi(x,r)\|^2$.
Write $E=g-H$, $P=V-E^2$. Residual coverage is $P\geq0$ everywhere.
Transferred coverage fails exactly where $(g>0,E>0,P<0)$ or
$(g<0,E<0,P<0)$. Evaluate stationary points, real sign cells and polynomial
tails; use rational isolation for ambiguous roots/signs. Never substitute the
sufficient coefficient-containment event for these function-level events.

The lower endpoint is $L=\min(\widehat f,\widehat f+H-\sqrt{V})$.
Its branch derivatives are $\widehat f'$ and
$\widehat f'+H'-V'/(2\sqrt{V})$. At ties either active branch gives a
one-sided derivative. Repository first-order solves are checked globally:
$L>\ell$ iff all three polynomials $\widehat f-\ell$,
$\widehat f+H-\ell$, and $(\widehat f+H-\ell)^2-V$ are positive.
Since $L\leq\widehat f=b^2/3.2-.8(r-b/1.6)^2$, an achieved value L0
gives the finite reference interval documented in the protocol; the optimizer
itself remains unrestricted. On transferred coverage, regret at an endpoint
with global gap at most epsilon is bounded by $U(\mu)-L(\mu)+\epsilon$.
See `docs/synthetic_manuscript.md` for fixed-design pairing and support metrics.

### 7.24a Full-design weighting for the manuscript frozen-MLP comparison

For the full logged calibration feature design $P=QR$, set
$h_i=\Vert Q_{i,:}\Vert_2^2$, $\tau=\kappa p/n$, and
$w_i=\min(1,\tau/h_i)$. These weights depend only on the full design and remain
fixed across all bootstrap refits. They do not use a trusted subset.
Let $c_n=\lambda_{\min}(Q^\top WQ)$. The weighted design's leverage satisfies
$h_i^W\leq w_i h_i/c_n\leq\tau/c_n$; record $c_n$ and actual maximum leverage.
Use the existing weighted QR coefficient-ellipsoid bootstrap of §7.20 with
$W^{1/2}P=Q_WR_W$, fitted residuals $e=y-P\widehat\beta_W$, and
$T_b=\Vert Q_W^\top W^{1/2}(e\odot\xi_b)\Vert_2$.
The 95% critical value is order statistic $\lceil .95B\rceil$, $B=1999$.
OLS and WLS share the historical draw seeds and the new calibration row order.

The manuscript revision reuses the November 2 two-layer tanh feature map
unchanged, transforms covariates with its original GLM preprocessor, then fits
new residual heads on the 4,999 eligible calibration rows. Representation
training/calibration separation is not audited, at the user's explicit request.
This coefficient-ball construction bounds standardized errors uniformly in
feature vectors, but is not an exact bootstrap supremum over the action domain;
its bootstrap coverage and feature approximation error remain unverified.
For every query, $L=\widehat f-[c\Vert R_W^{-\top}\phi\Vert-g]_+$ and
$U=\widehat f+[c\Vert R_W^{-\top}\phi\Vert+g]_+$. Transfer before averaging.

`scratch/generali_manuscript_mlp.py` extends the existing residual entry point
with separate prepare, pilot, optimize, evaluate and replay-report stages.
A shared deterministic sample of 20,000 training covariates excludes all
held-out policy IDs; no training outcomes are loaded. Policy preprocessing is
fitted on this sample. Both solves use the repository optimizer, the same
sigmoid-linear policy, historical predicted acceptance floor, and independent
objective/constraint action-Stein streams at sigma .01 with m=50. Exact tanh
formulas and native XGB split-interval responses apply off grid, including
Gaussian probes outside the policy bounds. Display grids never select actions.


### 7.24c Quartic synthetic target-supremum protocol

For r=a-x1, the new fixed predictor is the shifted truth plus 0.05:

$$
f=-r^2-6.25r^4,\qquad \widehat f=0.6r-2.5r^2+5r^3-6.25r^4,
\qquad g=-0.6r+1.5r^2-5r^3.
$$

All total-degree-at-most-three monomials in the three covariates and action
(including the intercept) span this residual exactly (p=35). The invertible
coordinate change to r and affine rescaling preserve that entire space.
QR geometry and raw-residual weighted Rademacher refits are as in 7.24b.
The calibration statistic is now the supremum of |P|/sqrt(D) across the
independent fixed optimization cohort and all real actions, not the
coefficient-ellipsoid norm. Here P is cubic and D is the positive degree-six
squared query norm. Stationary nonzero ratios satisfy

$$
2P'D-PD'=0.
$$

The degree-eight terms cancel. Include both tail limits and constant ratios.
For a fiber mapping M, write S=M-transpose G-inverse M. Cauchy--Schwarz
bounds the squared ratio by c-transpose S-inverse c, where c=M-transpose d
is the bootstrap numerator coefficient vector. This bound may skip a fiber
only when it cannot exceed an already evaluated lower bound for that same
bootstrap draw. An upward numerical margin protects pruning. Root and
sign checks concern the saved floating coefficients, not an interval
analysis of all QR roundoff.

The transferred lower envelope is the minimum of the predictor and the
predictor plus fitted residual minus radius. Its derivative uses the active
branch, exactly as in 7.24b. For a returned lower value L0, improving actions
satisfy |r-0.2| <= sqrt(z), with

$$
z=\frac{2(0.05-L_0)}{1+\sqrt{1+25(0.05-L_0)}}.
$$

This follows from L <= fhat = 0.05-(r-0.2)^2-6.25(r-0.2)^4.
To rule out a value above v, let F=fhat-v and H=F+ghat. The improvement
set is the strict conjunction F>0, H>0, H-squared-radius-squared>0.
The existing polynomial sign-cell checks certify its emptiness. Algebraic
candidates only initialize additional repository solves. Report numerical
global gaps separately from solver stopping flags.

At the true comparator r=0, regret is rhat-squared+6.25*rhat-to-the-fourth.
On the simultaneous transferred coverage event for every optimization
covariate and real action, each regret is at most the full band width at
r=0 plus that customer's certified gap. The bootstrap guarantee is
conditional on both cohorts and their fixed assignments; empirical coverage
uses one joint indicator per response/multiplier repetition. Unknown checks
remain in the denominator and produce lower/upper coverage bounds.
### 7.24c Previous-year frozen features and supplied acceptance comparison

For each of the twelve previous-year maps $\phi_j(x,u)$, retain all network,
input and output scaling parameters. One-hot categorical dictionaries are
fixed from representation training; U is the eleventh numeric input, before
the categorical columns. For acceptance artifact $a$, recompute calibration
targets $r_i^a=y_i-\widehat f_a(x_i,u_i)$ on the same 4,999 held-out rows.
Apply §7.24a's OLS and full-design WLS with $\kappa=1.5$, fixed design weights,
the same 1,999 Rademacher draws and 95% coefficient-ball order statistic.
For each customer, transfer $g_j^a=\phi_j^\top\widehat\beta_j^a$ and width
$c_j^a\Vert R_j^{-\top}\phi_j\Vert_2$ into asymmetric lower/upper radii
before averaging. This does not establish real-data simultaneous coverage.

Compare the two supplied acceptance artifacts as-is. The wrapper's saved
piecewise-polynomial coefficients, clipping and constant-left/linear-right
tails apply only to cached IDs (6 of the 20,000 optimization covariates and
2 calibration rows); other IDs use its original embedded XGBoost fallback.
Restore polynomial compatibility without refitting. All native tree splits
use float32 comparisons. The comparison includes different underlying trees
and therefore does not isolate smoothing. The fixed loss model is common.

Run 48 calibrated lower-profit solves and 2 nominal-profit baselines using the
repository optimizer and unchanged §7.24a policy settings: bounds [-.1,.2],
initial action .08, common acceptance floor 0.8840006029367447, m=50,
sigma=.01, trust-constr with at most 300 iterations and gtol=1e-6. Objective
and constraint streams restart identically for all tasks. GPU inference caches
only action-independent first-layer contributions and uses float64 tanh at
every off-grid action, including unclipped Gaussian probes. Validate against
independent NumPy and triangular-solve replay. No evaluation grid selects an
action, no global reference is asserted, and true counterfactual regret is
unknown. Report feasibility and solver stationarity separately. Cross-scoring
the saved policies under both artifacts introduces no further optimization.
