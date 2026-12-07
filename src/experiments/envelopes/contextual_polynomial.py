"""Total-degree synthetic fibers, continuous checks and repository solves (§7.24b)."""

from itertools import product

import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.linalg import solve_triangular
import sympy as sp

from objective.base import Objective
from optimization.solvers import run_first_order_minimize
from experiments.policy_utils import optimization_trace_summary
from experiments.offline_bootstrap_math import strict_conjunction_empty
from .quadratic import VARIABLE, nonnegative_on_real_line


def synthetic_parameters(x, *, quartic=False):
    """Return the fixed contextual center and discrepancy slope."""
    x = np.asarray(x)
    if quartic:
        return x[..., 0], np.zeros(x.shape[:-1])
    return .1 + x @ np.array([.2, -.15, .1]), .8+.15*x[..., 0]+.1*x[..., 1]*x[..., 2]


def synthetic_values(x, actions, *, quartic=False):
    """Evaluate truth, fixed predictor and residual at arbitrary real actions."""
    mu, b = synthetic_parameters(x, quartic=quartic)
    r = np.asarray(actions)-mu
    if quartic:
        truth = -r*r-6.25*r**4
        residual = -.6*r+1.5*r*r-5*r**3
        return truth, truth-residual, residual
    return -r*r, -.8*r*r+b*r, -.2*r*r-b*r


class TotalDegreeBasis:
    """Affine-rescaled monomials spanning the unchanged total-degree space."""

    def __init__(self, x, actions, degree, *, quartic=False):
        if type(degree) is not int or not 0 <= degree <= 5:
            raise ValueError('Require degree in 0..5.')
        self.quartic = quartic
        mu, _ = synthetic_parameters(x, quartic=quartic)
        z = np.column_stack((x, np.asarray(actions)-mu))
        self.degree = degree
        self.center, self.scale = z.mean(axis=0), z.std(axis=0)
        if np.any(self.scale <= 0):
            raise ValueError('Degenerate affine feature scaling.')
        self.powers = np.array(sorted((e for e in product(range(degree+1), repeat=4)
                                      if sum(e) <= degree), key=lambda e: (sum(e), e)))

    def evaluate(self, x, actions):
        """Return the full total-degree design, including the intercept."""
        mu, _ = synthetic_parameters(x, quartic=self.quartic)
        z = (np.column_stack((x, np.asarray(actions)-mu))-self.center)/self.scale
        return np.prod(z[:, None, :]**self.powers[None, :, :], axis=2)

    def fibers(self, x):
        """Map coefficients to ascending powers of r=a-mu at each context."""
        z = (np.asarray(x)-self.center[:3])/self.scale[:3]
        contextual = np.prod(z[:, None, :]**self.powers[None, :, :3], axis=2)
        out = np.zeros((len(x), len(self.powers), self.degree+1))
        for j, e in enumerate(self.powers[:, 3]):
            coeff = pol.polypow([-self.center[3]/self.scale[3], 1/self.scale[3]], int(e))
            out[:, j, :len(coeff)] = contextual[:, j, None]*coeff
        return out


def fiber_geometry(mapping, triangular):
    """Build squared query norms by triangular solves without a Gram inverse."""
    n, p, k = mapping.shape
    white = solve_triangular(triangular.T, mapping.transpose(1, 0, 2).reshape(p, -1), lower=True)
    white = white.reshape(p, n, k).transpose(1, 0, 2)
    squared = np.zeros((n, 2*k-1))
    for i in range(k):
        for j in range(k):
            squared[:, i+j] += np.sum(white[:, :, i]*white[:, :, j], axis=1)
    return squared


def evaluate_fibers(fitted, squared, r):
    """Evaluate fitted residual, half-width and both asymmetric radii."""
    h = pol.polyval(r, np.asarray(fitted).T, tensor=False)
    v = pol.polyval(r, np.asarray(squared).T, tensor=False)
    if np.any(v <= 0) or not np.isfinite(v).all():
        raise FloatingPointError('Nonpositive/nonfinite polynomial query norm.')
    width = np.sqrt(v)
    return h, width, np.maximum(0., width-h), np.maximum(0., width+h)


def _poly(c):
    return sp.Poly.from_list([sp.Rational(float(v)) for v in pol.polytrim(c)[::-1]], VARIABLE, domain=sp.QQ)


def _roots(c):
    c = pol.polytrim(np.asarray(c, float))
    if len(c) <= 1:
        return np.array([]), False
    if not np.isfinite(c).all():
        raise FloatingPointError('Nonfinite polynomial.')
    roots = pol.polyroots(c/max(abs(c)))
    real = np.sort(roots.real[abs(roots.imag) < 1e-9*(1+abs(roots.real))])
    suspect = np.any((abs(roots.imag) >= 1e-9*(1+abs(roots.real))) &
                     (abs(roots.imag) < 1e-5*(1+abs(roots.real))))
    if len(real) > 1:
        suspect |= np.any(np.diff(real) < 1e-7*(1+abs(real[:-1])))
    for root in real:
        scale = pol.polyval(abs(root), abs(c))
        suspect |= abs(pol.polyval(root, c)) > 1e-8*max(scale, 1e-300)
    return real, bool(suspect)


def _scaled_values(c, points):
    points = np.asarray(points, dtype=np.longdouble)
    c = np.asarray(c, dtype=np.longdouble)
    scale = pol.polyval(abs(points), abs(c))
    values = np.asarray(pol.polyval(points, c)/np.maximum(scale, np.longdouble(1e-300)), float)
    if not np.isfinite(values).all():
        raise FloatingPointError('Polynomial sign evaluation overflowed.')
    return values


def polynomial_nonnegative(c, interval=None):
    """Check stationary points and tails, refining ambiguous cases exactly."""
    c = pol.polytrim(np.asarray(c, float))
    if not np.any(c):
        return True, False
    if interval is None and (c[-1] < 0 or (len(c)-1) % 2):
        return False, False
    roots, suspect = _roots(pol.polyder(c))
    if interval is None:
        points = np.r_[0., roots]
    else:
        lo, hi = interval
        points = np.r_[lo, hi, roots[(roots > lo) & (roots < hi)]]
    values = _scaled_values(c, points)
    suspect |= np.any(abs(values) < 1e-9)
    if not suspect:
        return bool(np.all(values >= 0)), False
    if interval is None:
        result = nonnegative_on_real_line(_poly(c))
    else:
        result = strict_conjunction_empty([-_poly(c), _poly([-interval[0], 1]), _poly([interval[1], -1])])
    return bool(result), True


def positive_conjunction_empty(coefficients, interval=None):
    """Check all open polynomial sign cells, with rational isolation on ambiguity."""
    coeffs = [pol.polytrim(np.asarray(c, float)) for c in coefficients]
    if any(len(c) == 1 and c[0] <= 0 for c in coeffs):
        return True, False
    root_lists, suspect = [], False
    for c in coeffs:
        roots, ambiguous = _roots(c)
        root_lists.extend(roots)
        suspect |= ambiguous
    roots = np.unique(root_lists)
    if interval is None:
        if len(roots):
            samples = np.r_[roots[0]-max(1., abs(roots[0])), (roots[:-1]+roots[1:])/2,
                            roots[-1]+max(1., abs(roots[-1]))]
        else:
            samples = np.array([0.])
    else:
        points = np.r_[interval[0], roots[(roots > interval[0]) & (roots < interval[1])], interval[1]]
        samples = np.r_[interval, (points[:-1]+points[1:])/2]
    vals = np.array([_scaled_values(c, samples) for c in coeffs])
    # Clear witnesses establish failure without needing a complete root count.
    if np.any(np.all(vals > 1e-9, axis=0)):
        return False, False
    suspect |= np.any(np.all(vals > -1e-9, axis=0))
    if not suspect:
        return True, False
    exact = [_poly(c) for c in coeffs]
    if interval is not None:
        exact += [_poly([-interval[0], 1]), _poly([interval[1], -1])]
    return bool(strict_conjunction_empty(exact)), True


def fiber_coverage(b, fitted, squared, support, *, quartic=False):
    """Check actual residual and transferred function coverage on R and support."""
    truth = np.array([0., -.6, 1.5, -5.]) if quartic else np.array([0., -b, -.2])
    error = pol.polysub(truth, fitted)
    deficit = pol.polysub(pol.polymul(error, error), squared)
    out, refinements = [], 0
    for interval in (None, support):
        aux, refined = polynomial_nonnegative(-deficit, interval)
        refinements += refined
        trans = aux
        if not aux:
            pos, ref1 = positive_conjunction_empty([truth, error, deficit], interval)
            neg, ref2 = positive_conjunction_empty([-truth, -error, deficit], interval)
            trans = pos and neg
            refinements += ref1+ref2
        out.extend((aux, trans))
    return np.array(out, dtype=np.int8), refinements


class FiberObjective(Objective):
    """Negative mean over separate scalar actions, with exact branch derivatives."""

    def __init__(self, b, fitted=None, squared=None, *, oracle=False, quartic=False):
        self.b = np.asarray(b)
        self.fitted, self.squared, self.oracle = fitted, squared, oracle
        self.quartic = quartic

    def values(self, r):
        if self.quartic:
            u = np.asarray(r) if self.oracle else np.asarray(r)-.2
            value = -u*u-6.25*u**4+(0. if self.oracle else .05)
            if self.fitted is not None:
                value -= evaluate_fibers(self.fitted, self.squared, r)[2]
            return value
        if self.oracle:
            return -np.asarray(r)**2
        value = -.8*np.asarray(r)**2+self.b*r
        if self.fitted is not None:
            value -= evaluate_fibers(self.fitted, self.squared, r)[2]
        return value

    def derivatives(self, r):
        if self.quartic:
            u = np.asarray(r) if self.oracle else np.asarray(r)-.2
            derivative = -2*u-25*u**3
            if self.fitted is not None:
                h, w, _, _ = evaluate_fibers(self.fitted, self.squared, r)
                dh = pol.polyval(r, pol.polyder(self.fitted.T), tensor=False)
                dv = pol.polyval(r, pol.polyder(self.squared.T), tensor=False)
                derivative -= np.where(w-h > 0, dv/(2*w)-dh, 0.)
            return derivative
        if self.oracle:
            return -2*np.asarray(r)
        derivative = -1.6*np.asarray(r)+self.b
        if self.fitted is not None:
            h, w, _, _ = evaluate_fibers(self.fitted, self.squared, r)
            dh = pol.polyval(r, pol.polyder(self.fitted.T), tensor=False)
            dv = pol.polyval(r, pol.polyder(self.squared.T), tensor=False)
            derivative -= np.where(w-h > 0, dv/(2*w)-dh, 0.)
        return derivative

    def value(self, theta, x_batch):
        return -float(np.mean(self.values(theta)))

    def grad(self, theta, x_batch):
        return -self.derivatives(theta)/len(self.b)


def solve_fibers(objective, start, settings):
    """Invoke the shared repository first-order optimizer without action bounds."""
    actions, trace = run_first_order_minimize(np.broadcast_to(start, objective.b.shape).copy(),
        np.zeros((len(objective.b), 1)), objective, t_steps=settings['t_steps'],
        n_grad_samples=1, sigma=0., algorithm='l-bfgs-b',
        grad_norm_tol=settings['gradient_tolerance']/len(objective.b), ftol=settings['ftol'])
    summary = optimization_trace_summary(trace)
    summary['objective_values'] = list(trace.objective_values)
    return actions, summary


def _nominal_coefficients(b, quartic):
    return np.array([0., .6, -2.5, 5., -6.25]) if quartic else np.array([0., b, -.8])


def _gap_check(b, h, v, value, tolerance, *, quartic=False):
    nominal = _nominal_coefficients(b, quartic)
    level = float(np.nextafter(value+tolerance, np.inf))
    first = pol.polysub(nominal, [level])
    second = pol.polyadd(first, h)
    return positive_conjunction_empty([first, second, pol.polysub(pol.polymul(second, second), v)])


def _additional_starts(b, h, v, lo, hi, *, quartic=False):
    nominal = _nominal_coefficients(b, quartic)
    derivative = pol.polyder(pol.polyadd(nominal, h))
    stationary = pol.polysub(4*pol.polymul(pol.polymul(derivative, derivative), v),
                            pol.polymul(pol.polyder(v), pol.polyder(v)))
    kink = pol.polysub(pol.polymul(h, h), v)
    roots = np.r_[_roots(stationary)[0], _roots(kink)[0], .2 if quartic else b/1.6, lo, hi]
    return roots[(roots >= lo) & (roots <= hi)]


def optimize_lower(b, fitted, squared, settings, *, quartic=False):
    """Optimize with repository endpoints and enclose each global supremum."""
    objective = FiberObjective(b, fitted, squared, quartic=quartic)
    actions, attempts = None, []
    selected_success = np.zeros(len(b), dtype=bool)
    for start in settings['starts']:
        r, trace = solve_fibers(objective, float(start), settings)
        attempts.append(trace)
        better = np.ones(len(b), dtype=bool) if actions is None else objective.values(r) > objective.values(actions)
        actions = r.copy() if actions is None else np.where(better, r, actions)
        selected_success[better] = trace['success']
    values = objective.values(actions)
    center = b/1.6
    radius = np.sqrt(np.maximum(0., (b*b/3.2-values)/.8))
    if quartic:
        center = np.full(len(b), .2)
        difference = np.maximum(0., .05-values)
        radius = np.sqrt(2*difference/(1+np.sqrt(1+25*difference)))
    intervals = np.column_stack((center-radius, center+radius))
    gaps, refined = np.full(len(b), np.nan), 0
    repairs = []
    for i in range(len(b)):
        try:
            okay, refinement = _gap_check(b[i], fitted[i], squared[i], values[i], settings['global_gap_tolerance'], quartic=quartic)
            refined += refinement
            if not okay:
                scalar = FiberObjective(b[i:i+1], fitted[i:i+1], squared[i:i+1], quartic=quartic)
                # Roots propose starts only: every retained action is an actual repository endpoint.
                for start in _additional_starts(b[i], fitted[i], squared[i], *intervals[i], quartic=quartic):
                    candidate, trace = solve_fibers(scalar, start, settings)
                    val = scalar.values(candidate)[0]
                    repairs.append({'context': i, 'start': float(start), 'action': float(candidate[0]), **trace})
                    if val > values[i]:
                        actions[i], values[i], selected_success[i] = candidate[0], val, trace['success']
                okay, refinement = _gap_check(b[i], fitted[i], squared[i], values[i], settings['global_gap_tolerance'], quartic=quartic)
                refined += refinement
            if okay:
                gaps[i] = settings['global_gap_tolerance']
            else:
                # A reference upper value, not a replacement optimizer action.
                low, high = 0., max(0., (.05 if quartic else b[i]**2/3.2)-values[i])+settings['global_gap_tolerance']
                for _ in range(40):
                    if high-low <= settings['global_gap_tolerance']:
                        break
                    mid = (low+high)/2
                    bounded, _ = _gap_check(b[i], fitted[i], squared[i], values[i], mid, quartic=quartic)
                    if bounded:
                        high = mid
                    else:
                        low = mid
                gaps[i] = high
        except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            repairs.append({'context': i, 'unresolved': str(exc)})
    return actions, gaps, intervals, selected_success, {'attempts': attempts, 'repairs': repairs,
                                                      'exact_refinements': int(refined)}


__all__ = ['TotalDegreeBasis', 'synthetic_parameters', 'synthetic_values', 'fiber_geometry',
           'evaluate_fibers', 'fiber_coverage', 'FiberObjective', 'solve_fibers', 'optimize_lower']
