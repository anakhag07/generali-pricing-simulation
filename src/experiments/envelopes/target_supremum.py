"""Continuous polynomial target-supremum calibration (MATH section 7.24c)."""

import time
import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.linalg import solve_triangular
import sympy as sp

from .contextual_polynomial import _poly, _roots


def polynomial_ratio_supremum(numerator, denominator):
    """Return sup |P|/sqrt(D) on R, including tails and degenerate ratios.

    D is a strictly positive squared query norm. Root isolation refines
    ambiguous floating roots. This concerns saved coefficients, not all QR
    roundoff. It calibrates a statistic and never selects a policy action.
    """
    p, d = pol.polytrim(numerator), pol.polytrim(denominator)
    if not np.any(p):
        return 0., False
    if len(d) % 2 == 0 or d[-1] <= 0 or len(d)-1 < 2*(len(p)-1):
        raise ValueError('Require a positive even-degree norm with bounded ratio.')
    derivative = pol.polysub(2*pol.polymul(pol.polyder(p), d),
                             pol.polymul(p, pol.polyder(d)))
    # Equal top degrees cancel algebraically; remove floating subtraction noise.
    if len(d)-1 == 2*(len(p)-1) and len(derivative) == len(p)+len(d)-2:
        derivative[-1] = 0.
    roots, suspect = _roots(derivative)
    if suspect:
        intervals = _poly(derivative).intervals(eps=sp.Rational(1, 10**14))
        roots = np.array([float((ends[0]+ends[1])/2) for ends, _ in intervals])
    points = np.r_[0., roots].astype(np.longdouble)
    # Reciprocal evaluation avoids overflow at very distant stationary points.
    values = []
    for a in points:
        if abs(a) <= 1:
            den = pol.polyval(a, d.astype(np.longdouble))
            num = pol.polyval(a, p.astype(np.longdouble))
            ratio = abs(num)/np.sqrt(den) if den > 0 else np.nan
        else:
            den = pol.polyval(1/a, d[::-1].astype(np.longdouble))
            num = pol.polyval(1/a, p[::-1].astype(np.longdouble))
            ratio = abs(num)*abs(a)**((len(p)-1)-(len(d)-1)/2)/np.sqrt(den) if den > 0 else np.nan
        values.append(float(ratio))
    if not np.isfinite(values).all():
        raise FloatingPointError('Invalid polynomial ratio at a stationary point.')
    tail = abs(p[-1])/np.sqrt(d[-1]) if 2*(len(p)-1) == len(d)-1 else 0.
    return float(max(tail, *values)), bool(suspect)


class PolynomialTargetSupremum:
    """Cache fiber geometry and prune only with Cauchy--Schwarz upper bounds."""

    def __init__(self, mapping, triangular, *, action_scale=.2):
        mapping = np.asarray(mapping, float)
        if mapping.ndim != 3 or mapping.shape[2] != 4 or action_scale <= 0:
            raise ValueError('Require cubic fibers and a positive coordinate scale.')
        self.mapping = mapping*action_scale**np.arange(4)
        n, p, k = mapping.shape
        white = solve_triangular(triangular.T,
            self.mapping.transpose(1, 0, 2).reshape(p, -1), lower=True)
        white = white.reshape(p, n, k).transpose(1, 0, 2)
        gram = np.einsum('npi,npj->nij', white, white)
        self.inverse = np.linalg.solve(gram, np.broadcast_to(np.eye(4), gram.shape))
        if np.any(np.linalg.eigvalsh(gram) <= 0):
            raise ValueError('Singular target-fiber geometry.')
        self.denominator = np.zeros((n, 7))
        for i in range(k):
            for j in range(k):
                self.denominator[:, i+j] += gram[:, i, j]
        self.condition = float(np.linalg.cond(gram).max())

    def statistics(self, coefficient_errors, *, prune=True):
        """Compute each draw's continuous maximum over the fixed target cohort."""
        started = time.perf_counter()
        errors = np.asarray(coefficient_errors, float)
        coefficients = np.einsum('bp,npk->bnk', errors, self.mapping, optimize=True)
        upper2 = np.einsum('bni,nij,bnj->bn', coefficients, self.inverse, coefficients, optimize=True)
        # Include a condition-aware upward margin in the pruning bound.
        margin = max(1e-10, 128*np.finfo(float).eps*self.condition)
        upper2 = np.maximum(upper2, 0)*(1+margin)+np.finfo(float).tiny
        lower2 = np.maximum(coefficients[:, :, 0]**2/self.denominator[:, 0],
                            coefficients[:, :, 3]**2/self.denominator[:, 6]).max(axis=1)
        statistics = np.sqrt(lower2)
        checked, refined = 0, 0
        # High upper bounds first usually establish the final maximum early.
        order = np.argsort(-upper2, axis=1)
        for b in range(len(errors)):
            for i in order[b]:
                if prune and upper2[b, i] < statistics[b]**2:
                    break
                value, exact = polynomial_ratio_supremum(coefficients[b, i], self.denominator[i])
                statistics[b] = max(statistics[b], value)
                checked += 1
                refined += exact
        if not np.isfinite(statistics).all():
            raise FloatingPointError('Nonfinite target-supremum statistics.')
        return statistics, {'seconds': time.perf_counter()-started,
            'fibers_total': int(np.prod(coefficients.shape[:2])), 'fibers_checked': checked,
            'root_refinements': refined, 'max_fiber_condition': self.condition,
            'pruning_relative_margin': margin}


__all__ = ['PolynomialTargetSupremum', 'polynomial_ratio_supremum']
