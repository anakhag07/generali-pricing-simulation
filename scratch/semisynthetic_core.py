"""Fixed-ReLU semisynthetic calibration, direct allocation, and numerical bounds.

All reported allocations are repository Optimization iterates. Scalar extrema
below calibrate statistics or bound objective gaps; they never select a policy.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, logit
from scipy.sparse import diags, csr_matrix

BETA = np.array([0., -.10, .10, -.025])
LOW, HIGH, FLOOR = -.10, .20, .88


def features(premium, hinge, actions):
    pu = premium*actions
    return np.stack([np.ones_like(pu), np.maximum(pu, 0),
                     np.maximum(-pu, 0), premium*np.maximum(actions-hinge, 0)], axis=-1)


class Functions:
    def __init__(self, premium, loss, intercept, slope, hinge):
        self.premium, self.loss, self.intercept, self.slope, self.hinge = [
            np.asarray(v, float) for v in (premium, loss, intercept, slope, hinge)]
        self.n = len(self.premium)
        assert all(v.shape == (self.n,) for v in self.arrays())
        assert np.all(self.premium > 0) and np.all(self.slope > 0)
        assert np.all(self.loss >= 0) and np.all((self.hinge >= .06) & (self.hinge <= .10))

    def arrays(self):
        return self.premium, self.loss, self.intercept, self.slope, self.hinge

    def subset(self, index):
        return Functions(*(v[index] for v in self.arrays()))

    def acceptance(self, actions):
        return expit(self.intercept-self.slope*actions)

    def actions(self, probabilities):
        return (self.intercept-logit(probabilities))/self.slope

    def evaluate(self, actions, indices=None):
        p, ell, alpha, k, t = self.arrays() if indices is None else [v[indices] for v in self.arrays()]
        a = np.asarray(actions)
        q = expit(alpha-k*a)
        dq = -k*q*(1-q)
        ddq = k*k*q*(1-q)*(1-2*q)
        margin = p*(1+a)-ell
        f, df, ddf = q*margin, dq*margin+q*p, ddq*margin+2*dq*p
        phi = features(p, t, a)
        dphi = np.stack([np.zeros_like(a), p*(a>=0), -p*(a<0), p*(a>t)], axis=-1)
        nominal = f-phi@BETA
        return {"q":q, "dq":dq, "ddq":ddq, "truth":f, "dtruth":df, "ddtruth":ddf,
            "nominal":nominal, "dnominal":df-dphi@BETA, "ddnominal":ddf,
            "phi":phi, "dphi":dphi}


class TargetSupremum:
    """All customers and all actions, using three affine ReLU pieces per row."""
    def __init__(self, premium, hinge, triangular):
        self.premium, self.hinge = np.asarray(premium), np.asarray(hinge)
        n = len(premium)
        self.pieces = []
        for segment in range(3):
            c0, c1 = np.zeros((n,4)), np.zeros((n,4))
            c0[:,0] = 1
            if segment == 0:
                c1[:,2] = -premium
                lo, hi = np.full(n, LOW), np.zeros(n)
            elif segment == 1:
                c1[:,1] = premium
                lo, hi = np.zeros(n), hinge.copy()
            else:
                c0[:,3] = -premium*hinge
                c1[:,1] = premium
                c1[:,3] = premium
                lo, hi = hinge.copy(), np.full(n, HIGH)
            z0 = solve_triangular(triangular.T,c0.T,lower=True).T
            z1 = solve_triangular(triangular.T,c1.T,lower=True).T
            d0 = np.einsum('ij,ij->i', z0,z0)
            d1 = np.einsum('ij,ij->i', z0,z1)
            d2 = np.einsum('ij,ij->i', z1,z1)
            self.pieces.append((c0,c1,z0,z1,d0,d1,d2,lo,hi))

    def statistics(self, errors, *, absolute=True, segments=(0,1,2), batch=16):
        errors = np.atleast_2d(errors)
        out = np.full(len(errors), -np.inf)
        for start in range(0,len(errors),batch):
            stop = min(start+batch,len(errors))
            block = errors[start:stop]
            values = np.full(len(block),-np.inf)
            for segment in segments:
                c0,c1,z0,z1,d0,d1,d2,lo,hi = self.pieces[segment]
                aa,bb = block@c0.T, block@c1.T
                denom = bb*d1-aa*d2
                with np.errstate(divide='ignore',invalid='ignore'):
                    root = (aa*d1-bb*d0)/denom
                # A constant ratio has no isolated stationary point; endpoints suffice.
                valid = np.isfinite(root)&(root>lo)&(root<hi)
                points = [lo[None,:],hi[None,:],np.where(valid,root,lo)]
                for point in points:
                    # Polynomial evaluation is followed by direct whitened checks in audit.
                    dsq = d0+2*d1*point+d2*point*point
                    if np.any(dsq<=0):
                        raise FloatingPointError('Nonpositive target scale')
                    ratio = (aa+bb*point)/np.sqrt(dsq)
                    if absolute:
                        ratio = np.abs(ratio)
                    values = np.maximum(values, np.max(ratio,axis=1))
            out[start:stop] = values
        return out

    def audit(self, errors, *, draws=16, customers=16):
        """Independent polynomial roots and direct feature/norm evaluations."""
        draw_ids = np.linspace(0,len(errors)-1,min(draws,len(errors)),dtype=int)
        ids = np.linspace(0,len(self.premium)-1,min(customers,len(self.premium)),dtype=int)
        max_error, comparisons = 0.,0
        for b in draw_ids:
            for segment in range(3):
                c0,c1,z0,z1,d0,d1,d2,lo,hi = self.pieces[segment]
                for i in ids:
                    aa,bb = c0[i]@errors[b],c1[i]@errors[b]
                    P = np.polynomial.Polynomial([aa,bb])
                    D = np.polynomial.Polynomial([d0[i],2*d1[i],d2[i]])
                    derivative = 2*P.deriv()*D-P*D.deriv()
                    # Highest quadratic coefficient cancels exactly in this affine case.
                    roots = np.polynomial.Polynomial(derivative.coef[:2]).roots()
                    points = [lo[i],hi[i]]+[float(r.real) for r in roots if abs(r.imag)<1e-12 and lo[i]<r.real<hi[i]]
                    independent = max(abs((c0[i]+a*c1[i])@errors[b])/np.linalg.norm(z0[i]+a*z1[i]) for a in points)
                    den = bb*d1[i]-aa*d2[i]
                    a = (aa*d1[i]-bb*d0[i])/den if den != 0 else lo[i]
                    points2 = [lo[i],hi[i]]+([a] if lo[i]<a<hi[i] else [])
                    value = max(abs(aa+bb*a)/np.sqrt(d0[i]+2*d1[i]*a+d2[i]*a*a) for a in points2)
                    max_error = max(max_error,abs(value-independent))
                    comparisons += 1
        if max_error > 1e-8:
            raise AssertionError(f'Target supremum audit error: {max_error}')
        return {"fiber_checks":comparisons,"max_absolute_error":float(max_error)}


class BandObjective:
    """Original objective in invertible acceptance coordinates, one per customer.

    q_i=expit(alpha_i-k_i*a_i) changes no prices or feasible set. It turns the
    portfolio constraint into a linear one. Derivatives are exact on each piece;
    the independent certificate checks the unsmoothed nonsmooth objective.
    """
    def __init__(self, functions, kind, beta=None, triangular=None, critical=0.):
        self.functions,self.kind = functions,kind
        self.beta = None if beta is None else np.asarray(beta)
        self.inverse = None if triangular is None else solve_triangular(triangular,np.eye(4))
        self.critical = float(critical)
        self.acceptance_floor = FLOOR
        self.n = functions.n
        self._last = None

    def components(self,a,indices=None):
        v = self.functions.evaluate(a,indices)
        if self.kind == 'truth':
            return {**v,"objective":v['truth'],"derivative":v['dtruth'],"second":v['ddtruth']}
        if self.kind == 'nominal':
            return {**v,"objective":v['nominal'],"derivative":v['dnominal'],"second":v['ddnominal']}
        z,dz = v['phi']@self.inverse, v['dphi']@self.inverse
        scale = np.linalg.norm(z,axis=-1)
        dscale = np.sum(z*dz,axis=-1)/scale
        ddscale = np.maximum(0.,np.sum(dz*dz,axis=-1)-dscale*dscale)/scale
        mean = v['phi']@self.beta
        surplus = mean-self.critical*scale
        active = surplus<0
        correction_derivative = v['dphi']@self.beta-self.critical*dscale
        return {**v,"objective":v['nominal']+np.minimum(0.,surplus),
            "derivative":v['dnominal']+active*correction_derivative,
            "second":v['ddnominal']-active*self.critical*ddscale,
            "corrected":v['nominal']+surplus,"dcorrected":v['dnominal']+correction_derivative,
            "residual_fit":mean,"width":self.critical*scale,
            "upper":v['nominal']+np.maximum(0.,mean+self.critical*scale)}

    def cached(self,q):
        if self._last is None or not np.array_equal(q,self._last):
            a = self.functions.actions(q)
            self._parts = self.components(a)
            self._parts['actions'] = a
            self._last = q.copy()
        return self._parts

    def value(self,q,X):
        return -float(self.cached(q)['objective'].mean())

    def grad(self,q,X):
        da = -1/(self.functions.slope*q*(1-q))
        return -self.cached(q)['derivative']*da/self.n

    def hess(self,q):
        k = self.functions.slope
        da = -1/(k*q*(1-q))
        dda = (1-2*q)/(k*q*q*(1-q)**2)
        v = self.cached(q)
        return diags(-(v['second']*da*da+v['derivative']*dda)/self.n,format='csr')

    def mean_acceptance(self,q,X):
        return float(np.mean(q))

    def mean_acceptance_grad(self,q,X):
        return np.full(self.n,1/self.n)

    def acceptance_hess(self,q,multiplier):
        return csr_matrix((self.n,self.n))

    def _step_metrics(self,q,X):
        self.recorded_q = q.copy()
        return {"mean_acceptance":float(q.mean())}


def _parabola_upper(value,derivative,curvature,radius):
    with np.errstate(divide='ignore',invalid='ignore'):
        stationary = -derivative/curvature
    point = np.where(curvature<0,np.clip(stationary,-radius,radius),np.where(derivative>=0,radius,-radius))
    return value+derivative*point+.5*curvature*point*point


def dual_bound(objective,eta,*,tolerance=1e-7,max_rounds=28):
    """Numerical interval upper bound on the coupled objective, for any eta>=0.

    Within a ReLU piece, both nominal and corrected branches have second
    derivative at most that of q(a)*(P*(1+a)-ell+eta): the width is a norm of
    an affine vector, hence convex. Bound that second derivative by interval
    products, then use midpoint Taylor upper parabolas and adaptive subdivision.
    The minimum of the two branch upper bounds bounds the transferred lower.
    Extrema here are certificates only, never reported actions.
    """
    eta = max(0.,float(eta))
    f = objective.functions
    n = f.n
    index = np.tile(np.arange(n),3)
    lo = np.r_[np.full(n,LOW),np.zeros(n),f.hinge]
    hi = np.r_[np.zeros(n),f.hinge,np.full(n,HIGH)]
    lower = np.full(n,-np.inf)
    peak_intervals, evaluations = len(index),0
    for iteration in range(max_rounds+1):
        if not len(index):
            break
        mid,radius = (lo+hi)/2,(hi-lo)/2
        vm = objective.components(mid,index)
        vl,vh = objective.components(lo,index),objective.components(hi,index)
        values = np.maximum.reduce([v['objective']+eta*v['q'] for v in [vl,vm,vh]])
        np.maximum.at(lower,index,values)
        qlow,qhigh = vh['q'],vl['q']
        slow = np.minimum(qlow*(1-qlow),qhigh*(1-qhigh))
        shigh = np.maximum(qlow*(1-qlow),qhigh*(1-qhigh))
        shigh = np.where((qlow<=.5)&(qhigh>=.5),.25,shigh)
        p,k,ell = f.premium[index],f.slope[index],f.loss[index]
        mlo,mhi = p*(1+lo)-ell+eta,p*(1+hi)-ell+eta
        zlo,zhi = 1-2*qhigh,1-2*qlow
        product_hi = np.maximum.reduce([zlo*mlo,zlo*mhi,zhi*mlo,zhi*mhi])
        bracket = k*product_hi-2*p
        curvature = k*np.where(bracket>=0,shigh,slow)*bracket
        curvature += 1e-10*(1+np.abs(curvature))
        if objective.kind == 'truth':
            upper = _parabola_upper(vm['truth']+eta*vm['q'],vm['dtruth']+eta*vm['dq'],curvature,radius)
        else:
            upper = _parabola_upper(vm['nominal']+eta*vm['q'],vm['dnominal']+eta*vm['dq'],curvature,radius)
            if objective.kind == 'lower':
                corrected = _parabola_upper(vm['corrected']+eta*vm['q'],vm['dcorrected']+eta*vm['dq'],curvature,radius)
                upper = np.minimum(upper,corrected)
        upper += 1e-10*(1+np.abs(upper))
        if np.any(upper < values-1e-7):
            raise AssertionError('Interval upper bound below a directly evaluated value')
        upper = np.maximum(upper,values)
        evaluations += 3*len(index)
        keep = upper>lower[index]+tolerance
        if iteration == max_rounds:
            break
        ids = index[keep]
        left,right,center = lo[keep],hi[keep],mid[keep]
        index = np.r_[ids,ids]
        lo,hi = np.r_[left,center],np.r_[center,right]
        peak_intervals = max(peak_intervals,len(index))
        if len(index)>4_000_000:
            raise RuntimeError('Certificate interval budget exceeded')
    upper_rows = lower+tolerance
    if len(index):
        np.maximum.at(upper_rows,index,upper)
    return {"upper_bound":float(upper_rows.mean()-eta*FLOOR),
        "fiber_supremum_lower_mean":float(lower.mean()),
        "max_fiber_interval_gap":float(np.max(upper_rows-lower)),
        "mean_fiber_interval_gap":float(np.mean(upper_rows-lower)),
        "eta":eta,"rounds":iteration+1,"evaluations":evaluations,
        "peak_intervals":peak_intervals,"remaining_intervals":int(len(index)),
        "tolerance":tolerance,"roundoff_margin_relative":1e-10}
