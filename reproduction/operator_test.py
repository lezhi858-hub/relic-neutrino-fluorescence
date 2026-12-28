"""Tests for Theorem 1 using an outcome optimization and positive-part duals.
No Fourier traces from the previous calculation are used.
"""
import itertools
import numpy as np
from math import sqrt
from numpy.linalg import eigh, eigvalsh
from scipy.integrate import quad
from reference import table

def pos(A):
    d,Q=eigh((A+A.conj().T)*.5)
    return (Q*d.clip(min=0.))@Q.conj().T

def geom():
    rng=np.random.default_rng(836512)
    rows=[]
    for j in range(96):
        n=2+j%7
        t=2+j%9
        x=rng.normal(size=n)*10**rng.uniform(-2.,1.)
        # The scalar case is a purification. Spin degrees of freedom are
        # independent coordinates of this normalized vector.
        weights=rng.gamma(.9,1.,n)
        weights/=weights.sum()
        x-=x@weights
        sigma=sqrt((x*x)@weights)
        r=np.sort(rng.uniform(.05,2.,t))
        if j%6==0:
            r=np.linspace(.9999,1.,t)
        V=np.sqrt(weights)[None,:]*np.exp(1j*np.outer(r,x))*r[:,None]
        K=np.einsum("ji,jk->jik",V,V.conj())
        Y=K[0].copy()
        for i in range(1,t):
            Y+=pos(K[i]-K[i-1])
        # This dual dominates all the outcomes simultaneously, including any
        # POVM with noncommuting effects and these energy values.
        cert=min(eigvalsh(Y-H)[0] for H in K)
        assert cert>=-2.e-12
        exact_upper=np.trace(Y).real
        l,u=r[0],r[-1]
        analytic=l*l+quad(lambda s:s*(1.+np.hypot(1.,sigma*s)),l,u,
                          epsabs=1.e-13,epsrel=5.e-13)[0]
        old=u**2+sigma*(u**3-l**3)/3
        # Explicit POVMs: the best of all pairwise Helstrom measurements.
        # Each assigns the positive subspace of a difference to one outcome.
        best=max(np.trace(K[i]+pos(K[k]-K[i])).real for i,k in itertools.combinations(range(t),2))
        assert u*u<=best+1.e-11 and best<=exact_upper+1.e-11
        assert exact_upper<=analytic+2.e-11 and analytic<=old+2.e-11
        if t==2:
            assert abs(best-exact_upper)<2.e-12
        rows.append([j,n,t,sigma,l,u,best,exact_upper,analytic,old,cert])
    table("dual","case dim outcomes sigma lower upper achieved discrete_dual analytic finite_original eigen_margin",rows)
    print("Positive matrix dual, %d tests. Smallest eigenvalue %.3g. Largest pair/flat %.7f"%(
        len(rows),min(z[-1] for z in rows),max(z[6]/z[5]**2 for z in rows)))
    return rows

def ang_w(t,u):
    # p=1. Get transverse, longitudinal factors by constructing and averaging
    # the tensor on the actual cone. Algebraic averages use a pair of
    # orthogonal transverse axes. The triangle is enforced by the caller.
    x=((1.-t)*(1.+t)+u*u)/(2*u)
    y=(x-u)/t
    ab=(1-u*x)/t
    return .5*u*t*np.array([1.-x*y,1.-ab+2*x*y])

def exact_sup(u,l,R):
    lo=max(l,abs(1.-u))
    hi=min(R,1.+u)
    if lo>=hi or u==0.:
        return 0.
    # Global maximum from both ends and the positive stationary points.
    # T: t^3-t=u^2. L: t=1 or 2t(t+1)=u^2.
    if u**2<=2./np.sqrt(27.):
        crit=2/np.sqrt(3.)*np.cos(np.arccos(min(np.sqrt(27.)*u*u/2.,1.))/3.)
    else:
        crit=2/np.sqrt(3.)*np.cosh(np.arccosh(np.sqrt(27.)*u*u/2.)/3.)
    candidate=[lo,hi,1.,crit,(np.sqrt(1.+2*u*u)-1.)/2]
    vs=np.array([ang_w(t,u) for t in candidate if lo<=t<=hi and t>0.])
    a,b=vs.max(axis=0)
    return (2*a+b)/3.

def drop(t):
    # Downward variation, exactly integrated over allowed q (in p=1 units).
    if t<=np.sqrt(5.)-2. or t==1.:
        return 0.
    a=abs(t-1.)
    z=2*t*(1.+t) if t<1. else t*(t*t-1.)
    b=min(np.sqrt(z),t+1.)
    L=z*np.log(b/a)-(b*b-a*a)/2
    return ((1.-t)*L/2 if t<1. else L+t*(t-1.))/3.

def test_angle():
    vals=[]
    for R in [.02,.22,.245,.52,.92,1.,1.08,1.9,2.4142,3.,10.,80.,200.]:
        for l in [0.,R*.4,R*.995]:
            br=[1.,2.,abs(1.-R),1.+l,abs(1-l)]
            for t in [R,l]:
                br.append(np.sqrt(2.*t*(1.+t)))
                if t>1.:br.append(np.sqrt(t*(t*t-1.)))
            br=sorted(x for x in set(br) if 0.<x<1.+R)
            sup,err=quad(lambda u:exact_sup(u,l,R),0.,1.+R,points=br,
                         limit=260,epsabs=R**2*1.e-11,epsrel=5.e-11)
            variation=R*R+quad(drop,l,R,points=[u for u in (np.sqrt(5.)-2.,1.,1.+np.sqrt(2.)) if l<u<R],
                               epsrel=3.e-12,epsabs=R**2*1.e-11,limit=260)[0]
            bound=R*R+(R**3-l**3)/3.
            assert sup>=R*R*(1.-1.e-7) and sup<variation+1.e-7*bound and variation<=bound*(1.+2.e-11)
            vals.append([l,R,sup,variation,bound,err])
    table("angular_sup","low_over_p high_over_p exact_sup variation original quadrature_err",vals)
    print("Independent fixed-p angular supremum, %d intervals. Maximum envelope/bound %.9g"%(
          len(vals),max(z[2]/z[4] for z in vals)))
    return vals

def helstrom_example():
    # An exact 2-site, 2-frequency POVM challenge to a unit area rule.
    # Choose r1=0.8, r2=1. The differential source vectors are orthogonal.
    sep=np.pi/.2
    r=np.array([.8,1.])
    V=np.exp(1j*np.outer(r,[-sep/2,sep/2]))/np.sqrt(2.)
    assert np.linalg.norm(V@V.conj().T-np.eye(2))<2.e-14
    print("Two outcomes at one fixed direction: achievable %.5g, flat reference 1, size bound %.8g"%(
          r@r,1.+sep/2.*(1.-.8**3)/3))

if __name__=="__main__":
    geom()
    test_angle()
    helstrom_example()
