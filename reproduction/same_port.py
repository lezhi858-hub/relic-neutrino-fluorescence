"""Same initial state and same photon channel in a soluble benchmark.
A = matter half-width. k = monitored optical half-width. On the parent-rest
shell x=q-Q and g(q)^2 = eta q. The photon half-width is an adjustable
readout model, not an identification with the surface of a particular slab.
"""
import mpmath as mp
from math import pi,sqrt
import numpy as np
from scipy.integrate import quad_vec
from numpy.polynomial.legendre import leggauss
from reference import Q, ETA, A, W0, table

def point(eta,a,k,Q0,kind="exact"):
    """Dimensionless area divided by Q0^2, both ports. High precision.
    The interval is exactly 0<q<2Q0. The coupling and q^2 are not frozen.
    The root primitive also evaluates the Born approximation by leaving
    eta in the photon numerator but omitting the feedback in the denominator.
    """
    eta,a,k,w=map(mp.mpf,[eta,a,k,Q0])
    h=eta if kind=='exact' else mp.mpf(0)
    c=h+mp.j*(2*a+k)
    disc=mp.sqrt(c*c+8*(h*w+a*k))
    roots=[(c+disc)/4,(c-disc)/4]
    other=[z.conjugate() for z in roots]
    # For D=2 x^2-c x-h*w-a*k the two propagators are D and D*.
    T=mp.mpf(0)
    M=2*a/w
    for z in roots:
        # The difference of principal logs is continuous along the real
        # integration segment for a pole strictly off that segment.
        factor=(mp.log(w-z)-mp.log(-w-z))/((4*z-c)*(2*z*z-c.conjugate()*z-h*w-a*k))
        T+=2*mp.re(factor*(z+w)**3*eta*k/(w*w))
        M+=2*mp.re(factor*(z+w)**2*a*(4*z*z+k*k)/(w*w))
    return T/mp.pi,M/mp.pi

def check_real(eta,a,k,w):
    """Independent positive integrals. Locate peaks, resolve their width,
    and integrate the squared amplitudes directly in a local coordinate.
    """
    c=complex(eta,2*a+k)
    z=np.sqrt(c*c+8*(a*k+eta*w))
    poles=sorted([(c+z)/4,(c-z)/4],key=lambda p:p.real)
    out=np.zeros(2)
    mid=.5*(poles[0].real+poles[1].real)
    for pole,(l,h) in zip(poles,[(-w,mid),(mid,w)]):
        # Affine center and width, then hyperbolic stretching for long tails.
        o=pole.real
        d=abs(pole.imag)
        # Retain both roots explicitly to avoid losing narrow resonances.
        def f(t):
            dx=d*np.sinh(t)
            x=o+dx
            q=x+w
            den=4.
            for r in poles:
                den*=((o-r.real)+dx)**2+r.imag**2
            return (q/w)**2*d*np.cosh(t)/(np.pi*den)*np.array([k*eta*q,a*(4*x*x+k*k)])
        val,_=quad_vec(f,np.arcsinh((l-o)/d),np.arcsinh((h-o)/d),
                       points=[0.],epsrel=2e-11,epsabs=1e-15,norm='max')
        out+=val
    return out

def average(peak_eta,k,n=22):
    # spin flip (1,i,0), circular moment parallel to it. p=0 averaged spin.
    # Integrate cos(theta) over (0,1); integrand is even.
    t,wt=leggauss(n)
    total=np.zeros(2)
    for mu,coef in zip((1+t)/2,wt/2):
        eta=peak_eta*.5*(1.+mu*mu)
        total+=coef*np.array(point(eta,A,k,Q),float)
    # Born integrand linear in eta.
    born=float(point(peak_eta*2./3.,A,k,Q,"born")[0])
    return np.array([born,total[0],total.sum()])

def run():
    mp.mp.dps=60
    print("A common monitored optical port; finite physical integration limits.")
    print("k/a, Born, exact photon, exact inclusive [yr^-1], ratio")
    rows=[]
    rel=0.
    for r in [.001,.01,1.,1.e3,1.e6,1.e7,1.e8]:
        vals=average(ETA,r*A)
        alt=average(ETA,r*A,n=34)
        discrepancy=np.max(np.abs(alt/vals-1.))
        rel=max(rel,discrepancy)
        born,phot,inc=vals*W0
        print("%.5g %.12g %.12g %.12g %.9g"%(r,born,phot,inc,born/phot))
        assert 0.<phot<inc
        rows.append([r,r*A,born,phot,inc,born/phot,discrepancy])
    table("port_rates","k_over_a k_eV born_per_yr photon_per_yr inclusive_per_yr ratio quadrature_rel",rows)
    assert rel<1.e-10
    print("Changing the angular quadrature: largest relative change",rel)
    test=[]
    for g in [.002,.1,.5,1.5,20.,1.e4,sqrt(Q*ETA)/A]:
        for k in [.01,1.,123.,1.e6]:
            eta=g*g*A*A/Q
            T,M=point(eta,A,k*A,Q)
            u,v=check_real(eta,A,k*A,Q)
            ee=max(abs(u-float(T)),abs(v-float(M)))
            test.append(ee)
    print("Independent real-axis integration vs primitive, max normalized absolute error %.3e"%max(test))
    assert max(test)<1.e-7
    rows=[]
    for x in np.unique(np.r_[np.geomspace(1.e-4,1.e8,73),sqrt(Q*ETA)/A]):
        eta=x*x*A*A/Q
        k=.01*A
        exact=point(eta,A,k,Q)
        born=point(eta,A,k,Q,"born")
        rows.append([x,eta,float(born[0]),float(exact[0]),float(sum(exact)),float(exact[0]/born[0])])
    print("Small-g ratio exact/Born at g/a=1e-4 and k/a=0.01:",rows[0][-1])
    assert abs(rows[0][-1]-1.)<1.1e-6
    table("port_scan","g_over_a eta_eV Born photon inclusive photon_over_Born",rows)
    for ratio in [.01,1.,1.e6]:
        with mp.workdps(90):
            B=np.array(point(ETA,A,ratio*A,Q),float)
        C=np.array(point(ETA,A,ratio*A,Q),float)
        assert np.allclose(B,C,rtol=1.e-13,atol=0.)
    return rel,max(test)

if __name__=="__main__":
    run()
