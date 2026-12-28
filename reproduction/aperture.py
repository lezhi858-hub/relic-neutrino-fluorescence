"""An independent test of HZ's infinite-volume delta approximation.
For p=0 and a resonant isolated pole, integrate both final directions and
both final energies in a finite rectangle, BEFORE resumming optical feedback.
The common spin quantization axis is averaged as a rigid rotation for the
central result. A sandwich applies to any single fixed circular axis.
"""
from math import pi, sqrt, factorial, expm1
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import roots_legendre
from reference import A,Q,M,HC,ETA,W0,table

LBOX=np.array([20.,20.,.1])/HC
def nodes(n,small):
    # Split the thin end geometrically. The scale 1/200 must be resolved.
    edge=min(small,1.)
    seq=[0.,edge]
    while seq[-1]<1.:
        seq.append(min(seq[-1]*3.,1.))
    t,w=leggauss(n)
    nodes=np.hstack([(a+b+(b-a)*t)/2 for a,b in zip(seq,seq[1:])])
    weights=np.hstack([w*(b-a)/2 for a,b in zip(seq,seq[1:])])
    return nodes,weights

def spatial(L,a=A,n=32):
    # Divide the positive octant by the largest fractional coordinate.
    # If x_i/L_i=t is the largest, the other two are t*u and t*v.
    s=0.
    for i in range(3):
        D,B,C=np.roll(L,-i)
        u,wu=nodes(n,D/B)
        v,wv=nodes(n,D/C)
        u=u[:,None]
        R2=D*D+(B*u)**2+(C*v)**2
        z=2*a*np.sqrt(R2)
        assert z.max()<.2
        # Analytic t integral by expanding the exponential only.
        J=0.
        for k in range(12):
            coeff=1/((k+1)*(k+2))-(u+v)/((k+2)*(k+3))+u*v/((k+3)*(k+4))
            J+=(-z)**k/factorial(k)*coeff
        s+=wu@(J/R2)@wv
    return 4.*a/np.pi*np.prod(L)*s

def orientation(L,a=A,n=34):
    # Independent ray coordinates. For each direction n integrate the radial
    # overlap to min_i L_i/|n_i|. For a square plate the first octant can be
    # halved in phi. The polar transition cos theta is known analytically.
    assert L[0]==L[1]
    t,w=leggauss(n)
    x,wt=(t+1)/2,w/2
    val=0.
    for f,cf in zip(x*pi/4,wt*pi/4):
        m0=L[2]*np.cos(f)/np.hypot(L[0],L[2]*np.cos(f))
        phi,ws=nodes(n,2*np.arcsin(m0)/pi)
        mu=np.sin(.5*pi*phi)
        ws=ws*(pi/2)*np.cos(.5*pi*phi)
        nx,ny=np.sqrt(1.-mu*mu)*np.cos(f),np.sqrt(1.-mu*mu)*np.sin(f)
        T=np.minimum(L[0]/nx,L[2]/mu)
        y=T[:,None]*x
        profile=(1-y*nx[:,None]/L[0])*(1-y*ny[:,None]/L[1])*(1-y*mu[:,None]/L[2])
        val+=cf*ws@(T*((profile*np.exp(-2*a*y))@wt))
    return 8.*a/pi*val

def kernel(z):
    return 1. if z==0. else np.arctan(z)/z

def density(L,a=A):
    # Deliberately loose but analytic bound on the omitted s>m tail.
    tail=min(1.,4*sqrt(3.)/(pi*M)*sum(1./L))
    loss=kernel(Q/a)*tail
    direct=spatial(L,a)
    rays=orientation(L,a)
    direct2=spatial(L,a,n=49)
    simple=-expm1(-2.*a*(np.prod(L)*3/(4*pi))**(1/3))
    assert abs(direct-rays)<1.e-10*direct
    assert abs(direct2-direct)<1.e-11*direct
    assert 0.<direct<simple
    low=(1+(a/Q)**2)*(direct-loss)-(a/Q)**2
    high=direct
    return max(0.,low),high,simple,tail,loss,abs(direct-rays)/direct

def raw_angles():
    # A resolved synthetic rectangle, direct product quadrature over two
    # independent spheres and photon energy (five variables).
    w=1.
    a=.26
    L=np.array([3.3,2.8,1.5])
    def grid(n):
        t,wt=leggauss(n)
        ph=np.arange(2*n)*np.pi/n
        xx=np.sqrt(1.-t[:,None]**2)
        pts=np.stack(np.broadcast_arrays(xx*np.cos(ph),xx*np.sin(ph),t[:,None]),-1)
        return pts.reshape(-1,3),np.repeat(wt/(4.*n),2*n)
    def F2(y):
        return np.prod(np.sinc(y*L/(2*pi))**2,axis=-1)
    # Set z=delta/a then z=tan theta; no narrow integrand.
    u,wu=grid(9)
    z,dz=leggauss(40)
    t=np.arctan(w/a)
    direct=0.
    for x,c in zip(a*np.tan(t*z),dz*t):
        P=F2((w-x)*u[:,None,:]-(w+x)*u[None,:,:])
        direct+=c*(w-x)**2*(w+x)**3*(wu@P@wu)
    direct*=np.prod(L)*a/(pi**2*w**3)
    p,wp=grid(21)
    s,ws=leggauss(70)
    collapsed=0.
    for y,dy in zip(w*(1+s),w*ws):
        filt=(1+(a/w)**2)*kernel(y/(2*a))-(a/w)**2
        collapsed+=dy*y*y*filt*(wp@F2(y*p))
    collapsed*=np.prod(L)/(2*pi**2)
    print('Direct 5-D vs collapsed integral, synthetic shape:',direct,collapsed,abs(direct/collapsed-1))
    assert abs(direct/collapsed-1.)<3.e-8

def run():
    raw_angles()
    # Explicit energy integral test, with broad widths to avoid numerical
    # cancellation in this secondary verification.
    for ga in [.01,.1,1.,5.]:
        a=Q*ga
        for s in np.geomspace(.002*Q,2*Q,12):
            check=quad(lambda x:(Q-x)*(Q+x)**2/(a*a+x*x),-s/2,s/2,
                       epsabs=1.e-16,epsrel=1.e-12)[0]*a*a/(s*Q**3)
            predicted=(1.+ga*ga)*kernel(s/(2*a))-ga*ga
            assert abs(check-predicted)<1.e-12
    base=W0*Q*ETA/(3*A*A)
    rows=[]
    for lengths in [LBOX,np.full(3,40.**(1/3)/HC),LBOX*.01,LBOX*10]:
        low,high,simple,tail,loss,change=density(lengths)
        rows.append([*(lengths*HC),low,high,simple,tail,loss,change,
                     low*base,high*base,.75*low*base,1.5*high*base])
    table('finite_born','X_cm Y_cm Z_cm ratio_lower ratio_upper rearrangement_upper upper_tail omitted_correction ray_relative_error oriented_mean_low oriented_mean_high spin_axis_low spin_axis_high',rows)
    print('Finite Born test, plate dimensions in cm',rows[0][:3])
    inner=LBOX[2]/2
    lowerJ=np.prod(1.-inner/LBOX)*(-expm1(-2*A*inner))
    guaranteed_lower=(lowerJ-rows[0][7]-(A/Q)**2)*.75*base
    print("Analytic coarse interval for any circular axis:",guaranteed_lower,1.5*base*rows[0][5])
    print('Orientation-mean fractional limits %.12g to %.12g; analytic upper %.9g'%
          tuple(rows[0][3:6]))
    print('Omitted correction <= %.4g. Independent ray relative error %.3g.'%tuple(rows[0][7:9]))
    print('Mean rate [%.10g, %.10g], any circular axis [%.10g, %.10g] per yr'%tuple(rows[0][9:]))
    # The last column is a bound on the Born approximation only. The
    # calculation does not describe the self-consistent response of the plate.
    return rows
if __name__=="__main__":
    run()
