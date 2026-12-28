"""Exact one-excitation resonant Hamiltonian based on HZ Eq. (17).
No limit theorem from the paper being reviewed is assumed.
Use the true sqrt(q) magnetic coupling. Sum all daughter phase space.
"""
from math import pi,sqrt
import numpy as np
import mpmath as mp
from scipy.optimize import brentq
from scipy.special import zeta
from numpy.polynomial.legendre import leggauss
from reference import A, M, Q, TEMP, ETA, B2, W0, D0, table
CONTROL=.02*D0

def quad_nodes(n,lo,hi):
    t,w=leggauss(n)
    return lo+(1.+t)*(hi-lo)*.5,w*(hi-lo)*.5

def shell(u,eta,ov,os,om):
    # q is the length of momentum transfer and u=q+omega.
    # In units of eV, Qshell is real symmetric when the control is real.
    # Omitting an uncoupled level does not affect the bright projection.
    u,e=np.broadcast_arrays(u,eta)
    S=np.zeros(u.shape+(3,3))
    S[...,0,0]=u-ov+e/2
    S[...,1,1]=u/2
    S[...,2,2]=u-os
    S[...,1,0]=S[...,0,1]=np.sqrt(u*e)/2
    S[...,2,0]=S[...,0,2]=-om
    q,y=np.linalg.eigh(S)
    return q,y[...,0,:]**2

def original_h(q,eta,ov,os,om):
    return np.array([[ov,sqrt(eta*q),om],[sqrt(eta*q),q,0.],[om,0.,os]])

def compare():
    # Intersection roots and the normalization slopes from the original
    # frequency eigenproblem, including cases far away from m/2.
    rng=np.random.default_rng(20261227)
    errs=np.zeros(4)
    count=0
    for _ in range(320):
        u=rng.uniform(.047,.057)
        ov=rng.uniform(.008,.032)
        os=ov+rng.uniform(-.002,.002)
        eta=ETA*10**rng.uniform(-2.,.65)
        om=rng.uniform(1e-6,.0025)
        q,w=shell(u,eta,ov,os,om)
        if not(q.min()>0 and q.max()<u):raise ArithmeticError
        for j in range(3):
            f=lambda t:np.linalg.eigvalsh(original_h(t,eta,ov,os,om))[2-j]+t-u
            root=brentq(f,0,u,xtol=5e-18,rtol=1e-15)
            vals,x=np.linalg.eigh(original_h(root,eta,ov,os,om))
            b,h,s=x[:,2-j]
            dv=h*h+b*h*sqrt(eta/root)
            w0=b*b/(1.+dv)
            count+=1
            errs=np.maximum(errs,[abs(root-q[j]),abs(w0-w[j]),
                 abs(w.sum()-1.),abs(np.dot(w,q*q)-((u-ov+eta/2)**2+om**2+u*eta/4))])
    assert errs[0]<1e-15 and errs[1]<2.e-10 and max(errs[2:])<1.e-13
    print("Original H(q) vs shell reduction on %d roots: errors"%count,errs)

def rest_lossless(w0,eta0,om):
    # Average over a circular dipole. <f>=2/3 and <f^2>=7/15.
    return B2*((M-w0)**2+((M-w0)+M/4)*2*eta0/3+7*eta0**2/60+om*om)

def thermal(n,w0,eta0,om):
    # p is isotropic. Integrate z=(q-r)/p, and the cosine mu of q
    # with the circular dipole normal. Average the neutrino tensor at fixed q.
    xt,xw=quad_nodes(2*n,0.,55.)
    z,zw=quad_nodes(n,-1.,1.)
    mu,mw=quad_nodes(n,0.,1.)
    f=(1.+mu**2)[None,:]/2.
    z=z[:,None]
    wg=zw[:,None]*mw[None,:]/2
    ans=0.
    for x,d in zip(xt,xw):
        p=x*TEMP
        E=np.hypot(M,p)
        u=E+p*z
        roots,weights=shell(u,eta0*f,w0,w0,om)
        a=z[...,None]
        r=roots-p*a
        xi=a+p*(1.-a*a)/(2*roots)
        cond=(roots>p*(1+a)/2)&(roots<u[...,None])
        DT=1.-xi*(p*xi-roots)/r
        DL=1.-(p-roots*xi)/r+2*xi*(p*xi-roots)/r
        beam=DT*f[...,None]+DL*(1.-f[...,None])
        integ=np.sum(wg[...,None]*np.where(cond,weights*beam*r*roots,0.))
        ans+=d*x*x/(np.exp(x)+1.)*(1+p/E)*integ/(1.5*zeta(3.))
    return ans*B2

def direct_angles(n,w0,eta0):
    """Second thermal calculation for the two-level case.
    Keep incoming/outgoing directions fixed. Use the angle cos(a,b) and
    the azimuth of the dipole axis about q. No q+omega reduction.
    The only roots needed are those of the two bare polariton branches.
    """
    xt,xw=quad_nodes(2*n,0.,55.)
    c,cw=quad_nodes(n,-1.,1.)
    mu,mw=quad_nodes(n,0.,1.)
    c=c[:,None]
    f=(1.+mu[None,:]**2)/2.
    eta=eta0*f
    # The global orientation is integrated *before* finding r.
    # At each fixed r, qhat is uniformly rotated, so mu is independent of r.
    ans=0.
    for x,d in zip(xt,xw):
        p=x*TEMP
        E=np.hypot(M,p)
        val=0.
        for sign in (-1.,1.):
            lo=np.zeros((n,n))
            hi=np.full((n,n),E)
            def branch(r):
                q=np.sqrt(p*p+r*r-2.*p*r*c)
                root=np.sqrt((q-w0)**2+4*q*eta)
                lam=.5*(w0+q+sign*root)
                dv=.5*(1.+sign*(q-w0+2.*eta)/root)
                Z=.5*(1.-sign*(q-w0)/root)
                return q,lam,dv,Z
            for _ in range(60):
                r=(lo+hi)/2.
                diff=branch(r)[1]+r-E
                lo,hi=np.where(diff<0.,r,lo),np.where(diff>=0.,r,hi)
            q,lam,dv,Z=branch(r)
            assert np.max(np.abs(r+lam-E))<5.e-14
            ca=(p-r*c)/q
            cb=(p*c-r)/q
            D=(1.-ca*cb)*f+(1.-c+2*ca*cb)*(1.-f)
            jac=1.-dv*cb
            assert np.min(jac)>0.
            val+=np.sum(cw[:,None]*mw[None,:]*.5*r*r*Z*D/jac)
        ans+=d*x*x/(np.exp(x)+1.)*(1+p/E)*val/(1.5*zeta(3.))
    return B2*ans

def broad_moment(eta0,om,w0,n=16,precision=55):
    """Integrate the full finite material width exactly on the physical
    interval, using the analytic primitive of the passive rational line.
    Photons have no assigned escape width. The matter widths are A and A/1000.
    Finite-width central band refers to energy loss, not photon collection.
    """
    result=np.zeros(4)
    with mp.workdps(precision):
        for mu,coef in zip(*quad_nodes(n,0.,1.)):
            eta=eta0*(1+mu*mu)/2.
            rt,_=shell(M,eta,w0,w0,om)
            # Shift by M-w0. The local auxiliary level is retained for om!=0.
            h=mp.mpf(eta)
            w=mp.mpf(w0)
            m=mp.mpf(M)
            d=m-w
            a=mp.mpf(A)
            b=a/1000
            u=mp.mpf(om)
            def denom(t):
                return (t-d-h/2+1j*a)*(t-m/2)*(t-d+1j*b)-m*h*(t-d+1j*b)/4-u*u*(t-m/2)
            def deriv(t):
                return ((t-d-h/2+1j*a)*(2*t-m/2-d+1j*b)+(t-m/2)*(t-d+1j*b)-m*h/4-u*u)
            poles=[]
            for z in rt:
                z=mp.mpc(float(z))
                for _ in range(22):
                    z-=denom(z)/deriv(z)
                assert abs(denom(z))<mp.mpf('1e-39') and mp.im(z)<0
                poles.append(z)
            assert min(abs(z-y) for i,z in enumerate(poles) for y in poles[:i])>mp.mpf("1e-25")
            residue=[(z-m/2)*(z-d+1j*b)/deriv(z) for z in poles]
            assert abs(sum(residue)-1)<mp.mpf("1e-34")
            def band(L,R,moment):
                val=mp.mpc(0)
                for z,c in zip(poles,residue):
                    log=mp.log(R-z)-mp.log(L-z)
                    val+=c*(log if moment==0 else ((R-L)*((R+L)/2+z)+z*z*log))
                return -mp.im(val)/mp.pi
            dx=mp.mpf("6e-11")
            out=[band(0,m,0),B2*band(0,m,2),band(d-dx,d+dx,0),B2*band(d-dx,d+dx,2)]
            result+=coef*np.array(out,float)
    return result

def run():
    compare()
    rows=[]
    for e,d in [(Q,ETA),(.01,ETA/16)]:
        for mult in (0.,1.,1.e4):
            om=mult*CONTROL
            rest=rest_lossless(e,d,om)
            t1=thermal(18,e,d,om)
            t2=thermal(32,e,d,om)
            check=abs(t1/t2-1.)
            assert check<5.e-5
            direct=direct_angles(18,e,d) if mult==0 else 0.
            if mult==0:
                assert abs(direct/t1-1.)<2.e-7
            A1=broad_moment(d,om,e)
            A2=broad_moment(d,om,e,n=24,precision=74)
            change=max(abs(A2/A1-1.))
            assert abs(A2[1]/rest-1.)<2.e-7
            assert change<1.e-6
            assert A2[0]<=1.+1e-12
            print("w0=%.6g, Omega=%.6g: rest lossless %.12g, thermal lossless %.12g, finite-a rest %.12g, band %.12g"%
                  (e,om,rest,t2,A2[1],A2[3]))
            rows.append([e,d,om,rest,t2,*A2,check,change,
                         abs(direct/t1-1.) if mult==0. else "NA"])
    table("resonant_rates","energy eta0 control rest_lossless thermal_lossless area_rest rest_width area_60peV rest_60peV rel_quad_thermal rel_quad_width rel_direct",rows)
    # Parallel and transverse angular extrema of the split off-center poles.
    print("p=0 split roots (energy in meV, bright weights)")
    for mu in [0.,1.]:
        q,w=shell(M,ETA*(1+mu*mu)/2,Q,Q,CONTROL)
        print(mu,1000.*(M-q[::-1]),w[::-1])
    print("Rest matched ratio Born/inclusive: %.11g"%((W0*Q*ETA/(3*A*A))/rest_lossless(Q,ETA,0.)))
    return rows

if __name__=="__main__":
    run()
