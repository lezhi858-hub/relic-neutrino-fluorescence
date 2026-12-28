"""Dirac-basis particle and antiparticle currents, flux calibration,
and the HZ photon estimate, with explicit choices for its angular factor."""
import numpy as np
from math import sqrt,pi
from scipy.integrate import quad
from reference import (N,NV_CM,B1,B2,B3,Q,A,D0,C_cm,CHARGE,YEAR,ETA,ND,MIX,
                        ELECTRON,TAU,HB,GF,W0,HC,ND_CM,table)

I=np.eye(2)
Z=np.zeros((2,2))
PAULI=np.array([[[0.,1.],[1.,0.]],[[0.,-1j],[1j,0.]],[[1.,0.],[0.,-1.]]])
G0=np.block([[I,Z],[Z,-I]])
G=[np.block([[Z,s],[-s,Z]]) for s in PAULI]
G5=1j*G0@G[0]@G[1]@G[2]
VTX=np.array([G0@g@(np.eye(4)-G5) for g in G])
def state(direction,h,p,m,charge):
    E=np.hypot(p,m)
    spin=(direction[:,None,None]*PAULI).sum(axis=0)
    xi=np.linalg.eigh(spin)[1][:,int(h==1)]
    large=sqrt(E+m)
    small=p/large
    if charge==1:
        return np.r_[large*xi,h*small*xi]/sqrt(2.*E)
    eta=1j*PAULI[1]@xi.conj()
    return np.r_[-h*small*eta,large*eta]/sqrt(2.*E)
def current(a,b,p,r,m,mu,c):
    incoming=state(a,-c,p,m,c)
    M=np.zeros((3,3),complex)
    for h in (-1,1):
        outgoing=state(b,h,r,mu,c)
        u,v=(outgoing,incoming) if c==1 else (incoming,outgoing)
        j=np.array([np.vdot(u,O@v) for O in VTX])
        M+=np.outer(j,j.conj())
    return M
def spins():
    rng=np.random.default_rng(928821)
    worst=[0.,0.]
    for j in range(768):
        a,b=rng.normal(size=(2,3))
        a/=np.linalg.norm(a)
        b/=np.linalg.norm(b)
        if j%10<2:
            b=(-1)**j*a
        p=10.**rng.uniform(-6.,1.)
        r=10.**rng.uniform(-4.,1.)
        m=1.
        if j%7==0:p=0.
        mu=0. if j%2==0 else rng.uniform(.01,.99)
        T=.5*(current(a,b,p,r,m,mu,1)+current(a,b,p,r,m,mu,-1))
        expected=(1.+p/np.hypot(p,m))*(np.eye(3)+r/np.hypot(r,mu)*
                (np.outer(a,b)+np.outer(b,a)-(a@b)*np.eye(3)))
        worst[j%2]=max(worst[j%2],np.linalg.norm(T-expected))
    print("Dirac-basis check, 384 massless and 384 massive cases, max errors:",worst)
    assert max(worst)<2.e-13
    # A normalized spin flip and a parallel circular magnetic moment.
    s=np.array([op[1,0] for op in PAULI])
    assert np.vdot(s,s)==2.
    d=s/np.linalg.norm(s)
    def transverse(z):
        k=np.array([sqrt(1.-z*z),0.,z])
        # Vacuum transverse photon polarizations, magnetic field direction k x eps.
        e=np.array([[z,0.,-sqrt(1.-z*z)],[0.,1.,0.]])
        return sum(abs(np.vdot(d,np.cross(k,u)))**2 for u in e)
    t=quad(transverse,-1.,1.)[0]/2
    assert abs(t-2/3)<1.e-14
    return np.vdot(s,s).real*t/2

def scaling():
    # Independent SI/GeV route: point transition cross section times speed.
    f_theta=spins()
    G_GeV=1.1663787e-5
    hc_GeV_cm=1.973269804593025e-14
    q_GeV=2.5e-11
    sigma_v_over_c=MIX*2*G_GeV**2*q_GeV**2*hc_GeV_cm**2/(2*pi)
    flat=sigma_v_over_c*(112.*29979245800.)*(40.*6.02e23)*(365.25*86400.)
    assert abs(flat/W0-1)<1.e-12
    print("Area (sigma v/c) per spin flip, cm^2: %.13g"%sigma_v_over_c)
    print("Bare spin-flip rate /yr at p=0, q0=m/2: %.13g"%flat)
    print("Thermal normalization for S=3, yr^-1 eV^-2: %.13g"%B3)
    # HZ Eq.(6), using SI lengths for densities, reconstructed in GeV.
    def hz(V,T,f,Dk):
        nb=(6.02e23*hc_GeV_cm**3)
        d=np.sqrt(4*pi/137.035999)/.00051099895
        half=6.582119569509067e-25/(2*T)
        GeV=G_GeV**2*MIX*nb**2*d**2*f*Dk*q_GeV**3/(2*pi*half**2)
        return GeV*(112.*V)*(365.25*86400.)/6.582119569509067e-25
    rows=[]
    for V,T in [(5.e6,1.e-8),(40.,1.e-5)]:
        for f,Dk in [(.5,2.),(.5,.5),(f_theta,2.),(f_theta,.5)]:
            rows.append([V,T,f,Dk,hz(V,T,f,Dk)])
    table("hz_values","V_cm3 T_s f_theta Dk born_per_year",rows)
    print("HZ Eq.(7),(8) scale f=1/2 D=2: %.10g, %.10g /yr"%(rows[0][-1],rows[4][-1]))
    print("HZ Eq.(8), f=1/2 D=1/2: %.10g /yr"%rows[5][-1])
    born=flat*ETA*Q/(3*A**2)
    print("Matched spin flip f=%.12g, D=1/2, direct Born: %.12g /yr"%(f_theta,born))
    assert abs(rows[-1][-1]/born-1.)<2e-12
    print("eta0 [eV] %.14g ; g_max [eV] %.12g ; a [eV] %.13g"%(ETA,sqrt(ETA*Q),A))
    print("g_rms/a %.13g, dimensionless Born multiplier %.14g"%(sqrt(2*ETA*Q/3)/A,born/W0))
    # Numerical delta check: normalized delta_epsilon(2k-m) over k >=0.
    for eps in (1.e-3,1.e-6,1.e-11):
        # The integration variable t=(k-Q)/eps resolves the peak.
        z=quad(lambda t:np.exp(-(2*t)**2)/np.sqrt(pi),max(-12.,-Q/eps),12.,
               epsabs=1.e-14,epsrel=1.e-13)[0]
        assert abs(z-.5)<1.e-13
    print("Numerical vacuum Jacobian:",z)

if __name__=="__main__":
    scaling()
