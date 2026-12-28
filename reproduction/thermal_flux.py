"""Angularly integrated escaping flux for isotropic moving incident neutrinos.
Only passive 25 meV model here. The low-frequency positive integral uses
a reduced FD measure. Missing regions are bounded by the total spectrum.
"""
import numpy as np
from scipy.special import zeta
from scipy.interpolate import CubicSpline
from functools import lru_cache
from slab_all import M,Q,A,L,AL,PI,unit,direct,inv,channels,mean_exp
from reference import TEMP as T,B1
from slab_flux import real_axis,evanescent_axis,cut_width
I2=1.5*zeta(3.)
TOP=.038
PMAX=48.
SPAN=34.
@lru_cache(None)
def splines(step=.01):
    xx=np.linspace(0.,PMAX,round(PMAX/step)+1)
    s,w=unit(8)
    p=(xx[:-1,None]+s*step)*T
    E=np.hypot(M,p)
    e=p*p/(M+E)
    a=(1+p/E)/(2*(T*T)*I2*(np.exp(p/T)+1))
    h=(w*step*a)[...,None]*np.stack([np.ones_like(p),p,e,p*e,e*e],axis=-1)
    vals=np.zeros((len(xx),5))
    vals[:-1]=np.cumsum(h.sum(axis=1)[::-1],axis=0)[::-1]
    return CubicSpline(xx,vals)
def moments(u,step=.01):
    lower=abs((u-M)*(u+M)/(2*T*u))
    return np.moveaxis(splines(step)(np.minimum(lower,PMAX)),-1,0)
def W(u,q,vals):
    # F_T,F_L as defined in the flux appendix. (u-m) and E-m are small.
    one,p,e,pe,ee=vals
    du=u-M
    Y=du-.5*du*du/q
    Z=(u-q)/q
    X=Y*one+Z*e
    X2=Y*Y*one+2*Y*Z*e+Z*Z*ee
    rp=(q-du)*p+pe
    return (rp+q*X-X2)/q,(rp-q*X-2*M*e-ee+2*X2)/q
def moments_check():
    worst=0.
    for w in [.003,Q,.031,TOP]:
        x,v=unit(144)
        total=0.
        for sign in [-1.,1.]:
            u=M+sign*T*x*SPAN
            q=u-w
            tm,lm=W(u,q,moments(u))
            assert min(tm.min(),lm.min())>0
            total+=np.sum((2*tm+lm)*q*q*v*SPAN*T)
        p=x*PMAX*T
        E=np.hypot(M,p)
        analytic=3*PMAX*np.sum((E-w)**2*(1+p/E)*v*(p/T)**2/((np.exp(p/T)+1)*I2))
        worst=max(worst,abs(total/analytic-1))
    print('FD moment trace check',worst,flush=True)
    assert worst<3.e-9

def polarization(w,q,h,d,k0,p,beta):
    """U_T is the sum for two transverse spin directions and both faces.
    U_L is from the longitudinal spin direction, projected before squaring.
    """
    mu=1+h/d
    k=np.sqrt(k0*k0+h*w*w/d)
    phi=np.exp(1j*k*L)
    a0=mean_exp((k+p)*L)
    a1=np.exp(1j*p*L)*mean_exp((k-p)*L)
    def wave(b):
        r=phi*(k-b)/(k+b)
        c=(2*b/(k+b))/(1-r*r)
        A=a0+r*a1
        B=a1+r*a0
        return abs(c)**2,A,B,a0-r*a1,a1-r*a0
    y,ly,ry,_,_=wave(k0)
    T0=y*(abs(ly)**2+abs(ry)**2)
    e,l,r,m,n=wave(mu*k0)
    den=e/(q*q*abs(w*mu)**2)
    T1=den*(abs(p*k*m-beta**2*l)**2+abs(p*k*n+beta**2*r)**2)
    L0=den*beta**2*(abs(k*m+p*l)**2+abs(-k*n+p*r)**2)
    return T0+T1,L0
def polar_check():
    rng=np.random.default_rng(721)
    w=rng.uniform(.009,.036,(1500,))
    u=M+T*rng.uniform(-5,5,len(w))
    q=u-w
    beta=np.minimum(q,w)*rng.random(len(w))
    k0=np.sqrt(w*w-beta**2)
    p=np.sqrt(q*q-beta**2)
    d=inv(w-Q,w,Q,A,0.)
    ts,ls=polarization(w,q,AL,d,k0,p,beta)
    a,b=channels(w,q,d,AL,k0,p,beta**2)
    total=np.max(abs((ts+ls)/(a+b)-1))
    t,l=direct(p/q,w-Q,u=u,polar_flux=True)
    fact=AL*w*w*L/(4*k0*abs(d)**2)
    rel=np.max(np.abs(np.array([ts*fact/t,ls*fact/l])-1))
    print('Moving polarizations, sum and independent outgoing fields',total,rel,flush=True)
    assert total<1.e-10 and rel<1.e-6

def uintegral(w,t,n,step=.01):
    # At fixed (w,t) integrate over normal source momentum rather than u.
    d=inv(w-Q,w,Q,A,0.)
    k0=w*t
    beta=w*np.sqrt((1-t)*(1+t))
    def pz(du):
        return np.sqrt(np.maximum(0.,(M-w+du-beta)*(M-w+du+beta)))
    x,wt=unit(n)
    z=pz(0.)
    ans=[np.zeros_like(w),np.zeros_like(w)]
    for sign in [-1.,1.]:
        end=pz(sign*T*SPAN)
        a=(abs(end-z)>0)&(t>0)
        if not a.any():continue
        R=end[a,None]-z[a,None]
        p=z[a,None]+R*x
        q=np.hypot(p,beta[a,None])
        u=w[a,None]+q
        fT,fL=W(u,q,moments(u,step))
        sT,sL=polarization(w[a,None],q,AL,d[a,None],k0[a,None],p,beta[a,None])
        ans[0][a]+=np.sum(sT*fT*wt,axis=1)*abs(R[:,0])
        ans[1][a]+=np.sum(sL*fL*wt,axis=1)*abs(R[:,0])
    return np.array(ans)*w**3/abs(d)**2

def cells(side,cap,nk,na,ns,step=.01):
    b=2*AL/Q
    top=TOP/Q
    if side<0: r,wr=real_axis(cap,nk)
    elif side==1:r,wr=real_axis(np.sqrt(top**2*(1-b/(top**2-1))),nk)
    else:r,wr=evanescent_axis(cap,nk)
    v,wt=unit(na)
    total=np.zeros(2)
    for i in range(0,len(r),64):
        rho=r[i:i+64,None]
        R=rho*rho*(1 if side!=2 else -1)
        low=np.zeros_like(R) if side<0 else np.sqrt(np.maximum(0.,R/(top*top)+b/(top*top-1.)))
        t=low+(1.-low)*v
        S=R+b+t*t
        disc=np.sqrt(S*S-4*R*t*t)
        if side<0:z=np.sqrt(2*R/(S+disc))
        else:z=np.sqrt(np.where(S>=0,(S+disc)/(2*t*t),2*R/(S-disc)))
        assert np.all(z>0.) and np.max(z)<=top*(1+1.e-9)
        jac=Q*rho/(z*(t*t+b/(1-z*z)**2))
        f=uintegral(z*Q,t,ns,step)
        dv=wr[i:i+64,None]*wt*(1.-low)*jac
        total+=np.sum(f*dv,axis=(1,2))
    return total*B1*AL*L/(4*PI)
def trial(na,nk,ns,cap,step=.01):
    v=[]
    for side in [-1,1,2]:
        r=cells(side,cap,nk,na,ns,step)
        v.append(r)
        print('positive',na,nk,ns,cap,side,r,r.sum(),flush=True)
    print('sum',np.sum(v),flush=True)
    return np.array(v)
if __name__=='__main__':
    moments_check()
    polar_check()
    trial(28,8,16,4.)
    trial(48,11,24,4.)
