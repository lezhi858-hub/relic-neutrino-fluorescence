"""Independent real-axis calculation for emitted photons at o=m/2.
Frequency coordinates follow the phase of the *zero width two-level* slab.
Widths and control in the integrand are not approximated. We reserve a tiny
interval around line center for a separate positive upper bound.
"""
import numpy as np
from scipy.special import sici
from slab_all import PI,Q,A,AL,C,L,M,B1,B2,unit,axis,inv,channels,contour,table

def real_axis(stop,n,kind=2):
    # Distribute nodes on both sides of each etalon resonance, k L = j pi.
    z,w=unit(n)
    t=PI/(Q*L)
    j=np.arange(int(stop/t)+1)
    xx=[]
    ww=[]
    for shift,d in [(j,1),(j+1,-1)]:
        v=(shift[:,None]+d*.5*z**kind)*t
        b=.5*t*kind*w*z**(kind-1)
        # Last partial cell: split if needed and keep the same clustering.
        if d==1:
            dx=min(.5,stop/t-j[-1])
            v[-1]=(j[-1]+dx*z**kind)*t
            wt=np.broadcast_to(b,v.shape).copy()
            wt[-1]=2*dx*b
        else:
            dx=max(0.,stop/t-j[-1]-.5)
            v[-1]=stop-t*dx*z**kind
            wt=np.broadcast_to(b,v.shape).copy()
            wt[-1]=2*dx*b
        ix=wt>0
        xx.append(v[ix])
        ww.append(wt[ix])
    x,w=np.hstack(xx),np.hstack(ww)
    ii=np.argsort(x)
    assert abs(w.sum()/stop-1)<1.e-11
    return x[ii],w[ii]

def evanescent_axis(stop,n):
    # Uniform log intervals in asinh(kappa L) including the threshold kappa=0.
    t,w=unit(n)
    ext=np.arcsinh(stop*Q*L)
    b=int(np.ceil(ext*3.0))
    u=ext*(np.arange(b)[:,None]+t)/b
    return np.sinh(u).ravel()/(Q*L),(np.cosh(u)*w*ext/b).ravel()/(Q*L)

def upper_solve(R,c,b):
    """Invert R=z^2-b z^2/(z^2-1)-(1-c^2)(2-z)^2, 1<z<2.
    Bisection with a final Newton step, written in distance from threshold.
    """
    R,c=axis(R,c)
    s2=1.-c*c
    lo=np.zeros_like(R)
    hi=np.ones_like(R)
    for i in range(30):
        t=.5*(lo+hi)
        u=(1+t)**2-b-b/(t*(2+t))-s2*(1-t)**2
        lo,hi=np.where(u<R,t,lo),np.where(u>=R,t,hi)
    for i in range(2):
        v=t*(2.+t)
        Fp=2*((1+t)*(1.+b/(v*v))+s2*(1-t))
        eps=((1+t)**2-b-b/v-s2*(1-t)**2-R)/Fp
        t=t-eps
    assert np.min(t)>0 and np.max(t)<1.0000001 and np.max(abs(eps))<1.e-10
    return t,Fp

def one_side(side,nang,nk,cap,h=AL,a=A,om=0.,kind=2):
    # Below the resonance u is the exterior photon direction cosine. Above it
    # c is the direction cosine of the daughter momentum transfer.
    u,uw=unit(nang)
    u=u[None,:]
    b=2*h/Q
    if side==-1:
        kx,kw=real_axis(cap,nk,kind)
    elif side==1:
        kx,kw=real_axis(np.sqrt(4-4*b/3),nk,kind)
    elif side==2:
        kx,kw=evanescent_axis(cap,nk)
    else:raise ValueError
    rate=np.zeros(2)
    for j in range(0,len(kx),240):
        r=kx[j:j+240,None]
        wr=kw[j:j+240,None]
        if side==-1:
            # k0=w u, p_z=sqrt(q^2-w^2+w^2 u^2)
            S=r*r+u*u+b
            z=np.sqrt(2*r*r/(S+np.sqrt(S*S-4.*u*u*r*r)))
            x=(z-1.)*Q
            w=z*Q
            q=M-w
            k0=w*u
            p=np.sqrt(k0*k0-2*M*x)
            s2=w*w*(1.-u*u)
            jac=Q*r/(z*(u*u+b/(1.-z*z)**2))
            measure=q*w/p
        else:
            # Above line center x/Q=t. Use real K for R>0 and real kappa
            # for R<0. Both directions of integration use the absolute slope.
            t,Fp=upper_solve(r*r*(1 if side==1 else -1),u,b)
            x=Q*t
            w=Q+x
            q=Q-x
            p=q*u
            s2=q*q*(1-u*u)
            k0=np.sqrt(p*p+2*M*x)
            jac=2*Q*r/Fp
            measure=q*q/k0
        d=inv(x,w,Q,a,om)
        ch=channels(w,q,d,h,k0,p,s2)
        wt=wr*uw*jac*measure*w*w/(abs(d)**2)
        rate+=np.array([np.sum(wt*part) for part in ch])
    return rate*(B1*h*L/(4*PI))

def flux(nang,nk,cap,h=AL,a=A,om=0.,kind=2):
    vals=np.array([one_side(side,nang,nk,cap,h,a,om,kind) for side in [-1,1,2]])
    print('angle order',nang,'phase order',nk,'cap',cap,'control',om,
          'lower, upper, evanescent',vals.sum(axis=1),'escaped',vals.sum(),flush=True)
    return vals

def cut_width(cap,h=AL):
    # At w<Q the missing frequencies have |x|/Q <= b/(2(cap^2-1)).
    # At w>Q use k0^2>=0 and |K|/Q>cap; solve b z^2/(z^2-1)>cap^2.
    b=2*h/Q
    return Q*max(b/(2*(cap**2-1)),1./np.sqrt(1.-b/cap**2)-1.)

def vacuum(h=AL,a=A,om=0.,n=44):
    # Integrate both independent faces and polarizations analytically at
    # zero feedback, using finite L. Width regularization on the real axis.
    def primitive(z):
        return .5*np.sinc(z/np.pi)**2+np.sinc(2*z/np.pi)-sici(2*z)[1]
    pos=np.geomspace(a*1e-16,Q,225)
    if om:
        grid=om+np.r_[-pos,pos,0.]
        pos=np.unique(np.r_[pos,grid[(grid>0)&(grid<Q)]])
    v,wgt=unit(n)
    dx=np.diff(pos)[:,None]
    total=0.
    for sign in [-1,1]:
        x=sign*(pos[:-1,None]+dx*v)
        d=inv(x,x+Q,Q,a,om)
        f=(Q-x)*(Q+x)**2*(primitive(abs(x)*L)-primitive(Q*L))/(abs(d)**2)
        total+=np.sum(dx*wgt*f)
    return total*B2*h*L/(4*PI)

if __name__=='__main__':
    print('vac rates',vacuum(),vacuum(om=C),flush=True)
    for n,k,cap in [(48,8,5),(96,13,5),(144,18,7),(208,24,9)]:
        f=flux(n,k,cap)
        print(f,flush=True)
