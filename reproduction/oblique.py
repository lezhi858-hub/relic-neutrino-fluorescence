"""Escaping plane waves on both sides of a laterally infinite plate.
All directions, both polarizations, matched spin/isotropic medium. Restricted
to the indicated 120 peV wide band in a stationary passive oscillator model.
Observe that this is not the total rate in a driven sample.
"""
import numpy as np
from scipy.special import sici
from reference import Q,M,A,ETA,HC,D0,B1,B2,table
from radiating_slab import L,mean_exp,indices,nodes,scattering,C
HW=6.e-11

def channels(w,q,d,h,k0,p,s2):
    # w photon frequency, q=m-w, k0 exterior normal wave number,
    # p normal source momentum, s2 squared transverse momentum.
    mu=1.+h/d
    k=np.sqrt(k0*k0+w*w*h/d)
    phi=np.exp(1j*k*L)
    u=mean_exp((k+p)*L)
    v=np.exp(1j*p*L)*mean_exp((k-p)*L)
    def waves(a):
        t=2*a/(k+a)
        rp=phi*(k-a)/(k+a)
        c=t/(1-rp*rp)
        return (c*(u+rp*v),c*(v+rp*u),c*(u-rp*v),c*(v-rp*u))
    # H perpendicular to incidence plane.
    left,right,_,__=waves(k0)
    # E perpendicular.  Normalize to incident |H|=|E|=1 in vacuum.
    lz,rz,lx,rx=waves(mu*k0)
    den=abs(w*mu)**2
    return (abs(left)**2+abs(right)**2,
            ((abs(lx)**2+abs(rx)**2)*abs(k)**2+(abs(lz)**2+abs(rz)**2)*s2)/den)

def special_vac(t):
    # Integral_t^infty sinc^2(z) dz/z. Use series-safe sine and cosine ci.
    return .5*np.sinc(t/np.pi)**2+np.sinc(2*t/np.pi)-sici(2*t)[1]

def directed_test(o,h,om):
    x=np.linspace(-HW,HW,501)
    w,q,d,n,k,r=indices(x,o,h,om)
    y,z=channels(w,q,d,h,w,q,0.)
    u,v=scattering(x,o,h,om)
    t=(abs(u)**2+abs(v)**2)*4*abs(d)**2/(w*w*h*L**2)
    return max(np.max(abs(t/y-1.)),np.max(abs(t/z-1.)))

def integrate(o,h,om,level):
    # Trade the daughter polar angle for y. With k0^2-p^2=w^2-q^2,
    # z=(k0+p)/m=exp(-y),  |d cos(theta)|/k0=dy/q.
    # At fixed frequency the radiation cone maps to y in [0,Y].
    # Use a composite rule in u=y/Y to resolve both end faces and fringes.
    nb=48*level if o==Q else 12*level
    parts=np.linspace(0,1,nb+1)
    u,wu=nodes(18)
    u=(parts[:-1,None]+(u+1)/(2*nb)).ravel()
    wu=np.tile(wu/(2*nb),nb)
    result=np.zeros(4)
    for sign in (-1.,1.):
        # Propagation phase varies approximately linearly in sqrt(detuning)
        # on the EIT branch. Resolve both that phase and facet reflectivity.
        count=level*((90 if o==Q else 24) if sign==1 and om else 8)
        t,wt=nodes(24)
        s=(np.arange(count)[:,None]+(t+1)/2)/count
        x=sign*HW*s**2
        weights=wt[None,:]*HW*s/count
        for j in range(0,count,4):
            X=x[j:j+4].reshape(-1,1)
            dx=weights[j:j+4].reshape(-1,1)
            w,q,d,_,__,___=indices(X,o,h,om)
            # a0=(w-q)/m exactly, centered at possible threshold w=q.
            a0=(o-Q+X)/Q
            y=-.5*np.log(abs(a0))
            z=np.exp(-y*u)
            dy=y*wu
            k0=Q*(z+a0/z)
            p=Q*(z-a0/z)
            s2=Q**2*(1.-z*z)*(1.-(a0/z)**2)
            ch1,ch2=channels(w,q,d,h,k0,p,s2)
            common=dx*q*w*w*h*L/(4*np.pi*abs(d)**2)
            # Direct vacuum flux from both faces and an independent reduction
            # to an integral over normal momentum mismatch (Ci primitive).
            bare=np.sinc(Q*L*z/np.pi)**2+np.sinc(Q*L*a0/z/np.pi)**2
            baseline=special_vac(abs(a0)*Q*L)-special_vac(Q*L)
            result+=np.array([np.sum(common*dy*ch1),np.sum(common*dy*ch2),
                       np.sum(2*common*dy*bare),np.sum(2*common*baseline)])
    return result*B1

def run():
    rows=[]
    for o,h,om in [(0.01,2*ETA/16,C),(Q,2*ETA,0.),(Q,2*ETA,C)]:
        special=directed_test(o,h,om)
        # The 10 meV window contains sharp oblique etalon peaks.
        x=integrate(o,h,om,4 if o!=Q else 1)
        y=integrate(o,h,om,5 if o!=Q else 2)
        err=max(abs(x/y-1.))
        primitive=abs(y[2]/y[3]-1.)
        print("Stationary slab full-hemisphere escaped 60peV half-band, line %.3g, control %.5g"%(o,om))
        print("  To both faces [H_y,E_y,vacuum,independent vacuum] per yr",y)
        print("  Total",sum(y[:2]),"normal reference",special,"vs primitive",primitive,"refinement",err)
        assert special<1.e-9
        assert primitive<2.e-9
        assert err<5.e-6
        rows.append([o,h,om,HW,*y,sum(y[:2]),special,primitive,err])
    table("oblique","energy alpha control half_width H_polarization E_polarization no_feedback independent_vacuum total_escaped error_normal error_vacuum error_refine",rows)
    return rows
if __name__=="__main__":run()
