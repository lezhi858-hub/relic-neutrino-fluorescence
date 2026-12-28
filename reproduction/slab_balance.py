"""Full spectral partition at o=m/2. Resolve light-line openings in angle."""
import numpy as np
from slab_all import PI,Q,M,A,C,AL,L,B1,B2,unit,direct,dark,contour,optical_test,table
from slab_flux import real_axis,cut_width,flux,vacuum

def trace_open(order=5,nw=144,cap=6.,height=.245,power=3,h=AL,a=A,om=0., extra=72):
    # At k0=0, rho=K/Q in the lossless guide. Grazing thresholds K L=j*pi.
    # c=2 sqrt(1-z)/(2-z), z=w_min/Q=rho/sqrt(rho^2+b).
    b=2*h/Q
    t,wt=unit(nw)
    u=t+1j*height*t*(1.-t)
    v=u**power
    wr=wt*power*u**(power-1)*(1.+1j*height*(1.-2*t))
    R,g=real_axis(cap,order,1)
    z=R/np.sqrt(R*R+b)
    c=2*np.sqrt(1.-z)/(2.-z)
    jac=(z/np.sqrt(1-z)/(2-z)**2)*(b/(R*R+b)**1.5)
    g=g*jac
    z0=cap/np.sqrt(cap**2+b)
    c0=2*np.sqrt(1-z0)/(2-z0)
    y,dy=unit(extra)
    c=np.r_[c,c0*y]
    g=np.r_[g,c0*dy]
    assert abs(g.sum()-1)<1.e-6
    val=np.zeros(2)
    for i in range(0,len(c),100):
        ci=c[i:i+100,None]
        s=np.sqrt(1.-ci**2)
        low=-Q*ci**2/(1+s)**2
        x=low+(Q-low)*v
        weights=(Q-low)*wr*g[i:i+100,None]
        Y=direct(ci,x,h=h,a=a,om=om)
        Yd=dark(ci,x,h=h,a=a,om=om)
        val+=np.array([np.sum(weights*(Q-x)**2*Y).imag,np.sum(weights*Yd).imag])
    return B1/PI*val

if __name__=='__main__':
    for n,nw,cap,hh,p in [(4,128,4.,.26,2),(6,182,6.,.22,3),(8,226,8.,.24,3)]:
        t=trace_open(n,nw,cap,hh,p)
        print('angular/threshold',n,nw,cap,t,t[0]-t[1],flush=True)
    for r in [6.,12.,18.]:
        width=cut_width(r)
        for n in [42,76]:
            v=contour(n,3*n,.26,lower=Q-width,upper=Q+width,region='all')
            print('residual',r,width,n,v,flush=True)
