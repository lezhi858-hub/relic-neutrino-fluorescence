"""Four-dimensional inclusive neutrino conversion integral for moving parents.
The magnetic response is evaluated on the physical path q+omega=E+p*z.
Only the inclusive loss spectrum can be integrated this way. Squared far
fields must be integrated on the real axis.
"""
import numpy as np
from scipy.special import zeta
from slab_all import Q,M,AL,PI,C,unit,direct,table,contour
from reference import TEMP,B1,B3

def thermal(nx,nz,nc,nt,height,om=0.,temp=TEMP,h=AL,extent=55.,power=2):
    X,W=unit(nx)
    x=extent*X
    f=extent*W*x*x/(np.exp(x)+1)/(1.5*zeta(3))
    # Handling the p=0 test as a single rest direction.
    if not temp:
        x,f=[0.],[1.]
    z,wz=unit(nz)
    z=(2*z-1.)[:,None,None]
    c,wc=unit(nc)
    c=c[None,:,None]
    t,wt=unit(nt)
    v=t+1j*height*t*(1-t)
    weight=wz[:,None,None]*wc[None,:,None]*wt*power*v**(power-1)*(1+1j*height*(1-2*t))
    out=[]
    for y,fw in zip(x,f):
        p=temp*y
        E=np.hypot(M,p)
        u=E+p*z
        end=E-p*(1-z)/2
        w=end*v**power
        q=u-w
        r=E-w
        # xi = qhat.phat. Cancel the apparent singularity at q=0.
        h1=q*z+.5*p*(1-z*z)
        mix=p*h1*h1/q
        T=q*(r+h1)-mix
        L=q*(r-p-h1)+2*mix
        yt,yl=direct(c,w-Q,h=h,om=om,u=u,polarized=True)
        fac=fw*(1+p/E)*weight*end
        out.append([np.sum(fac*T*yt).imag,np.sum(fac*L*yl).imag])
    return B1*np.sum(out,axis=0)/PI,sum(f)

def run():
    ref=contour(36,135,.28,region='all')[0]
    t0,_=thermal(1,4,44,160,.28,temp=0.)
    print('p=0 limit',t0,t0.sum()/ref-1,flush=True)
    assert abs(t0.sum()/ref-1)<1.e-9
    rows=[]
    for om in [0.,C]:
        for nx,nz,nc,nt,h,power,extent in [(32,10,26,96,.23,2,50.),
            (44,14,38,128,.28,2,55.),(54,16,50,156,.22,3,60.)]:
            e,wt=thermal(nx,nz,nc,nt,h,om=om,extent=extent,power=power)
            rows.append([om,nx,nz,nc,nt,h,power,extent,wt,*e,e.sum(),e.sum()/ref])
            print('thermal slab',rows[-1],flush=True)
        assert abs(rows[-1][-1]/rows[-2][-1]-1)<1.e-7
        assert abs(rows[-1][8]-1.)<1.e-9
    table('thermal_slab','control np nz nc nt height power FDmax norm trans long inclusive relative_to_rest',rows)
if __name__=='__main__':run()
