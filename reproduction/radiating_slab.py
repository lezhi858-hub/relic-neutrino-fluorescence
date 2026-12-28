"""Open slab, physical HZ densities and thickness, transverse normal channel.
Normalized per dOmega_daughter/(4 pi), two equal transverse spin oscillators.
Both vacuum half-spaces are open and there is no optical port fit. This is a
directional model, not an angle integral for the 20 x 20 cm finite plate.
"""
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from reference import Q,M,A,ETA,HC,D0,B2,table
C=D0*.02
L=.1/HC

@lru_cache(maxsize=40)
def nodes(n):return roots_legendre(n)

def mean_exp(z):
    z=1j*np.asanyarray(z)
    return np.expm1(z)/np.where(z!=0,z,1)+(z==0)

def indices(x,o,h,om):
    # Use detuning as the integration coordinate, retaining small widths.
    w=o+x
    q=(M-o)-x
    dinv=-x*(2*o+x)/(2*o)-1j*w*A/o
    if om:dinv=dinv-om**2/(-x*(2*o+x)/(2*o)-1j*w*(A/1000)/o)
    n=np.sqrt(1+h/dinv)
    k=w*n
    r=(n-1)/(n+1)
    return w,q,dinv,n,k,r

def scattering(x,o,h,om,length=L):
    # Reciprocity. Incoming scattering waves of amplitude H=1 from each side.
    w,q,d,n,k,r=indices(x,o,h,om)
    rp=r*np.exp(1j*k*length)
    U=mean_exp((q+k)*length)
    W=np.exp(1j*q*length)*mean_exp((k-q)*length)
    fac=.5j*w*length*np.sqrt(h)/d*2./(1.+n)/(1-rp*rp)
    left=fac*(U+rp*W)
    right=fac*(W+rp*U)
    return left,right

def direct(x,o,h,om,length=L):
    # Driven Helmholtz solution in outgoing boundary conditions. Right-moving
    # amplitudes at the far face are referred to the source phase there.
    w,q,d,n,k,r=indices(x,o,h,om)
    delta=M*((M-2*o)-2*x)
    cp=w*w*np.sqrt(h)/(d*delta-h*w*w)
    a1=-(q+w)/(w*(1+n))*cp
    a2=(q-w)/(w*(1+n))*cp
    U=(k+q)*length
    V=(k-q)*length
    rp=r*np.exp(1j*U)
    rm=r*np.exp(1j*V)
    den=1-rp*rm
    a=(a1+rp*a2)/den
    b=(a2+rm*a1)/den
    gt=delta/(d*delta-h*w*w)
    sa=np.sqrt(h)/d*a
    sb=np.sqrt(h)/d*b
    G=gt+sa*mean_exp(V)+sb*mean_exp(U)
    return G,cp+a+b*np.exp(1j*U),cp+b+a*np.exp(1j*V),gt,sa,sb

def balance(x,o,h,om):
    # Use the volume norm of the three-wave solution of the driven equation.
    w,q,d,n,k,r=indices(x,o,h,om)
    E=mean_exp
    G,l,t,g,a,b=direct(x,o,h,om)
    phase=np.exp(-1j*q*L)
    c=a*E((k-q)*L)+b*E((k+q)*L)
    vol=abs(g)**2+np.real(E(2j*k.imag*L))*(abs(a)**2+abs(b)**2)
    vol+=2*np.real(np.conj(g)*c+
            a*np.conj(b)*phase*np.exp(-k.imag*L)*np.sinc(k.real*L/np.pi))
    rad=(abs(l)**2+abs(t)**2)/(w*L)
    u,v=scattering(x,o,h,om)
    scale=np.hypot(abs(u),abs(v))
    err=np.hypot(abs(u-l),abs(v*phase-t))/scale
    return np.max(abs(rad-d.imag*vol-G.imag)/np.maximum(abs(G.imag),1.e-17)),np.max(err)

def contour(o,h,om,lower,upper,order=320,height=.25):
    # Incident source and its dual carry analytic opposite phases.
    t,g=nodes(order)
    hw=(upper-lower)/2.
    x=(upper+lower)/2+hw*(t+1j*height*(1-t*t))
    dx=hw*(1.-2j*height*t)
    G=direct(x,o,h,om)[0]
    return np.imag(np.dot(g,dx*(M-o-x)**2*G))/np.pi

def breaks(o,h,om,lo,hi,refine=1):
    # Generate intervals that resolve the oscillatory propagation phase
    # wherever appreciable amplitude survives across the whole slab.
    xx=np.geomspace(A/1.e4,M,1150*refine)
    arr=np.unique(np.r_[-xx,0.,xx])
    if om:
        # The *no feedback* baseline has two absorption lines separated by
        # 2 Omega. They are much narrower than the first logarithmic grid.
        edge=np.r_[0.,np.geomspace(.025*A,20*A,28*refine)]
        arr=np.unique(np.r_[arr,om-edge,om+edge,-om-edge,-om+edge])
    x=arr[(arr>lo)&(arr<hi)]
    x=np.r_[lo,x,hi]
    k=indices(x,o,h,om)[4]
    valid=np.minimum(k.imag[:-1],k.imag[1:])*L<30.
    count=np.maximum(1,np.ceil(np.where(valid,abs(np.diff(k))*L,0.)*(1.2*refine))).astype(int)
    y=np.arange(count.sum())
    b=np.repeat(np.arange(len(count)),count)
    t=(y-(np.cumsum(count)-count)[b])/count[b]
    return np.r_[x[b]+np.diff(x)[b]*t,hi]

def real(o,h,om,lo,hi,n=36,refine=1):
    # Positive flux. No cancellation of large forward and reverse rates.
    arr=breaks(o,h,om,lo,hi,refine)
    t,wt=nodes(n)
    sums=np.zeros(3)
    for seg in range(0,len(arr)-1,512):
        ys=arr[seg:seg+513]
        hw=np.diff(ys)[:,None]/2.
        x=(ys[:-1,None]+hw)+hw*t
        w,q,d,N,k,r=indices(x,o,h,om)
        left,right=scattering(x,o,h,om)
        # The vacuum-only coherent contribution omits all feedback paths.
        vac=(np.sinc(((M-2*o)-2*x)*L/(2*np.pi))**2+np.sinc(M*L/(2*np.pi))**2)
        common=wt*hw*q*q/(np.pi*w*L)
        sums+=np.array([np.sum(common*abs(left)**2),np.sum(common*abs(right)**2),
                         np.sum(common*(w*L/2)**2*h*vac/abs(d)**2)])
    return sums,len(arr)-1

def run():
    rows=[]
    for o,h,om,lo,hi in [(Q,2*ETA,0.,-Q,Q),(Q,2*ETA,C,-Q,Q),
                      (.01,2*ETA/16,C,-6.e-11,6.e-11),(.01,2*ETA/16,C,-.01,.04)]:
        f1=contour(o,h,om,lo,hi,order=500,height=.44)
        f2=contour(o,h,om,lo,hi,order=850,height=.65)
        err=abs(f2/f1-1.)
        xc=np.r_[-np.geomspace(A/50,.8*abs(lo),1001),np.geomspace(A/50,.8*hi,1001)]
        ec,es=balance(xc,o,h,om)
        print("Normal incidence: o %.4g Omega %.5g band [%g,%g]"%(o,om,lo,hi))
        print("  Contour incl",f1*B2,f2*B2,"rel",err,"balance",ec,"reciprocity",es)
        z1,n1=real(o,h,om,lo,hi,n=24)
        z2,n2=real(o,h,om,lo,hi,n=40,refine=2)
        changes=np.abs(z2/z1-1.)
        print('  left, right, no-feedback [yr^-1 per normalized angle]',z2*B2,'photon fraction',z2[:2].sum()/f2)
        print('  relative changes',changes,'intervals',n1,n2)
        assert max(err,ec,es)<5.e-6
        assert max(changes)<5.e-6
        assert np.min(z2)>0 and z2[:2].sum()<=f2*(1+2.e-8)
        rows.append([o,h,om,lo,hi,f2*B2,*(z2*B2),sum(z2[:2])/f2,err,ec,es,max(changes),n2])
    table("slab","energy alpha control low_shift high_shift inclusive back_flux forward_flux no_feedback escape_fraction contour_rel balance_rel reciprocal_rel flux_refine_rel subdivisions",rows)
    return rows
if __name__=="__main__":run()
