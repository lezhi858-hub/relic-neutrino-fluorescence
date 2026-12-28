"""Angularly integrated slab in the stationary isotropic magnetic model.
Harmonic convention exp(-i w t). Rest neutrino, massless daughter, both faces.
No photon linewidth is assigned. All variables are in eV units.
"""
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from reference import Q,M,A,HC,B1,B2,B3,ETA,table
from radiating_slab import C,L,mean_exp
from oblique import channels
PI=np.pi
AL=2*ETA

@lru_cache(maxsize=64)
def unit(n):
    v,g=roots_legendre(n)
    return (v+1)/2,g/2
def axis(u,v):
    return np.broadcast_arrays(u,v)
def sqrtout(z):
    s=np.sqrt(z+0j)
    return np.where(s.imag<0,-s,s)
def inv(x,w,o,a,om):
    t=-x*(2*o+x)/(2*o)
    d=t-1j*a*w/o
    if om:
        d=d-om**2/(t-1j*(a/1000)*w/o)
    return d
def direct(c,x,o=Q,h=AL,a=A,om=0.,length=L,details=False,u=M,polarized=False,polar_flux=False):
    """Tangential boundary matching for three independent unit spin sources.
    The incoming spin basis (y,t,n) is orthonormal, n=(sin,0,c), t=(-c,0,sin).
    The analytic opposite phase is already included at the right face.
    """
    c,x=axis(c,x)
    s=np.sqrt((1-c)*(1+c))
    w=o+x
    q=u-o-x
    p=q*c
    bt=q*s
    d=inv(x,w,o,a,om)
    mu=(d+h)/d
    k0=sqrtout((w-bt)*(w+bt))
    k=sqrtout(k0*k0+h*w*w/d)
    tm=k-p
    tp=k+p
    P=np.exp(1j*length*tp)
    N=np.exp(1j*length*tm)
    m1=mean_exp(length*tm)
    m2=mean_exp(length*tp)
    den=d*u*(u-2*o-2*x)-h*w*w
    gt=u*(u-2*o-2*x)/den
    gl=1/(d+h)
    ht=np.sqrt(h)*w*w/den
    hl=-np.sqrt(h)*gl
    def match(b1,b2,b):
        r=(k-b)/(k+b)
        norm=(k+b)*(1-r*r*P*N)
        return (b1+r*P*b2)/norm,(b2+r*N*b1)/norm
    def channel(v,g,b1,b2,b,z1,z2):
        f1,f2=match(b1,b2,b)
        f1s=z1*f1*np.sqrt(h)/d
        f2s=z2*f2*np.sqrt(h)/d
        z=g+f1s*m1+f2s*m2
        left=v+f1+f2*P
        right=v+f2+f1*N
        return z,left,right,f1,f2
    # H_y source and E_y waves from transverse and longitudinal sources
    z0=channel(ht,gt,-(p+k0)*ht,(p-k0)*ht,k0,1.,1.)
    v=q*ht/w
    z1=channel(v,gt,mu*(-w*c*ht-k0*v),mu*(w*c*ht-k0*v),mu*k0,
               (c*k+s*bt)/(w*mu),(-c*k+s*bt)/(w*mu))
    z2=channel(0.,gl,mu*w*s*hl,-mu*w*s*hl,mu*k0,
               (-s*k+c*bt)/(w*mu),(s*k+c*bt)/(w*mu))
    if polar_flux:
        power=lambda z:k0.real*(abs(z[1])**2+abs(z[2])**2)/(length*w**2)
        return power(z0)+power(z1),power(z2)
    if polarized:
        return z0[0]+z1[0],z2[0]
    Y=z0[0]+z1[0]+z2[0]
    if not details:return Y
    # Real frequencies only. Independent positive volume norm of all waves.
    assert not np.iscomplexobj(x)
    wabs=0.
    flux=0.
    for j,z in enumerate((z0,z1,z2)):
        Z,left,right,f1,f2=z
        flux+=k0.real*(abs(left)**2+abs(right)**2)/(length*w**2)
        # Integrate |s|^2 over the thickness, including all interference.
        ga=gt if j!=2 else gl
        u,v=f1*np.sqrt(h)/d,f2*np.sqrt(h)/d
        R=mean_exp(2j*k.imag*length).real
        T=np.sinc(k.real*length/PI)*np.exp(-1j*p*length-k.imag*length)
        l0=1. if j==0 else (abs(k)**2+bt**2)/abs(w*mu)**2
        l1=1. if j==0 else (bt**2-abs(k)**2)/abs(w*mu)**2
        wabs+=-d.imag*(abs(ga)**2+2*np.real(ga.conj()*(Z-ga))+
               l0*R*(abs(u)**2+abs(v)**2)+2*l1*np.real(u*v.conj()*T))
    return Y,flux,wabs

def dark(c,x,o=Q,h=AL,a=A,om=0.,length=L):
    """q^2 G_L times projection onto gradients of Dirichlet scalars.
    A real projection on the axis, analytically continued on shallow paths.
    """
    c,x=axis(c,x)
    s=np.sqrt(1.-c*c)
    q=M-o-x
    w=o+x
    d=inv(x,w,o,a,om)
    z=q*s*length
    t=q*c*length
    sph=np.sinh(z)/np.where(z==0,1.,z)+(z==0)
    rem=4*(np.sinh(z/2)**2+np.sin(t/2)**2)/(length**2*sph)
    return (q*q-rem)/(d+h)

def reciprocal(c,x,o=Q,h=AL,a=A,om=0.,length=L):
    """Sum of reciprocally generated intensities, divided by pi only later."""
    assert length==L
    c,x=axis(c,x)
    w=o+x
    q=M-o-x
    p=q*c
    bt2=(1.-c*c)*q*q
    K=(w*w-bt2)
    assert np.min(K)>0
    k0=np.sqrt(K)
    d=inv(x,w,o,a,om)
    v=channels(w,q,d,h,k0,p,bt2)
    return w*w*h*L/(4*k0*abs(d)**2)*(v[0]+v[1])

def contour(nc=64,nw=140,height=.24,o=Q,h=AL,a=A,om=0.,length=L,
            region='open',lower=0.,upper=M):
    """Integrate trace and independent longitudinal projection.
    Smooth change of variable for the vacuum light-line threshold.
    The dark part is evaluated using a shallow contour for numerical stability.
    """
    t,g=unit(nw)
    nodes,weights=unit(nc)
    # c=cos(theta). Split off both endpoints, & threshold if applicable.
    edges=[0.,.018,.075,.25,.60,.90,.985,.998,.9999,1.]
    for w in [lower,upper,o]:
        if 0<w<Q:
            c0=np.sqrt(1-(w/(M-w))**2)
            edges.append(c0)
    edges=sorted(set(edges))
    val=np.zeros(2)
    for C1,C2 in zip(edges[:-1],edges[1:]):
        c=(C1+nodes*(C2-C1))[:,None]
        s=np.sqrt((1.-c)*(1.+c))
        left=M*s/(1+s) if region=='open' else 0*c
        l=np.maximum(lower,left)
        if np.min(l)>=upper: continue
        width=np.maximum(upper-l,0)
        near=l-o
        # A parabolic departure from the real endpoint resolves the root cut.
        u=t+1j*height*t*(1.-t)
        x=near+width*u*u
        dx=2*width*u*(1.+1j*height*(1.-2*t))
        Y=direct(c,x,o,h,a,om,length)
        Yd=dark(c,x,o,h,a,om,length)
        v=(C2-C1)*weights[:,None]*g*dx
        val+=np.array([np.sum(v*(M-o-x)**2*Y).imag,np.sum(v*Yd).imag])
    return val*B1/PI

def optical_test():
    rng=np.random.default_rng(76027)
    out=[]
    for o,h,om in [(Q,AL,0.),(Q,AL,C),(.01,AL/16,C)]:
        for a in [A,5.e-6]:
            u=rng.uniform(.0003,.9997,812)
            z=rng.uniform(-o+.0001,M-o-.0001,len(u))
            near=10**rng.uniform(-12.,-4.,len(u))*rng.choice([-1.,1.],len(u))
            z[::2]=near[::2]
            w=z+o
            q=M-w
            red=((w/q)**2>1-u*u)
            u[~red]=np.sqrt(1-(u[~red]*w[~red]/q[~red])**2)
            # Include additional evanescent and propagating tests.
            c=np.r_[u,rng.uniform(.0001,.9999,len(u))]
            x=np.r_[z,z]
            allowed=(x+o)**2>(1-c*c)*(M-o-x)**2
            v,f,t=direct(c,x,o,h,a,om,details=True)
            expected=reciprocal(c[allowed],x[allowed],o,h,a,om)
            d0=np.max(abs(expected-f[allowed])/np.maximum(expected,1.e-18))
            d1=np.max(abs(f+t-v.imag)/np.maximum(v.imag,1.e-16))
            dx=dark(c,x,o,h,a,om)
            test=np.max(((dx.imag/(M-o-x)**2)-t)/np.maximum(t+f,1.e-18))
            print("reciprocity, balance and dark excess",o,om,a,d0,d1,test,flush=True)
            out.append([o,h,a,om,len(c),int(allowed.sum()),d0,d1,test])
    return out

if __name__=='__main__':
    optical_test()
    for h in [.14,.26,.32]:
        for reg in ['all','open']:
            r=contour(42,112,h,region=reg)
            print('angular',h,reg,r,r[0]-r[1],flush=True)
