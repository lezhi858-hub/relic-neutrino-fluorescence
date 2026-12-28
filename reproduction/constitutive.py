"""Independent full-frequency Maxwell checks of the M1 response.
The H input implements HZ (26) and n^2=1+chi. A second B input
keeps the same bare line but changes the self field, hence the dispersion.
Only one is a match to that displayed n^2. Both are model tests.
"""
import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
from reference import M, A, ETA, Q, D0, B3, HC, table

OC=D0*.02

def lin(x,a,b,O,sgn):
    # sgn=+1 for a retarded auxiliary coherence, -1 for the printed sign.
    return 1j/(a-1j*x+O*O/(b-1j*sgn*x))

def local_test():
    mp.mp.dps=55
    alpha=mp.mpf(2*ETA/16.)
    a=mp.mpf(A)
    b=a/1000
    O=mp.mpf(OC)
    o=mp.mpf('.010')
    m=mp.mpf('.05')
    def get(s):
        N=lambda t:mp.sqrt(1+alpha*lin(t,a,b,O,s))
        f=lambda t:mp.re(N(t))*(o+t)+(o+t)-m
        x=mp.findroot(f,(s*mp.mpf("1.5e-11"),s*mp.mpf("2.5e-11")))
        assert abs(f(x))<mp.mpf("1e-37")
        n=N(x)
        ng=mp.re(n+(o+x)*mp.diff(N,x))
        att=2*(o+x)*mp.im(n)
        length=10*HC/att
        ratio=abs(lin(x,a,b,O,s))**2*(a*a+x*x)
        return list(map(float,[x*1.e12,mp.re(n),ng,1/ng,length,mp.exp(-1/length),ratio]))
    upper=(mp.sqrt((a+b)**2+4*O*O)-(a-b))/2
    print('HZ Eq.(27) x pole upper imaginary part %.12g eV'%upper)
    rows=[]
    for s in [1,-1]:
        row=get(s)
        print("Sign %d, detuning peV, n, ng, 1/ng, length mm, exp(-1mm/L), local bright intensity ratio"%s,row)
        rows.append([s]+row)
    table('eit_local','sign shift_peV Re_n group_index inverse_group_index length_mm attenuation_factor intensity_over_bare',rows)
    assert upper>0 and rows[0][3]>0 and rows[1][3]<0
    return rows

def susceptibility(z,o,h,a,b,O,rawB,T):
    # The first term is the bare inverse oscillator response. rawB=True
    # uses direct induction feedback. rawB=False uses magnetic field H.
    d=((o-z)*(o+z)-2j*a*z)/(2*o)
    if O:
        d-=O*O/(((o-z)*(o+z)-2j*b*z)/(2*o))
    d+=h*(1-int(rawB))
    if T:
        q=M-z
        return (q*q-z*z)/(d*(q*q-z*z)-h*q*q)
    return 1/d

def summation(o,h,O,rawB,T):
    """Sum all real lossless intersections directly, without a pencil.
    Monotonicity on positive subintervals guarantees one root at most,
    between the isolated poles of the scalar inverse.
    """
    with mp.workdps(65):
        m=mp.mpf(M)
        o,h,O=map(mp.mpf,[o,h,O])
        def inv(z):
            r=(o-z)*(o+z)/(2*o)
            val=r-(O*O/r if O else 0)+h*(1-int(rawB))
            if T:val-=h*(m-z)**2/(m*(m-2*z))
            return val
        poles=sorted(set([0,m]+([o] if O else [])+([m/2] if T else [])))
        out=[]
        def bisect(a,b):
            fa=inv(a)
            if fa*inv(b)>0:return None
            for _ in range(190):
                c=(a+b)/2
                if fa*inv(c)>0:a=c
                else:b=c
            return (a+b)/2
        for L,R in zip(poles[:-1],poles[1:]):
            y=bisect(L+mp.mpf('1e-40'),R-mp.mpf('1e-40'))
            if y is None:continue
            residue=-1/mp.diff(inv,y)
            assert residue>0
            out.append([y,residue])
        assert len(out)==len(poles)-1
        return float(sum(w for x,w in out)),float(sum(w*(m-x)**2 for x,w in out)),out

def integral(o,h,O,rawB,T,a,height,n=190):
    """Upper-half-plane deformed integral: normalized force spectrum.
    Used only for the passive model. For zero damping compare with a
    separate high-precision sum over real intersections.
    """
    t,gw=leggauss(n)
    z=M*((1+t)/2+1j*height*(1-t*t))
    dz=M*(.5-2j*height*t)
    F=susceptibility(z,o,h,a,a/1000,O,rawB,T)
    return np.imag(np.array([np.dot(gw,F*dz),np.dot(gw,(M-z)**2*F*dz)]))/np.pi

def run():
    local_test()
    rows=[]
    modes=[]
    for o,h in [(Q,2*ETA),(.01,2*ETA/16)]:
        for useB in [False,True]:
            for O in [0.,OC]:
                mat=np.array([[o**2-2*int(useB)*o*h,2*o*O],[2*o*O,o**2]])
                eig,X=np.linalg.eigh(mat)
                assert eig.min()>0
                area_ref=o*np.dot(X[0]**2,1./np.sqrt(eig))
                angular=0.
                for T,frac in [(True,2/3),(False,1/3)]:
                    w,I,pairs=summation(o,h,O,useB,T)
                    for i,(e,strength) in enumerate(pairs):
                        modes.append([o,h,O,int(useB),int(T),i,float(e),float(strength)])
                    lossless=integral(o,h,O,useB,T,0.,.32)
                    err=np.max(abs(lossless/[w,I]-1))
                    a1=integral(o,h,O,useB,T,A,.23,n=210)
                    a2=integral(o,h,O,useB,T,A,.57,n=260)
                    diff=np.max(abs(a1/a2-1))
                    assert err<5.e-11 and diff<5.e-11
                    assert max(w,a1[0])<area_ref+1.e-9
                    angular+=frac*B3*a2[1]
                    rows.append([o,h,O,int(useB),int(T),area_ref,w,I,*a2,err,diff])
                print("Scalar Maxwell  S=3, line %.3g, rawB=%d, control %.4g, p=0 inclusive %.12g /yr"%(
                    o,useB,O,angular))
    print("Max primitive relative discrepancies: lossless vs modes %.3g; finite widths two paths %.3g"%(
        max(z[-2] for z in rows),max(z[-1] for z in rows)))
    table("susceptibility","w0 alpha control rawB T bound_area pole_area pole_I finite_area finite_I pole_error contour_error",rows)
    table("poles","w0 alpha control rawB T index omega weight",modes)
    return rows
if __name__=="__main__":
    run()
