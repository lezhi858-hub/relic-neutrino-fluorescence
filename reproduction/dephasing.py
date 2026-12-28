"""Monitor all outgoing photons when the bright linewidth is partly pure dephasing.
Projector dephasing preserves the excitation and its mode label. A local
site bath that changes momentum would require additional sectors.
"""
from math import pi,sqrt
import numpy as np
from numpy.polynomial.legendre import leggauss
import mpmath as mp
from reference import A,Q,ETA,W0,table
from same_port import point

def branching(g,delta,a,k,phi):
    d=a-phi
    w=g*g*(a+k)/((a+k)**2+delta**2)
    return k*w/(d*k+(d+k)*w)

def analytic(x,g,a,k,phi):
    # x=q-Q, so omega_v-omega=x and omega_c-omega=2x.
    z=(x-1j*a)*(2*x-1j*k)-g*g
    den=pi*abs(z)**2
    v=(4*x*x+k*k)/den
    coh=k*g*g/den
    p=branching(g,x,a,k,phi)
    return np.array([coh,coh+p*phi*v,coh+a*v,p])

def supermatrix(H,jumps):
    I=np.eye(len(H))
    S=-1j*(np.kron(I,H)-np.kron(H.T,I))
    for J in jumps:
        K=J.conj().T@J
        S+=np.kron(J.conj(),J)-(np.kron(I,K)+np.kron(K.T,I))/2.
    return S

def liouville(x,g,a,k,phi):
    # Independent order-by-order solution of the steady three-state
    # Lindblad equation in vec(rho) with its trace in row zero.
    H=np.array([[0.,0.,0.],[0.,x,g],[0.,g,2*x]])
    F=np.zeros_like(H)
    F[0,1]=F[1,0]=-1.
    J=[np.zeros_like(F) for _ in range(3)]
    J[0][0,1]=sqrt(2*(a-phi))
    J[1][0,2]=sqrt(2*k)
    J[2][1,1]=sqrt(2*phi)
    V=supermatrix(F,[])
    S=supermatrix(H,J)
    rho0=np.eye(9)[:,0]
    S[0,:]=np.eye(3).reshape(9)
    def response(vec):
        rhs=-V@vec
        rhs[0]=0.
        return np.linalg.solve(S,rhs)
    R=response(rho0)
    T=response(R)
    # Starting excited with no source, integrate the excited block to infinity.
    ids=[4,5,7,8]
    X=np.linalg.solve(-S[np.ix_(ids,ids)],[1.,0.,0.,0.])
    return np.real([k*abs(R[2])**2/pi,k*T[8]/pi,
                  (k*T[8]+(a-phi)*T[4])/pi,2*k*X[3]])

def validate():
    rng=np.random.default_rng(475132)
    err=np.zeros(4)
    for j in range(240):
        a,k,g=10**rng.uniform(-.7,.7,3)
        x=rng.uniform(-3.,3.)
        phi=a*([0.,1.,rng.random()][j%3])
        b=analytic(x,g,a,k,phi)
        ref=liouville(x,g,a,k,phi)
        err=np.maximum(err,abs(ref/b-1))
        assert b[0]<=b[1]*(1+1.e-13) and b[1]<=b[2]*(1+1.e-13)
    print('240 steady Liouvillian and relaxation tests: relative errors',err)
    assert err.max()<2.e-10
    return err

def extra(eta,a,k,Q0,frac):
    # Extra contribution after the first dephasing jump. Integrate the
    # degree-six real rational function by conjugate pairs. Normalize by Q0^2.
    h,a,k,w,f=map(mp.mpf,[eta,a,k,Q0,frac])
    b=a*(1-f)
    if f==0:return mp.mpf(0)
    if f==1:return point(h,a,k,w)[1]
    # D = 2 x^2-(h+i(2a+k))x-h w-a k .
    # P = k h (w+x)(a+k)/[b k ((a+k)^2+x^2)+(b+k)h(w+x)(a+k)].
    v=h+mp.j*(2*a+k)
    D=lambda x,c:2*x*x-c*x-h*w-a*k
    s=mp.sqrt(v*v+8*(h*w+a*k))
    z=[(v-s)/4,(v+s)/4]
    B=b*k
    J=(b+k)*h*(a+k)
    C0=B*(a+k)**2+J*w
    t=mp.sqrt(J**2-4*B*C0)
    r=[(-J+t)/(2*B),(-J-t)/(2*B)]
    allpoles=z+[mp.conj(y) for y in z]+r
    ans=0
    for j,x in enumerate(allpoles):
        num=(w+x)**3*(4*x*x+k*k)*a*f*k*h*(a+k)/(w*w)
        den=4*B*mp.fprod([x-y for m,y in enumerate(allpoles) if m!=j])
        # Both real roots (if present) lie outside the physical interval.
        ans+=num/den*(mp.log(w-x)-mp.log(-w-x))
    assert abs(mp.im(ans))<mp.mpf('1e-33')
    return mp.re(ans)/mp.pi

def integrated(n=22,digits=64):
    rows=[]
    with mp.workdps(digits):
        u,wt=leggauss(n)
        for ratio in [.01,1.,1e3]:
            k=ratio*A
            for f in [0.,.25,.5,.75,.9,1.]:
                out=np.zeros(3)
                for mu,weight in zip((u+1.)/2,wt/2):
                    eta=ETA*(1+mu*mu)/2
                    T,M=point(eta,A,k,Q)
                    P=extra(eta,A,k,Q,f)
                    out+=weight*W0*np.array([T,T+P,T+M],float)
                assert out[0]<=out[1]*(1+1.e-12) and out[1]<=out[2]*(1+1.e-12)
                rows.append([ratio,f,*out])
    return np.array(rows)

def run():
    validate()
    # Cross-check the primitive at moderate coupling where ordinary
    # real-axis quadrature can resolve all of the features.
    err=0.
    with mp.workdps(65):
        for d in [.005,.07,.4]:
            for a,k,f in [(.1,.2,.7),(.06,.08,.3),(.13,.1,.92)]:
                def fun(x):
                    g2=d*(1+x)
                    p=branching(mp.sqrt(g2),x,a,k,a*f)
                    return (1+x)**2*(4*x*x+k*k)*a*f*p/(mp.pi*abs((x-1j*a)*(2*x-1j*k)-g2)**2)
                x=mp.quad(fun,[-1,-.3,0,.3,1])
                err=max(err,float(abs(extra(d,a,k,1,f)/x-1)))
    print('Extra channel primitive vs real axis:',err)
    assert err<1.e-12
    y=integrated(18,65)
    x=integrated(28,84)
    delta=np.max(np.abs(y[:,2:]/x[:,2:]-1))
    assert delta<1.e-11
    print('Physical dephasing scan: precision change',delta,'at k=a',x[6:12])
    table("dephasing","k_over_a pure_fraction coherent_photons all_photons inclusive",x)
if __name__=='__main__':run()
