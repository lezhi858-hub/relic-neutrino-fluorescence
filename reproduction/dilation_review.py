"""Independent matrix tests of Theorem 2, including a singular tilt metric.
Two evaluations of the positive spectral integral:
  (1) spectral projectors or a matrix-log primitive on the physical axis;
  (2) a pointwise inequality and integral on the imaginary axis.
The proof for continuous space is in the referee report.
"""
import numpy as np
from numpy.linalg import solve,eigh,eigvalsh,norm
from scipy.integrate import quad_vec
from scipy.linalg import block_diag
from reference import table

def star(A):return A.conj().T
def re(A):return .5*(A+star(A))
def im(A):return (A-star(A))/(2j)
def ipow(X,beta):
    w,v=eigh(X)
    return re((v*w**beta)@star(v))

def pencil(H,D,n):
    """Eliminate only the zero-metric field components. After scaling,
    the matter coordinate maps are unchanged. D is chosen diagonal here."""
    keep=D>0.
    R=H[keep][:,keep].copy()
    if not keep.all():
        J=H[keep][:,~keep]
        R-=J@solve(H[~keep][:,~keep],star(J))
    w=np.sqrt(D[keep])
    return R/np.outer(w,w)

def integral(H,D,n,loss):
    J=pencil(H,D,n)
    U=np.eye(len(J))[:,:n]
    Y=np.eye(len(J))[:,n:2*n]
    if not loss:
        # Positive-axis pole weights, and the independent first-moment
        # identity on the second block via the absolute generator.
        d,V=eigh(J)
        W=star(V)@U
        p=d>0.
        assert min(abs(d))>1.e-10
        X=star(W[p])@(W[p]/d[p,None])
        O=star(Y)@J@U
        T=star(V)@Y
        Z=solve(O,star(T)@(T*abs(d[:,None])))
        X2=.5*Z@np.linalg.inv(O)
        assert norm(X-X2)<2.e-10
        return re(X)
    # Non-normal dissipative generator. At zero, P1 J^{-1} P1^* vanishes,
    # so the lower-cutoff log terms and upper i*pi terms cancel. Evaluate
    # Im(P1 log(-J) J^{-1} P1^*) / pi by a separate spectral decomposition.
    w,T=np.linalg.eig(J)
    assert w.imag.max()<-1.e-12
    A=(T[:n,:]*(np.log(-w)/w))@solve(T,U)
    assert norm(solve(J,U)[:n])<1.e-11
    return im(A)/np.pi

def imaginary(H,D,O):
    n=len(O)
    rhs=np.eye(len(H))[:,:n]
    metric=np.diag(D)
    W=O@O
    def value(t):
        Y=solve(H-1j*t*metric,rhs)[:n]
        return im(Y)/t
    err=0.
    for t in np.geomspace(1.e-4,1.e4,26):
        F=value(t)
        M=ipow(W+np.eye(n)*t*t,.5)
        err=max(err,eigvalsh(re(M@F@M))[-1]-1.,-eigvalsh(re(M@F@M))[0])
    # Integral( Im Y(it)/t, t=0..inf ) / pi = positive weighted spectral integral.
    X,error=quad_vec(value,0.,np.inf,epsabs=2.e-11,epsrel=5.e-12,norm='max')
    return X/np.pi,err,error

def run():
    rng=np.random.default_rng(442271)
    rows=[]
    def X(n,k):return (rng.normal(size=(n,k))+1j*rng.normal(size=(n,k)))/np.sqrt(n+k)
    for j in range(80):
        n=3+j%4
        k=5
        h=X(n,n)
        O=.22*np.eye(n)+star(h)@h
        y=X(n,n)
        damping=.05*np.eye(n)+.15*star(y)@y if j%2 else np.zeros((n,n))
        V=X(k,n)*10**rng.uniform(-.7,.55)
        if j==0:V*=0.
        M=re(X(k,k))+.3*np.eye(k)
        M[-2:,-2:]-=2*np.eye(2)
        H=np.block([[-1j*damping,O,star(V)],
                    [O,np.zeros((n,n+k))],
                    [V,np.zeros_like(V),M]])
        tilt=[0.,.8,.997,1.][(j//2)%4]
        D=np.r_[np.ones(2*n),1+np.array([tilt,tilt,0.,-tilt,-tilt])]
        pos=integral(H,D,n,bool(j%2))
        alt,ineq,quaderr=imaginary(H,D,O)
        change=norm(alt-pos)
        A=ipow(O,.5)
        eigen=eigvalsh(re(2*A@pos@A))
        assert eigen[-1]<1.+1.e-9 and eigen[0]>-1.e-9 and ineq<2.e-8
        assert change<2.e-8,(j,change)
        rows.append([j,n,int(j%2),tilt,change,quaderr,ineq,eigen[0],eigen[-1]])
    table("passive","case matter_size lossy tilt delta imaginary_error violation minimum maximum",rows)
    print("Passive pencils, including zero metric directions, exact null coupling and damping")
    for l in (0,1):
        v=np.array([r for r in rows if r[2]==l])
        print("lossy=%s tests=%d max axis error %.3g, pointwise excess %.3g, largest weight %.12g"%(
            bool(l),len(v),v[:,4].max(),v[:,6].max(),v[:,-1].max()))
    # Test why a positive-frequency spectrum cannot be replaced by
    # the susceptibility alone once the initial oscillator is occupied.
    # <n|x|n+1>^2=(n+1)/(2 omega) whereas the commutator is unchanged.
    for occ in [0,1,8,20]:
        v=np.diag(np.sqrt(np.arange(1,occ+3)/2),1)
        x=v+v.T
        up=x[occ+1,occ]**2
        dn=x[occ-1,occ]**2 if occ else 0.
        assert abs(up-dn-.5)<1.e-13 and abs(2*up-(occ+1))<1e-13
    print("Populated oscillator negative control: n=1 doubles the positive weight at fixed commutator.")
    return rows
if __name__=="__main__":
    run()
