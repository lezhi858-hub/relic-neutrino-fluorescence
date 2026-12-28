"""Driven auxiliary pole with one control photon absorbed.
H in rotating coordinates has one shared spin-bright/photon/auxiliary
sector per wave vector and conserves excitation number. The incident
weak vertex in this example excites ONLY the auxiliary spin. This tests
a way to bypass the vanishing optical-source numerator at transparency.
All rates below are normalized to B1*(Q+wc)^2, with S_s=1.
"""
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import brentq
from reference import A,M,Q,ETA,D0,B1,table
C0=D0*.02
WC=1.e-5
def geometry(t,z,wc=WC):
    # t=omega_out-Q, r=Q+wc-t, z=cos(q_nu,k_control).
    r=Q+wc-t
    q=np.sqrt((r-wc)**2+2*r*wc*(1+z))
    mu=(r*z+wc)/q
    nu=(r+wc*z)/q
    g2=ETA*q*(1+mu**2)*.5
    gp=ETA*(nu*(1-mu*mu)+2*mu*z)/(4*np.sqrt(g2))
    # Use a rationalized expression around q=Q and t=0.
    den=q+r-wc
    mismatch=np.where(r>wc,2*t-2*r*wc*(1+z)/np.where(den==0,1,den),Q+t-q)
    return r,q,g2,gp,nu,mismatch

def lines(z,C,wc=WC):
    # Lossless poles. Eigh checks the product-vector prescription independently.
    def fun(t):
        r,q,h,gp,nu,d=geometry(t,z,wc)
        return (t*t-C*C)*d-t*h
    # Three roots, brackets follow from D(+/-C) and D(+/-Q/2).
    roots=np.array([brentq(fun,x,y,xtol=1.e-36,rtol=1.e-15)
                    for x,y in [(-Q/2,-C),(-C,C),(C,Q/2)]])
    r,q,h,gp,nu,d=geometry(roots,z,wc)
    g=np.sqrt(h)
    vec=np.array([roots/C,(roots**2-C*C)/(C*g),np.ones(3)]).T
    vec=vec/np.linalg.norm(vec,axis=1)[:,None]
    V,H,S=vec.T
    jac=1+H**2*nu+2*V*H*gp
    assert jac.min()>0
    err=0.
    for i,t in enumerate(roots):
        Hq=np.array([[0,g[i],C],[g[i],q[i]-Q,0],[C,0,0]])
        E,U=np.linalg.eigh(Hq)
        err=max(err,abs(E[i]-t)/Q,np.max(abs(U[:,i]**2-vec[i]**2)))
    assert err<5.e-14
    return roots,r,jac,vec**2,err

def pole_integral(z,C,b,k=A,a=A,wc=WC):
    rt,r,jac,p,err=lines(z,C,wc)
    weights=(r/(Q+wc))**2*p[:,2]/jac
    losses=p*np.array([a,k,b])
    total=losses.sum(axis=-1)
    width=total/jac
    out=weights[:,None]*losses/total[:,None]
    return rt,width,out,err

def integration_nodes(left,right,center,width,order):
    # Logarithmic coverage on BOTH sides of each peak. Split the
    # nearly singular interval at t=Q, the minimum of q near z=-1.
    edges=[left,center,right]
    if left<Q<right:edges.append(Q)
    edges=np.arcsinh((np.unique(edges)-center)/width)
    v,w=roots_legendre(order)
    xx=[]
    yy=[]
    for l,r in zip(edges[:-1],edges[1:]):
        x=np.linspace(l,r,1+max(1,int(np.ceil(abs(r-l)/2.4))))
        dx=np.diff(x)[:,None]
        u=x[:-1,None]+dx*(v+1)/2
        xx.append(center+width*np.sinh(u))
        yy.append(width*np.cosh(u)*w*dx/2)
    return np.concatenate(xx).ravel(),np.concatenate(yy).ravel()

def direct_integral(z,C,b,k=A,a=A,wc=WC,order=16):
    rt,width,lim,err=pole_integral(z,C,b,k,a,wc)
    edges=np.r_[wc-Q,(rt[1:]+rt[:-1])*.5,Q+wc]
    val=[]
    for i,t0 in enumerate(rt):
        t,wt=integration_nodes(edges[i],edges[i+1],t0,width[i],order)
        r,q,g2,gp,nu,d=geometry(t,z,wc)
        v=t+1j*a
        ph=d+1j*k
        s=t+1j*b
        D=v*ph*s-g2*s-C*C*ph
        vs=C*ph/D
        gs=C*np.sqrt(g2)/D
        ss=1/(s-C*C*ph/(v*ph-g2))
        part=np.array([a*abs(vs)**2,k*abs(gs)**2,b*abs(ss)**2]).T
        # Check the optical theorem on the same driven block.
        res=abs(part.sum(axis=-1)+ss.imag)
        assert np.max(res/np.maximum(part.sum(axis=-1),1e-30))<1e-4
        val.append(np.sum(part*(wt*(r/(Q+wc))**2/np.pi)[:,None],axis=0))
    return np.array(val),lim,err

def average(n,C,b,k=A,wc=WC,order=16):
    z,wt=roots_legendre(n)
    res=0.;th=0.;e=0.
    for angle,w in zip(z,wt):
        v,l,er=direct_integral(angle,C,b,k=k,wc=wc,order=order)
        res+=v*(w/2)
        th+=l*(w/2)
        e=max(er,e)
    return res,th,e

def run():
    # Cross-check the dark-state limiting solution at exact phase match.
    tests=[]
    for u in [1.e-6,1.e-4,.05,.2]:
        C=u*np.sqrt(Q*ETA)
        r,width,out,err=pole_integral(-1,C,A/1000)
        assert abs(r[1])<1.e-29
        area=1/(1+2*u*u)
        ph=area*u*u/(.001+u*u)
        assert abs(out[1].sum()/area-1.)<1.e-13
        assert abs(out[1,1]/ph-1.)<1.e-13
        tests.append([u,area,ph,width[1]])
    table("dark_limit","C_over_g dark_spin_area gamma_area width_eV",tests)
    rows=[]
    for wc in [0.,WC]:
        for C in [C0,1.e4*C0]:
            for b in [A/1000.,0.]:
                mid,_,_=average(16,C,b,wc=wc,order=14)
                done,lim,e=average(30,C,b,wc=wc,order=21)
                rad=done[:,1].sum()
                tot=done.sum()
                val=np.r_[done[1,1],rad,tot]
                v0=np.r_[mid[1,1],mid[:,1].sum(),mid.sum()]
                ref=np.r_[lim[1,1],lim[:,1].sum(),lim.sum()]
                err=np.max(abs(val/v0-1))
                rel=np.max(abs(val/ref-1))
                rate=B1*(Q+wc)**2
                rows.append([wc,C,b/A,done[1].sum(),done[1,1],rad,tot,rate*rad,rate*tot,
                            err,rel,e])
                print('Sideband result',rows[-1],flush=True)
                assert err<5.e-6 and rel<5.e-5
    table("sideband","omega_c C b_over_a central_weight central_photons all_photons inclusive photon_rate inclusive_rate error_refine rel_narrow error_eigh",rows)
if __name__=='__main__':run()
