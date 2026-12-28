"""Paper benchmark. All rates per yr. The retained positive flux and the
residual inclusive spectrum are calculated by different quadratures."""
import numpy as np
from reference import TAU,HB,W0,B1,B2,B3,table
from slab_all import PI,M,Q,A,C,L,AL,unit,contour,channels,inv,optical_test
from slab_flux import flux,vacuum,cut_width
from slab_balance import trace_open

def split(n,k,cap,a,om=0.,nt=40,nd=120,hgt=.285):
    p=flux(n,k,cap,a=a,om=om)
    x=cut_width(cap)
    mid=contour(nt,nd,hgt,a=a,om=om,region='all',lower=Q-x,upper=Q+x)[0]
    assert p.min()>0. and mid>0.
    return p,mid

def born3d(a):
    return W0*AL*Q/(4*a*a)

def thin_asymptote(a):
    from scipy.special import sici
    z=Q*L
    H=.5*np.sinc(z/PI)**2+np.sinc(2*z/PI)-sici(2*z)[1]
    return born3d(a)*a*L*(1.5-np.euler_gamma-np.log(2*a*L)-H)

def weak_limit(n=24):
    # The full outgoing fields must reproduce the finite L Born coefficient.
    # Integrate directly in detuning, without following the Fresnel phase.
    a=HB/(2*1.e-12)
    x,wx=unit(n)
    b,w=unit(22*n)
    # Boundary layer at the grazing end shrinks with alpha.
    b,w=b*(2-b),2*w*(1-b)
    target=vacuum(a=a)
    out=[]
    for eps in [0.,1.e-9,1.e-8,1.e-7,1.e-5]:
        v=0.
        for sign in [-1.,1.]:
            for j in range(22):
                y=(j+x[:,None])/22
                X=sign*Q*y**3
                dy=3*Q*y*y*wx[:,None]/22
                W=Q+X
                q=Q-X
                d=inv(X,W,Q,a,0.)
                end=-1.5*np.log(y)
                z=np.exp(-end*b)
                k0=Q*z+X/z
                p=Q*z-X/z
                s2=Q**2*(1.-z*z)*(1.-(X/(Q*z))**2)
                h1,h2=channels(W,q,d,eps*AL,k0,p,s2)
                v+=np.sum((h1+h2)*(dy*q*W**2*end/abs(d)**2)*w)
        rate=v*B1*AL*L/(4*PI)
        out.append([a,eps,n,rate,target,rate/target])
    return out

def full_run():
    rows=optical_test()
    assert max(r[-3] for r in rows)<1.e-8
    assert max(r[-2] for r in rows)<3.e-8
    assert max(r[-1] for r in rows)<1.e-8
    table("boundary","o_eV alpha_eV width control count open_count relative_reciprocity relative_balance max_dark_excess",rows)
    test=weak_limit(24)+weak_limit(36)
    print("Weak-field limit",test,flush=True)
    assert abs(test[5][-1]-1)<1.e-8
    assert abs(test[6][-1]-1)<2.e-5
    assert np.all(np.diff([r[-1] for r in test[5:]])<0.)
    assert np.max(np.abs(np.array(test[:5])[:,-1]-np.array(test[5:])[:,-1]))<1e-7
    table("weak_limit","width d_squared_ratio order rate_scaled analytic_born ratio",test)
    edges=[];rows=[]
    for om in [0.,C]:
        for n,nw,cap,hgt,p in [(4,142,4.,.24,2),(6,178,6.,.22,3),(8,226,8.,.24,3)]:
            t=trace_open(n,nw,cap,hgt,p,om=om)
            v=contour(56,220,hgt,om=om,region='all')[0]
            print('angle-resolved contours',om,n,nw,cap,v,t,t[0]-t[1],flush=True)
            edges.append([om,n,nw,cap,hgt,p,v,t[0],v-t[0],t[1],t[0]-t[1]])
        for n,k,cap,nt,nd,hh in [(108,17,12.,46,145,.26),(144,20,12.,64,194,.32),
                                (120,18,18.,48,160,.26),(156,22,18.,72,228,.31)]:
            y,extra=split(n,k,cap,A,om,nt,nd,hh)
            ph=y.sum()
            rows.append([om,n,k,cap,cut_width(cap),nt,nd,hh,*y.sum(axis=1),*y.sum(axis=0),ph,extra,ph+extra])
            print("  positive remainder ceiling",extra,"bracket",ph,ph+extra,flush=True)
        series=np.array(rows[-4:])
        assert np.max(np.abs(series[::2,13]/series[1::2,13]-1))<1.e-5
        assert np.max(np.abs(series[::2,14]/series[1::2,14]-1))<5.e-5
        assert np.max(series[:,13])<=np.min(series[:,15])
        assert min(ph,edges[-1][-1])>=2.495e-16 and max(ph+extra,edges[-1][-1])<=2.497e-16
        assert abs(ph/edges[-1][-1]-1)<3.e-4
    table("partition","control nangle nfreq cap height power all open closed dirichlet open_minus_dirichlet",edges)
    table("escaping","control nangle nphase cap excluded_halfband nangle_band nfreq_band band_height below above evanescent Hy Ey retained inclusive_remainder ceiling",rows)
    return rows

def scan():
    data=[]
    for lt in range(-14,-4):
        tau=10.**lt
        a=HB/(2*tau)
        b=vacuum(a=a,n=42)
        b2=vacuum(a=a,n=60)
        s=born3d(a)
        left,mid=split(80,13,7.,a,nt=32,nd=96)
        v=contour(48,180,.26,a=a,region='all')[0]
        assert abs(b/b2-1)<1.e-8
        ph=left.sum()
        assert ph<v and ph>0 and mid>=0
        print("  tau",tau,"Born",s,b,'collected',ph,"extra",mid,"incl",v,flush=True)
        data.append([tau,a,a*L,s,b,ph,mid,ph+mid,v,thin_asymptote(a) if a*L<.1 else 'NA'])
    table("coherence","T_s a_eV aL infinite_born slab_born retained inclusive_remainder ceiling inclusive asymptotic",data)
    return data
if __name__=="__main__":
    scan()
    full_run()
