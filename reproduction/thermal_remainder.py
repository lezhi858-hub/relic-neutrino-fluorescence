"""Check low-energy thermal measure against inclusive integration on a retarded contour."""
import numpy as np
from thermal_flux import M,Q,T,SPAN,TOP,PI,B1,unit,moments,W,direct,cut_width

def weighted_work(nu,nc,nw,h,lo,hi,power=2,step=.01):
    t,wt=unit(nw)
    v=t+1j*h*t*(1-t)
    w=lo+(hi-lo)*v**power
    dw=wt*power*(hi-lo)*v**(power-1)*(1+1j*h*(1-2*t))
    c,wc=unit(nc)
    c=c[:,None]
    wc=wc[:,None]
    x,vx=unit(nu)
    total=np.zeros(2)
    for sign in (-1.,1.):
        us=M+sign*SPAN*T*x
        for a in range(0,len(x),12):
            u=us[a:a+12,None,None]
            q=u-w
            yT,yL=direct(c,w-Q,u=u,polarized=True)
            fT,fL=W(u,q,moments(u,step))
            wts=wc*dw*vx[a:a+12,None,None]*SPAN*T*q*q
            total+=np.array([np.sum(yT*fT*wts).imag,np.sum(yL*fL*wts).imag])
    return total*B1/PI

def band(n,cap,step=.01):
    # Herglotz majorant for arbitrarily narrow spectral lines in the omitted band.
    X=cut_width(cap)
    s,ws=unit(n)
    u=M+T*SPAN*np.r_[s,-s][:,None]
    du=T*SPAN*np.r_[ws,ws][:,None]
    c,wc=unit(n)
    m=moments(u,step)
    z=Q+1j*X
    tm=2*(u-Q+X)*((M-Q+X)*m[1]+m[3])
    y=direct(c,z-Q,u=u)
    return B1*(2*X/(Q-X))*np.sum((z*y).imag*du*wc*tm)

def run():
    import csv
    from reference import table,OUT
    from thermal_flux import moments_check,polar_check,cells
    from thermal_angles import weighted_cells
    with (OUT/'thermal_slab.csv').open('r',encoding='utf8') as f:
        full=float([r for r in csv.DictReader(f) if float(r['control'])==0.][-1]['inclusive'])
    moments_check()
    polar_check()
    rows=[]
    for cap,na,nk,ns,step,n,h,nb in [
        (8.,38,10,24,.01,38,.26,88),
        (8.,56,12,32,.01,48,.22,130),
        (12.,68,14,40,.005,62,.27,175)]:
        lower=cells(-1,cap,nk,na,ns,step)
        print('lower',cap,na,nk,ns,lower,flush=True)
        upper=weighted_cells(1,cap,nk,na,ns,step)
        inside=weighted_cells(2,cap,nk,na,ns,step)
        print('upper, internal evanescent',upper,inside,flush=True)
        ret=lower.sum()+upper.sum()+inside.sum()
        low=weighted_work(n,n,n*3,h,0.,TOP,step=step).sum()
        b=band(nb,cap,step)
        miss=full-low
        assert 0<miss<5.e-21 and 0<b<1.e-18
        assert 0<ret<ret+miss+b<full
        rows.append([cap,na,nk,ns,step,n,h,nb,cut_width(cap),*lower,*upper,*inside,
                     ret,low,full,miss,b,ret+miss+b,ret/full,(ret+miss+b)/full])
        print('thermal retained and ceiling',rows[-1],flush=True)
    assert abs(rows[0][15]/rows[1][15]-1)<4.e-4
    assert max(r[15] for r in rows)<min(r[20] for r in rows)
    assert rows[-1][20]/rows[-1][15]<1.002
    table('thermal_flux','cap angle cells source mesh work contour band_nodes cut_width low_T low_L high_T high_L evan_T evan_L retained low_work all omitted_work center_bound ceiling escaped_frac_min escaped_frac_max',rows)

if __name__=='__main__':run()
