"""Phase-resolved angle coordinates for the photon spectrum above the bare pole.
P2 is the signed value of (p_z/Q)^2 for a parent at rest. It can be negative
because a moving parent also populates the adjacent angular interval."""
import numpy as np
from thermal_flux import T,TOP,SPAN,AL,PI,Q,B1,L,unit,uintegral,real_axis,evanescent_axis

def weighted_cells(side,cap,nk,na,ns,step=.01):
    b=2*AL/Q
    top=TOP/Q
    if side==1:r,wr=real_axis(np.sqrt(top**2*(1-b/(top**2-1))),nk)
    elif side==2:r,wr=evanescent_axis(cap,nk)
    else:raise ValueError
    v,wt=unit(na)
    total=np.zeros(2)
    def F(z):
        return 4*(z-1)-b*z*z/((z-1)*(z+1))
    for i in range(0,len(r),40):
        rho=r[i:i+40,None]
        R=rho*rho*(1 if side==1 else -1)
        S=R+b+1
        disc=np.sqrt(S*S-4*R)
        high=np.sqrt(np.where(S>=0,(S+disc)/2,2*R/(S-disc)))
        low=np.full_like(rho,top)
        grazing=R < -b*top**2/(top**2-1.)
        low[grazing]=np.sqrt(R[grazing]/(R[grazing]+b))
        # Physical interval of P2 at fixed R. At t=1 the maximal P2 is
        # (2-z)^2. The lower limit is at w=TOP or the opening of the cone.
        l=R-F(low)
        l[grazing]=4*(1.-low[grazing])
        a=(2-high)**2
        assert np.all(l<a)
        # No source in the retained u interval beyond this estimate.
        bot=np.maximum(l,-SPAN*T/Q*(2*(2-high)+SPAN*T/Q))
        neg=np.maximum(-bot,0.)
        start=np.sqrt(np.maximum(l,0.))
        length=2.-high-start
        # Only the near-threshold part of the negative interval is relevant.
        y,vw=unit((na+1)//2)
        sin=np.sin(PI*y/2)
        P=start+length*v
        V=np.concatenate([P**2,-neg*sin**2],axis=1)
        g=np.concatenate([2*P*length*wt,PI*sin*np.cos(PI*y/2)*neg*vw],axis=1)
        # F(z)=R-P2 is strictly increasing. Use t=z-1 in bisection.
        d=R-V
        left=np.zeros_like(V)
        right=np.ones_like(V)
        for _ in range(25):
            x=(left+right)/2
            pred=4*x-b-b/(x*(2+x))
            left,right=np.where(pred<d,x,left),np.where(pred>=d,x,right)
        for _ in range(2):
            D=4+2*b*(1+x)/(x*(2+x))**2
            x-=(4*x-b-b/(x*(2+x))-d)/D
        z=1+x
        D=4+2*b*z/(x*(2+x))**2
        t2=(4*x+V)/z**2
        assert np.min(t2)>0 and np.max(t2[g>0])<1.+1.e-9
        t=np.sqrt(np.minimum(t2,1.))
        jac=Q*rho/(z*z*t*D)
        f=uintegral(z*Q,t,ns,step)
        dv=wr[i:i+40,None]*g*jac
        total+=np.sum(f*dv,axis=(1,2))
    return total*B1*AL*L/(4*PI)
if __name__=='__main__':
    import time
    for n,k,ns in [(24,9,24),(42,12,30),(68,15,42)]:
        for s in (1,2):
            start=time.monotonic()
            f=weighted_cells(s,8.,k,n,ns)
            print(n,k,ns,s,f,f.sum(),time.monotonic()-start,flush=True)
