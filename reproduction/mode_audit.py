"""Independent check of slow-light weights using macroscopic H normal modes.
Conventions: eps=1, mu=1+alpha G, transverse isotropic weak channels, p=0.
The no-feedback comparator replaces only the kinematics in the vacuum
formula. Its value is not attributed to the authors as a computed result.
"""
import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
from reference import Q,M,ND,ETA,HB,HC,B2,D0,table
mpf=mp.mpf

def case(scale,tc,control,vol,oscillator=False):
    m=mpf(".05")
    o=mpf(".01")
    h=mpf(2*ETA)/(scale**2)
    a=mpf(HB)/(2*tc)
    b=a/1000
    C=mpf(control)
    def inv(x,y,z):
        R=lambda d: -x*(1+x/(2*o))-1j*d*(1+x/o) if oscillator else -x-1j*d
        return R(y)- (C**2/R(z) if C else 0)
    def den(x,y,z):
        w=o+x
        D=m*(m-2*w)
        return inv(x,y,z)*D-h*w*w
    guess=(15*C**2/h if C else -h/15)
    def root(a,b):
        v=mp.findroot(lambda x:den(x,a,b),(guess,guess*mpf("1.002")),tol=mpf("1.e-65"))
        assert abs(den(v,a,b))<mpf("1.e-55")
        return v
    x=mp.re(root(0,0))
    w=o+x
    q=m-w
    G=mp.re(1/inv(x,0,0))
    mu=1+h*G
    n=mp.sqrt(mu)
    ng=n+h*w*mp.re(mp.diff(lambda t:1/inv(t,0,0),x))/(2*n)
    Dk=ng/(ng+1)
    assert min(n,ng)>0 and abs(q/w-n)<mpf("1e-39")
    # 1. Magnetic field normalized as H of a lossless propagating mode.
    W_mode=h*q*q*G**2*Dk/(2*w*mu*n*ng)
    # 2. Derivative of the exact spin resolvent along q=m-w.
    W_res=-mp.re((q*q-w*w)/mp.diff(lambda t:den(t,0,0),x))
    # 3. Equivalent representation in terms of B instead of H.
    GB=G/(1+h*G)
    W_B=h*q*q*GB**2*Dk*mu/(2*w*n*ng)
    # A bare line and a locally corrected line, both with vacuum fields.
    W_vac=h*q*q*Dk/(2*w*x*x)
    W_local=h*q*q*G**2*Dk/(2*w)
    assert max(abs(W_res/W_mode-1),abs(W_B/W_mode-1))<mpf('1e-40')
    # A finite-width bin integral. Contour in the upper half-plane and,
    # independently, a direct positive real integral in asinh coordinates.
    hwhm=mpf("6e-11") if C else mpf('1e-6')
    center=0 if C else x
    pole=root(a,b)
    assert mp.im(pole)<0
    def integrate(order,complex_path):
        result=mp.mpf(0)
        t,wt=leggauss(order)
        d=-mp.im(pole)
        p=mp.re(pole)
        L=mp.asinh((center-hwhm-p)/d)
        H=mp.asinh((center+hwhm-p)/d)
        for node,coef in zip(t,wt):
            u=mp.mpf(node)
            if complex_path:
                z=center+hwhm*(u+mp.j*(1-u*u)/2)
                dz=hwhm*(1-mp.j*u)
            else:
                v=(H+L+(H-L)*u)/2
                z=p+d*mp.sinh(v)
                dz=d*mp.cosh(v)*(H-L)/2
            w=o+z
            D=m*(m-2*w)
            if complex_path:
                value=D/den(z,a,b)*dz
            else:
                value=-mp.im(inv(z,a,b))*D**2/abs(den(z,a,b))**2*dz
            result+=coef*(m-w)**2*value
        return (mp.im(result) if complex_path else result)/mp.pi
    C1=integrate(96,True)
    C2=integrate(390,False)
    assert abs(C2/C1-1)<mp.mpf("5e-10")
    ref=mpf(B2)*vol/40
    print("dipole 1/%d, control=%.3g, oscillator=%d, V=%.0f cm3"% (scale,C,int(oscillator),vol))
    print("  shift %.9g eV  n %.10g ng %.9g; Wvac %.10g Wlocal %.10g Wpath %.10g"%
          (x,n,ng,W_vac,W_local,W_res))
    print("  factor Wpath/Wlocal %.10g; lossless vs finite-bin rates %.10g vs %.10g; relative integral check %.3g"%
           (1/(mu*n*ng),ref*q*q*W_res,ref*C1,abs(C1/C2-1)))
    # Optional actual phase crossing with loss. k(omega) defined via Re n.
    nf=lambda y:mp.sqrt(1+h/inv(y,a,b))
    y=mp.findroot(lambda t:mp.re(nf(t))*(o+t)+o+t-m,(x,x*mpf('1.003')))
    length=10*mpf(HC)/(2*(o+y)*mp.im(nf(y)))
    print("  finite loss Re(k) crossing: shift %.8g eV, intensity attenuation length %.6g mm"%(y,length))
    return [scale,float(tc),float(C),int(oscillator),vol]+list(map(float,[x,n,ng,Dk,
         W_vac,W_local,W_res,1/(mu*n*ng),W_res/W_vac,ref*q*q*W_vac,ref*q*q*W_res,
         center,hwhm,ref*C1,abs(C1/C2-1),y,length,abs(W_res/W_mode-1)]))

def run():
    rows=[]
    with mp.workdps(72):
        for scale,tc,c,vol in [(4,1.e-5,0.,40.),(250,1.e-5,0.,40.),
                     (10000,1.e-2,0.,1000.),(4,1.e-5,D0*.02,40.)]:
            for full in ([False,True] if c else [True]):
                rows.append(case(scale,tc,c,vol,full))
    table("modes","dipole_denominator tc_s control_eV use_full_oscillator V_cm3 detuning_eV n ng Dk Wvac Wlocal Wpath Wpath_over_Wlocal Wpath_over_Wvac rate_kinematic_only rate_lossless center_shift_eV halfband_eV rate_finite quadrature_diff detuning_with_loss_eV L_mm mode_residue_diff",rows)
    return rows
if __name__=="__main__":
    run()
