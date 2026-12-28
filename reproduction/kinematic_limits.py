"""Independent positive-weight bounds in natural units. The incoming average
is performed by arbitrary-precision integration with the physical split at
p=1/sigma. A much looser estimate intentionally discards all angular structure.
"""
import mpmath as mp
from reference import B3,HC,SIGMA,TEMP,table

def calculate(dps):
    with mp.workdps(dps):
        m=mp.mpf('0.050')
        theta=mp.mpf('8.617333262145179e-5')*mp.mpf('1.95')
        sigma=mp.sqrt(mp.mpf('800.01'))/(6*mp.mpf(str(HC)))
        I=mp.mpf('1.5')*mp.zeta(3)
        f=lambda x:x*x/(I*(mp.exp(x)+1))
        split=[0,1/(theta*sigma),mp.mpf('.5'),3,10,30,mp.inf]
        assert abs(mp.quad(f,split)-1)<mp.mpf('1.e-23')
        # Composite quadrature, reusing nodes only inside this program.
        intervals=[("positive",mp.mpf(0),mp.inf),
                   ("10meV",mp.mpf('.01')-mp.mpf("6e-11"),mp.mpf('.01')+mp.mpf('6e-11')),
                   ("25meV",mp.mpf('.025')-mp.mpf('6e-11'),mp.mpf('.025')+mp.mpf('6e-11')),
                   ("1meV_full",mp.mpf('.0245'),mp.mpf('.0255')),
                   ("5to45",mp.mpf('.005'),mp.mpf('.045'))]
        rows=[]
        for title,lo,hi in intervals:
            def terms(x):
                p=x*theta
                E=mp.sqrt(p*p+m*m)
                R=E-lo
                L=max(0,E-hi)
                V=(R-L)*(R**2+R*L+L**2)/3
                # A dual envelope for the radius-weighted density matrices.
                a=mp.sqrt(1+(sigma*R)**2)
                b=mp.sqrt(1+(sigma*L)**2)
                gram=(R*R+L*L)/2+(R-L)*(R+L)*(a*a+b*b+a*b)/(3*(a+b))
                ang=R**2+V/p if p>0 else mp.inf
                rough=R*((p+R)**2-max(0,p-R,L-p)**2)/(2*p) if p>0 else mp.inf
                return [z*(1+p/E)*B3 for z in
                        (R**2,R**2+sigma*V,gram,ang,min(R**2+sigma*V,ang),rough)]
            rest=terms(mp.mpf(0))
            vals=[mp.quad(lambda x: f(x)*terms(x)[k] if x>0 else mp.mpf(0), split) for k in range(6)]
            assert vals[0]<=vals[2]<=vals[1] and vals[4]<=vals[3]<=vals[5]
            rows.append((title,*[float(v) for v in vals],float(rest[1]),float(rest[2])))
        return rows

def run():
    rows=calculate(31)
    check=calculate(41)
    diff=max(abs(x/y-1) for a,b in zip(rows,check) for x,y in zip(a[1:],b[1:]))
    assert diff<1.e-13
    print("Arbitrary precision check: largest change %.2g"%diff)
    print("Widths, all units yr^-1: Maxwell, old finite, dual finite, angle,"
          " combined, crude, old rest, dual rest")
    for r in rows:
        print(r[0]," ".join("%.11g"%x for x in r[1:]))
    table("theorem_limits","band Maxwell finite strengthened finite_free_angle combined simple rest rest_stronger",check)
    print("Min. kappa using combined and simple thermal, all nonnegative transfers:",
          8/rows[0][5],8/rows[0][6])

if __name__=="__main__":
    run()
