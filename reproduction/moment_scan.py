"""Test sensitivity to the dipole calibration without changing the spin
strength, spatial geometry or line width. Units are eV and inverse years.
The d0/2 row is a single spin-only electron moment on the singlet line."""
import numpy as np
from slab_all import Q,A,AL,B1,table,contour
from slab_flux import flux,cut_width,vacuum
def run():
    rows=[]
    for den in [2.,4.]:
        h=AL/den**2
        bulk=B1*h*Q**3/(2*A*A)
        finite=vacuum(h=h,n=48)
        for na,np_,cap,nc,nw,height in [(110,17,10.,42,154,.27),(156,21,16.,62,206,.31)]:
            got=flux(na,np_,cap,h=h).sum()
            w=cut_width(cap,h=h)
            extra=contour(nc,nw,height,h=h,region='all',lower=Q-w,upper=Q+w)[0]
            full=contour(nc,nw,height,h=h,region='all')[0]
            assert 0<got<got+extra<full
            rows.append([den,h,np.sqrt(h*Q/2)/A,na,np_,cap,bulk,finite,got,got+extra,full,bulk/(got+extra),bulk/got])
            print('dipole scan',rows[-1],flush=True)
        assert max(t[8] for t in rows[-2:]) < min(t[9] for t in rows[-2:])
        assert abs(rows[-1][10]/rows[-2][10]-1.)<1.e-7
    table('moment_scan','dipole_denominator alpha_eV g_over_a nangle nphase cap bulk_born slab_born retained ceiling inclusive ratio_min ratio_max',rows)
if __name__=='__main__':run()
