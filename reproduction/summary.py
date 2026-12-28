"""Compact reader's audit of the headline numbers. No saved rates are used
as inputs to the underlying physical calculations."""
import csv
from math import log10,sqrt,pi
from reference import B1,B2,B3,Q,M,W0,A,ETA,HC,OUT,table
def rows(n):
    with (OUT/(n+'.csv')).open('r',encoding='utf8') as file:
        return list(csv.DictReader(file))
def homogeneous():
    """Unbounded Lorentz medium with the same transition and local law as the slab.
    First find every lossless normal mode and its spin residue. Then integrate
    the independent retarded functions along a contour with and without damping.
    """
    import numpy as np
    from scipy.special import roots_legendre
    h=2*ETA/Q
    roots=np.sort(np.roots([2.,-2.-h,-2.,2.]))
    assert roots[0]<0<roots[1]<1<roots[2]<2
    y=roots[1:]
    z=2*y/(y*y+y+2)
    assert np.max(abs(z+4*(1-y)/(2*(y-1)*(3*y+1)-2*h*y)))<2.e-13
    yl=sqrt(1+2*h)
    rate=B1*Q**2*(2*np.sum((2-y)**2*z)+(2-yl)**2/yl)
    def path(a,n,height):
        t,v=roots_legendre(n)
        w=Q*(1+t+1j*height*(1-t*t))
        q=M-w
        d=(Q*Q-w*w-2j*a*w)/(2*Q)
        f=(q*q-w*w)/(d*(q*q-w*w)-2*ETA*w*w)
        g=1/(d+2*ETA)
        return B1*np.imag(np.sum(q*q*(2*f+g)*Q*(1-2j*height*t)*v))/pi
    assert abs(path(0.,140,.28)/rate-1)<2.e-13
    damped=path(A,156,.29)
    assert abs(damped/path(A,120,.36)-1.)<2.e-12
    return [('lower_transverse_energy',Q*y[0],'eV'),('upper_transverse_energy',Q*y[1],'eV'),
            ('longitudinal_energy',Q*yl,'eV'),('lower_transverse_weight',z[0],'weight'),
            ('upper_transverse_weight',z[1],'weight'),('longitudinal_weight',1/yl,'weight'),
            ('bulk_all_lossless',rate,'per_year'),('bulk_all_damped',damped,'per_year'),
            ('bulk_all_in_spin_units',rate/(B1*Q**2),'ratio')]
def run():
    values=[]
    def emit(name,x,unit='per_year'):
        print('%-35s %.11g %s'%(name,x,unit))
        values.append((name,unit,x))
    spin=rows('theorem_limits')[0]
    c=rows('coherence')[-1]
    p=[v for v in rows('partition') if float(v['control'])==0.][-1]
    y=[v for v in rows('escaping') if float(v['control'])==0.][-1]
    bulk=float(c['infinite_born'])
    slab=float(c['slab_born'])
    l=float(y['retained']);h=float(y['ceiling'])
    val=(l+h)*.5
    all_=float(p['all'])
    assert l<val<h
    assert abs(bulk/(B1*ETA*Q**3/A**2)-1.)<1.e-13
    assert float(p['open_minus_dirichlet'])>l
    assert all_ < B3*M*M
    assert abs(float(c['inclusive'])/all_-1.)<1.e-9
    assert abs(slab/float(c['asymptotic'])-1.)<1.e-6
    assert (all_>float(p['open'])>val)
    for key,num,unit in [('flat_strength_two',W0,'per_year'),('g_at_f1',sqrt(ETA*Q),'eV'),
                         ('g_at_f1_over_a',sqrt(ETA*Q)/A,'ratio'),('a_inverse',HC/(100*A),'m'),
                         ('bulk_multiplier',bulk/W0,'ratio'),('bulk_born',bulk,'per_year'),
                         ('slab_born',slab,'per_year'),('escaping_retained',l,'per_year'),
                         ('escaping_with_remainder',h,'per_year'),('conversions',all_,'per_year'),
                         ('open_dirichlet',float(p['dirichlet']),'per_year'),
                         ('closed',float(p['closed']),'per_year'),
                         ('thickness_decades',log10(bulk/slab),'decades'),
                         ('feedback_decades_min',log10(slab/h),'decades'),
                         ('feedback_decades_max',log10(slab/l),'decades'),
                         ('bulk_over_flux_min',bulk/h,'ratio'),('bulk_over_flux_max',bulk/l,'ratio'),
                         ('fraction_escape_min',l/all_,'ratio'),('fraction_escape_max',h/all_,'ratio'),
                         ('thermal_inclusive',float(rows('thermal_slab')[2]['inclusive']),'per_year')]:
        emit(key,num,unit)
    bulkchecks=homogeneous()
    for key,num,unit in bulkchecks:emit(key,num,unit)
    inc=dict((k,v) for k,v,_ in bulkchecks)['bulk_all_damped']
    emit('bulk_born_to_all',bulk/inc,'ratio')
    emit('slab_to_bulk_all',all_/inc,'ratio')
    for volume in [1.e3,5.e6]:
        emit('thermal_bound_'+str(int(volume))+'_cm3',float(spin['finite_free_angle'])*volume/40)
    thermal=rows('thermal_flux')[-1]
    for field in ['retained','ceiling','center_bound','omitted_work']:
        emit('thermal_escaping_'+field,float(thermal[field]))
    for name in ['rest','combined','Maxwell']:
        emit('bound_'+name,float(spin[name]))
        emit('eight_over_'+name,8/float(spin[name]),'ratio')
    for case in rows('sideband'):
        if float(case['omega_c'])>0. and float(case['C'])<1.e-7:
            emit('auxiliary_photons_b_over_a_'+case['b_over_a'],float(case['photon_rate']))
    rate=[r for r in rows('oblique') if float(r['energy'])<.02][0]
    emit('narrow_10meV_gain',float(rate['total_escaped'])/float(rate['no_feedback']),'ratio')
    table('summary','quantity unit value',values)
if __name__=='__main__': run()
