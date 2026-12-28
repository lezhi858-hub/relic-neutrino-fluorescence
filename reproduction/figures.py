"""Make vector figures from numerical tables plus analytic formulae."""
from pathlib import Path
import csv, math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,LogFormatterMathtext,NullLocator
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reference import ETA,Q,A,M,OUT,ROOT,HC,D0
INK='#152D40'
BLUE='#125C92'
TEAL='#007961'
RED='#BA4929'
GRAY='#546976'
OCHRE='#935500'
VIOLET='#71519D'
GRID='#D3DFE5'
BG='#F0F5F7'
def read(file):
    with (OUT/(file+'.csv')).open('r',encoding='utf8') as f:
        return list(csv.DictReader(f))
def records(file):
    return [{k:float(v) if v!='NA' else np.nan for k,v in r.items()} for r in read(file)]
def log_ticks(axis,ticks):
    axis.set_major_locator(FixedLocator(10.**np.array(ticks)))
    axis.set_major_formatter(LogFormatterMathtext(base=10))
    axis.set_minor_locator(NullLocator())
def mix(target):
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.labelsize':7.5,'axes.linewidth':.6,
        'axes.edgecolor':GRAY,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,
        'axes.spines.right':False,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.pad':1.8,
        'ytick.major.pad':1.5,'xtick.major.size':2.7,'ytick.major.size':2.7,'text.color':INK,
        'legend.handlelength':1.65,'legend.fontsize':6.9,'legend.borderpad':.1,'legend.handletextpad':.46,
        'legend.labelspacing':.29,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
    f=plt.figure(figsize=(7.02,2.48))
    axes=[f.add_axes(pos) for pos in [[.067,.185,.234,.674],[.399,.185,.212,.674],[.716,.185,.272,.674]]]
    for a,name in zip(axes,['(a)  Mode splitting','(b)  Same output, $k=a$','(c)  Open slab, 1 mm']):
        a.set_title(name,loc='left',fontsize=8.1,fontweight='bold',pad=6.8,color=INK)
        a.set_axisbelow(True)
        a.grid(axis='y',lw=.5,color=GRID)
    a=axes[0]
    q=np.linspace(.014,.036,500)
    ww=(Q+q)/2
    shift=np.sqrt((Q-q)**2+4*ETA*q)/2
    a.plot(q*1000,q*1000,color=GRAY,ls=':',lw=1)
    a.axhline(Q*1000,color=GRAY,ls=':',lw=1)
    for sign in (1,-1):
        a.plot(q*1000,1000*(ww+sign*shift),lw=1.65,c=BLUE)
    a.plot(q*1000,1000*(M-q),color=RED,lw=1.05,ls='--')
    qr=Q+ETA/4+np.array([-1.,1.])*np.sqrt(M*ETA/4+(ETA/4)**2)
    a.scatter(qr*1e3,(M-qr)*1e3,s=20,ec='white',lw=.6,facecolor=INK,zorder=5)
    a.scatter([25],[25],s=17,ec=GRAY,lw=.8,facecolor='white',zorder=5)
    a.set(xlim=(14,36),ylim=(13.4,37.9),xlabel=r'Momentum $q$ (meV)',ylabel=r'Energy $\omega$ (meV)')
    a.set_xticks([15,20,25,30,35])
    a.set_yticks([15,20,25,30,35])
    a.text(16.5,35.7,r'$m-q$',color=RED,ha='left',va='center')
    a.text(34.95,26.05,'Spin',color=GRAY,ha='right',va='center',fontsize=6.7)
    a.text(18.6,18.6,'Photon',color=GRAY,rotation=42.7,ha='center',va='center',fontsize=6.6,
           bbox=dict(facecolor='white',pad=.48,edgecolor='none'))
    a=axes[1]
    y=np.logspace(-2.5,8.5,700)
    a.set_xscale('log');a.set_yscale('log')
    a.axvspan(1.,10**8.75,color='#F9F3E9')
    a.axvline(1.,color='#BCAA89',lw=.6)
    a.plot(y,y*y/3,ls='--',lw=1.45,c=RED,label='Born')
    a.plot(y,np.ones_like(y),lw=1.05,c=BLUE,ls=':',label='Inclusive')
    a.plot(y,y*y/(3*(1+y*y)),lw=1.6,c=TEAL,label='Photon')
    Y=np.sqrt(ETA*Q)/A
    for val,color in [(Y*Y/3,RED),(Y*Y/(3*(1+Y*Y)),TEAL)]:
        a.scatter([Y],[val],s=16,ec='white',lw=.4,facecolor=color,zorder=5)
    a.set(xlim=(10**-2.25,10**8.75),ylim=(10**-5.6,10**16.9),xlabel=r'Coupling $g/a$',ylabel='Integrated weight')
    log_ticks(a.xaxis,[-2,0,4,8]);log_ticks(a.yaxis,[-5,0,5,10,15])
    a.legend(loc='upper left',frameon=True,edgecolor='none',facecolor='white',framealpha=1,borderpad=.36,borderaxespad=.26)
    a.text(2.5e7,1.e-3,'$g^2 > ak$',color=OCHRE,ha='right',fontsize=6.7)
    d=records('coherence')
    d=[r for r in d if r['T_s']>=1.e-12]
    x=np.array([r['T_s'] for r in d])
    a=axes[2]
    a.set_xscale('log');a.set_yscale('log')
    a.set(xlim=(6.e-13,2.0e-5),ylim=(1.e-18,5.e1),xlabel=r'Coherence time $T_c$ (s)',ylabel=r'Rate (yr$^{-1}$)')
    log_ticks(a.xaxis,[-12,-10,-8,-6]);log_ticks(a.yaxis,[-16,-12,-8,-4,0])
    styles=[('infinite_born','Bulk Born',RED,'--','o',1.12),('slab_born','Slab Born',VIOLET,'-.','s',1.22),
            ('inclusive','Inclusive',BLUE,':','^',1.04),('retained','Escaping',TEAL,'-','o',1.35)]
    for key,name,color,ls,mark,width in styles:
        val=np.array([r[key] for r in d])
        if key=='retained':
            val=val+.5*np.array([r['inclusive_remainder'] for r in d])
        a.plot(x,val,color=color,ls=ls,lw=width,marker=mark,markersize=2.7,markeredgewidth=.35,
               markeredgecolor='white',label=name)
    a.legend(loc='upper left',frameon=False)
    f.savefig(target/'mixing.pdf',metadata={'CreationDate':None,'Title':'Mode splitting and photon emission at fixed spin strength'})
    plt.close(f)
def transparency(target):
    # Left: rotating-frame local response at 10 meV. Right: conditional
    # auxiliary projection at the matched 25 meV direction. No slab lifetime.
    f=plt.figure(figsize=(7.02,2.37))
    ax=[f.add_axes(b) for b in [[.086,.185,.388,.66],[.594,.185,.39,.66]]]
    for a,title in zip(ax,['(a)  Shared transition, 10 meV','(b)  Auxiliary source at a dark crossing']):
        a.set_title(title,loc='left',fontsize=8.15,fontweight='bold',color=INK,pad=6.7)
        a.set_axisbelow(True)
        a.grid(axis='y',lw=.5,color=GRID)
        a.set_yscale('log')
    a=ax[0]
    x=np.r_[np.linspace(0,1,500),np.linspace(1.05,60,900)]
    b=A/1000.;C=D0*.02;h=2*ETA/16
    def local(x):
        d=x*1.e-12
        w=d+.01
        G=1j/(A-1j*d+C*C/(b-1j*d))
        n=np.sqrt(1+h*G)
        return np.exp(-2*w*n.imag*.1/HC),(A*A+d*d)*abs(G)**2
    amp,weak=local(x)
    a.plot(x,amp,color=TEAL,lw=1.6)
    a.plot(x,weak,color=RED,ls='--',lw=1.45)
    e=records('eit_local')[0]
    d=e['shift_peV']
    v,z=local(d)
    assert abs(v/e['attenuation_factor']-1.)<1.e-9 and abs(z/e['intensity_over_bare']-1.)<1.e-9
    a.vlines(d,1.e-18,1.8,color=GRAY,ls=':',linewidth=.85)
    for val,color in [(v,TEAL),(z,RED)]:
        a.scatter([d],[val],s=18,facecolor=color,edgecolor='white',lw=.5,zorder=5)
    a.set(xlabel=r'Detuning $\delta$ (peV)',ylabel='Intensity ratio',ylim=(2.e-18,5.),xlim=(-.3,60.))
    log_ticks(a.yaxis,[-16,-12,-8,-4,0]);a.set_xticks([0,10,20,30,40,50,60])
    a.text(33,1.3e-2,'Propagation',color=TEAL,fontsize=7.05)
    a.text(33,1.1e-7,'Bright source',color=RED,fontsize=7.05)
    a.text(d+1.65,9.e-17,'Phase match',color=GRAY,fontsize=6.95)
    a=ax[1]
    a.set_xscale('log')
    r=np.geomspace(1.e-6,10,500)
    wt=1/(1+2*r**2)
    u=C/np.sqrt(Q*ETA)
    a.plot(r,wt,color=BLUE,lw=1.5,label=r'Auxiliary weight $Z_s^D$')
    a.plot(r,wt*r*r/(.001+r*r),color=VIOLET,ls='--',lw=1.5,label=r'Photon weight, $b/k=10^{-3}$')
    a.vlines(u,1.e-10,1.,color=GRAY,ls=':',linewidth=.9)
    for val,color in [(1/(1+2*u*u),BLUE),(u*u/((.001+u*u)*(1+2*u*u)),VIOLET)]:
        a.scatter([u],[val],s=18,facecolor=color,edgecolor='white',lw=.5,zorder=5)
    a.set(xlabel=r'Control to mixing ratio $|C|/g$',ylabel='Integrated weight',xlim=(.85e-6,10),ylim=(2.e-10,2.9))
    a.text(5.e-6,3.e-2,r'$|C|/g=2.63\times10^{-6}$',fontsize=6.9,color=GRAY)
    log_ticks(a.yaxis,[-9,-6,-3,0]);log_ticks(a.xaxis,[-6,-4,-2,0])
    a.legend(loc='lower right',frameon=False,fontsize=6.9,borderaxespad=.48)
    f.savefig(target/'transparency.pdf',metadata={'CreationDate':None,'Title':'Shared and distinct transition responses at transparency'})
    plt.close(f)
def plate(target):
    root=Path(mpl.get_data_path())/'fonts'/'ttf'
    for name,t in [('DVS','DejaVuSans.ttf'),('DVSB','DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(root/t)))
    p=Canvas(str(target/'slab.pdf'),pagesize=(504,134),invariant=1,initialFontName='DVS')
    p.setTitle('Direct and reciprocal fields and inclusive spectral weight')
    p.setAuthor('')
    p.setLineCap(1);p.setLineJoin(1)
    def tx(x,y,t,sz=7.4,col=INK,anc='left',bold=False):
        p.setFont('DVSB' if bold else 'DVS',sz)
        p.setFillColor(HexColor(col))
        fun={'left':p.drawString,'right':p.drawRightString,'mid':p.drawCentredString}[anc]
        fun(x,y,t)
    def ln(x,y,x1,y1,col=INK,lw=.7,dash=None):
        p.setLineWidth(lw)
        p.setStrokeColor(HexColor(col))
        p.setDash(dash or [])
        p.line(x,y,x1,y1)
        p.setDash([])
    def rec(x,y,w,h,col):
        p.setFillColor(HexColor(col));p.rect(x,y,w,h,stroke=0,fill=1)
    def ar(x,y,x1,y1,col,lw=1.3,l=5.):
        u=complex(x1-x,y1-y)
        u=u/abs(u)
        ln(x,y,x1-.7*u.real,y1-.7*u.imag,col,lw)
        t=complex(x1,y1)
        p.setFillColor(HexColor(col));path=p.beginPath();path.moveTo(x1,y1)
        for k in (1,-1):
            z=t-l*u+k*.4j*l*u
            path.lineTo(z.real,z.imag)
        path.close();p.drawPath(path,stroke=0,fill=1)
    tx(3,122.8,'(a)  Radiation from a spin wave',8.35,bold=True)
    tx(233,122.8,'(b)  Inclusive rate and outgoing flux',8.35,bold=True)
    tx(500,122.8,'10⁻¹⁶ yr⁻¹',7.75,GRAY,'right')
    ln(219,7,219,117,GRID,.75)
    x0,x1=63,153
    rec(x0,21,x1-x0,87,'#E7F1F6')
    for x in [x0,x1]:
        ln(x,21,x,108,BLUE,1.1)
    tx(108,97,'Magnetic slab',7.3,BLUE,'mid',True)
    tx(32,97,'Vacuum',7.1,GRAY,'mid');tx(181,97,'Vacuum',7.1,GRAY,'mid')
    ln(30,45,187,45,GRAY,.5,[2.2,2.4])
    ar(108,45,144,69,RED,1.65)
    tx(123,62,'q',8.6,RED,'mid',True)
    ar(144,45,144,68,GRAY,.75,3.8)
    tx(146,51.5,'β',7.5,INK)
    ar(108,45,144,45,GRAY,.75,3.8)
    tx(125,35.4,'p',8,INK,'mid');tx(129,33.9,'z',5.9,INK,'mid')
    ln(108,45,63,62,TEAL,1.2);ln(108,45,153,62,TEAL,1.2)
    ar(63,62,17,86,TEAL,1.4);ar(153,62,199,86,TEAL,1.4)
    p.setFillColor(HexColor(INK));p.circle(108,45,2.25,fill=1,stroke=0)
    tx(22,57,'Left',7.25,TEAL,'mid',True);tx(22,47.7,'flux',7.25,TEAL,'mid',True)
    tx(192,57,'Right',7.25,TEAL,'mid',True);tx(192,47.7,'flux',7.25,TEAL,'mid',True)
    ln(x0,13,x1,13,INK,.55);ln(x0,10,x0,16);ln(x1,10,x1,16)
    rec(84,8,48,10,'#FFFFFF');tx(108,10.6,'L = 1 mm',7.35,INK,'mid')
    ar(24,21,44,21,GRAY,.7,3.7);ar(24,21,24,35,GRAY,.7,3.7)
    tx(49,19,'z',7,GRAY);tx(16,33,'x',7,GRAY)
    d=[r for r in records('partition') if r['control']==0][-1]
    e=[r for r in records('escaping') if r['control']==0][-1]
    factor=1.e16
    y=d['all']*factor;op=d['open']*factor;closed=d['closed']*factor
    dark=d['dirichlet']*factor
    flux=(e['retained']+.5*e['inclusive_remainder'])*factor
    assert abs(flux-(op-dark))<.0004
    a=234;z=500;w=z-a
    m=a+op/y*w;f=a+flux/y*w
    tx(a,103,'Total conversion rate',7.75,INK,'left',True)
    tx(z,103,f'{y:.3f}',8.1,INK,'right',True)
    rec(a,77,m-a-.6,18,BLUE);rec(m+.6,77,z-m-.6,18,'#526675')
    tx((a+m)/2,83.6,f'Open cone   {op:.3f}',7.55,'#FFFFFF','mid',True)
    tx((m+z)/2,83.6,f'Closed   {closed:.3f}',7.05,'#FFFFFF','mid',True)
    ln(a,74,a,57,GRAY,.62);ln(m,74,m,57,GRAY,.62)
    ln(z,74,z,57,GRAY,.62,[1.6,1.9])
    rec(a,36,f-a-.6,18,TEAL)
    rec(f+.6,36,m-f-1.2,18,'#8C572B')
    rec(m+.6,36,z-m-.6,18,BG)
    tx((a+f)/2,42.4,f'Escaping   {flux:.3f}',7.5,'#FFFFFF','mid',True)
    tx((f+m)/2,42.5,f'Dark   {dark:.3f}',7.4,'#FFFFFF','mid',True)
    tx((m+z)/2,42.4,'No far field',7.25,GRAY,'mid')
    tx(a,18,'Fraction reaching the two faces',7.4,INK)
    tx(z,17.6,f'{100*flux/y:.1f}%',8.55,TEAL,'right',True)
    p.showPage();p.save()
def run(target=None):
    dest=Path(target) if target else ROOT/'figures'
    dest.mkdir(exist_ok=True,parents=True)
    mix(dest);transparency(dest);plate(dest)
    print('Figures written to',dest.name)
if __name__=='__main__':run()
