"""Independent comparison to the retained numerical snapshot after reproduce.py."""
from pathlib import Path
import csv,math
root=Path(__file__).resolve().parent
current=root/'tables'
baseline=root/'baseline'
def read(f):
    with f.open(encoding='utf8') as fp:
        return list(csv.DictReader(fp))
def run():
    checks=0
    tab=sorted(baseline.glob('*.csv'))
    assert len(tab)==27
    assert set(x.name for x in current.glob('*.csv'))==set(x.name for x in tab)
    for name in ('slab','mixing','transparency'):
        f=root/'figures'/(name+'.pdf')
        assert f.read_bytes().startswith(b'%PDF-') and f.stat().st_size>1000
    worst=(0.,'')
    for file in tab:
        computed=current/file.name
        rows=read(computed)
        orig=read(file)
        assert len(rows)==len(orig)>0,file.name
        for n,(one,two) in enumerate(zip(orig,rows),start=2):
            assert list(one)==list(two)
            for col,s in one.items():
                r=two[col]
                label=f'{file.name} line {n} field {col}'
                checks+=1
                try:a=float(s)
                except ValueError:
                    assert r==s,label
                    continue
                b=float(r)
                assert math.isfinite(a) and math.isfinite(b),label
                # Residuals may differ at nearly zero. Physical quantities and
                # tiny nonzero rates are compared in relative units only.
                tol=2.e-7
                if any(t in col for t in ('error','_err','rel_','_rel','_diff','violation',
                                         'eigen_margin','mode_residue','quadrature','relative_balance',
                                         'relative_reciprocity','max_dark_excess')) or (
                         file.name=='passive.csv' and col=='delta'):
                    assert abs(b)<=max(5.e-6,10*abs(a)),(label,a,b)
                    continue
                if col in ('subdivisions',):continue
                if file.name=='passive.csv' and col=='minimum':
                    assert abs(b-a)<1.e-7,(label,a,b)
                    continue
                if file.name in ('oblique.csv','slab.csv','angular_sup.csv'):
                    tol=5.e-6
                if a==0:
                    assert abs(b)<1.e-25,(label,a,b)
                else:
                    err=abs(b/a-1.)
                    if err>worst[0]:worst=(err,label)
                    assert err<tol,(label,a,b)
        print(file.name,len(rows),'rows OK')
    assert 'All internal numerical checks passed.' in (root/'checks.txt').read_text(encoding='utf8')
    print(f'Checked {checks} entries in {len(tab)} files. Max physical relative change {worst[0]:.3g}',worst[1])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    run()
