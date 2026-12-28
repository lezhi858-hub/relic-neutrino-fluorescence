"""Regenerate every numerical table. Run inside an unpacked copy of this folder.
No external files, previous calculations, or network are consulted.
"""
from pathlib import Path
import os, sys, contextlib
BASE=Path(__file__).resolve().parent
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
if not __debug__:raise RuntimeError("Do not disable assertions (python -O).")
os.chdir(BASE)

class Tee:
    def __init__(self,f):self.f=f
    def write(self,s):
        sys.__stdout__.write(s)
        self.f.write(s)
        return len(s)
    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()

def main():
    import numpy,scipy,mpmath,platform,matplotlib,reportlab
    import vertex,operator_test,kinematic_limits,dilation_review,same_port,resonant_sector
    import aperture,constitutive,mode_audit,radiating_slab,oblique
    import sideband,dephasing,paper_slab,thermal_slab,thermal_remainder,figures,summary,moment_scan
    print("Python",platform.python_version(),"NumPy",numpy.__version__,"SciPy",scipy.__version__,"mpmath",mpmath.__version__)
    print("Matplotlib",matplotlib.__version__,"ReportLab",reportlab.Version)
    for method in (vertex.scaling,operator_test.geom,operator_test.test_angle,
                   operator_test.helstrom_example,kinematic_limits.run,dilation_review.run,
                   same_port.run,dephasing.run,resonant_sector.run,sideband.run,
                   aperture.run,constitutive.run,mode_audit.run,radiating_slab.run,
                   oblique.run,paper_slab.scan,paper_slab.full_run,moment_scan.run,thermal_slab.run,
                   thermal_remainder.run,
                   summary.run,figures.run):
        print("\n--- "+method.__module__+"."+method.__name__+" ---",flush=True)
        with mpmath.workdps(15):
            method()
    print("\nCompleted. All internal numerical checks passed.")
if __name__=="__main__":
    with open('checks.txt','w',encoding='utf8',newline='\n') as logfile,contextlib.redirect_stdout(Tee(logfile)):
        main()
