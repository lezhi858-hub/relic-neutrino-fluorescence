"""Conventions and physical inputs for the fluorescence calculations.
This package requires no external datasets.
"""
from pathlib import Path
import csv
from math import pi, sqrt
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tables'

def table(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+'.csv')).open("w",encoding="utf8",newline="") as record:
        csvout=csv.writer(record,lineterminator="\n")
        csvout.writerow(header.split())
        csvout.writerows(rows)

# Nominal HZ and review benchmark. Natural units unless marked otherwise.
C_cm=29979245800.
HB=6.582119569509067e-16
HC=HB*C_cm
YEAR=31557600.
GF=1.1663787e-23
MIX=0.015
ND_CM=6.02e23
NV_CM=112.
VOL=40.
N=ND_CM*VOL
ND=ND_CM*HC**3
TEMP=1.95*8.617333262145179e-5
M=.050
Q=M*.5
TAU=1.e-5
A=HB/(2*TAU)
ELECTRON=510998.95
CHARGE=sqrt(4.*pi/137.035999)
D0=CHARGE/ELECTRON
ETA=ND*D0**2/2.
SIGMA=np.linalg.norm([20.,20.,.1])/(6*HC)
B1=YEAR*GF**2*MIX*NV_CM*HC**3*N/(2*pi*HB)
B2=B1*2
B3=B1*3
W0=B2*Q*Q
