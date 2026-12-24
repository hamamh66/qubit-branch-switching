"""Time-integrated readout and its inversion. H. Hamam."""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(os.environ.get('FIGURES','../Figures'));out.mkdir(exist_ok=True)
a=np.loadtxt('results/area.csv',delimiter=',',skiprows=1)
r=.36
c=np.pi/4-.5
k=(np.sqrt(1-r*r)*np.arccos(r)/2-(1-r)*np.pi/4)/(1+r)
x=np.linspace(0,16,301)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,(l,h)=plt.subplots(1,2,figsize=(7.35,2.75),layout='constrained')
l.plot(x,k*(1+x)/(1+c*(1+x)),color='#154E87',label='Exact ratio')
l.errorbar(a[:,0],a[:,4],yerr=1.96*a[:,5],fmt='o',ms=4,color='#e56723',capsize=2,label='Simulated')
l.set(xlabel='Refresh rate λ',ylabel='Integrated ratio',title='(a) Fixed source pair',xticks=[0,4,8,12,16])
l.legend(frameon=False,fontsize=8,loc='lower right')
h.plot(x,(1+c*(1+x))**2/k,color='#154E87')
h.set(xlabel='Refresh rate λ',ylabel='Inverse slope',title='(b) Error amplification',xticks=[0,4,8,12,16])
for ax in [l,h]:ax.grid(alpha=.17)
fig.savefig(out/'area.pdf',metadata={'Author':'H. Hamam','CreationDate':None})
