import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'mathtext.fontset':'dejavusans','font.size':9,'axes.linewidth':0.6,
  'axes.edgecolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','grid.color':'#e6e6e6','grid.linewidth':0.5,'legend.frameon':False})
D=json.load(open('identify.json')); R=[r for r in D['rows'] if r['rel']>0]
d=np.array([r['delta'] for r in R]); em=np.array([r['err_mean'] for r in R]); ex=np.array([r['err_max'] for r in R])
sl=np.polyfit(np.log(d),np.log(em),1)[0]; print("fitted slope (mean) %.3f"%sl, "max-err slope %.3f"%np.polyfit(np.log(d),np.log(ex),1)[0])
c0=D['c0']
fig,ax=plt.subplots(figsize=(4.6,3.0))
ax.loglog(d,4/c0*d,color='#999999',ls='--',lw=1.0); ax.text(1.2e-3,4/c0*1.2e-3*0.35,r'$4\delta/c_0$ (Corollary 6.2)',fontsize=8,color='#666666',rotation=24)
ax.loglog(d,ex,'o-',color='#f47230',ms=5,mec='white',mew=1.0,lw=1.4,label='maximum over 5 noise realizations')
ax.loglog(d,em,'s-',color='#257de0',ms=5,mec='white',mew=1.0,lw=1.4,label='mean over 5 noise realizations')
ax.set_xlabel(r'noise level $\delta=\|y^\delta-F(p^\dagger)\|_{L^2(\tau,T)}$'); ax.set_ylabel(r'$|\alpha^\delta-\alpha^\dagger|+|\beta^\delta-\beta^\dagger|$')
ax.grid(True,which='major'); ax.legend(fontsize=8,loc='upper left')
fig.tight_layout(); fig.savefig('Fig4.pdf'); fig.savefig('Fig4.png',dpi=200)
