import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'mathtext.fontset':'dejavusans','font.size':9,'axes.linewidth':0.6,
  'axes.edgecolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#191919',
  'grid.color':'#e6e6e6','grid.linewidth':0.5,'legend.frameon':False,'lines.linewidth':1.6})
BLUE,ORANGE,AQUA='#257de0','#f47230','#00b894'
SEQ=['#9cc3f0','#5a9ce8','#1a5fae']   # one hue, light->dark (t = 0.1, 0.5, 1)
TXT='#191919'

# Fig 1: norms vs t
TS,nh,na,nb=np.load('norms.npy')
fig,ax=plt.subplots(figsize=(4.6,2.9))
for y,c,ls,lab in [(nh,BLUE,'-',r'$\|h(t)\|_H$'),(na,ORANGE,'--',r'$\|\partial_\alpha h(t)\|_H$'),(nb,AQUA,'-.',r'$\|\partial_\beta h(t)\|_H$')]:
    ax.plot(TS,y,color=c,ls=ls,label=lab)
ax.set_xscale('log'); ax.set_xlabel(r'$t$'); ax.set_ylabel('norm in $H=L^2(0,1)$')
ax.grid(True,which='major'); ax.set_xlim(1e-6,1); ax.set_ylim(0,None)
ax.legend(loc='upper left',fontsize=8)
fig.tight_layout(); fig.savefig('Fig1.pdf'); fig.savefig('Fig1.png',dpi=200); plt.close(fig)

# Fig 2: profiles
d=np.load('profiles.npz'); x,TP,prof=d['x'],d['TP'],d['prof']
fig,axs=plt.subplots(1,2,figsize=(6.6,3.0),sharey=False)
for j,(ax,lab) in enumerate(zip(axs,[r'$|\partial_\alpha h(x,t)|$',r'$|\partial_\beta h(x,t)|$'])):
    for i,(t,c,ls) in enumerate(zip(TP,SEQ,['-','--','-.'])):
        ax.plot(x,abs(prof[i,j+1]),color=c,ls=ls,label=r'$t=%g$'%t)
    ax.set_xlabel(r'$x$'); ax.set_ylabel(lab); ax.set_title('A' if j==0 else 'B',fontsize=10,color=TXT,loc='left',fontweight='bold')
    ax.grid(True); ax.set_xlim(0,1); ax.set_ylim(0,None)
hd,lb=axs[0].get_legend_handles_labels()
fig.legend(hd,lb,loc='upper center',ncol=3,fontsize=8,bbox_to_anchor=(0.5,1.0),handlelength=2.8,columnspacing=2.0)
fig.tight_layout(rect=(0,0,1,0.9)); fig.savefig('Fig2.pdf'); fig.savefig('Fig2.png',dpi=200); plt.close(fig)

# Fig 3: Remark 4.5
R=np.load('rem45.npy'); L=float(np.load('rem45_L.npy')[0])
fig,ax=plt.subplots(figsize=(4.6,2.9))
ll=np.linspace(0,27,50)
ax.plot(ll,L*ll,color='#999999',lw=1.0,ls='--')
ax.text(19.5,L*19.5-0.55,r'$L\,\log\lambda_k,\ L=%.4f$'%L,fontsize=8,color='#666666')
ax.plot(R[:,1],R[:,2],'o',color=BLUE,ms=5,mec='white',mew=1.0)
for k,l,s in R[:,:3]:
    ax.annotate(r'$k=10^{%d}$'%round(np.log10(k)) if k>1 else r'$k=1$',(l,s),textcoords='offset points',xytext=(-8,7),fontsize=7,color='#666666')
ax.set_xlabel(r'$\log\lambda_k$'); ax.set_ylabel(r'$\sup_{0<t\leq 1}|\partial_\beta m_k(t)|$')
ax.set_xlim(0,27.5); ax.set_ylim(0,4.4); ax.grid(True)
fig.tight_layout(); fig.savefig('Fig3.pdf'); fig.savefig('Fig3.png',dpi=200); plt.close(fig)
print('ok')
