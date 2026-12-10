import numpy as np
d=np.load('results_fd.npz'); res=d['res']; KS=d['KS']; TS=d['TS']; DEL=d['DELTAS']
def Hn(c): return np.sqrt((abs(c)**2).sum(axis=0))
h,Sa,Sb=res[:,:,0],res[:,:,1],res[:,:,2]
print("time grid: %d points in [%.0e, %.1f]"%(len(TS),TS[0],TS[-1]))
for nm,X in [('h',h),('S_a',Sa),('S_b',Sb)]:
    n=Hn(X); i=n.argmax(); print("max_t ||%s|| = %.4e at t=%.3e"%(nm,n[i],TS[i]))
print("\nFD relative sup-errors")
for i,dl in enumerate(DEL):
    hap,ham,hbp,hbm=[res[:,:,3+4*i+j] for j in range(4)]
    Da=(hap-ham)/(2*dl); Db=(hbp-hbm)/(2*dl)
    print("delta=%.0e  E_alpha=%.3e  E_beta=%.3e"%(dl,Hn(Sa-Da).max()/Hn(Sa).max(),Hn(Sb-Db).max()/Hn(Sb).max()))
print("\nTruncation: sup_t ||sum_{K<k<=401}||/sup_t||sum_{k<=401}||")
for nm,K in [(25,49),(50,99),(100,199)]:
    print(K, ["%.3e"%(Hn(X[nm:]).max()/Hn(X).max()) for X in (h,Sa,Sb)])
np.save('norms.npy',np.vstack([TS,Hn(h),Hn(Sa),Hn(Sb)]))
