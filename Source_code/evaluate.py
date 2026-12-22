from experiment import *
def actor(H,X,V,A,B):
 global rng
 import experiment
 experiment.rng=np.random.default_rng(314159)
 rng=np.random.default_rng(678)
 a=Net([12,64,32,28]);grid=np.indices((3,3,3)).reshape(3,-1).T*5.+10
 best=-np.inf;curve=[]
 for e in range(100):
  idx=rng.permutation(len(X))
  for j in range(0,len(X),64):
   k=idx[j:j+64];out=a.forward(X[k].reshape(-1,12));pr=softmax(out[:,:27],axis=1)
   action=(pr.cumsum(1)<rng.random((len(k),1))).sum(1)
   adv=score(H[k],grid[action])-out[:,27]
   pr[np.arange(len(k)),action]-=1
   a.update(np.column_stack([pr*adv[:,None],-adv])/len(k))
  val=score(V,grid[a.forward(A.reshape(-1,12))[:,:27].argmax(1)]).mean()
  curve.append(val)
  if val>best:best=val;weights=[w.copy() for w in a.par]
 a.par=weights;save('actor',a);np.savetxt(R/'actor_validation.txt',curve)
 return grid[a.forward(B.reshape(-1,12))[:,:27].argmax(1)]
def de(H,guide=None,seed=991):
 gen=np.random.default_rng(seed);n=len(H);rows=np.arange(n)[:,None];cols=np.arange(40)
 P=gen.uniform(10,20,(n,40,3));f=score(H[:,None],P);trace=[]
 for j in range(1,101):
  # Distinct non-target donors, one shared index schedule per generation.
  a,b,c=np.array([gen.choice(cols[cols!=l],3,False) for l in cols]).T
  mutant=P[:,a]+.5*(P[:,b]-P[:,c])
  mask=gen.random(P.shape)<.9;mask[rows,cols,gen.integers(3,size=(n,40))]=True
  trial=np.where(mask,np.clip(mutant,10,20),P)
  if guide is not None and j%5==0:trial[np.arange(n),f.argmin(1)]=guide
  v=score(H[:,None],trial);P=np.where((v>f)[...,None],trial,P);f=np.maximum(v,f)
  trace.append(f.max(1).mean())
 return P[np.arange(n),f.argmax(1)],trace
def run(H,X,V,A,T,B,L,ID,net,cnn):
 guide=np.clip(15+5*net.forward(B.reshape(-1,4)).reshape(-1,3),10,20)
 methods={'Probe':B[:,:,3]*np.load(R/'scaler.npz')['sd'][3]+np.load(R/'scaler.npz')['mean'][3],'Fixed':np.full_like(guide,15),'DResL':guide,'CNN':np.clip(15+5*cnn.forward(features(B)).reshape(-1,3),10,20),'Actor':actor(H,X,V,A,B)}
 methods['DE'],d=de(T);methods['Hybrid'],h=de(T,guide)
 pd.DataFrame({'DE':d,'Hybrid':h}).to_csv(R/'convergence.csv',index=False)
 pieces=[]
 for name,p in methods.items():
  z,i=radio(T,p);r=np.log2(1+z)*.18
  ber=2*(1-1/np.sqrt(L))/np.log2(L)*erfc(np.sqrt(1.5*z/(L-1)))
  pieces.append(pd.DataFrame(dict(method=name,slot=np.repeat(np.arange(851,1001),30),device=ID.ravel(),channel=np.tile(np.repeat(np.arange(1,11),3),150),power_dbm=p.ravel(),sinr_db=10*np.log10(z.ravel()),interference_mw=i.ravel(),ber=ber.ravel(),rate_mbps=r.ravel(),utility=np.repeat(score(T,p),3))))
 pd.concat(pieces).to_csv(R/'test_decisions.csv',index=False)
if __name__=='__main__':
 H,X,_,_=load('train');V,A,_,_=load('validation');T,B,L,ID=load('test')
 z=np.load(R/'scaler.npz');X,A,B=[(x-z['mean'])/z['sd'] for x in (X,A,B)]
 def restore(name,widths,res):
  n=Net(widths,res);n.par=list(np.load(R/(name+'.npz')).values());return n
 run(H,X,V,A,T,B,L,ID,restore('DResL',[4,64,64,128,128,64,32,1],True),restore('CNN',[12,32,16,1],False))
