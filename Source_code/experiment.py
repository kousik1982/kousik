import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd
from scipy.special import erfc,softmax
from pathlib import Path
D=Path('data');R=Path('results');R.mkdir(exist_ok=True)
rng=np.random.default_rng(314159)
def load(name):
 d=pd.read_csv(D/(name+'.csv'));d=d[d.active==1].sort_values(['slot','channel','cell'])
 return (d[['gain1','gain2','gain3']].values.reshape(-1,3,3),d[['interference_dbm','sinr_db','gain_db','power_dbm']].values.reshape(-1,3,4),d.M.values.reshape(-1,3),d.device.values.reshape(-1,3))
def radio(H,p):
 w=10**(p/10);s=w*H.diagonal(axis1=-2,axis2=-1)
 i=(w[...,0:1]*H[...,0,:]+w[...,1:2]*H[...,1,:]+w[...,2:3]*H[...,2,:])-s
 return s/(i+1e-10),np.maximum(i,0)
def score(H,p):
 z,i=radio(H,p)
 return (np.log1p(z)-.25*np.log1p(i/1e-7)).mean(-1)
def teacher(H):
 grid=np.indices((3,3,3)).reshape(3,-1).T*5.+10
 return grid[score(H[:,None],grid).argmax(1)]
class Net:
 def __init__(self,widths,res=False):
  self.par=[];self.res=res;self.t=0
  for a,b in zip(widths,widths[1:]):self.par.extend([rng.normal(size=(a,b))*np.sqrt(2/a),np.zeros(b)])
  self.m=[np.zeros_like(v) for v in self.par];self.v=[v.copy() for v in self.m]
 def forward(self,x):
  self.X=[x];self.Z=[]
  for j,(w,b) in enumerate(zip(self.par[::2],self.par[1::2])):
   z=x@w+b
   if self.res and j in (1,3,5):
    a=self.X[j-1];n=min(a.shape[1],z.shape[1]);z[:,:n]+=a[:,:n]
   self.Z.append(z);x=np.maximum(0,z) if 2*j+2<len(self.par) else z;self.X.append(x)
  return x
 def update(self,dy):
  self.t+=1;grad=[None]*len(self.par);skip={}
  for j in reversed(range(len(self.Z))):
   if j<len(self.Z)-1:dy=dy*(self.Z[j]>0)
   if self.res and j in (1,3,5):
    a=self.X[j-1];n=min(a.shape[1],dy.shape[1]);q=np.zeros_like(a);q[:,:n]=dy[:,:n];skip[j-1]=q
   grad[2*j]=self.X[j].T@dy;grad[2*j+1]=dy.sum(0)
   dy=dy@self.par[2*j].T+skip.get(j,0)
  for p,m,v,g in zip(self.par,self.m,self.v,grad):
   m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
   p-=.001*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
def fit(name,x,y,xv,yv,res):
 net=Net([x.shape[1]]+([64,64,128,128,64,32] if res else [32,16])+[1],res)
 best=np.inf
 for e in range(100):
  idx=rng.permutation(len(x))
  for j in range(0,len(x),64):
   k=idx[j:j+64];err=net.forward(x[k])-y[k];net.update(2*err/len(k))
  a,b=[np.mean((net.forward(u)-v)**2) for u,v in [(x,y),(xv,yv)]]
  history.append([name,e+1,a,b])
  if b<best:best=b;params=[p.copy() for p in net.par]
  if e%20==0:print(name,e,a,b,flush=True)
 net.par=params;save(name,net);return net
def save(name,net):np.savez(R/(name+'.npz'),*net.par)
def features(x):return np.concatenate([np.roll(x,i,axis=1) for i in [-1,0,1]],axis=2).reshape(-1,12)
if __name__=='__main__':
 H,X,M,U=load('train');V,A,_,_=load('validation');T,B,L,ID=load('test')
 mu=X.mean((0,1));sd=X.std((0,1));np.savez(R/'scaler.npz',mean=mu,sd=sd)
 X,A,B=[(x-mu)/sd for x in (X,A,B)]
 y,yv=[(teacher(h).reshape(-1,1)-15)/5 for h in (H,V)]
 np.savez(R/'labels.npz',train=y,validation=yv)
 history=[]
 net=fit('DResL',X.reshape(-1,4),y,A.reshape(-1,4),yv,True)
 cnn=fit('CNN',features(X),y,features(A),yv,False)
 pd.DataFrame(history,columns=['model','epoch','train','validation']).to_csv(R/'loss.csv',index=False)
 from evaluate import run
 run(H,X,V,A,T,B,L,ID,net,cnn)
