"""Matched MATLAB/Python Park-Miller stream. Power in mW internally."""
import numpy as np,pandas as pd
from pathlib import Path
D=Path('data');D.mkdir(exist_ok=True)
def generate():
 s=271828
 def stream(n):
  nonlocal s
  for i in range(n):
   s=s*16807%2147483647
   yield s/2147483647
 def U(n):return np.fromiter(stream(n),float,n)
 k=np.arange(150000); t=k//150+1; u=k%150; c=u//50; h=u%10; g=u%50//10
 B=np.array([[0,0],[500,0],[250,433.0127018922193]])
 r=30+200*U(150);a=2*np.pi*U(150)
 xy=B[np.arange(150)//50]+np.stack([r*np.cos(a),r*np.sin(a)],1)
 dist=np.linalg.norm(xy[:,None]-B,axis=2)
 G=10**(-(32+32*np.log10(dist[u]))/10)*(-np.log(U(450000).reshape(-1,3)))
 H=G.reshape(1000,3,50,3).transpose(0,2,1,3)
 P=10+10*U(150000); H=H*10**(P.reshape(1000,3,50).transpose(0,2,1)[:,:,:,None]/10)
 I=((H.sum(2)[:,:,None,:]-H).transpose(0,2,1,3).reshape(-1,3)[k,c])
 direct=G[k,c];active=(t-1)%5==g
 df=pd.DataFrame(dict(slot=t,device=u+1,cell=c+1,channel=h+1,group=g+1,active=active.astype(int),M=4*4**(u%3),gain1=G[:,0],gain2=G[:,1],gain3=G[:,2],gain_db=10*np.log10(direct),interference_dbm=10*np.log10(I),sinr_db=P+10*np.log10(direct/(I+1e-10)),power_dbm=P,split=1+(t>700).astype(int)+(t>850).astype(int)))
 df.to_csv(D/'all.csv',index=False,float_format='%.12g')
 for j,name in enumerate(['train','validation','test'],1):df[df.split==j].to_csv(D/(name+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':generate()
