from evaluate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
def sweep(groups):
 raw=pd.read_csv(D/'test.csv')
 d=raw[(raw.slot-1)%groups==raw.group-1].sort_values(['slot','channel','cell'])
 t=d[['gain1','gain2','gain3']].values.reshape(-1,3,3)
 x=d[['interference_dbm','sinr_db','gain_db','power_dbm']].values
 z=np.load(R/'scaler.npz');x=(x-z['mean'])/z['sd']
 n=Net([4,64,64,128,128,64,32,1],True);n.par=list(np.load(R/'DResL.npz').values())
 q=np.clip(15+5*n.forward(x).reshape(-1,3),10,20)
 rows=[]
 for name,p in [('Fixed',np.full_like(q,15)),('DResL',q),('DE',de(t)[0]),('Hybrid',de(t,q)[0])]:
  rate=.18*np.log2(1+radio(t,p)[0]).sum()/150
  rows.append([groups*30,name,rate,rate/(groups*30)])
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(3) as pool:rows=sum(pool.map(sweep,range(1,6)),[])
 df=pd.DataFrame(rows,columns=['devices','method','Mbps','Mbps_per_device']);df.to_csv(R/'load.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(9,3.6))
 for ax,col,label in zip(axes,['Mbps','Mbps_per_device'],['Aggregate rate (Mbps)','Mean rate per device (Mbps)']):
  for (m,a),ls in zip(df.groupby('method',sort=False),['-','-','-','--']):ax.plot(a.devices,a[col],ls,marker='o' if m!='Hybrid' else None,label=m)
  ax.set(xticks=[30,60,90,120,150],xlabel='Registered devices',ylabel=label);ax.grid(alpha=.2)
 axes[1].legend(fontsize=8);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig('figures/Load.'+ext,dpi=300)
