from evaluate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
F=Path('figures');F.mkdir(exist_ok=True)
df=pd.read_csv(R/'test_decisions.csv');raw=pd.read_csv(D/'all.csv')
assert len(raw)==150000 and raw.active.sum()==30000 and not raw.duplicated(['slot','device']).any()
assert np.isfinite(raw.values).all()
pd.testing.assert_frame_equal(raw,pd.concat([pd.read_csv(D/(s+'.csv')) for s in ['train','validation','test']],ignore_index=True))
g=raw[['gain1','gain2','gain3']].values.reshape(-1,3,50,3);w=10**(raw.power_dbm.values.reshape(-1,3,50)/10)
for j in range(3):
 i=sum(w[:,l]*g[:,l,:,j] for l in range(3) if l!=j)
 assert np.allclose(10*np.log10(i),raw.interference_dbm.values.reshape(-1,3,50)[:,j],rtol=0,atol=1e-6)
 assert np.allclose(10*np.log10(w[:,j]*g[:,j,:,j]/(i+1e-10)),raw.sinr_db.values.reshape(-1,3,50)[:,j],rtol=0,atol=1e-6)
assert len(df)==31500 and df.power_dbm.between(10,20).all()
for s in ['train','validation']:
 a=raw[(raw.active==1)&(raw.split==(1 if s=='train' else 2))].sort_values(['slot','channel','cell'])[['slot','device']]
 a['target_dbm']=15+5*np.load(R/'labels.npz')[s].ravel()
 a.to_csv(D/(s+'_targets.csv'),index=False)
df['block']=(df.slot-851)//5
rows=[]
for (name,k),a in df.groupby(['method','block'],sort=False):
 assert a.device.nunique()==len(a)==150
 r=a.rate_mbps.values
 rows.append([name,k,a.sinr_db.mean(),a.ber.mean(),r.sum()/5,r.mean()**2/(r*r).mean(),a.utility.mean(),(a.interference_mw>1e-7).mean(),a.power_dbm.mean()])
b=pd.DataFrame(rows,columns=['method','block','SINR_dB','BER','Mbps','Jain','utility','exceed','power_dBm']);b.to_csv(R/'blocks.csv',index=False)
ix=np.random.default_rng(719).integers(0,30,(10000,30));s=[];delta=[]
for m,a in b.groupby('method',sort=False):
 for metric in b.columns[2:]:
  x=a[metric].values
  for v,tab in [(x,s),(b[b.method=='Hybrid'][metric].values-x,delta)]:
   tab.append([m,metric,v.mean(),v.std(ddof=1),*np.quantile(v[ix].mean(1),[.025,.975])])
for name,tab in [('summary',s),('hybrid_minus_baseline',delta)]:
 pd.DataFrame(tab,columns=['method','metric','mean','sd','low','high']).to_csv(R/(name+'.csv'),index=False)
print(b.groupby('method').mean().round(7).to_string());print(delta[-14:-11])
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
def save(n,label):
 plt.ylabel(label);plt.grid(axis='y',alpha=.2);plt.tight_layout()
 for ext in ['png','pdf']:plt.savefig(F/('Fig'+str(n)+'.'+ext),dpi=300)
 plt.close()
for n,metric,label in [(3,'SINR_dB','Mean link SINR (dB)'),(4,'BER','Approximate bit error probability'),(5,'Jain','Jain index of device rates')]:
 plt.figure(figsize=(8,3.6))
 for j,(m,k,v,sd,l,h) in enumerate(row for row in s if row[1]==metric):
  plt.errorbar(j,v,yerr=[[v-l],[h-v]],fmt='o',capsize=5,color='#b44921' if m=='Hybrid' else '#165776')
 plt.xticks(range(7),b.method.unique());save(n,label)
conv=pd.read_csv(R/'convergence.csv');plt.figure(figsize=(8,3.6))
plt.plot(range(1,101),1e3*(conv.Hybrid-conv.DE),color='#165776');plt.axhline(0,color='gray',lw=.8);plt.xlabel('Generation');save(6,'Hybrid minus DE utility (× 10⁻³)')
loss=pd.read_csv(R/'loss.csv');a=loss[loss.model=='DResL'];print(a.loc[a.validation.idxmin()])
plt.figure(figsize=(8,3.6))
for k in ['train','validation']:plt.plot(a.epoch,a[k],label=k.capitalize())
plt.xlabel('Epoch');plt.legend();save(7,'Normalized power MSE')
print('Checks passed')
