from evaluate import *
from concurrent.futures import ProcessPoolExecutor
def one(seed):
 t,_,_,_=load('test')
 df=pd.read_csv(R/'test_decisions.csv')
 g=df[df.method=='DResL'].power_dbm.values.reshape(-1,3)
 rows=[]
 for name,guide in [('DE',None),('Hybrid',g)]:
  p,tr=de(t,guide,seed);z,i=radio(t,p)
  rows.append([seed,name,*[tr[j-1] for j in [5,10,25,50,100]],.18*np.log2(1+z).sum()/150])
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(3) as pool:
  data=sum(pool.map(one,range(991,996)),[])
 pd.DataFrame(data,columns=['seed','method','g5','g10','g25','g50','g100','Mbps']).to_csv(R/'seeds.csv',index=False)
