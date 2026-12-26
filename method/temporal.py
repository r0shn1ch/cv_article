"""Separate diagnostic. Standard score always uses unmodified CASPER decoder output."""
import numpy as np,cv2 as cv
from pathlib import Path
root=Path(__file__).parent
def correct(pred,mask,z,q):
 # Inputs consist exclusively of restored RGB, user's mask and aligned source observations.
 src=pred[mask].astype('f')
 a=z[mask].astype('f')
 v=a[:,:3]
 support=np.clip((a[:,3]-1)/5,0,1)*np.exp(-a[:,4]/16)*(.52+.48*np.exp(-a[:,5]/40))
 h=q[mask].astype('f')
 delta=(src-v).mean(-1)
 weight=np.clip((delta+2)/12,0,1)*np.clip((h[:,6]-3)/6,0,1)*np.exp(-np.maximum((h[:,:3]-src).mean(-1)-5,0)/12)
 v=v+(h[:,:3]-v)*weight[:,None]
 support*=np.exp(-np.maximum(0,(src-v).mean(-1)-8)/15)
 support*=np.exp(-np.maximum(0,np.abs(src-v).mean(-1)-28)/28)
 out=pred.copy()
 out[mask]=np.rint(src+np.minimum(.9,support[:,None])*(v-src)).clip(0,255).astype('uint8')
 return out
def get_aux(i,path):
 with np.load(path/f'temporal/{i:03}.npz') as raw:z=raw['v']
 return z,np.load(path/f'quantiles/{i:03}.npy')
if __name__=='__main__':
 a=[];p=root.parent/'v2'
 for i in range(1,81):
  with np.load(p/f'real/{i:03}.npz') as raw:m=raw['m']>0;gt=raw['gt'].astype('f')
  x=np.load(p/f'pred/wide/{i:03}.npy')
  y=correct(x,m,*get_aux(i,p))
  a.append([np.abs(v[m]-gt[m]).mean() for v in [x,y]])
 v=np.array(a);print(v.mean(0),100*(1-v[:,1].mean()/v[:,0].mean()),(v[:,1]<v[:,0]).sum())

