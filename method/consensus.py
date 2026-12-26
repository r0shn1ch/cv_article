"""Input-only camera registration and robust estimates from unoccluded observations."""
from pathlib import Path
import cv2 as cv,numpy as np,sys,time,warnings
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
cache=root/'temporal'
cache.mkdir(exist_ok=True)
cv.setNumThreads(1)
def dilate(m,r):
 return cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(r*2+1,r*2+1)))
def track(g,h,m,n):
 a=cv.goodFeaturesToTrack(g,600,.002,4,mask=255-dilate(m,4)*255,blockSize=5)
 if a is None or len(a)<5:return np.eye(3)
 b,ok,_=cv.calcOpticalFlowPyrLK(g,h,a,None,winSize=(15,15),maxLevel=2)
 c,flag,_=cv.calcOpticalFlowPyrLK(h,g,b,None,winSize=(15,15),maxLevel=2)
 H,W=m.shape
 uv=np.rint(b[:,0]).astype(int)
 good=(ok[:,0]>0)&(flag[:,0]>0)&(np.linalg.norm((a-c)[:,0],axis=1)<.65)&(dilate(n,3)[uv[:,1].clip(0,H-1),uv[:,0].clip(0,W-1)]==0)
 if good.sum()<4:return np.eye(3)
 p=a[:,0][good];q=b[:,0][good]
 M,inliers=cv.estimateAffinePartial2D(p,q,method=cv.RANSAC,ransacReprojThreshold=.78,maxIters=300)
 if M is None or inliers.sum()<4 or abs(M[0,0]-1)>.15:return np.eye(3)
 mask=inliers[:,0]>0
 # Scale and shift without rotation for digitally augmented tripod captures.
 for _ in range(3):
  u=p[mask].mean(0);v=q[mask].mean(0)
  dp=p[mask]-u;dq=q[mask]-v
  s=(dp*dq).sum()/max(1.,(dp*dp).sum())
  trans=v-s*u
  mask=np.linalg.norm(s*p+trans-q,axis=1)<.75
  if mask.sum()<4:return np.eye(3)
 if abs(s-1)>.13 or abs(trans).max()>25:return np.eye(3)
 return np.array([[s,0,trans[0]],[0,s,trans[1]],[0,0,1.]])
def compute(x,m):
 n,h,w,_=x.shape
 gray=[cv.cvtColor(v,cv.COLOR_RGB2GRAY) for v in x]
 mats=[np.eye(3)]
 for j in range(1,n): mats.append(track(gray[j-1],gray[j],m[j-1],m[j])@mats[-1])
 mats=np.stack(mats)
 corners=np.array([[0,0,1],[w,h,1]]).T
 inv=np.linalg.inv(mats)
 pts=(inv@corners)[:,:2]
 small=np.floor(pts.min((0,2))).astype(int)
 big=np.ceil(pts.max((0,2))).astype(int)
 if np.any(big-small>np.array([w,h])*2.4):
  mats[:]=np.eye(3);inv=mats.copy();small=np.zeros(2,dtype=int);big=np.array([w,h])
 size=tuple(map(int,big-small))
 inv[:,:2,2]-=small
 plate=[];valid=[]
 for a,frame,mask in zip(inv,x,m):
  plate.append(cv.warpAffine(frame,a[:2],size,flags=cv.INTER_LINEAR))
  valid.append(cv.warpAffine(1-dilate(mask,3),a[:2],size,flags=cv.INTER_NEAREST)>0)
 vis=np.stack(valid);values=np.stack(plate).astype(np.float32)
 count=vis.sum(0).astype('float32')
 values[~vis]=np.nan
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  med=np.nanmedian(values,axis=0)
  mae=np.abs(values-med).mean(-1)
  spread=np.nanmedian(mae,axis=0)
  q=np.nanpercentile(mae,78,axis=0)
 med=np.nan_to_num(med)
 spread=np.nan_to_num(spread,nan=255)
 q=np.nan_to_num(q,nan=255)
 ref=np.dstack([med,count,spread,q]).astype('float32')
 outputs=[]
 for a in inv:
  z=cv.warpAffine(ref,a[:2],(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
  outputs.append(z)
 return np.rint(np.stack(outputs)).clip(0,255).astype('uint8'),mats
def apply(i):
 path=cache/f'{i:03}.npz'
 if path.exists():return
 with np.load(root/'real'/f'{i:03}.npz') as a:x=a['x'];m=a['m']
 obs,mat=compute(x,m)
 np.savez(path,v=obs,motion=mat)
 print(i,round((obs[...,3][m>0]>2).mean(),3),flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(4) as q:list(q.map(apply,range(int(sys.argv[1]),int(sys.argv[2])+1)))
 print('OK')

