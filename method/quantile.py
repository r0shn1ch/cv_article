if __package__:
 from .consensus import *
else:
 from consensus import *
alt=root/'quantiles'
alt.mkdir(exist_ok=True)
def gather(x,m,mats):
 n,h,w,_=x.shape
 inv=np.linalg.inv(mats)
 corners=np.array([[0,0,1],[w,h,1]]).T
 pts=(inv@corners)[:,:2]
 small=np.floor(pts.min((0,2))).astype(int)
 big=np.ceil(pts.max((0,2))).astype(int)
 size=tuple(map(int,big-small))
 inv[:,:2,2]-=small
 plate=[];valid=[]
 for a,frame,mask in zip(inv,x,m):
  plate.append(cv.warpAffine(frame,a[:2],size,flags=cv.INTER_LINEAR))
  valid.append(cv.warpAffine(1-dilate(mask,2),a[:2],size,flags=cv.INTER_NEAREST)>0)
 vis=np.stack(valid);values=np.stack(plate)
 bright=values.astype('int16').sum(-1)
 bright[~vis]=999
 inds=np.argsort(bright,axis=0)
 count=vis.sum(0)
 iy,ix=np.indices(count.shape)
 def pick(fraction):
  t=inds[np.floor(fraction*np.maximum(count-1,0)).astype(int),iy,ix]
  return values[t,iy,ix]
 high=np.mean([pick(a) for a in [.7,.78,.85,.92]],axis=0)
 high[count==0]=0
 low=pick(.2)
 low[count==0]=0
 ref=np.dstack([high,low,count]).astype('float32')
 out=np.stack([cv.warpAffine(ref,a[:2],(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP) for a in inv])
 return np.rint(out).clip(0,255).astype('uint8')
def work(i):
 dest=alt/f'{i:03}.npy'
 if dest.exists():return
 with np.load(root/'real'/f'{i:03}.npz') as q:x,m=q['x'],q['m']
 with np.load(cache/f'{i:03}.npz') as q:mats=q['motion']
 np.save(dest,gather(x,m,mats));print(i,flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(4) as q:list(q.map(work,range(50)))
 print('OK')
