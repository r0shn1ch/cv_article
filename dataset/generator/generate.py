from worlds import *
import json,shutil,hashlib,time,sys,concurrent.futures as cf,zipfile,io
root=Path(__file__).resolve().parent
folder=root/'dataset'
folder.mkdir(exist_ok=True)
def write(i,meta,x,a,b,m,regions):
 split='train' if i<2160 else ('validation' if i<2430 else 'test')
 path=folder/split
 path.mkdir(exist_ok=True)
 name=f's{i:04}'
 meta.update(id=name,split=split,fps=12,size=[256,144],frames=33,instances=[name+'_A',name+'_B'])
 tmp=path/(name+'.tmp')
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for k,v in dict(x=x,deltaA=x^a,deltaB=x^b,mask=m,opened=regions).items():
   q=io.BytesIO();np.save(q,v);z.writestr(k+'.npy',q.getvalue())
 with np.load(tmp) as d:
  assert np.array_equal(d['x']^d['deltaA'],a) and np.array_equal(d['x']^d['deltaB'],b)
 meta['sha256']=hashlib.sha256(tmp.read_bytes()).hexdigest()
 tmp.replace(path/(name+'.npz'))
 (path/(name+'.json')).write_text(json.dumps(meta,separators=(',',':')),encoding='utf-8')
def make(ren,i,thread):
 for trial in range(48):
  meta=setup(ren,i,trial)
  x=[];a=[];b=[];m=[];regions=[]
  for cam,poses in meta['trajectory']:
   fr,l=ren.render(cam,poses)
   fa,la=ren.render(cam,poses,1)
   fb,lb=ren.render(cam,poses,2)
   x.append(fr);a.append(fa);b.append(fb)
   m.append(((l==128)+2*(l==255)).astype('uint8'))
   regions.append(((l==128)&(la==255)).astype('uint8')+2*((l==255)&(lb==128)).astype('uint8'))
  ren.clear()
  m=np.stack(m);regions=np.stack(regions)
  sizes=np.stack([(m==v).sum((1,2)) for v in [1,2]])
  over=(regions>0).sum((1,2))
  if (sizes>80).sum(1).min()<18 or sizes.mean(1).min()<380 or over.max()<90 or (over>24).sum()<3:continue
  meta.update(visible_frames=(sizes>80).sum(1).tolist(),visible_px=sizes.sum(1).tolist(),overlap_px=int(over.sum()),overlap_frames=int((over>24).sum()),attempt=trial)
  x,a,b=map(np.stack,[x,a,b])
  for k,t in enumerate([a,b],1):
   assert np.abs(x.astype('i2')-t.astype('i2'))[m==k].mean()>1
  return thread.submit(write,i,meta,x,a,b,m,regions)
 raise RuntimeError(i)
if __name__=='__main__':
 ren=Renderer(256,2)
 print(ren.ctx.info['GL_RENDERER'])
 pending=[];t=time.time()
 with cf.ThreadPoolExecutor(3) as pool:
  for i in range(int(sys.argv[1]),int(sys.argv[2])):
   if any(folder.glob(f'*/s{i:04}.json')):continue
   if shutil.disk_usage(root).free<45e9:raise RuntimeError('disk')
   pending.append(make(ren,i,pool))
   if len(pending)>5:pending.pop(0).result()
   print(i,round(time.time()-t,1),flush=True)
  for q in pending:q.result()
 print('OK')
