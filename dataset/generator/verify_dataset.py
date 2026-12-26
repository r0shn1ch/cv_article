from pathlib import Path
import numpy as np,hashlib,collections,csv,json,shutil,concurrent.futures as cf,cv2,io
root=Path(__file__).resolve().parent
folder=root/'dataset'
def audit(i):
 split='train' if i<2160 else 'validation' if i<2430 else 'test'
 p=folder/split/f's{i:04}.npz'
 meta=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))
 assert meta['split']==split and meta['scene']==i
 buf=p.read_bytes()
 assert hashlib.sha256(buf).hexdigest()==meta['sha256']
 with np.load(io.BytesIO(buf),allow_pickle=False) as d:
  x=d['x'];a=x^d['deltaA'];b=x^d['deltaB'];m=d['mask'];o=d['opened']
 assert a.shape==b.shape==x.shape==(33,144,256,3)
 assert x.dtype==np.uint8 and m.shape==o.shape==x.shape[:-1]
 assert (o[m!=o]==0).all() and (m<=2).all() and m.min()==0
 assert int((o>0).sum())==meta['overlap_px']>0
 assert len(set(hashlib.sha256(f).digest() for f in x))==33
 for k,y in enumerate([a,b],1):
  mask=m==k
  assert (mask.sum((1,2))>80).sum()>=18
  assert mask.sum()==meta['visible_px'][k-1]
  assert np.abs(x[mask].astype('i2')-y[mask]).mean()>1
  assert len(set(hashlib.sha256(f).digest() for f in y))==33
  assert np.abs(x[mask].astype('i2')-y[mask]).max()>15
 return dict(id=meta['id'],seed=meta['seed'],split=split,setting=meta['setting'],A=meta['kinds'][0],B=meta['kinds'][1],A_color=meta['colors'][0],B_color=meta['colors'][1],overlap_frames=meta['overlap_frames'],overlap_px=meta['overlap_px'],sha256=meta['sha256'],input_sha256=hashlib.sha256(x).hexdigest(),frames=33,bytes=len(buf))
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as q:
  records=[]
  for i,item in enumerate(q.map(audit,range(2700))):
   records.append(item)
   if i%50==0:print(i,flush=True)
 assert all(len(set(q[k] for q in records))==2700 for k in ['seed','input_sha256','sha256','id'])
 assert len(set((q['setting'],q['A'],q['B'],q['A_color'],q['B_color'],q['seed']) for q in records))==2700
 with (folder/'manifest.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
 byenv=collections.defaultdict(set)
 for x in records:byenv[x['setting']].add(x['split'])
 assert len(byenv)==300 and all(len(v)==1 for v in byenv.values())
 assert set(collections.Counter(x['setting'] for x in records).values())=={9}
 counts=collections.Counter(x[k] for x in records for k in ['A','B'])
 print(counts);assert len(counts)==30
 print(collections.Counter(x['split'] for x in records))
 print('OK',len(records))
