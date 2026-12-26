import numpy as np,csv,json
from pathlib import Path
def run(path):
 data=list(csv.DictReader((path/'scores.csv').open()))
 assert len(data)==50*len({x['method'] for x in data})
 nums=['mask','outside','motion','frame','mask_edges','uncovered','without_first']
 modes=list(dict.fromkeys(x['method'] for x in data))
 stats={}
 for name,ids in [('all',range(50)),('first',range(25)),('last',range(25,50))]:
  rng=np.random.default_rng(45102)
  ids=list(ids);n=len(ids)
  idx=rng.integers(0,n,(20000,n))
  # Adjacent videos sometimes share a location. Sensitivity, not a grouping by author.
  chunks=[np.arange(j,min(n,j+5)) for j in range(0,n,5)]
  blocks=rng.integers(0,len(chunks),(20000,len(chunks)))
  def contrast(x,y):
   gain=lambda u,v:100*(1-u/v)
   g=gain(x.mean(),y.mean())
   draws=gain(x[idx].sum(1),y[idx].sum(1))
   bs=lambda a:np.array([a[t].sum() for t in chunks])[blocks].sum(1)
   block=gain(bs(x),bs(y))
   loo=gain(x.sum()-x,y.sum()-y)
   return dict(gain=float(g),ci=np.percentile(draws,[2.5,97.5]).tolist(),block=np.percentile(block,[2.5,97.5]).tolist(),loo=[float(loo.min()),float(loo.max())],wins=int((x<y).sum()),median=float(np.median(gain(x,y))),n=n)
  t={}
  for k in modes:
   rows=[a for a in data if a['method']==k and int(a['case']) in ids]
   assert [int(v['case']) for v in rows]==ids
   t[k]=np.array([[float(v[l]) for l in nums] for v in rows])
   assert np.isfinite(t[k][:,[0,1,2,3,4,6]]).all()
  stats[name]=dict(metrics={k:dict(zip(nums,[float(np.nanmean(c)) if np.isfinite(c).any() else None for c in v.T])) for k,v in t.items()},
   comparisons={a:{b:contrast(t[a][:,0],t[b][:,0]) for b in modes if b!=a} for a in ['lora','synthetic','temporal','base_temporal','hint','hint_lora','hint_corrected','full']})
 return stats
if __name__=='__main__':
 p=Path(__file__).parent
 if (p/'measurements').exists():p=p/'measurements'
 v=run(p)
 ref=json.loads((p/'summary.json').read_text())
 def equal(x,y):
  if isinstance(x,dict):
   assert x.keys()==y.keys()
   for k in x:equal(x[k],y[k])
  elif x is None:assert y is None
  else:assert np.allclose(x,y,atol=1e-10)
 equal(v,ref)
 print('All saved statistics match.')
 for key in ('wide', 'rose', 'propainter', 'hint_lora', 'hint_corrected'):
  info=v['all']['comparisons']['full'][key]
  print(f"Full vs {key}: {info['gain']:.3f}% reduction, {info['wins']}/{info['n']} clips")
