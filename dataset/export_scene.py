"""python export_scene.py test/s0672.npz"""
import numpy as np, cv2, sys, hashlib, json
from pathlib import Path
src=Path(sys.argv[1])
meta=json.loads(src.with_suffix('.json').read_text())
assert hashlib.sha256(src.read_bytes()).hexdigest()==meta['sha256']
dest=Path.cwd()/src.stem
dest.mkdir(exist_ok=True)
def write(key,frames):
 out=cv2.VideoWriter(str(dest/(key+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),meta['fps'],tuple(meta['size']))
 assert out.isOpened()
 for frame in frames:out.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
 out.release()
with np.load(src,allow_pickle=False) as d:
 x=d['x']
 write('input',x)
 for j,k in enumerate('AB',1):
  write('without_'+k,x^d['delta'+k])
  write('mask_'+k,np.repeat((d['mask']==j)[...,None],3,axis=-1).astype('uint8')*255)

