"""Differentiable object-level loss. Segmentation inputs optional. No thresholded predictions for training."""
if __package__:
 from .paired9 import paired
else:
 from paired9 import paired
import torch
import torch.nn.functional as F
def rim(m):
 return m+F.max_pool2d(-m,3,1,1)
def distance(p,q,w):
 return ((p-q).abs()*w).sum()/((torch.maximum(p,q)*w).sum()+1e-6)
def loss14(p,y,inside,edges,tracks,frames,seg=None,*,direct=False,cap=.25):
 assert 1<=frames<=33 and inside.any() and 0<=cap<=1
 prev,z=paired(p,y,inside,edges,[v for v in tracks if v[0].numel()>=8],0.)
 c,e,t=z[0],z[1],z[4]
 s=c*0;b=c*0
 if seg is not None:
  prob,teacher,truth,region=seg
  assert prob.ndim==3 and not truth.requires_grad and not teacher.requires_grad
  if direct:
   s=distance(prob,truth,region)
   b=distance(rim(prob),rim(truth),region)
  else:
   trust=region*(1-(teacher-truth).abs()).square()
   s=distance(prob,teacher,trust)
   trust=region*(1-(rim(teacher)-rim(truth)).abs()).square()
   b=distance(rim(prob),rim(teacher),trust)
 spatial=.35*c+.15*e+.2*(1+frames/33)*(.65*s+.35*b)
 temporal=cap*spatial*t/(spatial+t+1e-7)
 return spatial+temporal,torch.stack([c,e,s,b,t,spatial,temporal])
