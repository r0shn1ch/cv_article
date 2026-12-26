"""Inputs are flattened samples. Correspondences and teacher labels are constants."""
import torch
def wm(v,w):
 return (v*w).sum()/w.sum().clamp_min(1e-8)
def paired(p,y,inside,spatial,tracks,u=0.,seg=None,feature=None):
 # RGB float [N,3], per-instance hidden selector [N].
 assert not y.requires_grad and 0<=u<=1
 e=p-y
 color=e[inside].abs().mean()
 a,b=spatial
 edge=(e[a]-e[b]).abs().mean() if a.numel() else color*0
 z=color*0
 shape=old=confidence=z
 if seg is not None:
  prob,teacher,truth,band=seg
  assert not teacher.requires_grad and not truth.requires_grad
  w=1+band
  old=1-((w*prob*truth).sum()+1e-6)/((w*(prob+truth-prob*truth)).sum()+1e-6)
  # Calibrate soft masks against the same frozen extractor on the paired target.
  trust=(1-(teacher-truth).abs()).square()
  confidence=wm(trust,w*truth)
  shape=confidence*(w*trust*(prob-teacher).abs()).sum()/((w*trust*torch.maximum(prob,teacher)).sum()+1e-6)
 temporal=[]
 for a,b,q,reveal in tracks:
  if a.numel():
   v=(e[a]-e[b]).abs().mean(-1)
   temporal.append(wm(v*(1+reveal),q))
 time=torch.stack(temporal).mean() if temporal else z
 identity=z if feature is None else feature
 loss=.35*color+.15*edge+.2*(1+u)*shape+.3*time+.1*u*identity
 return loss,torch.stack([color,edge,old,shape,time,confidence])
def combined(flow,keep,objects,scale):
 return flow+scale*(keep if not objects else .2*keep+.8*torch.stack(objects).mean())

