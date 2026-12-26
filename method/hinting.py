import cv2,numpy as np
def hint(x,m,aux):
 z,q=aux
 result=x.copy()
 for t in range(len(x)):
  b=cv2.dilate(m[t].astype('uint8'),np.ones((5,5),'uint8'))
  if b.mean()>.87 or not b.any():continue
  rough=cv2.inpaint(x[t],b,4,cv2.INPAINT_NS)
  support=np.clip(z[t,:,:,3].astype('f')/6,0,1)*np.exp(-z[t,:,:,4].astype('f')/12)
  ref=rough.astype('f')+(z[t,:,:,:3].astype('f')-rough)*support[...,None]
  alpha=cv2.GaussianBlur(b.astype('f'),(5,5),.8)[...,None]
  result[t]=np.clip(x[t]+alpha*(ref-x[t]),0,255).astype('uint8')
 return result
