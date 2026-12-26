"""Refine the predicted colours of pixels inside the removal mask.

The full method applies this function after the CASPER-Wan decoder.
The uncorrected ablation uses the decoder output directly.
Run this module to check the observation-count example with NumPy.
"""
import numpy as np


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


def check_observations():
    # Three masked points and one unmasked point. With two observations,
    # zero dispersion and an eight-level residual, the correction is 1/5.
    image = np.full((1, 1, 4, 3), 80, dtype=np.uint8)
    mask = np.array([[[True, True, True, False]]])
    stats = np.zeros((*mask.shape, 6), dtype=np.uint8)
    stats[..., :3] = 72
    stats[..., 3] = [0, 1, 2, 2]
    bright = np.zeros((*mask.shape, 7), dtype=np.uint8)
    bright[..., :3] = 72
    bright[..., 6] = stats[..., 3]
    actual = correct(image, mask, stats, bright)
    expected = image.copy()
    expected[0, 0, 2, :] = 78
    np.testing.assert_array_equal(actual, expected)
    print("Zero, one and two observations and the unmasked pixel verified.")


if __name__ == "__main__":
    check_observations()
