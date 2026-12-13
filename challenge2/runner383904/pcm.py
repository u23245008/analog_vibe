"""PCM16 round-to-nearest with explicit range, no reference-dependent scaling."""
import numpy as np
def nearest(y):
 return np.clip(np.rint(np.asarray(y,dtype=float)*32768),-32768,32767)/32768
