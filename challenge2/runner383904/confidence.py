"""One continuous Noisy-only uncertainty gate, independent of filenames/labels."""
import numpy as np
def strength(x,b,maximum,gate):
 x=np.asarray(x,dtype=float);b=np.asarray(b,dtype=float)
 snr=10*np.log10((np.mean(b*b)+1e-20)/(np.mean((x-b)**2)+1e-20))
 v=np.clip((snr-float(gate['threshold_dB']))/float(gate['transition_dB']),-60,60)
 return float(maximum)/(1+np.exp(v))
