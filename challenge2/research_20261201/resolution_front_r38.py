"""64ms common-noise covariance analysis with unchanged 8ms hop and waveform grid."""
import sys
import common_blue_r17 as q
from common_blue_r17 import R
import json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft

if __name__=='__main__':
 q.enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2]
 q.dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:48000]
 data=q.Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);source=json.loads((R/'noisy_only_cache/train_noise_bank_r9/complete.json').read_text())['input_files'][0];x,sr=sf.read(data/'train/noisy'/source,dtype='float64');assert sr==16000 and x.shape==(48000,);error=float(abs(q.dec(q.enc(x))-x).max());assert error<1e-10
 q.main(prefix='r38_resolution',root_name='research_r38',diagnostic_name='resolution_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.6,reference_threshold=.35)
 for suffix in ['front75','front100','front115','delta25','delta50','delta75']:
  p=R/'runs'/('r38_resolution_'+suffix)/'inference_complete.json';m=json.loads(p.read_text());m.update({'analysis_fft':1024,'analysis_hop':128,'analysis_window_ms':64,'Noisy_analysis_roundtrip_max_error':error,'reference_speech_source':'Original frozen Noisy-only bank, unchanged for controlled resolution comparison'});p.write_text(json.dumps(m,indent=2))
