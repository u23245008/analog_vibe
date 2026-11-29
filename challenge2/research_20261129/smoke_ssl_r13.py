"""Noisy-only feature precision and input-gradient smoke check; zero updates."""
import sys
from ssl_teacher_r13 import R,bridge,load_ssl,features
from pathlib import Path
import torch,numpy as np,soundfile as sf,json,time

def main():
 bridge();torch.set_num_threads(4);root=R/'noisy_adaptation_r13';split=json.loads((root/'split.json').read_text());assert split['complete'] and not split['provided_clean_used'] and not split['validation_audio_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);x,sr=sf.read(data/'train/noisy'/split['speech_train'][0],dtype='float32');n,nsr=sf.read(R/split['noise_bank_root']/'residuals'/split['noise_train'][0],dtype='float32');assert sr==nsr==16000 and x.shape==n.shape==(48000,);x=torch.from_numpy(x[512:17152][None]).to('xpu');n=torch.from_numpy(n[512:17152][None]).to('xpu');m=load_ssl(torch.float32)
 with torch.no_grad():reference=features(m,x)
 m.to(dtype=torch.bfloat16)
 with torch.no_grad(),torch.autocast('xpu',dtype=torch.bfloat16):target=features(m,x).detach()
 difference=float(torch.linalg.vector_norm(reference-target)/torch.linalg.vector_norm(reference));y=(x+.05*n).detach().requires_grad_(True);started=time.time()
 with torch.autocast('xpu',dtype=torch.bfloat16):f=features(m,y)
 loss=(1-torch.nn.functional.cosine_similarity(f,target,dim=-1)).mean();loss.backward();norm=float(y.grad.norm());assert difference<.05 and bool(torch.isfinite(loss)) and np.isfinite(norm) and norm>0 and all(not p.requires_grad for p in m.parameters());j={'passed':True,'provided_clean_used':False,'validation_audio_used':False,'optimizer_updates':0,'feature_relative_difference_BF16_vs_FP32':difference,'input_gradient_norm':norm,'all_SSL_weights_frozen':True,'seconds_forward_and_backward':time.time()-started,'source':'Public GAP DeWavLM-Omni','Noisy_file':split['speech_train'][0]};(root/'ssl_smoke.json').write_text(json.dumps(j,indent=2));print(json.dumps(j),flush=True)
if __name__=='__main__':main()
