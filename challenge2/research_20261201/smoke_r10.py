"""Mixed-precision gradient check using old Train-Noisy-derived estimates only."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
import torch,numpy as np,json,time

def main():
 split=json.loads((R/'noisy_adaptation_r10/split.json').read_text());assert split['complete'] and not split['provided_clean_used'];root=R/split['teacher_root']/split['teacher_dir'];names=split['speech_train'][:2]
 with np.load(root/(names[0].removesuffix('.wav')+'.npz')) as a:s=a['pseudo_speech'][512:16896].copy()
 with np.load(root/(names[1].removesuffix('.wav')+'.npz')) as a:n=a['pseudo_noise'][512:16896].copy()
 x=torch.from_numpy((s+n)[None]).to('xpu');target=torch.from_numpy(s[None]).to('xpu');scale=x.std().clamp_min(1e-4);x=x/scale;target=target/scale;torch.set_num_threads(4);bridge()
 from models.predictor.tfgridnet import TFGridNet
 strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt',frozen=False).to('xpu').eval();model.requires_grad_(True)
 with torch.no_grad():reference=model(x,sr=16000).detach()
 started=time.time()
 with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000);loss=(y-target).square().mean()
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3.);torch.xpu.synchronize();relative=float(torch.linalg.vector_norm(y.detach()-reference)/torch.linalg.vector_norm(reference));passed=bool(torch.isfinite(loss)) and bool(torch.isfinite(norm)) and relative<.02
 j={'passed':passed,'provided_clean_used':False,'files':names,'precision':'BF16 autocast, FP32 stored weights and parameter gradients','relative_output_difference_vs_FP32':relative,'finite_loss':bool(torch.isfinite(loss)),'gradient_norm':float(norm),'seconds':time.time()-started,'optimizer_updates':0};(R/'noisy_adaptation_r10/precision_smoke.json').write_text(json.dumps(j,indent=2));print(json.dumps(j));assert passed
if __name__=='__main__':main()
