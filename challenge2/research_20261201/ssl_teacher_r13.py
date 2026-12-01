"""Frozen robust speech-feature teacher for Noisy-only adaptation.
Public GAP-URGENet DeWavLM weights; no course code or reference waveforms.
"""
import sys
from infer_gap_r6 import R,W,bridge
import torch
import torch.nn.functional as F

def load_ssl(dtype=torch.bfloat16):
 from models.wavlm.WavLM import WavLM,WavLMConfig
 c=torch.load(W/'DeWavLM-Omni.pt',map_location='cpu',weights_only=True,mmap=True);m=WavLM(WavLMConfig(c['cfg']));m.load_state_dict(c['model'],strict=True);del c;m.requires_grad_(False);m.eval();m.feature_grad_mult=1.;return m.to(device='xpu',dtype=dtype)

def features(m,x):
 pad=(-x.shape[-1]+80)%320;x=F.pad(x,(0,pad));z=m.extract_features(x,output_layer=24,mask=False)[0]['layer_reps'][24].float();return F.layer_norm(z,z.shape[1:],eps=1e-6)

def load_predictor(weight):
 from models.predictor.tfgridnet import TFGridNet
 from infer_student_r8 import install_exact_istft_length
 if not getattr(TFGridNet,'_r13_exact_length',False):install_exact_istft_length(TFGridNet);TFGridNet._r13_exact_length=True
 c=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);m=TFGridNet(**c['cfg']);del c;c=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);assert not c['provided_clean_used'] and not c['validation_audio_used'];m.load_state_dict(c['model'],strict=True);return m.to('xpu')
