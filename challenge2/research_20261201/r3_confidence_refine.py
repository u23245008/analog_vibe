"""Fixed reference-free phase correction and consensus noise attenuation.

Only completed Noisy-derived outputs are opened. No metrics or Clean paths.
Phase correction retains baseline magnitudes. Attenuation is bounded and
protects narrow spectral peaks to reduce damage to voiced harmonics.
"""
import sys
from pathlib import Path
import sys
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R / 'model_env/Lib/site-packages'))
import json,argparse
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from scipy.ndimage import gaussian_filter

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='r2_safe_balanced50');p.add_argument('--prefix',default='r3');p.add_argument('--only-consensus',action='store_true');args=p.parse_args()
    assert Path(args.base).name==args.base and Path(args.prefix).name==args.prefix
    parents = [args.base] + [f'r3_bsrnn_{s}_level' for s in ['medium', 'xlarge', 'xlarge_dns']]
    meta = [json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents]
    assert all(m['complete'] and m['provided_clean_used_in_inference'] is False for m in meta)
    names = sorted(meta[0]['input_files'])
    assert len(names) == 164 and all(set(m['input_files']) == set(names) for m in meta)
    recipes = [(f'phase{k}_{int(a*100)}', k, a, 0.) for k in range(1, 4) for a in [.25, .5]]
    recipes += [(f'consensus_{int(db*10)}', 0, 0., db) for db in [.3, .6, 1.2]]
    recipes += [('phase1_25_consensus6', 1, .25, .6)]
    if args.only_consensus:recipes=[r for r in recipes if r[1]==0]
    prefix=args.prefix+'_'
    pending = [r for r in recipes if not (R/'runs'/(prefix+r[0])/'inference_complete.json').exists()]
    for tag, *_ in pending:
        (R/'runs'/(prefix+tag)).mkdir(exist_ok=True)
    for name in names:
        waves = [sf.read(R/'runs'/p/name, dtype='float32') for p in parents]
        x, sr = waves[0]
        assert sr == 16000 and all(s == sr and v.shape == x.shape for v, s in waves)
        specs = [stft(v, nperseg=400, noverlap=300)[2] for v, _ in waves]
        X = specs[0]; mag = np.abs(X); eps = 1e-8
        # Agreement on less energy is necessary for suppressing a bin.
        log_ratios = np.stack([np.log(np.abs(Y)+eps)-np.log(mag+eps) for Y in specs[1:]])
        consensus = gaussian_filter(np.maximum.reduce(log_ratios), sigma=(1.5, 2.))
        peakness = mag/(gaussian_filter(mag, sigma=(3., 0.))+eps)
        protection = np.clip((peakness-1.3)/1.2, 0., 1.)
        for tag, k, alpha, db in pending:
            phase = np.angle(X)
            if k:
                Y = specs[k]; ym = np.abs(Y)
                cross = X*np.conj(Y)
                cross_re = gaussian_filter(cross.real, sigma=(2., 1.))
                cross_im = gaussian_filter(cross.imag, sigma=(2., 1.))
                denom = np.sqrt(gaussian_filter(mag**2, sigma=(2., 1.))*gaussian_filter(ym**2, sigma=(2., 1.)))+eps
                coherence = np.clip(np.hypot(cross_re, cross_im)/denom, 0., 1.)
                confidence = np.clip((coherence-.7)/.3, 0., 1.)
                delta = np.angle(Y*np.conj(X))
                phase += alpha*confidence*np.clip(delta, -np.pi/4, np.pi/4)
            gain = 1.
            if db:
                # No amplification and at most the fixed dB bound; preserve peaks.
                bounded = np.clip(consensus, -db*np.log(10)/20, 0.)
                gain = np.exp(bounded*(1.-.8*protection))
            Z = mag*gain*np.exp(1j*phase)
            y = istft(Z, nperseg=400, noverlap=300)[1][:len(x)]
            assert y.shape == x.shape and np.isfinite(y).all()
            sf.write(R/'runs'/(prefix+tag)/name, np.clip(y, -1, 1-1/32768), sr, subtype='PCM_16')
    for tag, k, alpha, db in pending:
        (R/'runs'/(prefix+tag)/'inference_complete.json').write_text(json.dumps({
            'complete': True, 'provided_clean_used_in_inference': False,
            'input_files': names, 'parents': parents, 'fixed_global_recipe': True,
            'phase_expert_index': k, 'phase_alpha': alpha, 'attenuation_bound_db': db,
            'reference_gain_or_time_fitted': False,
            'algorithm': 'coherence-gated phase correction; all-expert consensus attenuation with spectral-peak protection'
        }, indent=2))
        print(prefix+tag, flush=True)

if __name__ == '__main__':
    main()
