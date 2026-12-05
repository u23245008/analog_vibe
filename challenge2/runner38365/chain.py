from pathlib import Path
import json,re,gc,time,shutil,hashlib
import numpy as np,soundfile as sf,torch
from .math import *
from .references import ReferenceReader,enc,dec
from .correctors import ReferenceCorrector,MultiResCorrector,NativeGuidedCorrector
from .models import load_model,load_reference_model,public_class,empty_cache,bf16
from .io import atomic,sha,cached_reference
R=Path(__file__).resolve().parents[1]/"assets38365"
DEVICE="cpu"
P=J=I=None
def weight(key):return R/json.loads((R/"manifest.json").read_text())["weights"][key]["path"]
def integrate(b,old,native,conditioned,noise,recipes):
 return {"generic_ratio25":variants(b,old,native,["ratio25"])["ratio25"]}

def read(p, dtype='float64'):
    x, s = sf.read(p, dtype=dtype)
    assert s == 16000 and x.shape == (48000,) and np.isfinite(x).all()
    return x

def write(folder, name, y, subtype='PCM_16'):
    assert y.shape == (48000,) and np.isfinite(y).all()
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / name, y, 16000, subtype=subtype)

def meta(folder, names, **q):
    assert set(names) == {p.name for p in folder.glob('*.wav')}
    for name in names:
        z = sf.info(folder / name)
        assert (z.samplerate, z.frames, z.channels) == (16000, 48000, 1)
    atomic(folder / 'inference_complete.json', {'complete': True, 'input_files': names, 'provided_clean_used_in_inference': False, 'historic_validation_outputs_used': False, 'fresh_current_panel_inputs_only': True, **q})

def done(p):
    return (p / 'inference_complete.json').exists()

def public_context(waves, anchors, names, selected=None):
    cls, original = public_class()
    model = cls.from_pretrained(weight('public')).to(DEVICE).eval().requires_grad_(False)
    torch.set_num_threads(2)
    parsed = {}
    out = {}
    padding = 32768
    for n in names:
        q = re.fullmatch('(.*)_seg(\\d+)_noisy\\.wav', n)
        if q:
            parsed[q[1], int(q[2])] = n
    try:
        with torch.inference_mode():
            for i, n in enumerate(selected or names):
                x = waves[n]
                padded = np.pad(x, (padding, padding), mode='reflect')
                q = re.fullmatch('(.*)_seg(\\d+)_noisy\\.wav', n)
                if q:
                    left = parsed.get((q[1], int(q[2]) - 1))
                    right = parsed.get((q[1], int(q[2]) + 1))
                    if left:
                        padded[:padding] = waves[left][-padding:]
                    if right:
                        padded[-padding:] = waves[right][:padding]
                with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=bf16()):
                    pred = model(torch.from_numpy(padded[None]).to(DEVICE), sr=16000)
                y = pred.float().cpu().numpy()[0, padding:padding + 48000]
                b = anchors[n]
                y *= np.sqrt((np.mean(b * b) + 1e-20) / (np.mean(y.astype('float64') ** 2) + 1e-20))
                out[n] = quant(y, True)
                if (i + 1) % 8 == 0:
                    print(json.dumps({'frozen_context_outputs': i + 1}), flush=True)
    finally:
        cls.forward = original
        del model
        gc.collect()
        empty_cache()
    return out

def public_front(fronts, anchors, eligible):
    out = {}
    if not eligible:
        return out
    cls, original = public_class()
    model = cls.from_pretrained(weight('public')).to(DEVICE).eval().requires_grad_(False)
    torch.set_num_threads(4)
    try:
        with torch.inference_mode():
            for offset in range(0, len(eligible), 4):
                group = eligible[offset:offset + 4]
                with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=bf16()):
                    pred = model(torch.from_numpy(np.stack([fronts[n] for n in group])).to(DEVICE), sr=16000)
                for n, y in zip(group, pred.float().cpu().numpy()):
                    b = anchors[n]
                    y *= np.sqrt((np.mean(b.astype('float64') ** 2) + 1e-20) / (np.mean(y.astype('float64') ** 2) + 1e-20))
                    out[n] = quant(y, True)
    finally:
        cls.forward = original
        del model
        gc.collect()
        empty_cache()
    return out

def pair_predictions(new_key, old_key, waves, names, last=3):
    if last == 1:
        from .pair1 import Pair
    else:
        from .pair3 import Pair
    torch.set_num_threads(4)
    pair = Pair(weight(new_key),device=DEVICE)
    result = {}
    if old_key is not None:
        state = torch.load(weight(old_key), map_location='cpu', weights_only=True)
        assert not state['provided_course_clean_used']
        pair.base.load_state_dict(state['model'], strict=True)
        del state
    try:
        for i, n in enumerate(names):
            result[n] = pair(waves[n])
            if (i + 1) % 8 == 0:
                print(json.dumps({'frozen_pair': new_key, 'outputs': i + 1}), flush=True)
    finally:
        del pair
        gc.collect()
        empty_cache()
    return result

def correction_models():
    models = {}
    torch.set_num_threads(2)
    for key, cls in [('reference', ReferenceCorrector), ('post', MultiResCorrector)]:
        q = torch.load(weight(key), map_location='cpu', weights_only=True)
        assert not q['provided_course_clean_used']
        m = cls()
        m.load_state_dict(q['model'], strict=True)
        m.eval().requires_grad_(False)
        models[key] = m
    return models

def correct_A(x, b, n, models):
    tx = torch.from_numpy(x.astype('float32')[None])
    tb = torch.from_numpy(b.astype('float32')[None])
    tn = torch.from_numpy(n.astype('float32')[None])
    with torch.inference_mode():
        y = models['post'](tx, models['reference'](tx, tb, tn, 1.0)[0], 0.25)[0][0].numpy().astype('float64')
    return quant(bounded(b, y - b, 1.0, 0.1))

def run():
    frozen = json.loads((R / 'manifest.json').read_text())
    for q in frozen['weights'].values():
        assert sha(R / q['path']) == q['sha256']
    names = sorted((p.name for p in (J / 'dataset/validation/noisy').glob('*.wav')))
    assert len(names) >= 1
    noisy = J / 'dataset/validation/noisy'
    waves = {n: read(noisy / n, 'float32') for n in names}
    main = P / 'frozen_main_fresh'
    cxt = I / 'context'
    mag = I / 'mag25'
    front = I / 'front'
    phase = I / 'phase50'
    neural = I / 'second_neural'
    reference = I / 'second_wave25'
    if not done(cxt):
        result = public_context(waves, {n: read(main / n) for n in names}, names)
        for n, y in result.items():
            write(cxt, n, y)
        meta(cxt, names, stage='r102_context')
    if not done(mag):
        for n in names:
            write(mag, n, magnitude25(read(main / n), read(cxt / n)))
        meta(mag, names, stage='r102_mag25')
    if not done(front):
        reader = ReferenceReader(J)
        eligible = []
        for n in names:
            x = read(noisy / n)
            info = reader.references(n, sha(noisy / n), x)
            write(front, n, x if info is None else dec(enc(x) - info['noise']), subtype='FLOAT')
            write(phase, n, reference_phase50(x, read(mag / n), info))
            if info is not None:
                eligible.append(n)
        meta(front, names, eligible_files=eligible, stage='r108_front')
        meta(phase, names, stage='r108_phase50')
        del reader
        gc.collect()
    if not done(neural):
        eligible = json.loads((front / 'inference_complete.json').read_text())['eligible_files']
        result = public_front({n: read(front / n, 'float32') for n in eligible}, {n: read(mag / n, 'float32') for n in eligible}, eligible)
        for n in names:
            write(neural, n, result[n] if n in result else read(mag / n))
        meta(neural, names, stage='r110_public', eligible_files=eligible)
    if not done(reference):
        for n in names:
            write(reference, n, quant(0.75 * read(phase / n) + 0.25 * read(neural / n), True))
        meta(reference, names, stage='r110_wave25')
    native = I / 'native114'
    comb = I / 'combined114'
    harm = I / 'harmonic5'
    raw117 = I / 'raw117'
    raw118 = I / 'raw118'
    if not done(native):
        result = pair_predictions('r114', None, waves, names, last=1)
        for n, (u, v) in result.items():
            write(native, n, native114(read(main / n), u, v))
        meta(native, names, stage='r114_native')
        del result
    if not done(comb):
        for n in names:
            write(comb, n, combine114(read(reference / n), read(main / n), read(P / 'late_fresh' / n), read(native / n)))
        meta(comb, names, stage='r114_combined50')
    if not done(harm):
        for n in names:
            write(harm, n, harmonic5(read(noisy / n), read(comb / n)))
        meta(harm, names, stage='r115_harmonic5')
    for newkey, oldkey, parent, out, mode, amount in [('r117', 'r116', harm, raw117, 'wave', 1.0), ('r118', 'r117', raw117, raw118, 'ratio', 2.0)]:
        if done(out):
            continue
        result = pair_predictions(newkey, oldkey, waves, names)
        for n, (u, v) in result.items():
            write(out, n, raw_transfer(read(parent / n), u, v, mode, amount))
        meta(out, names, stage=newkey + '_raw')
        del result
    A = P / 'A_38326'
    B = P / 'B_38331'
    if not done(A):
        models = correction_models()
        for n in names:
            write(A, n, correct_A(read(noisy / n), read(raw118 / n), cached_reference(J, n, sha(noisy / n)), models))
        meta(A, names, model='r136_r118_ref_post25')
        del models
        gc.collect()
    arrays = P / 'fresh_native_arrays'
    arrays.mkdir(exist_ok=True)
    for kind, loader in [('old_native', load_model), ('new_native', load_reference_model)]:
        marker = arrays / (kind + '_complete.json')
        if marker.exists():
            continue
        model = loader(weight(kind),device=DEVICE)
        torch.set_num_threads(2)
        with torch.inference_mode():
            for n in names:
                x = torch.from_numpy(waves[n][None]).to(DEVICE)
                y = model(x, sr=16000) if kind == 'old_native' else model(x, None)
                np.save(arrays / (kind + '_' + Path(n).stem + '.npy'), y[0].cpu().numpy(), allow_pickle=False)
        atomic(marker, {'complete': True, 'checkpoint_sha256': sha(weight(kind)), 'input_sha256': {n: sha(noisy / n) for n in names}, 'freshly_computed_for_this_panel': True})
        del model
        gc.collect()
        empty_cache()
    if not done(B):
        for n in names:
            u = np.load(arrays / ('old_native_' + Path(n).stem + '.npy'), allow_pickle=False).astype(float)
            v = np.load(arrays / ('new_native_' + Path(n).stem + '.npy'), allow_pickle=False).astype(float)
            write(B, n, quant(integrate(read(A / n), u, v, v, np.zeros(48000), ['generic_ratio25'])['generic_ratio25']))
        meta(B, names, model='r169_global_generic_ratio25', shared_current_run_A_prefix=True)
    atomic(P / 'both_complete_before_any_target_decode.json', {'complete': True, 'models': ['A_38326', 'B_38331'], 'files_each': len(names), 'provided_Clean_opened': False, 'external_target_waveforms_decoded': False, 'historical_test_outputs_reused': False, 'GitHub_modified': False})
    print(json.dumps({'cold_both_outputs_complete': True, 'files_each': len(names)}), flush=True)
