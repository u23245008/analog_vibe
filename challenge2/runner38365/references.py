from pathlib import Path
import json,collections,hashlib
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt,stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d
N=48000
enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2]
dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:N]
def estimate(x, g, refs, debias=True, wide_transfer=False):
    u = x - g
    A = []
    V = []
    support = []
    speakers = []
    for raw, voice, lag, quality, speaker in refs:
        lo = max(0, lag)
        hi = min(N, N + lag)
        sb = max(0, -lag)
        q = raw[sb:sb + hi - lo]
        target = u[lo:hi]
        dot = float(np.dot(q, target))
        corr = dot / np.sqrt(np.dot(q, q) * np.dot(target, target) + 1e-20)
        scale = dot / (np.dot(target, target) + 1e-20)
        if abs(corr) < 0.15 or abs(scale) < 1e-06:
            continue
        a = np.zeros(N)
        v = np.zeros(N)
        s = np.zeros(N)
        a[lo:hi] = q / scale
        v[lo:hi] = voice[sb:sb + hi - lo] / scale
        s[lo:hi] = 1.0
        A.append(enc(a))
        V.append(enc(v))
        support.append(np.clip(abs(enc(s)[0]), 0, 1)[None, :])
        speakers.append(speaker)
    unique = list(dict.fromkeys(speakers))
    if len(unique) < 6:
        return None
    A = np.stack(A)
    V = np.stack(V)
    S = np.stack(support)
    smooth = lambda v: gaussian_filter(v, (1.0, 3.0))
    pn = gaussian_filter(abs(A - V) ** 2, (0, 1.0, 3.0))
    pv = gaussian_filter(abs(V) ** 2, (0, 1.0, 3.0))
    weights = S / (pv + 0.1 * pn + 1e-14)
    speaker_index = {s: i for i, s in enumerate(unique)}
    groups = [np.array([i for i, s in enumerate(speakers) if speaker_index[s] % 2 == k]) for k in range(2)]
    means = []
    voices = []
    effective = []
    for group in groups:
        w = weights[group].copy()
        w /= np.maximum(w.max(axis=0, keepdims=True), 1e-20)
        total = w.sum(axis=0)
        ids = [speakers[i] for i in group]
        for speaker in dict.fromkeys(ids):
            loc = np.array([i for i, s in enumerate(ids) if s == speaker])
            sw = w[loc].sum(axis=0)
            w[loc] *= np.minimum(1.0, (0.35 * total + 1e-15) / (sw + 1e-20))[None, :, :]
        sw = w.sum(axis=0)
        means.append((w * A[group]).sum(axis=0) / (sw + 1e-20))
        voices.append((w * V[group]).sum(axis=0) / (sw + 1e-20))
        speaker_weights = np.stack([w[np.array([i for i, s in enumerate(ids) if s == speaker])].sum(axis=0) for speaker in dict.fromkeys(ids)])
        effective.append(sw * sw / ((speaker_weights * speaker_weights).sum(axis=0) + 1e-20))
    raw1, raw2 = means
    voice1, voice2 = voices
    raw_common = np.maximum(smooth((raw1 * raw2.conj()).real), 0)
    beta = np.zeros_like(raw_common)
    if debias:
        leakage = 0.5 * smooth((voice1 * raw2.conj() + voice2 * raw1.conj()).real)
        beta = gaussian_filter(np.clip(leakage / (raw_common + 1e-20), 0, 0.8), (2.0, 6.0))
        means = [(1 + beta) * a - v for a, v in zip(means, voices)]
    m1, m2 = means
    M = 0.5 * (m1 + m2)
    cross = m1 * m2.conj()
    common = np.maximum(smooth(cross.real), 0)
    uncertainty = 0.25 * smooth(abs(m1 - m2) ** 2)
    coherence = np.clip(abs(smooth(cross.real) + 1j * smooth(cross.imag)) ** 2 / (smooth(abs(m1) ** 2) * smooth(abs(m2) ** 2) + 1e-20), 0, 1)
    confidence = common / (common + 2 * uncertainty + 1e-20) * coherence * np.clip((np.minimum(*effective) - 1) / 1.5, 0, 1)
    X, G = (enc(x), enc(g))
    ns = common / (common + smooth(abs(G) ** 2) + 1e-20)
    fw = 0.05 + 0.95 * ns ** 2
    if wide_transfer:
        H = np.ones_like(M)
        fold = np.minimum(np.arange(M.shape[1]) * 4 // M.shape[1], 3)
        for held in range(4):
            fit = fold != held
            W = fw[:, fit]
            c = gaussian_filter1d((W * X[:, fit] * M[:, fit].conj()).sum(axis=1), 2.0)
            den = gaussian_filter1d((W * (abs(M[:, fit]) ** 2 + uncertainty[:, fit])).sum(axis=1), 2.0) + 1e-20
            h = c / den
            h = np.clip(abs(h), 0.5, 2.0) * np.exp(1j * np.clip(np.angle(h), -np.pi / 12, np.pi / 12))
            H[:, fold == held] = h[:, None]
    else:
        C = X * M.conj()
        den = smooth(fw * abs(M) ** 2) + smooth(fw * uncertainty) + 1e-20
        H = (smooth(fw * C.real) + 1j * smooth(fw * C.imag)) / den
        H = np.clip(abs(H), 10 ** (-1.5 / 20), 10 ** (1.5 / 20)) * np.exp(1j * np.clip(np.angle(H), -np.pi / 12, np.pi / 12))
    noise = H * M * confidence
    noise *= np.minimum(1.0, (2.25 if wide_transfer else 1.75) * abs(X - G) / (abs(noise) + 1e-15))
    trusted = float(np.sum(confidence * common) / (np.sum(common) + 1e-20))
    if trusted < 0.18 or confidence.mean() < 0.025:
        return None
    assert np.isfinite(noise).all()
    return {'noise': noise, 'confidence': confidence, 'trusted': trusted, 'references': len(A), 'speakers': len(unique), 'mean_beta': float(beta.mean()), 'mean_transfer_gain': float(abs(H).mean()), 'group_speakers_disjoint': True}

def read(p):
    import soundfile as sf
    y, sr = sf.read(p, dtype='float64')
    assert sr == 16000 and y.shape == (N,) and np.isfinite(y).all()
    return y

class ReferenceReader:

    def __init__(self, job):
        self.job = Path(job)
        self.data = Path(json.loads((self.job / 'DATA_POLICY.json').read_text())['dataset_root'])
        p = json.loads((self.job / 'research_r18/expanded_probe.json').read_text())
        assert p['complete'] and (not p['provided_clean_used'])
        self.matches = {q['file']: q for q in p['rows']}
        self.cache = collections.OrderedDict()
        self.voices = {}
        gm = json.loads((self.job / 'runs/r9_gap_exact/inference_complete.json').read_text())
        assert gm['complete'] and (not gm['provided_clean_used_in_inference'])
        vc = self.job / 'noisy_only_cache/train_gap_native_r34'
        for name in ['sparse_complete.json', 'trusted_complete.json', 'train141_complete.json']:
            m = json.loads((vc / name).read_text())
            assert m['complete'] and (not m['provided_clean_used'])
            for f in m['train_noisy_input_files']:
                self.voices[f] = vc / 'voices' / f
        tm = Path(__file__).resolve().parents[1] / '.runtime38365/teacher/teacher_manifest.json'
        m = json.loads(tm.read_text())
        assert m['complete'] and (not m['provided_clean_used']) and (not m['validation_audio_used'])
        for f in m['selected_files']:
            self.voices[f] = tm.parent / 'pseudo_speech' / f
        self.sos = butter(3, [70, 7500], btype='bandpass', fs=16000, output='sos')

    def references(self, name, digest, x):
        row = self.matches[name]
        assert row['query_noisy_sha256'] == digest
        g = read(self.job / 'runs/r9_gap_exact' / name)
        gx = sosfiltfilt(self.sos, g)
        refs = []
        counts = collections.Counter()
        for m in row['matches']:
            f = m['reference']
            speaker = f.split('_')[0]
            if abs(m['correlation']) < 0.35 or counts[speaker] >= 3:
                continue
            if f not in self.cache:
                raw = read(self.data / 'train/noisy' / f)
                if f in self.voices:
                    voice = read(self.voices[f])
                else:
                    voice = raw - read(self.job / 'noisy_only_cache/train_noise_bank_r9/residuals' / f)
                self.cache[f] = (raw, sosfiltfilt(self.sos, raw), sosfiltfilt(self.sos, voice))
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
            raw, a, v = self.cache[f]
            self.cache.move_to_end(f)
            if np.array_equal(raw, x):
                continue
            lag = m['lag_samples']
            lo = max(0, lag)
            hi = min(N, N + lag)
            sb = max(0, -lag)
            vv = v[sb:sb + hi - lo]
            gg = gx[lo:hi]
            co = float(vv @ gg) / np.sqrt(float(vv @ vv) * float(gg @ gg) + 1e-20)
            if abs(co) > 0.6:
                continue
            refs.append((a, v, lag, abs(m['correlation']), speaker))
            counts[speaker] += 1
            if len(refs) >= 96:
                break
        if not refs or max((q[3] for q in refs)) < 0.6:
            return None
        return estimate(sosfiltfilt(self.sos, x), gx, refs, debias=True, wide_transfer=True)
