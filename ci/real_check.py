"""Real-weights check: reference vs new bundle graphs vs our published files."""
import io, json, os, sys, wave
import numpy as np, torch, huggingface_hub, pyarrow.parquet as pq, soundfile as sf
from ai_edge_litert.compiled_model import CompiledModel
from litert_torch.generative.export_hf.model_ext import omni_testing
from models.underdog.underdog_bark_3.export import bark_checkpoint, underdog_bark_3 as B
repo, tflite, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True); os.makedirs('/tmp/ck', exist_ok=True)
m = B.UnderdogBark3(bark_checkpoint.prepare_checkpoint(repo, '/tmp/ck'))
tok = m.get_processor()
p = huggingface_hub.hf_hub_download('hf-internal-testing/librispeech_asr_dummy', 'clean/validation-00000-of-00001.parquet', repo_type='dataset')
rows = pq.read_table(p).to_pylist()[:16]
clips = []
for r in rows:
    a, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32'); assert sr == 16000
    clips.append((a, r['text']))
clips.append((np.concatenate([c[0] for c in clips[:6]]), ' '.join(c[1] for c in clips[:6])))
class G:
    def __init__(s, feats, encs, dec): s.f, s.e, s.d = feats, encs, dec
    def run(s, cm, sig, x):
        sig = sig if sig in cm.get_signature_list() else list(cm.get_signature_list())[0]
        return omni_testing.run_tflite_signature(cm, x, signature_name=sig)
    def text(s, a):
        ids = []
        for st in range(0, len(a), 479840):
            w = a[st:st + 479840]; n = len(w)
            if n < 320: continue
            T = 1000 if n <= 160000 else 3000
            x = np.zeros((1, T * 160), np.float32); x[0, :n] = w
            f = s.run(s.f[T], f'features_{T}', {'audio': x, 'n_valid': np.array([n], np.int32)})
            enc = s.run(s.e[T], f'encode_{T}', {'features': f['features'], 'mel_mask': f['mel_mask']})['enc'][0]
            V = (n // 160 + 7) // 8; h = c = np.zeros((2, 1, 640), np.float32); tk = 8192; t = 0; em = 0; need = True
            while t < V:
                if need: o = s.run(s.d, 'predict', {'token': np.array([[tk]], np.int32), 'h': h, 'c': c}); need = False
                l = s.run(s.d, 'joint', {'enc_frame': enc[t:t + 1], 'dec_out': o['dec_out']})['logits'][0]
                k, d = int(l[:8193].argmax()), int(l[8193:].argmax())
                if k == 3: break
                if k == 8192: t += max(d, 1); em = 0; continue
                ids.append(k); tk, h, c, need = k, o['h_out'], o['c_out'], True
                if d: t += d; em = 0
                else:
                    em += 1
                    if em >= 10: t += 1; em = 0
        return tok.decode([ids])[0].strip()
new = CompiledModel.from_file(tflite)
N = G({1000: new, 3000: new}, {1000: new, 3000: new}, new)
name = repo.split('/')[1]; pre = 'bark_3_0' + name.split('Bark-3.0')[1].lower().replace('-', '_')
old_repo = f'timmyboy26/{name}-LiteRT'; files = huggingface_hub.list_repo_files(old_repo)
pick = lambda end: CompiledModel.from_file(huggingface_hub.hf_hub_download(old_repo, next(f for f in files if f.endswith(end))))
O = G({1000: pick('_mel_10s.tflite'), 3000: pick('_mel_30s.tflite')}, {1000: pick('_encoder_10s_i8.tflite'), 3000: pick('_encoder_30s_i8.tflite')}, pick('_decoder_i8.tflite'))
norm = lambda s: ''.join(ch for ch in s.upper() if ch.isalnum() or ch in " '").split()
def wer(h, r):
    h, r = norm(h), norm(r); d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        pv, d[0] = d[0], i
        for j, b in enumerate(h, 1): pv, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, pv + (a != b))
    return d[-1], len(r)
tot = {k: [0, 0] for k in ('reference', 'new', 'published')}; same = {'new=reference': 0, 'new=published': 0, 'published=reference': 0}; man = []
for i, (a, ref) in enumerate(clips):
    if len(a) <= 479840:
        x = tok._processor(audio=[a], sampling_rate=16000, return_tensors='pt')
        R = tok.decode([[int(k) for k in m.run_original_model(dict(x)).tokens[0] if int(k) not in (3, 8192)]])[0].strip()
    else: R = None
    T = {'reference': R, 'new': N.text(a), 'published': O.text(a)}
    for k, v in T.items():
        if v is not None: e, n = wer(v, ref); tot[k][0] += e; tot[k][1] += n
    for k in same: x1, x2 = k.split('='); same[k] += T[x1] == T[x2]
    wavp = f'clip_{i:02d}.wav'; sf.write(os.path.join(out, wavp), a, 16000, subtype='PCM_16'); man.append({'wav': wavp, 'seconds': len(a) / 16000, 'truth': ref, **T})
    print(i, round(len(a) / 16000, 1), json.dumps(T, ensure_ascii=False), flush=True)
json.dump(man, open(os.path.join(out, 'manifest.json'), 'w'), ensure_ascii=False, indent=1)
print('WER', {k: f'{v[0]}/{v[1]}' for k, v in tot.items()}); print('IDENTICAL of', len(clips), same)
