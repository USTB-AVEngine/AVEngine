"""Compare a render output directory with a reference (e.g. the November showcase files).

    python tools/compare_outputs.py NEW_DIR REF_DIR [--new-frames DIR --ref-frames DIR] [--json OUT.json]

Audio: byte equality, else RMS of the difference and cross-correlation peak lag.
Video: byte equality, else per-frame PSNR / max pixel difference of the decoded frames.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audio(new, ref):
    import soundfile as sf
    r = dict(identical_bytes=sha(new) == sha(ref))
    a, sa = sf.read(new, always_2d=True, dtype='float64'); b, sb = sf.read(ref, always_2d=True, dtype='float64')
    r.update(sample_rate=[sa, sb], shape=[list(a.shape), list(b.shape)])
    if a.shape != b.shape or sa != sb:
        return r
    d = a - b
    r.update(identical_samples=bool(np.array_equal(a, b)), max_abs_diff=float(np.abs(d).max()),
             rms_diff=float(np.sqrt(np.mean(d ** 2))), rms_ref=float(np.sqrt(np.mean(b ** 2))))
    r['rms_diff_db_re_ref'] = None if r['rms_diff'] == 0 else float(20 * np.log10(r['rms_diff'] / max(r['rms_ref'], 1e-30)))
    x, y = a[:, 0], b[:, 0]; n = 1 << int(np.ceil(np.log2(len(x) * 2)))
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
    lag = int(np.argmax(np.abs(c))); lag = lag - n if lag > n // 2 else lag
    r['xcorr_peak_lag_samples'] = lag
    return r


def decode(path, w=1280, h=720):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def frames_stats(A, B):
    psnr = []; maxd = []; same = 0
    for x, y in zip(A, B):
        d = x.astype(np.int16) - y.astype(np.int16); mse = float(np.mean(d.astype(np.float64) ** 2))
        psnr.append(float('inf') if mse == 0 else 10 * np.log10(255 ** 2 / mse)); maxd.append(int(np.abs(d).max())); same += mse == 0
    finite = [p for p in psnr if np.isfinite(p)]
    return dict(frames=[len(A), len(B)], identical_frames=same, max_pixel_diff=max(maxd) if maxd else None,
                psnr_min_db=min(finite) if finite else None, psnr_mean_db=float(np.mean(finite)) if finite else None)


def video(new, ref):
    r = dict(identical_bytes=sha(new) == sha(ref))
    if not r['identical_bytes']:
        r.update(frames_stats(decode(new), decode(ref)))
    return r


def png_frames(new_dir, ref_dir):
    from PIL import Image
    names = sorted(p.name for p in Path(ref_dir).glob('*.png'))
    A = [np.asarray(Image.open(Path(new_dir) / n).convert('RGB')) for n in names]
    B = [np.asarray(Image.open(Path(ref_dir) / n).convert('RGB')) for n in names]
    return frames_stats(A, B)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('new'); ap.add_argument('ref')
    ap.add_argument('--new-frames'); ap.add_argument('--ref-frames'); ap.add_argument('--json')
    a = ap.parse_args(); new, ref = Path(a.new), Path(a.ref); out = {}
    for name in ('audio_foa.wav', 'audio_mono.wav', 'binaural.wav'):
        if (new / name).exists() and (ref / name).exists():
            out[name] = audio(new / name, ref / name)
    for name in ('video.mp4', 'display.mp4'):
        if (new / name).exists() and (ref / name).exists():
            out[name] = video(new / name, ref / name) if name == 'video.mp4' else dict(identical_bytes=sha(new / name) == sha(ref / name))
    if a.new_frames and a.ref_frames:
        out['png_frames'] = png_frames(a.new_frames, a.ref_frames)
    text = json.dumps(out, indent=2)
    if a.json:
        Path(a.json).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
