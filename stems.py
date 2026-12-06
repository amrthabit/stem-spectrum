"""The per-stem spectrum: splits a song into drums, bass, other and vocals
with demucs (htdemucs), then cuts each into spectrum bands
(spectrum_bands.py). Torch is big, so this runs in its own venv.

    stems.py SONG OUTDIR             everything into OUTDIR (see README)
    stems.py SONG OUT [AUDIO_PREFIX] the raw form: band file OUT, parts as AUDIO_PREFIX.<part>.opus
    stems.py --vocals SONG OUT.wav   the vocals alone, 16 kHz mono, for speech-to-text

Output: per 1/60 s frame, 4 x BINS bytes in the order drums, bass, other,
vocals. Seeing the four on one axis shows where parts fight for the same
frequencies (masking), the mids above all."""
import json
import os
import subprocess
import sys

import tempfile

import numpy as np
import torch

from spectrum_bands import SR, bands, stem_map

ORDER = ("drums", "bass", "other", "vocals")
# STEMS_MODEL=htdemucs_6s: the six-stem model also pulls out guitar and
# piano. The 4-stem file stays the
# same for everything that reads it (guitar + piano folded back into other);
# <out>.gp holds other, guitar and piano apart, 3 x BINS a frame.
GP = ("other", "guitar", "piano")


def split(src):
    """The song's stems, {name: stereo float32 (2, n) at SR}, sample-aligned
    with the song (demucs keeps the length). Callers wanting mono take .mean(0)."""
    # oneDNN (Intel's fast maths in torch) writes machine code at run time; a
    # sandbox that forbids write-then-run memory (systemd's
    # MemoryDenyWriteExecute) makes it fail "could not create a primitive".
    # Plain torch maths: ~20% slower. STEMS_ONEDNN=1 turns it back on.
    torch.backends.mkldnn.enabled = os.environ.get("STEMS_ONEDNN") == "1"
    # On a CUDA GPU (a 4060 Ti) the split runs ~13x realtime; on a CPU about realtime.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Two CPU threads by default, so a background split leaves the machine
    # usable (STEMS_THREADS to change).
    torch.set_num_threads(int(os.environ.get("STEMS_THREADS", "2")))
    torch.set_num_interop_threads(1)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vn", "-ac", "2", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    wav = torch.from_numpy(np.frombuffer(raw, "<f4").reshape(-1, 2).T.copy())
    from demucs.apply import apply_model   # here, so the hq venv (audio-separator) needs no demucs package
    from demucs.pretrained import get_model
    model = get_model(os.environ.get("STEMS_MODEL", "htdemucs"))
    model.eval()
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        parts = apply_model(model, ((wav - mu) / sd)[None], device=device, split=True, overlap=0.25, progress=True)[0].cpu()
    parts = parts * sd + mu
    return {s: parts[model.sources.index(s)].numpy() for s in model.sources}


# THE BETTER SPLIT (needs a GPU in practice). STEMS_ENGINE=hq, in a venv
# with audio-separator: BS-RoFormer takes the vocals (12.1 SDR against htdemucs' 9.9),
# htdemucs_6s splits what is left into drums, bass, guitar, piano and other,
# and MDX23C DrumSep splits the drums into the kit, so kick and hats need
# not be guessed from bands of one drums stem. Same outputs as split(), plus
# the kit parts.
KIT = ("kick", "snare", "toms", "hh", "ride", "crash")
HQ_VOCALS = "model_bs_roformer_ep_368_sdr_12.9628.ckpt"
HQ_REST = "htdemucs_6s.yaml"
HQ_KIT = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
# LEAD VOCALS. The vocals part split again: a karaoke model (Gabox's MelBand RoFormer, lead 8.7 / rest 16.4 SDR,
# the best scored in audio-separator's list) takes the lead voice from the
# harmonies, doubles and adlibs, then a de-reverb model (anvuew's MelBand
# RoFormer, 19.2 SDR) takes the room off the lead. lead = the dry lead;
# backing = everything else that was voice (harmonies, adlibs, the lead's
# reverb, what htdemucs still heard as voice). lead + backing = vocals.
# About 30 s each on a 4060 Ti for a 3-minute song.
HQ_KARAOKE = "mel_band_roformer_karaoke_gabox.ckpt"
HQ_DEREVERB = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
VOICE = ("lead", "backing")


def _read(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2).T.copy()


def split_hq(src):
    from audio_separator.separator import Separator
    work = tempfile.mkdtemp(prefix="stems-hq-")
    wav = os.path.join(work, "song.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-ac", "2", "-ar", "44100", wav], check=True)
    # overlap 2, not the default 8: eight passes over the song took 764 s for
    # an 8-minute song on a shared GPU (2026-11-07); two keep the seams clean.
    sep = Separator(output_dir=work, output_format="WAV", log_level=40,
                    mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 1,
                                 "overlap": 2, "pitch_shift": 0})
    def run(model, path):
        sep.load_model(model_filename=model)
        out = {}
        for f in sep.separate(path):
            f = f if os.path.isabs(f) else os.path.join(work, f)
            name = os.path.basename(f).rsplit("_(", 1)[-1].split(")")[0].lower()
            out[name] = f
        return out
    first = run(HQ_VOCALS, wav)
    rest = run(HQ_REST, first["instrumental"])
    kit = run(HQ_KIT, rest["drums"])
    kara = run(HQ_KARAOKE, first["vocals"])
    dry = run(HQ_DEREVERB, kara["vocals"])
    n = len(_read(wav)[0])
    def fit(x):
        return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))
    parts = {"vocals": fit(_read(first["vocals"]) + _read(rest["vocals"])),   # what htdemucs still hears as voice goes back with it
             "drums": fit(_read(rest["drums"])), "bass": fit(_read(rest["bass"])),
             "other": fit(_read(rest["other"])), "guitar": fit(_read(rest["guitar"])), "piano": fit(_read(rest["piano"]))}
    for k in KIT:
        parts["kit." + k] = fit(_read(kit[k]))
    lead = fit(_read(dry["noreverb"]))
    parts["voc.lead"] = lead
    parts["voc.backing"] = parts["vocals"] - lead    # by difference, so lead + backing is the vocals exactly
    subprocess.run(["rm", "-rf", work], check=False)
    return parts


def vocals(src, out):
    """The vocals stem alone, as the 16 kHz mono wav that speech-to-text
    (whisper) wants: on the full mix whisper often hears only the beat and
    answers "(upbeat music)" for a whole verse."""
    v = split(src)["vocals"].mean(0).astype("<f4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-ar", "16000", "-ac", "1", "-f", "wav", out], input=v.tobytes(), check=True)


def audio(parts, prefix, names=None):
    """Each part as stereo Ogg Opus, <prefix>.<part>.opus, to play one part
    alone (say, a different part on each speaker). Opus at 160 kbps, ~4 MB a
    part for a 4-minute song. ffmpeg trims Opus's pre-skip on decode, so the
    part lines up with the song to the sample: a player can switch from the
    song to one part at the same position without a skip."""
    for name in names or ORDER:
        x = np.ascontiguousarray(parts[name].T, "<f4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-c:a", "libopus", "-b:a", "160k", "-f", "ogg", prefix + f".{name}.opus.tmp"],
                       input=x.tobytes(), check=True)
        os.replace(prefix + f".{name}.opus.tmp", prefix + f".{name}.opus")


def _env(x, hop=SR // 20):
    m = x.mean(0) if x.ndim > 1 else x
    n = len(m) // hop
    return np.sqrt((m[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)


SOLO_CORR, SOLO_SHARE = 0.8, 0.6


def fold_solo(parts):
    """SOLO FOLD: a lone instrument (a solo clarinet, say) leaks into every stem, and each leak
    plays the same notes as the instrument. A stem whose loudness follows the
    loudest stem's note for note (envelope correlation over SOLO_CORR) and is
    quieter than SOLO_SHARE of it is that instrument's echo, not a part: it is
    folded back into the leader. Real bands keep their stems, since a drum or
    bass line moves on its own."""
    main_keys = [k for k in parts if not k.startswith(("kit.", "voc."))]
    energy = {k: float((parts[k] ** 2).mean()) for k in main_keys}
    lead = max(energy, key=energy.get)
    le = _env(parts[lead])
    folded = []
    for k in main_keys:
        if k == lead or energy[k] == 0 or energy[k] > SOLO_SHARE * energy[lead]:
            continue
        e = _env(parts[k])
        n = min(len(e), len(le))
        c = float(np.corrcoef(np.log(e[:n]), np.log(le[:n]))[0, 1])
        if c > SOLO_CORR:
            parts[lead] = parts[lead] + parts[k]
            parts[k] = np.zeros_like(parts[k])
            folded.append(f"{k} {c:.2f}")
    if "drums" in [f.split()[0] for f in folded]:
        for k in parts:
            if k.startswith("kit."):
                parts[k] = np.zeros_like(parts[k])
    print(f"solo-fold: lead {lead}; folded {', '.join(folded) or 'none'}", flush=True)
    return parts


def main(src, out, prefix=None):
    src = split_hq(src) if os.environ.get("STEMS_ENGINE") == "hq" else split(src)
    src = fold_solo(src)
    kit = {k[4:]: src.pop(k) for k in list(src) if k.startswith("kit.")}
    voice = {k[4:]: src.pop(k) for k in list(src) if k.startswith("voc.")}
    if kit:   # <out>.kit, the drum kit's spectra, 6 x BINS a frame
        per_kit = [bands(kit[k].mean(0)) for k in KIT]
        nk = min(len(p) for p in per_kit)
        with open(out + ".kit", "wb") as f:
            f.write(np.stack([p[:nk] for p in per_kit], axis=1).tobytes())
    six = "guitar" in src
    if six:
        src = dict(src, other4=src["other"] + src["guitar"] + src["piano"])
    st = dict(src, other=src["other4"]) if six else src
    if prefix:
        audio(st, prefix)
        if voice and src["vocals"].any():   # a solo folded into vocals has no lead to speak of
            audio(voice, prefix, VOICE)
    src = {k: v.mean(0) for k, v in src.items()}
    mono = {k: v.mean(0) for k, v in st.items()}
    per = [bands(mono[s]) for s in ORDER]
    n = min(len(p) for p in per)
    if six:
        gp = [bands(src[s]) for s in GP]
        n = min(n, *(len(p) for p in gp))
        with open(out + ".gp", "wb") as f:
            f.write(np.stack([p[:n] for p in gp], axis=1).tobytes())   # (frames, 3, BINS)
    data = np.stack([p[:n] for p in per], axis=1)   # (frames, 4, BINS)
    with open(out, "wb") as f:
        f.write(data.tobytes())


def to_dir(song, d):
    """stems.py SONG OUTDIR: stems.u8 (+ .gp, .kit), the parts as .opus, and
    map.json (stem_map: kicks, snares, hats, envelopes, notes, melody, chords)."""
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "stems.u8")
    main(song, out, os.path.join(d, "part"))
    rd = lambda p: open(p, "rb").read() if os.path.exists(p) else None
    with open(os.path.join(d, "map.json"), "w") as f:
        json.dump(stem_map(rd(out), rd(out + ".gp"), rd(out + ".kit")), f)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "--vocals":
        vocals(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and (os.path.isdir(sys.argv[2]) or sys.argv[2].endswith("/")):
        to_dir(sys.argv[1], sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
