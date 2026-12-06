"""Spectrum bands, the per-stem picture (stems.py), and what is read from it:
kicks, snares, hats, levels, notes, melody, chords. numpy only. One Hann FFT per
1/60 s frame, cut into BINS bands spaced evenly in x = log(1 + f / KNEE) from
0 Hz to HI. A plain log scale has no 0 Hz; this one is linear near 0 and
logarithmic above ~100 Hz (the mel-scale idea), so 0-20 Hz is ~10% of the
width and the first band holds the DC bin. A band narrower than the FFT's
resolution (the low end) is read between two bins, a wider one takes its
loudest. Levels -80..0 dB as 0..255."""
import numpy as np

BINS, SR, NFFT, FPS = 544, 44100, 8192, 60   # 544: one band per 2 px of a 1088 px wide analyser
KNEE, HI, FLOOR_DB = 20.0, 20000.0, -80.0
# Version tag for a cache of this output: "dc" = the bands below the FFT's
# first bin show the true DC offset (before, the 0 Hz bars always stood up,
# from sub-bass leaking into bin 0 through the Hann window).
TAG = "dc2"
DC_WIN = 2 * SR


def bands(x, bins=BINS):
    """x: mono float32 at SR. Returns uint8 (frames, bins). bins=BINS by
    default; a wider picture can ask for one band per pixel."""
    hop, nfft = SR // FPS, NFFT
    n = len(x) // hop
    pad = np.concatenate([np.zeros(nfft // 2, np.float32), x.astype(np.float32), np.zeros(nfft, np.float32)])
    win = np.hanning(nfft).astype(np.float32)
    fb = np.fft.rfftfreq(nfft, 1 / SR)
    xs = np.linspace(0, np.log1p(HI / KNEE), 2 * bins + 1)
    edges = KNEE * np.expm1(xs[::2])
    centre = KNEE * np.expm1(xs[1::2])  # the band's middle on screen
    lo = np.searchsorted(fb, edges[:-1])
    hi = np.searchsorted(fb, edges[1:])
    wide = np.nonzero(hi - lo >= 2)[0]        # bands holding 2+ FFT bins: their loudest
    narrow = np.nonzero(hi - lo < 2)[0]       # the low end: read between two bins
    pos = centre[narrow] / fb[1]
    j0 = np.floor(pos).astype(int)
    fr = (pos - j0).astype(np.float32)
    data = np.empty((n, bins), np.uint8)
    csum = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])   # for the DC means
    for s0 in range(0, n, 1000):
        m = min(1000, n - s0)
        idx = (np.arange(s0, s0 + m)[:, None] * hop) + np.arange(nfft)[None, :]
        mag = np.abs(np.fft.rfft(pad[idx] * win, axis=1)) / (nfft / 4)
        db = 20 * np.log10(np.maximum(mag, 1e-9))
        # Bin 0 is replaced by the true DC offset (DC is slow: the mean over
        # 2 s around the frame; bin 0 itself is mostly sub-bass leaking in
        # through the Hann window), at a bin's scale (x2). The bands below
        # the first bin then ramp from it to bin 1, no flat block, no step.
        c = (np.arange(s0, s0 + m) * hop).clip(0, len(x))
        lo_, hi_ = (c - DC_WIN // 2).clip(0, len(x)), (c + DC_WIN // 2).clip(0, len(x))
        mean = (csum[hi_] - csum[lo_]) / np.maximum(hi_ - lo_, 1)
        db[:, 0] = 20 * np.log10(np.maximum(np.abs(mean) * 2, 1e-9))
        band = np.empty((m, bins), np.float32)
        band[:, narrow] = db[:, j0] * (1 - fr) + db[:, j0 + 1] * fr
        for b in wide:
            band[:, b] = db[:, lo[b]:hi[b]].max(axis=1)
        data[s0:s0 + m] = np.clip((band - FLOOR_DB) / -FLOOR_DB * 255, 0, 255).astype(np.uint8)
    return data


HAT_HZ = 5000.0


def hat_hits(stems):
    """The hat hits of a song, in seconds, from its per-stem spectrum (stems.py
    output): the drums part above HAT_HZ, an onset where its level is 1.8x its
    running average and rising, at least 70 ms apart (one frame is 17 ms).
    Checked on a trap song: 306 hits, its 214 ms hi-hat triplets all found."""
    a = np.frombuffer(stems, np.uint8).reshape(-1, 4, BINS)
    lo = int(round(np.log1p(HAT_HZ / KNEE) / np.log1p(HI / KNEE) * BINS))
    e = (10 ** ((a[:, 0, lo:].astype(np.float32) / 255 * -FLOOR_DB + FLOOR_DB) / 20)).mean(axis=1)
    avg, last, hits = float(e[:30].mean()) if len(e) else 0.0, -10**9, []
    for i in range(1, len(e)):
        if e[i] > avg * 1.8 and e[i] > e[i - 1] and e[i] > 1e-3 and i - last >= 0.07 * FPS:
            hits.append(round(i / FPS, 3)); last = i
        avg += 0.05 * (float(e[i]) - avg)
    return hits


# THE KIT'S HITS: each drum part's own onsets, from the <stems>.kit file
# (stems.py's DrumSep split, STEMS_ENGINE=hq; 6 x BINS a frame in KIT order),
# the same rule as hat_hits on the part's whole level. No guessing kick and
# hats from bands of one drums stem.
KIT = ("kick", "snare", "toms", "hh", "ride", "crash")


def kit_hits(kit):
    a = np.frombuffer(kit, np.uint8).reshape(-1, len(KIT), BINS)
    out = {}
    for k, name in enumerate(KIT):
        e = (10 ** ((a[:, k, :].astype(np.float32) / 255 * -FLOOR_DB + FLOOR_DB) / 20)).mean(axis=1)
        avg, last, hits = float(e[:30].mean()) if len(e) else 0.0, -10**9, []
        for i in range(1, len(e)):
            if e[i] > avg * 1.8 and e[i] > e[i - 1] and e[i] > 1e-4 and i - last >= 0.07 * FPS:
                hits.append(round(i / FPS, 3)); last = i
            avg += 0.05 * (float(e[i]) - avg)
        out[name] = hits
    return out


# THE STEM MAP: the kicks from the drums stem below KICK_HZ, and each stem's
# loudness, made to drive a light show (one light per role: a flash per kick,
# a light per stem).
KICK_HZ, ENV_FPS = 150.0, 30
STEM_NAMES = ("drums", "bass", "other", "vocals")   # stems.py ORDER


def _level(a, s, lo, hi):
    """Linear level of stem s between bands lo and hi, per frame."""
    return (10 ** ((a[:, s, lo:hi].astype(np.float32) / 255 * -FLOOR_DB + FLOOR_DB) / 20)).mean(axis=1)


def _onsets(e, gap_s, jump=2.0, floor_k=0.4):
    """Where a level jumps to `jump` x its running average, rises and is past
    floor_k of its 90th percentile, at least gap_s apart (the kick rule)."""
    avg, last, out = float(e[:30].mean()) if len(e) else 0.0, -10**9, []
    floor = float(np.percentile(e, 90)) * floor_k if len(e) else 0.0
    for i in range(1, len(e)):
        if e[i] > avg * jump and e[i] > e[i - 1] and e[i] > floor and i - last >= gap_s * FPS:
            out.append(round(i / FPS, 3)); last = i
        avg += 0.05 * (float(e[i]) - avg)
    return out


def stem_map(stems, gp=None, kit=None):
    """{"kicks", "snares", "hats": [s], "fps": ENV_FPS, "env": {stem or
    "stem.lo|mid|hi": [0-100 per frame]}}.
    A kick is where the drums' low end jumps to 2x its running average,
    rises and reaches 40% of its loud level, at least 150 ms apart (bass cannot fake one: it is not in the
    drums stem). Each envelope is the stem's level over all bands, scaled to
    its own 98th percentile, so a quiet vocal still uses its bulbs' range."""
    a = np.frombuffer(stems, np.uint8).reshape(-1, 4, BINS)
    hi = int(round(np.log1p(KICK_HZ / KNEE) / np.log1p(HI / KNEE) * BINS))
    e = _level(a, 0, 1, hi)
    avg, last, kicks = float(e[:30].mean()) if len(e) else 0.0, -10**9, []
    # Kicks are loud, so a sensitive rule only adds false hits: a jump to 2x,
    # and at least 40% of the stem's loud low end.
    floor = float(np.percentile(e, 90)) * 0.4 if len(e) else 0.0
    for i in range(1, len(e)):
        if e[i] > avg * 2.0 and e[i] > e[i - 1] and e[i] > floor and i - last >= 0.15 * FPS:
            kicks.append(round(i / FPS, 3)); last = i
        avg += 0.05 * (float(e[i]) - avg)
    step = FPS // ENV_FPS
    env = {}
    # AN ABSENT STEM STAYS DARK (an instrumental's vocal stem can peak at
    # -69.5 dB, 40 dB under its drums: the split's noise floor, which the
    # per-stem scaling stretched into a steady bright white bulb). A stem
    # whose 98th percentile is ABSENT_DB under the loudest stem's is silence.
    tops = {n: float(np.percentile(_level(a, s_, 0, BINS), 98)) for s_, n in enumerate(STEM_NAMES)}
    loud = max(tops.values()) if tops else 0.0
    absent = {n for n, t in tops.items() if loud <= 0 or t < loud * 10 ** (-ABSENT_DB / 20)}
    for s, name in enumerate(STEM_NAMES):
        lv = _level(a, s, 0, BINS) * (0 if name in absent else 1)
        n = len(lv) // step
        lv = lv[:n * step].reshape(n, step).max(axis=1)
        top = float(np.percentile(lv, 98)) if n else 0.0
        env[name] = (np.clip(lv / top, 0, 1) * 100).round().astype(int).tolist() if top > 1e-6 else [0] * n
    # SUB ROLES (three lights on the drums: one for the deep hit, one the
    # mids, one the hats; the same split for every stem): the snare/mid hits of the drums (250 Hz-4 kHz onsets), the
    # hats (hat_hits), and each stem's low/mid/high loudness as "stem.lo" etc.
    b250 = _band_at(250.0); b4k = _band_at(4000.0)
    m = _level(a, 0, b250, b4k)
    avg, last, snares = float(m[:30].mean()) if len(m) else 0.0, -10**9, []
    mfloor = float(np.percentile(m, 90)) * 0.4 if len(m) else 0.0
    for i in range(1, len(m)):
        if m[i] > avg * 2.0 and m[i] > m[i - 1] and m[i] > mfloor and i - last >= 0.15 * FPS:
            snares.append(round(i / FPS, 3)); last = i
        avg += 0.05 * (float(m[i]) - avg)
    for s_, name in enumerate(STEM_NAMES):
        for part, lo_, hi_ in (("lo", 0, b250), ("mid", b250, b4k), ("hi", b4k, BINS)):
            lv = _level(a, s_, lo_, hi_) * (0 if name in absent else 1)
            n = len(lv) // step
            lv = lv[:n * step].reshape(n, step).max(axis=1)
            top = float(np.percentile(lv, 98)) if n else 0.0
            env[f"{name}.{part}"] = (np.clip(lv / top, 0, 1) * 100).round().astype(int).tolist() if top > 1e-6 else [0] * n
    # DYNAMIC LEVEL (the "other" stem is often a steady synth with little
    # loudness variation, and each song varies differently): "stem.dyn" is the level against its own last DYN_S seconds
    # (10th to 95th percentile stretched to 0-100), so a steady synth's small
    # swings fill the range; a span under DYN_MIN stays flat, not noise.
    from numpy.lib.stride_tricks import sliding_window_view as _sw
    w = DYN_S * ENV_FPS
    for name in STEM_NAMES:
        e_ = np.array(env[name], np.float32) / 100
        if len(e_) <= w:
            env[name + ".dyn"] = env[name]
            continue
        pad = np.concatenate([np.full(w - 1, e_[0]), e_])
        win = _sw(pad, w)
        lo_, hi_ = np.percentile(win, 10, axis=1), np.percentile(win, 95, axis=1)
        dyn = np.clip((e_ - lo_) / np.maximum(hi_ - lo_, DYN_MIN), 0, 1)
        env[name + ".dyn"] = (dyn * 100).round().astype(int).tolist()
    # GUITAR AND PIANO: with the six-stem split (<stems>.gp: other, guitar,
    # piano), "other.synth|guitar|piano" are each part's share of "other"'s
    # loudness, 0-100, so a light can colour "other" by what is playing.
    if gp and "other" not in absent:
        g = np.frombuffer(gp, np.uint8).reshape(-1, 3, BINS)
        k = min(len(g), len(a))
        n = k // step
        lv = np.stack([_level(g[:k], s_, 0, BINS)[:n * step].reshape(n, step).max(axis=1) for s_ in range(3)])
        share = lv / np.maximum(lv.sum(axis=0), 1e-9)
        for s_, part in enumerate(("synth", "guitar", "piano")):
            env[f"other.{part}"] = (share[s_] * 100).round().astype(int).tolist()
    hats = None
    if kit:
        # THE REAL KIT: kicks, snares and hats from their own parts, and the drums' lo / mid / hi
        # levels from kick, snare + toms, and the cymbals.
        K = np.frombuffer(kit, np.uint8).reshape(-1, len(KIT), BINS)
        k = min(len(K), len(a))
        lvl = {name: _level(K[:k], i, 0, BINS) for i, name in enumerate(KIT)}
        kicks = _onsets(lvl["kick"], 0.15)
        snares = _onsets(lvl["snare"], 0.15)
        cym = lvl["hh"] + lvl["ride"] + lvl["crash"]
        hats = _onsets(cym, 0.07, jump=1.8, floor_k=0.2)
        for part, e in (("lo", lvl["kick"]), ("mid", lvl["snare"] + lvl["toms"]), ("hi", cym)):
            n = len(e) // step
            e = e[:n * step].reshape(n, step).max(axis=1)
            top = float(np.percentile(e, 98)) if n else 0.0
            env[f"drums.{part}"] = (np.clip(e / top, 0, 1) * 100).round().astype(int).tolist() if top > 1e-6 else [0] * n
    return {"kicks": kicks, "snares": snares, "hats": hats if hats is not None else hat_hits(stems), "kit": bool(kit),
            "fps": ENV_FPS, "env": env,
            "notes": {name: [] if name in absent else note_changes(a, k) for k, name in enumerate(STEM_NAMES) if name != "drums"},
            "absent": sorted(absent),
            "melody": {name: [] if name in absent else melody(a, k) for k, name in enumerate(STEM_NAMES) if name != "drums"},
            "chords": {name: [] if name in absent else chords(a, k) for k, name in enumerate(STEM_NAMES) if name in ("other", "bass")}}


DYN_S, DYN_MIN = 4, 0.15
ABSENT_DB = 30


def note_changes(a, s):
    """NOTE CHANGES AT ANY LOUDNESS (an E going to a G at the same level is
    still an event): times where stem s's strongest frequency
    between 60 Hz and 4 kHz moves by NOTE_MOVE bands or more and holds there
    NOTE_HOLD frames (about 70 ms). Only frames where that peak stands
    NOTE_CLEAR (of 255, about 16 dB) over the stem's median, and the stem is
    within 30 dB of its own peak, so a mushy chord does not flicker.
    The first try (spectrum-shape distance frame to frame) was too noisy to
    see a fast synth solo at all; this finds its 105 notes in 15 s."""
    lo, hi = _band_at(60.0), _band_at(4000.0)
    X = a[:, s, lo:hi].astype(np.float32)
    pk = X.argmax(axis=1)
    clear = (X.max(axis=1) - np.median(X, axis=1)) > NOTE_CLEAR
    lvl = _level(a, s, 0, BINS)
    heard = (lvl > np.percentile(lvl, 98) * 10 ** (-30 / 20)) & clear
    out, cur, cand, cnt = [], int(pk[0]) if len(pk) else 0, None, 0
    for j in range(1, len(pk)):
        if not clear[j]:
            cand, cnt = None, 0
            continue
        p_ = int(pk[j])
        if abs(p_ - cur) >= NOTE_MOVE:
            if cand is not None and abs(p_ - cand) < NOTE_MOVE:
                cnt += 1
            else:
                cand, cnt = p_, 1
            if cnt >= NOTE_HOLD:
                cur = cand
                if heard[j]:
                    out.append(round((j - NOTE_HOLD + 1) / FPS, 3))
                cand, cnt = None, 0
        else:
            cand, cnt = None, 0
    return out


NOTE_MOVE, NOTE_HOLD, NOTE_CLEAR = 3, 4, 50


def melody(a, s):
    """EACH NOTE, ITS NAME AND LENGTH (so a light per note can flash exactly
    as long as the note is played): [[start s, pitch class 0-11 (C=0), length s], ...] from stem
    s's strongest pitch (60 Hz-4 kHz) per frame, as its note NAME: the
    strongest peak often jumps an octave on the same note, so octaves are
    dropped. A note is a run of one name at least MEL_MIN long where the peak
    stands clear (NOTE_CLEAR) and the stem is heard. The same synth solo:
    ~129 notes in 15 s, about 0.1 s each, mostly A# F F# D# G#."""
    lo, hi = _band_at(60.0), _band_at(4000.0)
    X = a[:, s, lo:hi].astype(np.float32)
    pk = X.argmax(axis=1) + lo
    f = KNEE * np.expm1((pk + 0.5) / BINS * np.log1p(HI / KNEE))
    pc = (np.round(69 + 12 * np.log2(np.maximum(f, 1) / 440)).astype(int)) % 12
    clear = (X.max(axis=1) - np.median(X, axis=1)) > NOTE_CLEAR
    lvl = _level(a, s, 0, BINS)
    ok = clear & (lvl > np.percentile(lvl, 98) * 10 ** (-30 / 20))
    pc = np.where(ok, pc, -1)
    out, st = [], 0
    for j in range(1, len(pc) + 1):
        if j == len(pc) or pc[j] != pc[st]:
            if pc[st] >= 0 and (j - st) / FPS >= MEL_MIN:
                out.append([round(st / FPS, 3), int(pc[st]), round((j - st) / FPS, 3)])
            st = j
    return out


MEL_MIN = 0.05

CHORD_NAMES = [n + q for n in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B") for q in ("", "m")]


def chords(a, s):
    """EACH STEP A CHORD (a stab of a progression is a chord, not one note):
    [[start s, chord name, length s], ...]. Per frame the stem's
    spectrum (55 Hz-2 kHz) folds into a chroma, 12 bins C..B; it is matched
    to the 24 major and minor triads, smoothed over CHORD_SMOOTH frames (a
    major/minor flicker otherwise), and runs of one chord at least MEL_MIN
    long where the stem is heard and clear are the chords. The same solo:
    ~105 chords in 14 s, mostly A# D# F F#, then G# B, then C# F#."""
    lo, hi = _band_at(55.0), _band_at(2000.0)
    b = np.arange(lo, hi)
    f = KNEE * np.expm1((b + 0.5) / BINS * np.log1p(HI / KNEE))
    pcs = np.round(69 + 12 * np.log2(f / 440)).astype(int) % 12
    X = a[:, s, lo:hi].astype(np.float32)
    L = 10 ** ((X / 255 * -FLOOR_DB + FLOOR_DB) / 20)
    C = np.stack([L[:, pcs == k].sum(axis=1) for k in range(12)], axis=1)
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    T = []
    for r in range(12):
        for iv in ((0, 4, 7), (0, 3, 7)):
            t = np.zeros(12); t[[(r + i) % 12 for i in iv]] = 1
            T.append(t / np.linalg.norm(t))
    sc = C @ np.array(T).T
    k = CHORD_SMOOTH
    sc = np.cumsum(np.vstack([np.zeros((1, 24)), sc]), axis=0)
    sc = (sc[k:] - sc[:-k]) / k                       # mean score over k frames
    best = np.concatenate([np.full(k // 2, -1), sc.argmax(axis=1), np.full(k - 1 - k // 2, -1)])
    clear = (X.max(axis=1) - np.median(X, axis=1)) > NOTE_CLEAR
    lvl = _level(a, s, 0, BINS)
    ok = clear & (lvl > np.percentile(lvl, 98) * 10 ** (-30 / 20))
    best = np.where(ok, best, -1)
    # THE ATTACKS SAY WHEN, THE CHORD SAYS WHICH: every attack is one step, named by the chord
    # sounding just after it (STEP_LOOK s on, where the chord has settled)
    # and lasting until the next attack (at most STEP_MAX). Cutting at chord
    # name changes instead put steps ~60 ms before the strike and swallowed
    # re-strikes: measured 85/100 struck, 7 extra.
    out = []
    hits = [h for h in onsets(a, s)]
    for k, h in enumerate(hits):
        i = int((h + STEP_LOOK) * FPS)
        if i >= len(best) or best[i] < 0:
            continue
        nxt = hits[k + 1] if k + 1 < len(hits) else h + STEP_MAX
        out.append([round(h, 3), CHORD_NAMES[best[i]], round(min(nxt - h, STEP_MAX), 3)])
    return out


CHORD_SMOOTH = 3
STEP_LOOK, STEP_MAX = 0.04, 0.6


def onsets(a, s):
    """Every attack in stem s, in seconds: our own SuperFlux (Boeck and
    Widmer, DAFx 2013). Each frame's bands minus the previous frame's after
    a maximum over 3 neighbouring bands (so a sliding pitch is not a
    strike), the rises summed; a frame is an attack where that is the
    largest within +-2 frames and above 1.1x its median over +-8 frames
    (and a floor of ONSET_FLOOR of the stem's 95th percentile, so silence
    has none), at least 5 frames (83 ms) after the last. The synth solo:
    121 strikes, none missed on its grid, no doubles. Plain flux against
    1.8x its median, before: the solo's strikes sit on a 0.117 s grid, and
    gaps of two steps counted 21 missed strikes in 14 s; this leaves 1, with
    no doubles."""
    from numpy.lib.stride_tricks import sliding_window_view as _sw
    X = a[:, s, :].astype(np.float32) / 255 * -FLOOR_DB
    n = len(X)
    if n < 3:
        return []
    M = _sw(np.pad(X, ((0, 0), (1, 1)), mode="edge"), 3, axis=1).max(axis=-1)
    f = np.zeros(n, np.float32)
    f[1:] = np.maximum(0, X[1:] - M[:-1]).sum(axis=1)
    # The local MEDIAN, not the mean (a soft strike 130 ms after a hard one lost to the mean the hard one had
    # pulled up; the median ignores one loud neighbour).
    avg = np.median(_sw(np.pad(f, 8, mode="edge"), 17), axis=-1)[:n] * ONSET_OVER
    top = _sw(np.pad(f, 2, mode="edge"), 5).max(axis=-1)[:n]
    floor = float(np.percentile(f, 95)) * ONSET_FLOOR
    out, last = [], -99
    for i in range(1, n):
        if f[i] == top[i] and f[i] > avg[i] and f[i] > floor and i - last >= ONSET_GAP:
            out.append(i / FPS); last = i
    return out


ONSET_FLOOR, ONSET_OVER, ONSET_GAP = 0.05, 1.1, 5   # 5 frames = 83 ms: 67 ms let two strikes double


def _band_at(hz):
    return int(round(np.log1p(hz / KNEE) / np.log1p(HI / KNEE) * BINS))
