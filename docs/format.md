# Output format

## The bands (stems.u8, .gp, .kit)

Raw uint8, no header. One frame every 1/60 s; a frame is P x 544 bytes, one row per part:

- stems.u8  4 parts: drums, bass, other, vocals (with the 6-stem split, other includes guitar and piano)
- stems.u8.gp   3 parts: other, guitar, piano (6-stem or hq split only)
- stems.u8.kit  6 parts: kick, snare, toms, hi-hat, ride, crash (hq split only)

Frames = file size / (P x 544). In numpy: np.fromfile(p, np.uint8).reshape(-1, P, 544).

Band b spans frequencies evenly spaced in x = log(1 + f / 20) from 0 Hz to 20 kHz:

```
# LABEL: release-stem-splitter
x(f)        = log(1 + f / 20)
band of f   = round(x(f) / x(20000) * 544)
centre of b = 20 * (exp((b + 0.5) / 544 * x(20000)) - 1)
```

Linear near 0 and logarithmic above about 100 Hz (the mel-scale idea), so 0-20 Hz is about a tenth of the width.
Value v is a level in dB: dB = v / 255 * 80 - 80, so 0 = -80 dB or quieter, 255 = 0 dB (full scale).

## Timing: events show early

Each frame is an 8192-sample (186 ms) Hann window centred on the frame's time, so a sound shows up to half a
window before it starts: measured 67 ms early for a kick, 100 ms for a bass note, 25 ms for a short synth note.
A consumer that needs exact times (lights on the beat) adds its own delay, about 50 ms works for kicks.

Below about 100 Hz the FFT bins (5.4 Hz apart) are wider than a semitone: low bands are read between two bins and
cannot name a sub-bass note; name it from its overtone an octave up.

## The parts as audio (part.NAME.opus)

Stereo Ogg Opus, 160 kbps, sample-aligned with the song (ffmpeg trims Opus's pre-skip on decode). Parts: drums,
bass, other, vocals; with the hq split also lead and backing (lead + backing = vocals).

## map.json (stem_map)

- kicks, snares, hats: onset times in seconds (from the kit parts when there is a kit)
- fps: 30, the envelope rate; env: per part and per part.lo|mid|hi|dyn, levels 0-100
- absent: parts more than 30 dB under the loudest (left dark)
- notes: times a part's strongest pitch moves; melody: [start, pitch class 0-11 (C = 0), length];
  chords: [start, name, length] for other and bass
