# stem-spectrum

A song in, its parts out: drums, bass, other, vocals (and guitar, piano, the drum kit, the lead voice), each
cut into a spectrum picture of 544 bands, 60 frames a second, and read for kicks, snares, hats, notes, melody
and chords. It splits and measures; it draws nothing.

## For

- The owner, later, on a machine without his personal tools, needing a quick reference for how a song becomes
  per-stem spectrum bands and why each step is the way it is.
- Someone building a music visualiser or a light show who wants precomputed, per-part data to draw from
  instead of a live FFT of the mix.

It is a reference, not a product: it runs on one file, but there is no support, and the better split depends on
third-party models with their own licences (below).

Licence: see LICENSE.md (free to use and copy; not for large companies or AI training). Copyright (c) 2026 Amr Thabit.

## What it looks like in use

This repo makes the numbers. A viewer that draws them is in [tv-media-ui](https://github.com/amrthabit/tv-media-ui) (src/main.jsx `MiniCard`,
src/native-graphics.jsx `MiniRaster`): one column per frequency band, split into each part's share, coloured
by part.

![This output drawn on a TV: per-part columns by frequency (top left), the spectrogram (bottom left), every part's spectrum over time with the drum kit split out (right)](screenshots/in-use.png)

bass kick yellow, bass drone orange, vocals white, kicks and hats greens, others purple

## Run it

```
python3 -m venv venv && venv/bin/pip install -r requirements.txt   # ffmpeg on PATH
venv/bin/python stems.py song.flac out/
```

out/ then holds stems.u8 (the bands), part.drums.opus and the other parts as audio, and map.json (what was read
from the bands). The format is in docs/format.md.

## How a song becomes stems

```
# LABEL: release-stem-splitter
read the song with ffmpeg: stereo float32, 44.1 kHz
split it:
    default             demucs htdemucs: drums, bass, other, vocals          (MIT)
    STEMS_MODEL=htdemucs_6s   + guitar and piano (folded back into other in the 4-part file)
    STEMS_ENGINE=hq     audio-separator chain, a GPU in practice:
        BS-RoFormer takes the vocals          (12.1 SDR, against htdemucs' 9.9)
        htdemucs_6s splits the rest           (drums, bass, guitar, piano, other)
        MDX23C DrumSep splits the drums       (kick, snare, toms, hi-hat, ride, crash)
        MelBand RoFormer karaoke + de-reverb  (dry lead voice; backing = vocals - lead, exact)
fold solos: a quiet part that follows the loudest part note for note is its leak, folded back into it
per part: mono -> bands (spectrum_bands.py) -> one byte per band per frame
read the bands: stem_map -> kicks, snares, hats, levels per part, notes, melody, chords
```

SDR (signal-to-distortion ratio) is the separation score: higher means less of the other parts leaking in.

## The models

demucs is MIT. The hq models are downloaded by audio-separator on first use; this repo ships none of them. Their
licences could not be confirmed when this was written: BS-RoFormer (viperx), MDX23C DrumSep (aufr33, jarredou),
MelBand RoFormer karaoke (Gabox) state none found; the de-reverb's author (anvuew) publishes sibling models under
GPL-3.0. Check each model card before using its output for anything beyond your own listening.

## Files

- stems.py           the split and the CLI (torch, demucs or audio-separator)
- spectrum_bands.py  the band cutter and everything read from the bands (numpy only)
- docs/format.md     the output files, byte by byte
