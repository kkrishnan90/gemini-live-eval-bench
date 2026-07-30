# Noise beds (spec §11.2 — background-noise axis)

Looped noise beds mixed under the user channel at a target SNR by
`audiobus.perturb.NoiseStage`. The bed plays **continuously, including user
silence** — steady noise through "silence" is what stresses the agent's VAD
end-of-speech detection.

## Files (real ambient recordings)

All three beds are trimmed from **The Designer's Choice UCS Collection —
AMBIENCES** by **Nicholas A. Judy**, published on the Internet Archive under
**CC0 1.0 (public domain dedication)**:

- Item page: <https://archive.org/details/Designers-Choice-Collection-Ambiences>
- License: CC0 1.0 — <https://creativecommons.org/publicdomain/zero/1.0/>
  (as declared in the item's `licenseurl` metadata; no attribution required,
  credited here anyway)
- Retrieved: 2026-07-15 via `https://archive.org/download/Designers-Choice-Collection-Ambiences/<file>`

| Bed | Source file (within the item) | Contents |
| --- | --- | --- |
| `cafe.wav` | `AMBIENCES/RESTAURANT & BAR/AMBRest-Samsung Galaxy Smartphone, CU_Restaurant Or Bar Walla_The Designer's Choice_GNRL1.flac` (153.8 s) | restaurant/bar crowd walla (speech-band babble) |
| `street.wav` | `AMBIENCES/TRAFFIC/AMBTraf-Samsung Galaxy Smartphone, CU_Traffic, Cars, Trucks, Buses, Motorcycle, Passing, Stop and Go_Nicholas Judy_TDC.flac` (329.8 s) | stop-and-go street traffic: cars, trucks, buses, motorcycle |
| `office.wav` | `AMBIENCES/ROOM TONE/AMBRoom-Samsung Galaxy Smartphone, CU_Tone, Faint Fan Running_The Designer's Choice_GNRL2.flac` (76.9 s) | indoor room tone with a faint fan running (office-style HVAC hum) |

### Processing applied (2026-07-15)

Each source FLAC (44.1 kHz stereo) was converted to the committed bed with
`soundfile` + `scipy` (no ffmpeg):

1. decode FLAC, downmix to mono (channel mean);
2. take a 60.5 s segment starting at t = 5 s (skips handling noise at the
   head of the recording);
3. polyphase-resample to 16 kHz (`scipy.signal.resample_poly`);
4. equal-power crossfade of the final 0.5 s into the first 0.5 s, then trim
   to exactly 60 s — so the position-based loop point is seamless;
5. peak-normalize to 0.7 FS and write 16-bit mono PCM WAV.

Result: 60 s, 16 kHz, 16-bit mono, ~1.9 MB each, no clipped samples.

## Additional beds (added 2026-07-16)

Two more real ambient beds, sourced from the Internet Archive
**radio-aporee-maps** collection. Both are **CC BY 3.0** — attribution given
below; license per each item's `licenseurl` metadata, verified before
download. Retrieved 2026-07-16 via
`https://archive.org/download/<identifier>/<file>`.

| Bed | Source | Author / License | Contents |
| --- | --- | --- | --- |
| `traffic-india.wav` | [`aporee_63708_73349`](https://archive.org/details/aporee_63708_73349) — "Alappuzha, Kerala 688001, India - Alleppey Traffic", `Allepeytraffic.flac` (290.1 s) | stuartfisher60 — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | genuine Indian rush-hour main-road traffic recorded in Alleppey (Alappuzha), Kerala: engine/road rumble with frequent multi-tone horns and two-wheeler passes. Segment taken at t = 224 s (the most horn-dense 60.5 s window of the recording). |
| `crowd-chatter.wav` | [`aporee_41092_46889`](https://archive.org/details/aporee_41092_46889) — "Barcelona, Spain - CROWD WALLA Large Place, Tourists, Restaurant Dishes, Few Birds, Spain", `...LOOP.ogg` (120.1 s, Sony PCM-D100 ORTF, Plaça Reial) | Vincent Fliniaux — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | dense open-plaza crowd babble (tourist walla, dish clatter); speech-band (300–3000 Hz) energy fraction 0.65 — denser than `cafe.wav`'s restaurant walla (0.54). Segment taken at t = 5 s. |

Processing is identical to the recipe above (mono downmix → 60.5 s segment →
polyphase resample to 16 kHz → 0.5 s equal-power crossfade loop → trim to
60 s → peak 0.7 FS → 16-bit PCM WAV); only the segment start times differ,
as noted per bed. No clipped samples in either file.

## Using your own beds

1. Drop a 16-bit mono WAV here (any sample rate; `load_bed` resamples to
   16 kHz). ≥10 s recommended — the bed loops seamlessly by position.
2. Reference it from a `NoiseSpec` by name (`bed: "cafe"` → `cafe.wav` in
   this directory) or by explicit path. The lookup directory can be
   overridden with the `AUDIOBUS_NOISE_DIR` environment variable or the
   `bed_dir` argument to `build_chain` / `chain_and_directives`.

Level normalization does not matter: `NoiseStage` rescales the bed against a
fixed reference speech RMS (−20 dBFS by default) to hit the requested SNR.

## Synthetic fallback

`generate_beds.py` is the **legacy synthetic-bed generator** kept as an
offline fallback: it deterministically regenerates numpy-shaped placeholder
beds (brown/pink/white noise mixes) with the same three filenames. Running it
**overwrites the real recordings above** — only do that if you need
license-free synthetic beds or have no network access, and restore the real
ones afterwards (they are committed to git).

```sh
uv run python datasets/noise/generate_beds.py  # overwrites with synthetic beds
```
