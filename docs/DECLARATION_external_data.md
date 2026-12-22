External data declaration (abderrahman1): VTUAD (rebuilt) v1.3.2

Dataset: VTUAD: An AIS-Auto-Labeled Vessel-Type Underwater Acoustic Dataset Reconstructed from Ocean Networks Canada Archives, v1.3.2, by Hao Yuan, Wenbo Wang, Tian Li, Guici Chen, Lingjiang Zeng and Sixian Liu.
Source: https://doi.org/10.5281/zenodo.23037895 (Zenodo record 23037895, public download, no login). Licence: CC BY 4.0.
Upstream data: Ocean Networks Canada, Oceans 3.0, https://www.oceannetworks.ca/, https://doi.org/10.17616/R3RW43.

Files used:
- vtuad_strict_wav_vessel.zip (parts 01-03, joined as the record's README describes) and vtuad_strict_wav_background.zip
- the 12 per-class archives vtuad_wav_<class>.zip (including background), for the 300 s wrap-around extensions of 167 clips
- metadata.csv, clip_acoustic_stats.csv, the wrap-around manifest and the dataset card

Preprocessing: one channel at the files' 32 kHz rate, converted with the starter notebook's reference function (2 s Hann periodograms, 25 deci-decade bands, linear mean of 30 segments per minute). The 2 s segment powers are kept so that minute boundaries can be redrawn.

Use: training only. The clips are mixed with the released South African background measurements to make synthetic training windows with a known share. Vessel clips are counted additions. Background-labelled clips are also added in some windows but not counted. The clip identity is used only as an auxiliary training target. It has no effect on the predictions (checked by removing those heads: identical outputs).

Test.csv is used for inference only. Each window gets the same fixed prediction procedure. No test window is matched or fitted to any recording, clip or released data, and no audio is redistributed.

No other external data are used (no HearMyShip, no other ONC data, no AIS).
