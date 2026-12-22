# How much of this sound is a ship? Underwater vessel noise estimation

My solution to the [Underwater Vessel Noise Challenge](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge) (French Embassy in South Africa, on Zindi, closed in December 2026).

**In one line:** estimate the share of acoustic energy that a vessel adds to a 15-minute recording, with Transformers trained only on simulated mixtures of real ocean backgrounds and real ship passages.

| | |
|---|---|
| Task | One energy fraction in [0, 1] per window of 15 minutes x 25 frequency bands |
| Metric | 1 - RMSE (higher is better) |
| Public score | 0.945 for the main single model (`v17`), 0.948 for my best ensemble as of 26 November 2026 |
| Training data | Simulated, unlimited; no labelled window exists |
| Stack | Python, PyTorch (Apple MPS), NumPy, SciPy, pandas |

## The problem

Ship engines and propellers disturb animals that rely on hearing. Scientists on the South African coast have hydrophones, but nobody has labelled which sounds come from ships.

The challenge gives 1.7 million one-minute noise levels from ten stations, without labels. Each test window is a real background to which the organisers added a ship passage of known energy. The model must recover

```
share = energy of the added passage / total energy
```

The trap: a window that gets louder for a few minutes is not always a ship. Wind, other sounds and recorder changes look similar.

## Pipeline

```mermaid
flowchart TD
    A[South African stations<br/>1-minute levels, 25 bands] --> B[Background bank<br/>quality filters, missing minutes]
    C[VTUAD v1.3.2<br/>ship passages and ship-free clips, CC BY 4.0] --> D[Converted to the same<br/>minute x band format]
    B --> E[Mixture simulator<br/>energies added in linear scale]
    D --> E
    E --> F[Hard negatives<br/>ship-free clip added, share stays 0]
    E --> G[Domain randomisation<br/>channel, timing, noise, station backgrounds]
    F --> H[ShareNet4<br/>one token per minute]
    G --> H
    F --> I[ShareNetT<br/>one token per frequency band]
    G --> I
    H --> J[Fraction per cell<br/>share = energy-weighted sum]
    I --> J
    J --> K[Average with the<br/>time-reversed window]
    K --> L[Ensemble]
```

### Ideas that mattered

1. **Simulate the task instead of labelling.** Backgrounds and passages are real; only their mixture is synthetic, so the target is exact.
2. **Hard negatives.** Most zero-share windows also receive an added clip, taken from recordings without ships. Loudness alone stops being a cue, and the model has to recognise the ship.
3. **Predict cells, then sum.** The network outputs a fraction for each minute and band. The share is their energy-weighted sum, which matches the definition of the target.
4. **Two views of the same window.** Tokens are minutes in one model and frequency bands in the other, which makes their errors differ.
5. **Break the simulator on purpose.** Larger models improved my local scores but not the leaderboard. Stress tests traced this pattern to small per-cell noise missing from the simulator. Adding noise and more varied backgrounds led to `v17`.

## Results

| Version | Main change | Public score |
|---|---|---|
| sub01 | first Transformer | 0.664 |
| sub04 | larger training run | 0.688 |
| sub10 | new simulator with ship-free controls, fraction predicted per cell | 0.906 |
| sub14 | passage and control modelled separately, refined simulator | 0.938 |
| sub19 | v12 + v10 | 0.941 |
| sub32 | v17, stronger background variety | 0.945 |
| sub35 | v17, v15, v14, v15c and t1 averaged | **0.948** |

Later runs (`v18`, `v19`, `t2`) are in the code; I did not record their public scores.

## Compliance and limits

- **Test data is only used for prediction.** Each window is processed alone. `src/analysis/batch_independence.py` checks that batch order changes nothing.
- **No test window is matched to a known recording.** Clip identity is an auxiliary training target only; `src/analysis/idhead_check.py` shows that removing it leaves predictions identical.
- **Public scores influenced the simulator.** The rate of empty windows and the mix of weak and strong passages were chosen partly from the public scores of my earlier submissions.
- **Simulated accuracy is not field accuracy.** The test measures controlled additions, not natural ship traffic.
- Training on Apple GPUs is not bit-reproducible.
- An AI coding assistant was used during development.

## Run

```bash
pip install -r requirements.txt
# challenge files in the repository root, VTUAD files in external/vtuad/ (see docs/DECLARATION_external_data.md)
cd src && mkdir -p logs runs localval localval_x
python3 build_train.py && python3 build_background_bank2.py && python3 build_background_bank3.py
python3 -I convert_vtuad.py <wav_folder> ../external/vtuad/metadata.csv <out.npz>
python3 make_localval.py && python3 make_localval_r4.py
bash launch_v17.sh                                        # about 100 s per pass, 200 passes, on an M1 Pro
python3 make_submission3.py ../submission.csv v17 t2      # equal-weight ensemble
```

## Repository

| Path | Content |
|---|---|
| `src/build_*.py`, `convert_vtuad.py` | background and passage banks |
| `src/simulate.py`, `simulate3.py`, `simulate5.py`, `segwarp.py` | mixture simulator |
| `src/model*.py` | networks; `model4.py` and `model6.py` are the final ones |
| `src/train16.py`, `launch_*.sh` | training and the exact settings of each run |
| `src/local_score.py`, `make_localval*.py`, `src/analysis/` | validation, stress tests, checks |
| `docs/` | external data declaration |

Data, audio and trained weights are not included. VTUAD: Yuan et al., [doi:10.5281/zenodo.23037895](https://doi.org/10.5281/zenodo.23037895).
