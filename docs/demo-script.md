# Demo script: 5 minutes

**Setup, before the judges arrive:**
- Run `streamlit run app/app.py` and open <http://localhost:8501>.
- Open `results/REPORT.md` in a second tab, as a backup for any question.

The app only loads saved models and results. Nothing trains live, so nothing can stall mid-demo.

## 1. Overview (45 s)

**Show:** the dataset cards (synthetic SAR, Kaggle MSTAR, SAMPLE, synthetic waveforms) and the sample grid on each.

**Say:**
- "One pipeline handles two input types, SAR image chips and raw radar waveforms."
- "There are two real SAR datasets. SAMPLE pairs measured chips with simulated twins of the same vehicles."
- "Every number on screen comes from one command: `python -m radar.core.run --final`. That's 3 seeds, every source and every protocol."
- Point at the Friend/Foe note: "Friend/Foe is a grouping of vehicle types that we define. It is not separate ground truth, and the app says so on every page."

## 2. Predict (1 min 15 s)

**In the sidebar:** SAR imagery, SAMPLE (real + simulated), Standard.

1. **Random test sample:**
   - "All four models classify the same real chip."
   - Point at confidence, Friend/Foe and the *Direct Friend/Foe* column, then at the true label under the chip.
2. **Generate class C at level L:**
   - Pick a vehicle and push the speckle level to the top.
   - "We add noise on top of a real chip. Watch the confidences fall and the models start to disagree in the top-3 chart."

**Fallback:** if a real source's data isn't on this machine, use Synthetic. It needs no data files.

## 3. Compare models (1 min 15 s)

**Reselect in the sidebar:** Source → SAMPLE (real + simulated). Every page opens on SAR imagery / Synthetic, so the selection does not carry over between pages.

- **Summary table:** "Mean ± std over three seeds. The CNN leads on every real source."
- **Confusion matrices:** pick the CNN. "The errors sit between visually similar vehicles."
- **Friend/Foe, derived vs direct:** "Mapping the predicted type to Friend/Foe mostly matches or beats training a classifier on Friend/Foe directly, often by a wide margin on SAR. Each side is a mix of very different vehicles, so the type model holds more information. Direct wins only narrowly: the CNN on Kaggle MSTAR and the SVM on waveforms."
- Switch the source to *Synthetic*.
- **Feature-group ablation:** "We dropped HOG, texture or intensity statistics one at a time. HOG carries most of the classical models' accuracy."

## 4. Robustness (1 min 15 s)

The page opens on SAR imagery / Synthetic. Leave it there for the first chart.

- **Accuracy vs speckle (Synthetic):** "On synthetic chips the CNN degrades the most gracefully."
- Switch the source to *SAMPLE (real + simulated)*.
- **Accuracy vs speckle (SAMPLE):** "On real chips, added speckle wipes out every model, the CNN included, from 0.5 upward. Robustness on synthetic data does not transfer to real data."
- **Protocol comparison** (scroll down): this is the main finding. On SAMPLE:
  - "Train on simulated chips, test on real ones (`sim2real`): every model collapses."
  - "Test on aspect angles the model never saw: accuracy drops, but much less."
  - "Synthetic-to-real transfer is the hard open problem, and our pipeline measures it directly."
- Switch the data type to *Radar waveforms* and scroll to *Protocol comparison*: "The same story for signals. Train at 5–20 dB, test at low SNR."

## 5. Close (30 s)

- **Reproducible:**
  - one command, seeded, regenerates every table and figure
  - `results/REPORT.md` and the paper figures are written from saved results
  - `pytest` (120+ tests) covers the contract, every data source and every app page
- **Honest about limits:**
  - the waveforms are generated, following the DeepRadar protocol
  - Kaggle MSTAR has a known background bias
  - Friend/Foe is a grouping we define
  - All three are stated in the report.

## Likely questions

| Question | Answer |
|---|---|
| Why is the CNN so much better on real data? | It learns features end to end. The classical models depend on hand-built HOG, GLCM and statistics features. |
| Is 98% on MSTAR leakage? | We removed 2,047 byte-identical duplicates and the SLICY target, and split stratified. MSTAR backgrounds still carry a class bias (stated in the report). That's why SAMPLE's harder protocols matter. |
| Why are some ± values 0.000? | SAMPLE and Kaggle use fixed benchmark splits, and the SVM and XGBoost are deterministic on fixed data. The seeds only vary the models that use randomness. |
| Could this use real waveforms? | DeepRadar is 12 GB. Our generator follows its protocol and adds receiver impairments (phase noise, multipath, IQ imbalance). Adding a real loader is a new data source only; no core code changes. |
