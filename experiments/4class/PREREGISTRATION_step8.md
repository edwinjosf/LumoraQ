# Pre-registration: confirmation study of the raw-pixel VQC lead (step 8)

Written and committed **before** any step-8 run. Step 7 found, on the hard subset with 4x4 grey
pixels, an 8-qubit re-uploading VQC (124 weights) at 50.98 % vs 49.54 % for the best weight-matched
classical model, +1.45 pp on 5/5 seeds (paired t p = 0.037). That comparator was chosen after looking
at test results and several models were compared, so the p-value is not trustworthy. This study tests
the claim on fresh seeds with the comparator fixed in advance.

## Data
* Grey images, average-pooled to s x s (s = 4, 6, 8), standardised with training statistics.
* Test set: the fixed test split of `common.split_indices` (never used for any choice).
* Train/val: re-drawn per seed from the pooled train+val images (stratified, 70:15 proportions),
  so seeds vary data, initialisation and batch order.

## Models (all tuned on validation only, evaluated once on test)
* **VQC**: 8 qubits, 3 data re-uploading layers + StronglyEntangling layer, <Z_i> -> Linear(8, 4).
  Same circuit as step 7, simulated exactly (`qsim.py`, checked against PennyLane to 1e-7).
  lr in {3e-2, 1e-1}, weight decay 1e-4, 100 epochs, AdamW + OneCycle, batch 256, best-val epoch.
* **Weight-matched classical** (closest weight count to the VQC): MLP tanh, MLP ReLU,
  cos/sin-feature net (step 7's best), small CNN (conv 3x3 -> ReLU -> 2x2 pool -> linear).
  lr in {3e-3, 1e-2, 3e-2, 1e-1} x weight decay {1e-4, 1e-2}, 100 epochs, same optimiser, schedule
  and checkpointing as the VQC (so classical models get 4x the tuning budget).
* **Unmatched references** (reported, not part of the test): MLP with 64 hidden units, logistic
  regression, RBF SVM (C in {0.3..100}, gamma in {0.3, 1, 3}/F).

## Primary hypothesis and test
* Config: **hard subset, 4x4**. Seeds **100-119** (20 seeds, none used before).
* Per seed, the classical comparator is the weight-matched model with the **highest validation
  accuracy** (ties -> fewer weights). d = test(VQC) - test(comparator).
* Test: two-sided **Wilcoxon signed-rank** on the 20 values of d, alpha = 0.05. The lead is
  "confirmed" only if p < 0.05 and median d > 0. Paired t-test and a bootstrap 95 % CI of mean d are
  reported as support only.

## Secondary analyses (Holm-corrected over the 6 tests, same rule, seeds 100-109)
* hard 6x6, hard 8x8 (where does the edge fade?)
* median 4x4, easy 4x4, randA 4x4, randB 4x4. randA/randB were drawn with
  `np.random.RandomState(2026)` from the 207 other four-class subsets:
  randA = AnnualCrop, Forest, Highway, SeaLake; randB = AnnualCrop, Forest, PermanentCrop, SeaLake.
* Descriptive: VQC vs each matched model separately, vs the unmatched references, McNemar on
  pooled test predictions.

## Noise (descriptive)
The 20 trained hard-4x4 VQCs are evaluated on the test set with the IBM Heron noise model of
FakeKingston (qiskit-aer, gate + readout + T1/T2 errors, routed to the heavy-hex chip), with finite
shots. Reported: accuracy drop vs noiseless, per seed.

## What would count as what
* Confirmed lead: primary test passes. Even then it is a small effect in a deliberately starved
  regime, not a quantum advantage (the circuit is classically simulated in milliseconds).
* Not confirmed: primary test fails; we report that the step-7 lead does not survive.
