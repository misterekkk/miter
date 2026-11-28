# E12 (exploratory): one shared symmetric structure per round for multiclass

Not pre-registered: the 25 multiclass datasets of E8's dev, conf and held-out sets have been seen
(E9/E11 multiclass work). Protocol of E8 (5 folds, early stopping 50, one thread, at most 25,000
rows), `D0` from E8. Branch `exp/e12` (`multiclass_shared_tree`). Log-loss; near zero = both < 0.01.

| arm | datasets | wins / losses | median | worst | p (better) | time |
|---|---:|---:|---:|---:|---:|---:|
| `E12_RP` (random projection sketch) | 24 (+1 near zero) | 18 / 6 | −0.91% | +75.4% | 0.020 | 0.26× |
| `E12_TOP` (largest-gradient class) | 24 (+1 near zero) | 10 / 14 | +1.29% | +156% | 0.89 | 0.25× |

`E12_RP` by set: dev −2.26% (5/6), conf −2.06% (8/10), held-out −0.20% (5/8).

Largest gains: vowel −24.5%, optdigits −19.7%, mfeat-factors −14.6%, texture −12.3%, segment −5.9%.
Losses: analcatdata_authorship +75% (log-loss 0.026 → 0.046), car +10.9% (0.021), letter +5.3%
(26 classes), dna +2.2%, eucalyptus +0.65%, jannis +0.02%.

Reading: one structure shared by the classes regularises and is about 4× faster (one tree search
per round instead of K). A one-dimensional random sketch loses where many classes need different
splits (letter) and on near-separable data. Candidates for a confirmation: `E12_RP`, and an exact
multi-output gain (sum over classes of G_k^2 / (H_k + lambda), K-channel histograms) or a k-dim
sketch for large K.
