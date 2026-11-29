# E17 confirmation: quantizer="auto_dataset" as the default — summary

Pre-registration: `exp_e17_auto_dataset_prereg.md`. Run 2026-11-29 14:05–14:29, build
`feat/adaptive-es` at 402fc97. All 45 datasets complete; no failures.

**Outcome: fails rule 1; the default stays `quantizer="linear"`.**

| changed | near zero | decided | median | mean | wins/losses | worst | > +5% | p (one-sided) | time per tree | time total |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 14 | 0 | 14 | −0.02% | +4.98% | 7/7 | +73.5% | 2 | 0.596 | 0.91× | 0.99× |

- Rule 1 fails on every count: median ≈ 0, p 0.60, two datasets above +5%
  (`coffee_distribution_across_94_counties` +73.5%, `Buzzinsocialmedia_Twitter` +12.8%).
- Rule 2 holds: on stratum N one dataset of 30 changed (`bengaluru_real_estate_price`, −0.46%).
- Rule 3 holds (0.99× in total).
- Largest gain: `Job_Profitability` −18.6% (5 of 5 folds).

Reading (not part of the decision): quantile codes help where the tails are noise for the target
(the bankruptcy ratios, `Job_Profitability`) and hurt where the size of extreme values carries the
signal (counts and sales regressed on heavy-tailed inputs). The median kurtosis of the features does
not tell these apart. `auto_dataset` stays an option; choosing the quantizer belongs to tuning (or a
validation-based choice), not to a fixed default.

## Per dataset

```
== P20: 45 complete datasets of 45
                                                                stratum kind   err_b   err_a      rel  fold_wins  changed  near_zero
dataset                                                                                                                             
Job_Profitability                                                     H  reg  0.8774  0.7146 -18.5508          5     True      False
Within-project-Defect-Prediction-for-Ansible                          H  reg  0.7593  0.7498  -1.2412          4     True      False
page-blocks                                                           H   mc  0.0799  0.0795  -0.5899          3     True      False
dating_profile                                                        H  reg  0.7575  0.7560  -0.1880          4     True      False
Candy-crush                                                           H  reg  0.6907  0.6901  -0.0867          3     True      False
WorkersCompensation                                                   H  reg  0.9449  0.9443  -0.0579          3     True      False
UNSW_NB15                                                             H  reg  0.0000  0.0000   0.0000          0    False       True
balloon                                                               H  reg  0.5181  0.5181   0.0000          0    False      False
Santander_Customer_Satisfaction                                       H  reg  0.9595  0.9596   0.0120          2     True      False
VulNoneVul                                                            H  reg  1.0011  1.0014   0.0338          3     True      False
cnae-9                                                                H   mc  0.2715  0.2727   0.4338          1     True      False
jEdit_4.2_4.3                                                         H  clf  0.2643  0.2679   1.3560          0     True      False
ujiindoorloc_latitude                                                 H  reg  0.0619  0.0636   2.7343          0     True      False
Buzzinsocialmedia_Twitter                                             H  reg  0.2993  0.3375  12.7776          0     True      False
coffee_distribution_across_94_counties                                H  reg  0.0343  0.0596  73.5050          0     True      False
bengaluru_real_estate_price                                           N  reg  0.5431  0.5406  -0.4605          2     True      False
Ailerons                                                              N  reg  0.3772  0.3772   0.0000          0    False      False
Cancer_Drug_Response                                                  N  reg  0.8064  0.8064   0.0000          0    False      False
Internet-Advertisements                                               N  clf  0.0247  0.0247   0.0000          0    False      False
NASA_PHM2008                                                          N  reg  0.6013  0.6013   0.0000          0    False      False
RAM_price                                                             N  reg  3.4199  3.4199   0.0000          0    False      False
SWD                                                                   N  reg  0.7776  0.7776   0.0000          0    False      False
TRS_SCZ                                                               N  reg  0.9785  0.9785   0.0000          0    False      False
TabClustPFN-openml-16-v1-6c4e5550                                     N   mc  0.2078  0.2078   0.0000          0    False      False
UCI-student-performance-mat                                           N  reg  0.3464  0.3464   0.0000          0    False      False
Waterstress                                                           N  reg  0.8802  0.8802   0.0000          0    False      False
aids.id                                                               N  reg  0.7431  0.7431   0.0000          0    False      False
ames_housing                                                          N  reg  0.2744  0.2744   0.0000          0    False      False
bladder0                                                              N  reg  0.8695  0.8695   0.0000          0    False      False
colic                                                                 N  clf  0.0641  0.0641   0.0000          0    False      False
debutanizer                                                           N  reg  0.3590  0.3590   0.0000          0    False      False
delta_elevators                                                       N  reg  0.5938  0.5938   0.0000          0    False      False
disclosure_x_tampered                                                 N  reg  1.0088  1.0088   0.0000          0    False      False
fri_c3_500_25                                                         N  reg  0.3043  0.3043   0.0000          0    False      False
german.numer                                                          N  reg  0.8762  0.8762   0.0000          0    False      False
guillermo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True       N  clf  0.4198  0.4198   0.0000          0    False      False
leaf                                                                  N   mc  0.9617  0.9617   0.0000          0    False      False
mw1                                                                   N  clf  0.2256  0.2256   0.0000          0    False      False
nafld1                                                                N  reg  0.9826  0.9826   0.0000          0    False      False
plasma_retinol                                                        N  reg  1.0684  1.0684   0.0000          0    False      False
sa-heart                                                              N  clf  0.2622  0.2622   0.0000          0    False      False
test_dataset                                                          N  reg  0.6504  0.6504   0.0000          0    False      False
tumor                                                                 N  reg  0.9469  0.9469   0.0000          0    False      False
user-knowledge                                                        N   mc  0.2541  0.2541   0.0000          0    False      False
clean1                                                                N  clf  0.0000  0.0000      NaN          0    False       True
{'arm': 'QDS', 'base': 'D0', 'datasets': 45, 'changed': 14, 'near_zero_changed': 0, 'n': 14, 'median': np.float64(-0.0229), 'mean': np.float64(4.977), 'wins': 7, 'losses': 7, 'worst': np.float64(73.505), 'over_5': 2, 'p': 0.5961, 'time_per_tree': np.float64(0.9126), 'time_total': np.float64(0.9861)} 

  H: n 13, median +0.012%, wins 6, losses 7
  N: n 1, median -0.461%, wins 1, losses 0

```
