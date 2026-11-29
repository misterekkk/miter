# E15 confirmation: adaptive early-stopping patience and quantizer="auto" — summary

Pre-registration: `exp_e15_es_quantizer_prereg.md` and amendment 1 (tail condition). Run 2026-11-29
10:40–10:58, build `feat/adaptive-es` at ecbbd7a. All 40 datasets complete; no failures.

**Outcome: neither change passes rule 1 under Holm; the default is unchanged.**

| arm | changed | near zero | decided | median | mean | wins/losses | worst | > +5% | p (one-sided) | Holm threshold | rule 1 | time per tree | time total | rule 2 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| AGES | 25 | 4 | 21 | −0.10% | +0.08% | 15/6 | +4.15% | 0 | 0.044 | 0.025 | fail | 1.07× | 1.81× | pass |
| QAUTO | 20 | 1 | 19 | +0.13% | +0.42% | 8/11 | +4.48% | 0 | 0.834 | 0.05 | fail | 0.98× | 0.99× | pass |
| BOTH (reported) | 31 | 4 | 27 | −0.01% | +0.08% | 14/13 | +4.03% | 0 | 0.448 | — | — | 1.08× | 1.80× | — |

Holm, m = 2: the smaller p (AGES, 0.044) is above 0.025, so no hypothesis is rejected.

BOTH vs AGES: median +0.07%, 9/10; BOTH vs QAUTO: median −0.11%, 15/6 (p 0.006).

Reading (not part of the decision):
- AGES is small and consistent on this protocol (15 of 21 changed datasets better, worst +4.2% on
  `scene`). The validation split here is 20% of the training part; under TabArena's 8-fold bagging it
  is one eighth, noisier, which is where a fixed 50 rounds stops early. Elo counts wins, not their
  size: TabArena's 35/51 wins at median −0.32% gave +29.
- QAUTO does not replicate on the T stratum (8/11): its trigger fires on many features whose tails
  are mild, while the TabArena gains were on two bankruptcy tasks with extreme financial ratios.

## Per dataset

```
40 complete datasets of 40

== AGES vs D0
                                          stratum kind   err_b   err_a     rel  fold_wins  changed  near_zero
dataset                                                                                                      
Run_or_walk_information                         G  clf  0.0007  0.0007 -1.8510          5     True       True
puma32H                                         G  reg  0.2110  0.2082 -1.2952          5     True      False
ECG5000                                         G  reg  0.1710  0.1705 -0.2873          3     True      False
MagicTelescope                                  G  clf  0.0549  0.0548 -0.1464          3     True      False
bkd1kmc1                                        G  reg  0.3128  0.3125 -0.1148          5     True      False
Hyperplane_10_1E-3                              G   mc  0.5686  0.5686 -0.0130          1     True      False
blastchar                                       G  clf  0.1519  0.1519  0.0000          0    False      False
cardiotocography                                G   mc  0.0000  0.0000  0.0000          0    False       True
chscase_foot                                    G  reg  0.9964  0.9964  0.0000          0    False      False
climate_change_impact_on_agriculture_2024       G  reg  0.6937  0.6937  0.0000          0    False      False
hdfail                                          G  reg  0.3774  0.3774  0.0000          0    False      False
pollen                                          G  reg  0.4665  0.4665  0.0000          0    False      False
puma8NH                                         G  reg  0.5658  0.5658  0.0000          0    False      False
sf-police-incidents                             G  clf  0.3876  0.3876  0.0000          0    False      False
turing_binary                                   G  reg  0.9196  0.9196  0.0000          0    False      False
rmftsa_ladata                                   G  reg  0.6736  0.6737  0.0166          0     True      False
a9a                                             G  reg  0.7571  0.7573  0.0318          0     True      False
w5a                                             G  reg  0.5973  0.5980  0.1020          0     True      False
ringnorm                                        G  clf  0.0033  0.0033  0.1558          1     True       True
twonorm                                         G  clf  0.0027  0.0027  0.6443          0     True       True
aztrees4                                        T  clf  0.0003  0.0003 -8.6962          4     True       True
DutchTwitterDataset                             T  reg  0.4239  0.4193 -1.1022          4     True      False
BitcoinHeist_Ransomware                         T  clf  0.0639  0.0634 -0.8020          5     True      False
IEEE80211aa-GATS                                T  reg  0.0844  0.0839 -0.6622          5     True      False
ASP-POTASSCO-regression                         T  reg  0.2657  0.2641 -0.6152          4     True      False
cpu_small                                       T  reg  0.1390  0.1384 -0.3919          4     True      False
kegg_metabolic_directed                         T  reg  0.1968  0.1966 -0.1128          3     True      False
Sberbank_Russian_Housing_Market                 T  reg  0.5423  0.5417 -0.0983          2     True      False
mtp                                             T  reg  0.6497  0.6493 -0.0671          3     True      False
Success-Rates-2                                 T   mc  0.0199  0.0198 -0.0514          1     True      False
Tallo                                           T  reg  0.4000  0.4000 -0.0184          4     True      False
CookbookReviews                                 T  reg  0.9384  0.9384  0.0000          0    False      False
CreditCardSubset                                T  clf  0.0729  0.0729  0.0000          0    False      False
PizzaCutter3                                    T  clf  0.1673  0.1673  0.0000          0    False      False
bookprice_prediction                            T  reg  0.7721  0.7721  0.0000          0    False      False
doa_bwin                                        T  clf  0.3591  0.3591  0.0000          0    False      False
pc3                                             T  clf  0.1617  0.1617  0.0000          0    False      False
physionet_sepsis                                T  reg  0.9833  0.9846  0.1305          0     True      False
oil_spill                                       T  clf  0.0733  0.0755  3.0504          0     True      False
scene                                           T  clf  0.0115  0.0120  4.1511          0     True      False
{'arm': 'AGES', 'base': 'D0', 'datasets': 40, 'changed': 25, 'near_zero_changed': 4, 'n': 21, 'median': np.float64(-0.0983), 'mean': np.float64(0.0811), 'wins': 15, 'losses': 6, 'worst': np.float64(4.1511), 'over_5': 0, 'p': 0.0444, 'time_per_tree': np.float64(1.0694), 'time_total': np.float64(1.8059)} 

== QAUTO vs D0
                                          stratum kind   err_b   err_a      rel  fold_wins  changed  near_zero
dataset                                                                                                       
ECG5000                                         G  reg  0.1710  0.1710   0.0000          0    False      False
Hyperplane_10_1E-3                              G   mc  0.5686  0.5686   0.0000          0    False      False
MagicTelescope                                  G  clf  0.0549  0.0549   0.0000          0    False      False
Run_or_walk_information                         G  clf  0.0007  0.0007   0.0000          0    False       True
a9a                                             G  reg  0.7571  0.7571   0.0000          0    False      False
bkd1kmc1                                        G  reg  0.3128  0.3128   0.0000          0    False      False
blastchar                                       G  clf  0.1519  0.1519   0.0000          0    False      False
cardiotocography                                G   mc  0.0000  0.0000   0.0000          0    False       True
chscase_foot                                    G  reg  0.9964  0.9964   0.0000          0    False      False
climate_change_impact_on_agriculture_2024       G  reg  0.6937  0.6937   0.0000          0    False      False
hdfail                                          G  reg  0.3774  0.3774   0.0000          0    False      False
pollen                                          G  reg  0.4665  0.4665   0.0000          0    False      False
puma32H                                         G  reg  0.2110  0.2110   0.0000          0    False      False
puma8NH                                         G  reg  0.5658  0.5658   0.0000          0    False      False
ringnorm                                        G  clf  0.0033  0.0033   0.0000          0    False       True
rmftsa_ladata                                   G  reg  0.6736  0.6736   0.0000          0    False      False
sf-police-incidents                             G  clf  0.3876  0.3876   0.0000          0    False      False
turing_binary                                   G  reg  0.9196  0.9196   0.0000          0    False      False
twonorm                                         G  clf  0.0027  0.0027   0.0000          0    False       True
w5a                                             G  reg  0.5973  0.5973   0.0000          0    False      False
BitcoinHeist_Ransomware                         T  clf  0.0639  0.0622  -2.7068          5     True      False
kegg_metabolic_directed                         T  reg  0.1968  0.1929  -1.9785          5     True      False
PizzaCutter3                                    T  clf  0.1673  0.1655  -1.0781          3     True      False
DutchTwitterDataset                             T  reg  0.4239  0.4197  -1.0047          3     True      False
Sberbank_Russian_Housing_Market                 T  reg  0.5423  0.5410  -0.2338          3     True      False
bookprice_prediction                            T  reg  0.7721  0.7713  -0.1018          2     True      False
CookbookReviews                                 T  reg  0.9384  0.9378  -0.0681          3     True      False
physionet_sepsis                                T  reg  0.9833  0.9829  -0.0406          2     True      False
cpu_small                                       T  reg  0.1390  0.1390   0.0091          2     True      False
Tallo                                           T  reg  0.4000  0.4006   0.1318          2     True      False
ASP-POTASSCO-regression                         T  reg  0.2657  0.2663   0.2252          1     True      False
mtp                                             T  reg  0.6497  0.6519   0.3399          3     True      False
CreditCardSubset                                T  clf  0.0729  0.0732   0.3909          2     True      False
IEEE80211aa-GATS                                T  reg  0.0844  0.0852   0.8905          2     True      False
doa_bwin                                        T  clf  0.3591  0.3638   1.3129          2     True      False
pc3                                             T  clf  0.1617  0.1649   1.9427          2     True      False
oil_spill                                       T  clf  0.0733  0.0750   2.3661          2     True      False
Success-Rates-2                                 T   mc  0.0199  0.0205   3.1615          1     True      False
scene                                           T  clf  0.0115  0.0121   4.4848          0     True      False

{'arm': 'QAUTO', 'base': 'D0', 'datasets': 40, 'changed': 20, 'near_zero_changed': 1, 'n': 19, 'median': np.float64(0.1318), 'mean': np.float64(0.4233), 'wins': 8, 'losses': 11, 'worst': np.float64(4.4848), 'over_5': 0, 'p': 0.834, 'time_per_tree': np.float64(0.9836), 'time_total': np.float64(0.9858)} 

== BOTH vs D0
                                          stratum kind   err_b   err_a      rel  fold_wins  changed  near_zero
dataset                                                                                                       
Run_or_walk_information                         G  clf  0.0007  0.0007  -1.8510          5     True       True
puma32H                                         G  reg  0.2110  0.2082  -1.2952          5     True      False
ECG5000                                         G  reg  0.1710  0.1705  -0.2873          3     True      False
MagicTelescope                                  G  clf  0.0549  0.0548  -0.1464          3     True      False
bkd1kmc1                                        G  reg  0.3128  0.3125  -0.1148          5     True      False
Hyperplane_10_1E-3                              G   mc  0.5686  0.5686  -0.0130          1     True      False
blastchar                                       G  clf  0.1519  0.1519   0.0000          0    False      False
cardiotocography                                G   mc  0.0000  0.0000   0.0000          0    False       True
chscase_foot                                    G  reg  0.9964  0.9964   0.0000          0    False      False
climate_change_impact_on_agriculture_2024       G  reg  0.6937  0.6937   0.0000          0    False      False
hdfail                                          G  reg  0.3774  0.3774   0.0000          0    False      False
pollen                                          G  reg  0.4665  0.4665   0.0000          0    False      False
puma8NH                                         G  reg  0.5658  0.5658   0.0000          0    False      False
sf-police-incidents                             G  clf  0.3876  0.3876   0.0000          0    False      False
turing_binary                                   G  reg  0.9196  0.9196   0.0000          0    False      False
rmftsa_ladata                                   G  reg  0.6736  0.6737   0.0166          0     True      False
a9a                                             G  reg  0.7571  0.7573   0.0318          0     True      False
w5a                                             G  reg  0.5973  0.5980   0.1020          0     True      False
ringnorm                                        G  clf  0.0033  0.0033   0.1558          1     True       True
twonorm                                         G  clf  0.0027  0.0027   0.6443          0     True       True
BitcoinHeist_Ransomware                         T  clf  0.0639  0.0617  -3.4221          5     True      False
DutchTwitterDataset                             T  reg  0.4239  0.4133  -2.5106          5     True      False
kegg_metabolic_directed                         T  reg  0.1968  0.1929  -1.9994          5     True      False
PizzaCutter3                                    T  clf  0.1673  0.1655  -1.0781          3     True      False
Sberbank_Russian_Housing_Market                 T  reg  0.5423  0.5402  -0.3717          4     True      False
ASP-POTASSCO-regression                         T  reg  0.2657  0.2647  -0.3643          3     True      False
cpu_small                                       T  reg  0.1390  0.1387  -0.2147          3     True      False
bookprice_prediction                            T  reg  0.7721  0.7713  -0.1018          2     True      False
CookbookReviews                                 T  reg  0.9384  0.9381  -0.0380          3     True      False
Tallo                                           T  reg  0.4000  0.4003   0.0574          3     True      False
IEEE80211aa-GATS                                T  reg  0.0844  0.0845   0.1154          2     True      False
physionet_sepsis                                T  reg  0.9833  0.9852   0.1986          1     True      False
mtp                                             T  reg  0.6497  0.6513   0.2462          3     True      False
CreditCardSubset                                T  clf  0.0729  0.0732   0.3909          2     True      False
doa_bwin                                        T  clf  0.3591  0.3638   1.3129          2     True      False
pc3                                             T  clf  0.1617  0.1649   1.9427          2     True      False
oil_spill                                       T  clf  0.0733  0.0750   2.3661          2     True      False
Success-Rates-2                                 T   mc  0.0199  0.0205   3.3472          1     True      False
scene                                           T  clf  0.0115  0.0120   4.0255          0     True      False
aztrees4                                        T  clf  0.0003  0.0004  13.0201          3     True       True
{'arm': 'BOTH', 'base': 'D0', 'datasets': 40, 'changed': 31, 'near_zero_changed': 4, 'n': 27, 'median': np.float64(-0.013), 'mean': np.float64(0.0813), 'wins': 14, 'losses': 13, 'worst': np.float64(4.0255), 'over_5': 0, 'p': 0.4483, 'time_per_tree': np.float64(1.0845), 'time_total': np.float64(1.7993)} 

BOTH vs AGES: {'arm': 'BOTH', 'base': 'AGES', 'datasets': 40, 'changed': 20, 'near_zero_changed': 1, 'n': 19, 'median': np.float64(0.068), 'mean': np.float64(0.0256), 'wins': 9, 'losses': 10, 'worst': np.float64(3.4003), 'over_5': 0, 'p': 0.5702, 'time_per_tree': np.float64(1.0076), 'time_total': np.float64(0.9982)}
BOTH vs QAUTO: {'arm': 'BOTH', 'base': 'QAUTO', 'datasets': 40, 'changed': 25, 'near_zero_changed': 4, 'n': 21, 'median': np.float64(-0.1148), 'mean': np.float64(-0.2791), 'wins': 15, 'losses': 6, 'worst': np.float64(0.2393), 'over_5': 0, 'p': 0.0063, 'time_per_tree': np.float64(1.0899), 'time_total': np.float64(1.8242)}
```
