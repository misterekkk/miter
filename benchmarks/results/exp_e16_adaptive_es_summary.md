# E16 confirmation: adaptive early-stopping patience as the default — summary

Pre-registration: `exp_e16_adaptive_es_prereg.md`. Run 2026-11-29 11:50–12:53, build
`feat/adaptive-es` at a3d6596. All 60 datasets complete; no failures.

**Outcome (P20, decides): fails rule 1; the library default stays at 50 rounds.**

| protocol | changed | near zero | decided | median | mean | wins/losses | worst | > +5% | p (one-sided) | time per tree | time total |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **P20 (decides)** | 36 | 4 | 32 | −0.03% | −0.00% | 18/14 | +3.41% | 0 | 0.319 | 1.03× | 1.51× |
| P8 (reported) | 38 | 4 | 34 | −0.10% | −0.30% | 24/10 | +2.16% | 0 | 0.011 | 1.04× | 1.65× |

By task kind (median over decided datasets): P20 binary +0.31% (2/8), multiclass −0.03% (8/3),
regression −0.10% (8/3); P8 binary −0.04% (5/5), multiclass −0.03% (9/3), regression −0.32% (10/2).

Reading (not part of the decision): with a 20% validation split a fixed 50 rounds is enough; with
one eighth, as a bag child under TabArena's 8-fold bagging, the longer patience helps (p 0.011,
24/10). This supports using AutoGluon's patience in the TabArena adapter (done, as for the other
GBDTs there) and not as the library default.

## Per dataset

```
== P20 (decides): 60 complete datasets of 60
                                                                    stratum kind   err_b   err_a     rel  fold_wins  changed  near_zero
dataset                                                                                                                                
aztrees3                                                                clf  clf  0.0003  0.0003 -8.6962          4     True       True
eeg-eye-state                                                           clf  clf  0.0066  0.0063 -3.4465          5     True      False
pol_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True               clf  clf  0.0024  0.0023 -1.2632          2     True       True
CodeXGLUE                                                               clf  clf  0.0527  0.0522 -0.9014          5     True      False
Skin_Cancer_PAD-UFES-20                                                 clf  clf  0.0030  0.0029 -0.2647          1     True       True
1StudentPerfromance                                                     clf  clf  0.0440  0.0440  0.0000          0    False      False
Cardiovascular-Disease-dataset                                          clf  clf  0.2009  0.2009  0.0000          0    False      False
Financial_Indicators_US_Stocks                                          clf  clf  0.0000  0.0000  0.0000          0    False       True
PieChart1                                                               clf  clf  0.1214  0.1214  0.0000          0    False      False
PizzaCutter1                                                            clf  clf  0.1455  0.1455  0.0000          0    False      False
bwin_amlb                                                               clf  clf  0.3591  0.3591  0.0000          0    False      False
dis                                                                     clf  clf  0.0804  0.0804  0.0000          0    False      False
ATLAS-Higgs-Boson-Machine-Learning-Challenge-2014                       clf  clf  0.0973  0.0974  0.0459          0     True      False
riccardo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True          clf  clf  0.0900  0.0901  0.1334          1     True      False
SEA(50)                                                                 clf  clf  0.1198  0.1200  0.1650          0     True      False
irish                                                                   clf  clf  0.0887  0.0891  0.4565          0     True      False
christine_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True         clf  clf  0.2227  0.2252  1.1542          1     True      False
autoUniv-au1-1000                                                       clf  clf  0.2796  0.2837  1.4593          0     True      False
PieChart3                                                               clf  clf  0.1637  0.1676  2.4070          0     True      False
wilt_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True              clf  clf  0.0092  0.0095  3.4050          1     True      False
synthetic_control                                                        mc   mc  0.0478  0.0472 -1.2951          2     True      False
dilbert_seed_1_nrows_2000_nclasses_10_ncols_100_stratify_True            mc   mc  0.2685  0.2669 -0.5910          4     True      False
covertype                                                                mc   mc  0.3680  0.3663 -0.4414          4     True      False
Mobile_Price                                                             mc   mc  0.1584  0.1582 -0.1250          3     True      False
Otto-Group-Product-Classification-Challenge                              mc   mc  0.5145  0.5143 -0.0394          2     True      False
USPS                                                                     mc   mc  0.1044  0.1044 -0.0324          2     True      False
walking-activity                                                         mc   mc  1.1092  1.1090 -0.0182          2     True      False
hls4ml_lhc_jets_hlf                                                      mc   mc  0.6779  0.6779 -0.0003          1     True      False
Fashion-MNIST_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True      mc   mc  0.5594  0.5594  0.0000          0    False      False
Interest_Rate                                                            mc   mc  0.9349  0.9349  0.0000          0    False      False
Products                                                                 mc   mc  0.9443  0.9443  0.0000          0    False      False
analcatdata_halloffame                                                   mc   mc  0.1893  0.1893  0.0000          0    False      False
baseball                                                                 mc   mc  0.1893  0.1893  0.0000          0    False      False
jungle_chess_2pcs_endgame_elephant_elephant                              mc   mc  0.0001  0.0001  0.0000          0    False       True
marketing-income                                                         mc   mc  1.7069  1.7069  0.0000          0    False      False
spoken-arabic-digit                                                      mc   mc  2.3025  2.3025  0.0000          0    False      False
total_score                                                              mc   mc  0.5098  0.5098  0.0000          0    False      False
Hyperplane_10_1E-4                                                       mc   mc  0.2985  0.2986  0.0259          1     True      False
waveform-5000                                                            mc   mc  0.3010  0.3014  0.1362          0     True      False
CovPokElec                                                               mc   mc  0.2193  0.2196  0.1402          3     True      False
NewFuelCar                                                              reg  reg  0.0352  0.0349 -0.9202          5     True      False
appliances_energy_prediction                                            reg  reg  0.6832  0.6781 -0.7490          4     True      False
dataset_sales                                                           reg  reg  0.4041  0.4020 -0.5331          3     True      False
3D_Estimation_using_RSSI_of_WLAN_dataset                                reg  reg  0.0058  0.0058 -0.5291          1     True       True
munich-rent-index-1999                                                  reg  reg  0.0640  0.0637 -0.4678          5     True      False
bank32nh                                                                reg  reg  0.6557  0.6549 -0.1108          3     True      False
Year_Prediction_MSD                                                     reg  reg  0.8294  0.8286 -0.1014          3     True      False
w4a                                                                     reg  reg  0.6009  0.6005 -0.0579          2     True      False
Code_Smells_Blob                                                        reg  reg  0.6802  0.6800 -0.0414          2     True      False
CPS1988                                                                 reg  reg  0.8409  0.8409  0.0000          0    False      False
colrec                                                                  reg  reg  0.5546  0.5546  0.0000          0    False      False
convai2_inferred                                                        reg  reg  0.7530  0.7530  0.0000          0    False      False
food_calorie_searches_36_languages                                      reg  reg  0.4667  0.4667  0.0000          0    False      False
law-school-admission-bianry                                             reg  reg  0.0000  0.0000  0.0000          0    False       True
md_gender_bias                                                          reg  reg  0.9969  0.9969  0.0000          0    False      False
metabric                                                                reg  reg  0.8659  0.8659  0.0000          0    False      False
svmguide3                                                               reg  reg  0.7737  0.7737  0.0000          0    False      False
dataFTR                                                                 reg  reg  0.9882  0.9882  0.0000          0     True      False
Forest-Fire-Area                                                        reg  reg  1.0133  1.0143  0.0970          0     True      False
check_times                                                             reg  reg  0.7255  0.7264  0.1104          0     True      False
{'arm': 'AGES', 'base': 'D0', 'datasets': 60, 'changed': 36, 'near_zero_changed': 4, 'n': 32, 'median': np.float64(-0.0253), 'mean': np.float64(-0.0043), 'wins': 18, 'losses': 14, 'worst': np.float64(3.405), 'over_5': 0, 'p': 0.3189, 'time_per_tree': np.float64(1.0323), 'time_total': np.float64(1.5065)} 

  clf: n 10, median +0.311%, wins 2, losses 8
  mc: n 11, median -0.032%, wins 8, losses 3
  reg: n 11, median -0.101%, wins 8, losses 3

== P8 (reported): 60 complete datasets of 60
                                                                    stratum kind   err_b   err_a      rel  fold_wins  changed  near_zero
dataset                                                                                                                                 
aztrees3                                                                clf  clf  0.0003  0.0002 -19.6116          4     True       True
eeg-eye-state                                                           clf  clf  0.0051  0.0049  -3.7471          5     True      False
CodeXGLUE                                                               clf  clf  0.0503  0.0493  -1.9176          4     True      False
pol_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True               clf  clf  0.0021  0.0021  -1.9002          2     True       True
christine_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True         clf  clf  0.2205  0.2202  -0.1723          3     True      False
riccardo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True          clf  clf  0.0787  0.0786  -0.1525          1     True      False
ATLAS-Higgs-Boson-Machine-Learning-Challenge-2014                       clf  clf  0.0971  0.0970  -0.1019          2     True      False
1StudentPerfromance                                                     clf  clf  0.0440  0.0440   0.0000          0    False      False
Cardiovascular-Disease-dataset                                          clf  clf  0.2011  0.2011   0.0000          0    False      False
Financial_Indicators_US_Stocks                                          clf  clf  0.0000  0.0000   0.0000          0    False       True
PieChart1                                                               clf  clf  0.1207  0.1207   0.0000          0    False      False
autoUniv-au1-1000                                                       clf  clf  0.2736  0.2736   0.0000          0    False      False
bwin_amlb                                                               clf  clf  0.3844  0.3844   0.0000          0    False      False
dis                                                                     clf  clf  0.0858  0.0858   0.0000          0    False      False
SEA(50)                                                                 clf  clf  0.1206  0.1207   0.0162          1     True      False
PieChart3                                                               clf  clf  0.1603  0.1604   0.0734          0     True      False
wilt_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True              clf  clf  0.0098  0.0098   0.1906          1     True      False
PizzaCutter1                                                            clf  clf  0.1251  0.1260   0.7270          1     True      False
irish                                                                   clf  clf  0.0255  0.0260   1.8991          1     True      False
Skin_Cancer_PAD-UFES-20                                                 clf  clf  0.0028  0.0029   3.8105          0     True       True
dilbert_seed_1_nrows_2000_nclasses_10_ncols_100_stratify_True            mc   mc  0.2527  0.2471  -2.2258          4     True      False
synthetic_control                                                        mc   mc  0.0360  0.0357  -0.9242          1     True      False
covertype                                                                mc   mc  0.3589  0.3563  -0.6984          5     True      False
total_score                                                              mc   mc  0.4758  0.4740  -0.3956          1     True      False
Fashion-MNIST_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True      mc   mc  0.5473  0.5463  -0.1904          1     True      False
hls4ml_lhc_jets_hlf                                                      mc   mc  0.6754  0.6752  -0.0385          4     True      False
Hyperplane_10_1E-4                                                       mc   mc  0.2977  0.2976  -0.0289          1     True      False
Otto-Group-Product-Classification-Challenge                              mc   mc  0.5097  0.5096  -0.0260          3     True      False
walking-activity                                                         mc   mc  1.0983  1.0982  -0.0080          1     True      False
Interest_Rate                                                            mc   mc  0.9336  0.9336   0.0000          0    False      False
Products                                                                 mc   mc  0.9442  0.9442   0.0000          0    False      False
analcatdata_halloffame                                                   mc   mc  0.1794  0.1794   0.0000          0    False      False
baseball                                                                 mc   mc  0.1794  0.1794   0.0000          0    False      False
jungle_chess_2pcs_endgame_elephant_elephant                              mc   mc  0.0001  0.0001   0.0000          0    False       True
marketing-income                                                         mc   mc  1.7046  1.7046   0.0000          0    False      False
spoken-arabic-digit                                                      mc   mc  2.3031  2.3031   0.0000          0    False      False
waveform-5000                                                            mc   mc  0.3027  0.3027   0.0000          0    False      False
CovPokElec                                                               mc   mc  0.2120  0.2121   0.0475          2     True      False
USPS                                                                     mc   mc  0.1011  0.1012   0.1153          2     True      False
Mobile_Price                                                             mc   mc  0.1538  0.1571   2.1647          1     True      False
appliances_energy_prediction                                            reg  reg  0.6810  0.6698  -1.6392          5     True      False
3D_Estimation_using_RSSI_of_WLAN_dataset                                reg  reg  0.0051  0.0050  -1.3606          3     True       True
munich-rent-index-1999                                                  reg  reg  0.0591  0.0585  -0.8966          5     True      False
NewFuelCar                                                              reg  reg  0.0347  0.0345  -0.8222          5     True      False
dataset_sales                                                           reg  reg  0.3979  0.3956  -0.5850          4     True      False
svmguide3                                                               reg  reg  0.7741  0.7703  -0.4858          1     True      False
Year_Prediction_MSD                                                     reg  reg  0.8292  0.8264  -0.3411          5     True      False
bank32nh                                                                reg  reg  0.6552  0.6533  -0.2899          3     True      False
Code_Smells_Blob                                                        reg  reg  0.6800  0.6794  -0.0911          2     True      False
Forest-Fire-Area                                                        reg  reg  1.0577  1.0568  -0.0854          1     True      False
dataFTR                                                                 reg  reg  0.9877  0.9877  -0.0000          1     True      False
CPS1988                                                                 reg  reg  0.8411  0.8411   0.0000          0    False      False
colrec                                                                  reg  reg  0.5531  0.5531   0.0000          0    False      False
convai2_inferred                                                        reg  reg  0.7526  0.7526   0.0000          0    False      False
food_calorie_searches_36_languages                                      reg  reg  0.4700  0.4700   0.0000          0    False      False
law-school-admission-bianry                                             reg  reg  0.0000  0.0000   0.0000          0    False       True
md_gender_bias                                                          reg  reg  0.9949  0.9949   0.0000          0    False      False
metabric                                                                reg  reg  0.8701  0.8701   0.0000          0    False      False
w4a                                                                     reg  reg  0.6023  0.6033   0.1628          2     True      False
check_times                                                             reg  reg  0.7221  0.7234   0.1799          0     True      False
{'arm': 'AGES', 'base': 'D0', 'datasets': 60, 'changed': 38, 'near_zero_changed': 4, 'n': 34, 'median': np.float64(-0.0965), 'mean': np.float64(-0.3026), 'wins': 24, 'losses': 10, 'worst': np.float64(2.1647), 'over_5': 0, 'p': 0.0113, 'time_per_tree': np.float64(1.0409), 'time_total': np.float64(1.6501)} 

  clf: n 10, median -0.043%, wins 5, losses 5
  mc: n 12, median -0.034%, wins 9, losses 3
  reg: n 12, median -0.315%, wins 10, losses 2

```
