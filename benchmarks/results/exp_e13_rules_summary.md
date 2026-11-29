# E13 confirmation: data-dependent rules H (hand-written) and T (learnt tree) — summary

Pre-registration: `exp_e13_rules_prereg.md`. Run 2026-11-29 01:49–10:20, build `exp/e13`.

**Outcome: both rules fail rule 1 (confirmation); neither goes to TabArena.** Results reported in full below.

- 46 of 48 datasets complete within the 8-hour limit. Left out: `aloi` (1000 classes; no fold of the
  default finished in 8 h) and `meta_stream_intervals.arff` (harness failure in every configuration,
  the default included: a class absent from a training fold breaks the metric).
- Execution order: from 04:00 three extra workers walked the job list from the end
  (`--reverse`, commit 76e20b6); the protocol is unchanged.

| rule | changed | near zero | decided | median | mean | wins/losses | worst | p (one-sided) | rule 1 | time per tree | time total | rule 2 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| H | 34 | 4 | 30 | −0.46% | −1.95% | 18/12 | +11.67% | 0.136 | fail | 0.07× | 0.08× | pass |
| T | 45 | 5 | 40 | −0.12% | −0.83% | 25/15 | +14.92% | 0.206 | fail | 0.08× | 0.09× | pass |

By stratum (median over changed datasets): A (multiclass K ≥ 10) H −3.09%, T −0.32%; B (3–9 classes)
H −0.24%, T −0.39%; C (small binary/regression with categoricals) both −1.55%; D (larger) H unchanged,
T −0.01%. H vs T over 40 datasets either changes: median 0.00%, H better on 12, T on 14, p 0.635.

The time ratios are dominated by the multiclass datasets with many classes, where the shared tree
grows one tree per round instead of K.

## Per dataset (relative error vs the default, %; folds better out of 5)

```
dataset                                                                                                                                                     
micro-mass                                                          A   mc  0.5485      SH_RESID  -43.8791            5            SH  -44.3573            5
mfeat-fourier                                                       A   mc  0.4297      SH_RESID   -9.8488            5            SH  -10.0044            5
Devnagari-Script                                                    A   mc  0.3995      SH_RESID   -8.1276            5            SH   -5.3419            5
kropt                                                               A   mc  0.4894      SH_RESID   -5.2645            5            SH   -0.4954            3
King-rook-vs-King                                                   A   mc  0.4780      SH_RESID   -5.1012            5            SH   -0.1534            2
LED(50000)                                                          A   mc  1.1288      SH_RESID   -1.0834            5            SH   -0.7050            5
ldpa                                                                A   mc  0.7156      SH_RESID    0.3048            2            SH    1.5263            0
Multiclass_Classification_for_Corporate_Credit_Ratings              A   mc  0.5288      SH_RESID    8.1718            0            SH    8.3919            0
artificial-characters                                               A   mc  0.3345      SH_RESID   11.6708            0            SH   14.9235            0
Afro_Mnist_Dataset                                                  A   mc  0.0009      SH_RESID   12.4235            1            SH   15.7849            1
jungle_chess_2pcs_endgame_panther_lion                              B   mc  0.0012         RESID  -15.9572            4         CPLX2  -35.2669            5
pokerhand                                                           B   mc  0.0122         RESID   -8.4961            5         MSH01    7.2124            0
Indian_pines                                                        B   mc  0.1153         RESID   -1.4461            2         MSH01   -1.8697            5
allrep                                                              B   mc  0.0427         RESID   -1.1234            2         MSH01   -1.9032            4
rmftsa_sleepdata                                                    B   mc  1.0791         RESID   -0.5423            4         RESID   -0.5423            4
thyroid-allbp                                                       B   mc  0.7267         RESID   -0.3783            4         RESID   -0.3783            4
autoUniv-au4-2500                                                   B   mc  0.8061         RESID   -0.1006            3         CPLX2   -4.2777            5
Financial-Risk-Assessment                                           B   mc  0.8987         RESID   -0.0334            2         CPLX2   -0.0378            3
Microsoft                                                           B   mc  0.9768         RESID    0.1156            1         MSH01   -0.0461            2
fabert                                                              B   mc  0.8111         RESID    0.7637            0         MSH01   -0.3993            5
dilbert_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True       B   mc  0.2715         RESID    2.6589            0         RESID    2.6589            0
company_quality_and_valuation_finance                               B   mc  0.5544         RESID    6.5441            0         RESID    6.5441            0
collins                                                             C  clf  0.0001  D4_CPLX2_ALL -100.0000            1  D4_CPLX2_ALL -100.0000            1
medical_cost                                                        C  reg  0.4236  D4_CPLX2_ALL   -6.4158            5  D4_CPLX2_ALL   -6.4158            5
uis                                                                 C  reg  0.6067  D4_CPLX2_ALL   -3.0055            5  D4_CPLX2_ALL   -3.0055            5
CPMP-2015-regression                                                C  reg  0.2556  D4_CPLX2_ALL   -2.2142            4  D4_CPLX2_ALL   -2.2142            4
cps_85_wages                                                        C  reg  0.9005  D4_CPLX2_ALL   -2.1143            3  D4_CPLX2_ALL   -2.1143            3
Titanic                                                             C  clf  0.0048  D4_CPLX2_ALL   -1.6897            2  D4_CPLX2_ALL   -1.6897            2
kick_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True          C  clf  0.2677  D4_CPLX2_ALL   -1.4184            2  D4_CPLX2_ALL   -1.4184            2
NHANES_age                                                          C  reg  0.8166  D4_CPLX2_ALL    0.5744            1  D4_CPLX2_ALL    0.5744            1
German-Credit-Risk-with-Target                                      C  clf  0.2454  D4_CPLX2_ALL    0.5772            1  D4_CPLX2_ALL    0.5772            1
cat_adoption                                                        C  reg  0.9746  D4_CPLX2_ALL    1.4124            1  D4_CPLX2_ALL    1.4124            1
mauna-loa-atmospheric-co2                                           C  reg  0.0254  D4_CPLX2_ALL    1.7951            2  D4_CPLX2_ALL    1.7951            2
rl_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True            C  clf  0.1995  D4_CPLX2_ALL    7.6312            0  D4_CPLX2_ALL    7.6312            0
30mlday                                                             D  reg  0.9829            D0    0.0000            0         CPLX2    0.0407            1
EpistasisBench                                                      D  reg  0.0344            D0    0.0000            0         CPLX2    0.1183            2
SpeedDating                                                         D  clf  0.1288            D0    0.0000            0         CPLX2   -1.0026            4
autos                                                               D  reg  0.6435            D0    0.0000            0         CPLX2   -1.0435            5
child                                                               D  reg  0.4544            D0    0.0000            0         CPLX2   -0.0073            3
flchain                                                             D  reg  0.6453            D0    0.0000            0         CPLX2   -0.0799            2
insurance_company                                                   D  clf  0.2434            D0    0.0000            0         CPLX2    1.5809            2
medicaid-dental-paid-by-state-2018-2024                             D  reg  0.0849            D0    0.0000            0         CPLX2   -0.0792            3
mv                                                                  D  reg  0.0087            D0    0.0000            0         CPLX2    0.1529            1
reddit_opinion_climate_change                                       D  reg  0.0186            D0    0.0000            0         CPLX2    0.0945            2
seoul_bike_sharing_demand                                           D  reg  0.3197            D0    0.0000            0         CPLX2   -0.2497            3
stock_fardamento02                                                  D  reg  0.6964            D0    0.0000            0         CPLX2    0.0000            0

```
