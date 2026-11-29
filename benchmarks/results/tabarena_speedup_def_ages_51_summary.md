# TabArena lite, 51 tasks: DEF_AGES {'early_stopping_rounds': 'adaptive'} vs MITER_SPEEDUP_E9_CTR_K16

- tasks: 51; wins 35, ties 12, losses 4
- relative error: median -0.318%, mean -0.694%, worst +0.32%
- one-sided Wilcoxon (variant worse): p = 1.0000
- train time (8-fold bag, this machine): total 2.92x, median per task 2.26x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| Is-this-a-good-customer | 0.27764 | 0.27853 | +0.32% | 1.32x |
| online_shoppers_intention | 0.072947 | 0.073131 | +0.25% | 1.70x |
| Bank_Customer_Churn | 0.1258 | 0.12597 | +0.14% | 1.78x |
| bank-marketing | 0.22495 | 0.22496 | +0.01% | 1.91x |
| coil2000_insurance_policies | 0.24955 | 0.24955 | +0.00% | 2.52x |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.19019 | 0.19019 | +0.00% | 1.74x |
| Amazon_employee_access | 0.16008 | 0.16008 | +0.00% | 1.38x |
| diabetes | 0.16908 | 0.16908 | +0.00% | 2.68x |
| MIC | 0.4987 | 0.4987 | +0.00% | 2.59x |
| healthcare_insurance_expenses | 4105 | 4105 | +0.00% | 2.61x |
| GiveMeSomeCredit | 0.13101 | 0.13101 | +0.00% | 1.69x |
| Fitness_Club | 0.19606 | 0.19606 | +0.00% | 3.02x |
| heloc | 0.20255 | 0.20255 | +0.00% | 2.14x |
| hiva_agnostic | 0.17392 | 0.17392 | +0.00% | 8.79x |
| kddcup09_appetency | 0.1739 | 0.1739 | +0.00% | 2.11x |
| blood-transfusion-service-center | 0.29754 | 0.29754 | +0.00% | 3.12x |
| website_phishing | 0.22582 | 0.22581 | -0.00% | 1.89x |
| students_dropout_and_academic_success | 0.5469 | 0.54682 | -0.01% | 1.59x |
| Another-Dataset-on-used-Fiat-500 | 690.76 | 690.59 | -0.02% | 2.34x |
| Diabetes130US | 0.32424 | 0.32408 | -0.05% | 1.36x |
| credit_card_clients_default | 0.20753 | 0.20741 | -0.06% | 2.26x |
| credit-g | 0.2438 | 0.24359 | -0.09% | 3.16x |
| Food_Delivery_Time | 7.4442 | 7.4352 | -0.12% | 1.76x |
| customer_satisfaction_in_airline | 0.0056939 | 0.0056867 | -0.13% | 2.87x |
| seismic-bumps | 0.19468 | 0.1942 | -0.25% | 3.40x |
| SDSS17 | 0.077727 | 0.07748 | -0.32% | 1.69x |
| QSAR-TID-11 | 0.84496 | 0.84136 | -0.43% | 3.82x |
| concrete_compressive_strength | 4.4039 | 4.3794 | -0.56% | 5.07x |
| NATICUSdroid | 0.014063 | 0.01398 | -0.59% | 1.63x |
| Marketing_Campaign | 0.063098 | 0.062645 | -0.72% | 2.18x |
| E-CommereShippingData | 0.2589 | 0.25696 | -0.75% | 2.44x |
| polish_companies_bankruptcy | 0.032599 | 0.032351 | -0.76% | 2.27x |
| qsar-biodeg | 0.074584 | 0.073971 | -0.82% | 2.44x |
| churn | 0.067477 | 0.066888 | -0.87% | 1.60x |
| Bioresponse | 0.111 | 0.11002 | -0.88% | 4.80x |
| diamonds | 531.22 | 526.52 | -0.88% | 2.00x |
| QSAR_fish_toxicity | 0.89217 | 0.88386 | -0.93% | 3.24x |
| miami_housing | 82957 | 82150 | -0.97% | 3.29x |
| taiwanese_bankruptcy_prediction | 0.062777 | 0.06213 | -1.03% | 3.37x |
| jm1 | 0.24067 | 0.23801 | -1.10% | 2.74x |
| superconductivity | 9.3059 | 9.196 | -1.18% | 4.81x |
| maternal_health_risk | 0.43515 | 0.42944 | -1.31% | 1.45x |
| splice | 0.091402 | 0.090032 | -1.50% | 1.58x |
| airfoil_self_noise | 1.3304 | 1.3103 | -1.51% | 2.16x |
| houses | 0.21088 | 0.20733 | -1.69% | 3.98x |
| anneal | 0.058522 | 0.057527 | -1.70% | 1.26x |
| in_vehicle_coupon_recommendation | 0.17969 | 0.17642 | -1.82% | 1.65x |
| wine_quality | 0.60842 | 0.59706 | -1.87% | 4.62x |
| physiochemical_protein | 3.4251 | 3.3605 | -1.89% | 2.18x |
| hazelnut-spread-contaminant-detection | 0.026737 | 0.025587 | -4.30% | 2.17x |
| APSFailure | 0.0048635 | 0.0046203 | -5.00% | 4.43x |
