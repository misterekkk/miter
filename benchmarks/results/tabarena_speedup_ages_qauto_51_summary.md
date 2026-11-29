# TabArena lite, 51 tasks: AGES_QAUTO {'early_stopping_rounds': 'adaptive', 'quantizer': 'auto'} vs MITER_SPEEDUP_E9_CTR_K16

- tasks: 51; wins 36, ties 10, losses 5
- relative error: median -0.587%, mean -1.469%, worst +0.49%
- one-sided Wilcoxon (variant worse): p = 1.0000
- train time (8-fold bag, this machine): total 3.68x, median per task 2.61x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| credit_card_clients_default | 0.20753 | 0.20854 | +0.49% | 2.61x |
| Is-this-a-good-customer | 0.27764 | 0.27853 | +0.32% | 1.86x |
| seismic-bumps | 0.19468 | 0.19507 | +0.20% | 3.86x |
| Bank_Customer_Churn | 0.1258 | 0.12597 | +0.14% | 1.68x |
| bank-marketing | 0.22495 | 0.22522 | +0.12% | 2.28x |
| MIC | 0.4987 | 0.4987 | +0.00% | 2.60x |
| hiva_agnostic | 0.17392 | 0.17392 | +0.00% | 11.13x |
| heloc | 0.20255 | 0.20255 | +0.00% | 2.12x |
| healthcare_insurance_expenses | 4105 | 4105 | +0.00% | 2.48x |
| diabetes | 0.16908 | 0.16908 | +0.00% | 3.64x |
| Amazon_employee_access | 0.16008 | 0.16008 | +0.00% | 1.50x |
| coil2000_insurance_policies | 0.24955 | 0.24955 | +0.00% | 3.21x |
| blood-transfusion-service-center | 0.29754 | 0.29754 | +0.00% | 5.17x |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.19019 | 0.19019 | +0.00% | 1.77x |
| Fitness_Club | 0.19606 | 0.19606 | +0.00% | 3.05x |
| website_phishing | 0.22582 | 0.22581 | -0.00% | 1.96x |
| students_dropout_and_academic_success | 0.5469 | 0.54682 | -0.01% | 2.14x |
| Food_Delivery_Time | 7.4442 | 7.4431 | -0.01% | 1.63x |
| Another-Dataset-on-used-Fiat-500 | 690.76 | 690.59 | -0.02% | 2.67x |
| Diabetes130US | 0.32424 | 0.32408 | -0.05% | 1.66x |
| credit-g | 0.2438 | 0.24359 | -0.09% | 2.59x |
| kddcup09_appetency | 0.1739 | 0.17366 | -0.14% | 2.82x |
| customer_satisfaction_in_airline | 0.0056939 | 0.0056807 | -0.23% | 3.87x |
| QSAR-TID-11 | 0.84496 | 0.84136 | -0.43% | 5.08x |
| concrete_compressive_strength | 4.4039 | 4.382 | -0.50% | 4.56x |
| NATICUSdroid | 0.014063 | 0.01398 | -0.59% | 1.97x |
| online_shoppers_intention | 0.072947 | 0.072514 | -0.59% | 1.97x |
| Marketing_Campaign | 0.063098 | 0.062645 | -0.72% | 2.60x |
| E-CommereShippingData | 0.2589 | 0.25696 | -0.75% | 2.63x |
| anneal | 0.058522 | 0.05807 | -0.77% | 1.47x |
| qsar-biodeg | 0.074584 | 0.073971 | -0.82% | 2.44x |
| churn | 0.067477 | 0.066888 | -0.87% | 2.35x |
| diamonds | 531.22 | 526.52 | -0.88% | 2.66x |
| QSAR_fish_toxicity | 0.89217 | 0.88386 | -0.93% | 2.80x |
| miami_housing | 82957 | 82150 | -0.97% | 3.70x |
| GiveMeSomeCredit | 0.13101 | 0.1297 | -1.00% | 2.31x |
| superconductivity | 9.3059 | 9.1933 | -1.21% | 6.16x |
| maternal_health_risk | 0.43515 | 0.42944 | -1.31% | 1.83x |
| Bioresponse | 0.111 | 0.10937 | -1.46% | 6.25x |
| splice | 0.091402 | 0.090032 | -1.50% | 1.59x |
| airfoil_self_noise | 1.3304 | 1.3103 | -1.51% | 2.84x |
| houses | 0.21088 | 0.20733 | -1.69% | 3.82x |
| in_vehicle_coupon_recommendation | 0.17969 | 0.17642 | -1.82% | 2.16x |
| wine_quality | 0.60842 | 0.59706 | -1.87% | 4.43x |
| jm1 | 0.24067 | 0.23614 | -1.88% | 2.71x |
| physiochemical_protein | 3.4251 | 3.3605 | -1.89% | 2.75x |
| hazelnut-spread-contaminant-detection | 0.026737 | 0.025587 | -4.30% | 2.15x |
| APSFailure | 0.0048635 | 0.0045954 | -5.51% | 5.69x |
| SDSS17 | 0.077727 | 0.06958 | -10.48% | 2.24x |
| polish_companies_bankruptcy | 0.032599 | 0.02857 | -12.36% | 3.86x |
| taiwanese_bankruptcy_prediction | 0.062777 | 0.052111 | -16.99% | 5.57x |
