# TabArena lite, 51 tasks: E18 {'early_stopping_rounds': 'adaptive'} vs MITER_SPEEDUP_DEF_AGES

- tasks: 51; wins 13, ties 32, losses 6
- relative error: median +0.000%, mean -0.662%, worst +2.25%
- one-sided Wilcoxon (variant worse): p = 0.9855
- train time (8-fold bag, this machine): total 0.63x, median per task 0.61x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| splice | 0.090032 | 0.092059 | +2.25% | 0.68x |
| E-CommereShippingData | 0.25696 | 0.25865 | +0.66% | 0.53x |
| seismic-bumps | 0.1942 | 0.19466 | +0.24% | 0.58x |
| diamonds | 526.52 | 527.73 | +0.23% | 0.70x |
| students_dropout_and_academic_success | 0.54682 | 0.54784 | +0.19% | 0.73x |
| bank-marketing | 0.22496 | 0.22512 | +0.07% | 0.71x |
| APSFailure | 0.0046203 | 0.0046203 | +0.00% | 0.68x |
| jm1 | 0.23801 | 0.23801 | +0.00% | 0.52x |
| hazelnut-spread-contaminant-detection | 0.025587 | 0.025587 | +0.00% | 0.52x |
| healthcare_insurance_expenses | 4105 | 4105 | +0.00% | 0.57x |
| heloc | 0.20255 | 0.20255 | +0.00% | 0.52x |
| hiva_agnostic | 0.17392 | 0.17392 | +0.00% | 0.63x |
| houses | 0.20733 | 0.20733 | +0.00% | 0.51x |
| physiochemical_protein | 3.3605 | 3.3605 | +0.00% | 0.60x |
| maternal_health_risk | 0.42944 | 0.42944 | +0.00% | 0.58x |
| miami_housing | 82150 | 82150 | +0.00% | 0.57x |
| concrete_compressive_strength | 4.3794 | 4.3794 | +0.00% | 0.49x |
| polish_companies_bankruptcy | 0.032351 | 0.032351 | +0.00% | 0.60x |
| qsar-biodeg | 0.073971 | 0.073971 | +0.00% | 0.50x |
| superconductivity | 9.196 | 9.196 | +0.00% | 0.58x |
| taiwanese_bankruptcy_prediction | 0.06213 | 0.06213 | +0.00% | 0.60x |
| website_phishing | 0.22581 | 0.22581 | +0.00% | 0.58x |
| diabetes | 0.16908 | 0.16908 | +0.00% | 0.70x |
| credit-g | 0.24359 | 0.24359 | +0.00% | 0.48x |
| wine_quality | 0.59706 | 0.59706 | +0.00% | 0.52x |
| QSAR_fish_toxicity | 0.88386 | 0.88386 | +0.00% | 0.50x |
| MIC | 0.4987 | 0.4987 | +0.00% | 0.61x |
| Fitness_Club | 0.19606 | 0.19606 | +0.00% | 0.52x |
| Bioresponse | 0.11002 | 0.11002 | +0.00% | 0.64x |
| NATICUSdroid | 0.01398 | 0.01398 | +0.00% | 0.66x |
| Bank_Customer_Churn | 0.12597 | 0.12597 | +0.00% | 0.48x |
| QSAR-TID-11 | 0.84136 | 0.84136 | +0.00% | 0.66x |
| SDSS17 | 0.07748 | 0.07748 | +0.00% | 0.61x |
| GiveMeSomeCredit | 0.13101 | 0.13101 | +0.00% | 0.68x |
| airfoil_self_noise | 1.3103 | 1.3103 | +0.00% | 0.70x |
| anneal | 0.057527 | 0.057527 | +0.00% | 0.60x |
| blood-transfusion-service-center | 0.29754 | 0.29754 | +0.00% | 0.54x |
| Another-Dataset-on-used-Fiat-500 | 690.59 | 690.59 | +0.00% | 0.61x |
| Food_Delivery_Time | 7.4352 | 7.4336 | -0.02% | 0.64x |
| credit_card_clients_default | 0.20741 | 0.20725 | -0.08% | 0.63x |
| churn | 0.066888 | 0.066586 | -0.45% | 0.65x |
| kddcup09_appetency | 0.1739 | 0.17291 | -0.57% | 0.82x |
| Diabetes130US | 0.32408 | 0.32152 | -0.79% | 0.80x |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.19019 | 0.18845 | -0.92% | 0.63x |
| coil2000_insurance_policies | 0.24955 | 0.24594 | -1.45% | 0.67x |
| Marketing_Campaign | 0.062645 | 0.061724 | -1.47% | 0.72x |
| online_shoppers_intention | 0.073131 | 0.071807 | -1.81% | 0.64x |
| in_vehicle_coupon_recommendation | 0.17642 | 0.17253 | -2.20% | 0.81x |
| Is-this-a-good-customer | 0.27853 | 0.27157 | -2.50% | 0.71x |
| customer_satisfaction_in_airline | 0.0056867 | 0.0053818 | -5.36% | 0.65x |
| Amazon_employee_access | 0.16008 | 0.12848 | -19.74% | 0.96x |
