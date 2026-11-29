# TabArena lite, 51 tasks: Q_AUTO {'quantizer': 'auto'} vs MITER_SPEEDUP_E9_CTR_K16

- tasks: 51; wins 16, ties 28, losses 7
- relative error: median +0.000%, mean -0.937%, worst +0.59%
- one-sided Wilcoxon (variant worse): p = 0.9850
- train time (8-fold bag, this machine): total 1.92x, median per task 1.24x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| credit_card_clients_default | 0.20753 | 0.20875 | +0.59% | 1.44x |
| seismic-bumps | 0.19468 | 0.19542 | +0.38% | 1.06x |
| splice | 0.091402 | 0.091568 | +0.18% | 0.95x |
| bank-marketing | 0.22495 | 0.22522 | +0.12% | 1.86x |
| customer_satisfaction_in_airline | 0.0056939 | 0.0057004 | +0.11% | 1.68x |
| concrete_compressive_strength | 4.4039 | 4.4067 | +0.06% | 1.48x |
| Food_Delivery_Time | 7.4442 | 7.4485 | +0.06% | 1.39x |
| healthcare_insurance_expenses | 4105 | 4105 | +0.00% | 1.11x |
| coil2000_insurance_policies | 0.24955 | 0.24955 | +0.00% | 1.12x |
| Amazon_employee_access | 0.16008 | 0.16008 | +0.00% | 1.12x |
| diabetes | 0.16908 | 0.16908 | +0.00% | 1.46x |
| diamonds | 531.22 | 531.22 | +0.00% | 1.02x |
| credit-g | 0.2438 | 0.2438 | +0.00% | 1.28x |
| heloc | 0.20255 | 0.20255 | +0.00% | 1.02x |
| churn | 0.067477 | 0.067477 | +0.00% | 1.13x |
| houses | 0.21088 | 0.21088 | +0.00% | 0.96x |
| in_vehicle_coupon_recommendation | 0.17969 | 0.17969 | +0.00% | 1.10x |
| miami_housing | 82957 | 82957 | +0.00% | 1.07x |
| physiochemical_protein | 3.4251 | 3.4251 | +0.00% | 1.51x |
| qsar-biodeg | 0.074584 | 0.074584 | +0.00% | 1.51x |
| hiva_agnostic | 0.17392 | 0.17392 | +0.00% | 2.07x |
| wine_quality | 0.60842 | 0.60842 | +0.00% | 1.35x |
| blood-transfusion-service-center | 0.29754 | 0.29754 | +0.00% | 1.27x |
| MIC | 0.4987 | 0.4987 | +0.00% | 1.15x |
| Diabetes130US | 0.32424 | 0.32424 | +0.00% | 1.46x |
| E-CommereShippingData | 0.2589 | 0.2589 | +0.00% | 0.92x |
| Fitness_Club | 0.19606 | 0.19606 | +0.00% | 1.12x |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.19019 | 0.19019 | +0.00% | 0.72x |
| Bank_Customer_Churn | 0.1258 | 0.1258 | +0.00% | 0.86x |
| Is-this-a-good-customer | 0.27764 | 0.27764 | +0.00% | 0.68x |
| Marketing_Campaign | 0.063098 | 0.063098 | +0.00% | 1.43x |
| QSAR-TID-11 | 0.84496 | 0.84496 | +0.00% | 2.28x |
| QSAR_fish_toxicity | 0.89217 | 0.89217 | +0.00% | 1.00x |
| airfoil_self_noise | 1.3304 | 1.3304 | +0.00% | 0.63x |
| Another-Dataset-on-used-Fiat-500 | 690.76 | 690.76 | +0.00% | 1.75x |
| website_phishing | 0.22582 | 0.22581 | -0.00% | 1.14x |
| students_dropout_and_academic_success | 0.5469 | 0.54685 | -0.01% | 1.23x |
| superconductivity | 9.3059 | 9.3048 | -0.01% | 2.59x |
| anneal | 0.058522 | 0.058499 | -0.04% | 1.12x |
| kddcup09_appetency | 0.1739 | 0.17366 | -0.14% | 1.86x |
| NATICUSdroid | 0.014063 | 0.01404 | -0.16% | 1.21x |
| hazelnut-spread-contaminant-detection | 0.026737 | 0.026687 | -0.19% | 1.47x |
| maternal_health_risk | 0.43515 | 0.43384 | -0.30% | 1.05x |
| jm1 | 0.24067 | 0.23956 | -0.46% | 1.24x |
| Bioresponse | 0.111 | 0.11047 | -0.47% | 3.31x |
| online_shoppers_intention | 0.072947 | 0.072514 | -0.59% | 1.03x |
| GiveMeSomeCredit | 0.13101 | 0.12974 | -0.97% | 1.86x |
| APSFailure | 0.0048635 | 0.0045477 | -6.49% | 4.30x |
| SDSS17 | 0.077727 | 0.069718 | -10.30% | 1.61x |
| polish_companies_bankruptcy | 0.032599 | 0.028546 | -12.43% | 2.48x |
| taiwanese_bankruptcy_prediction | 0.062777 | 0.052267 | -16.74% | 1.82x |
