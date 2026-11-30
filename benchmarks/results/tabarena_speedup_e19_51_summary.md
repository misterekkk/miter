# TabArena lite, 51 tasks: E19 {'early_stopping_rounds': 'adaptive'} vs MITER_SPEEDUP_E18

- tasks: 51; wins 18, ties 10, losses 23
- relative error: median +0.000%, mean +0.022%, worst +1.10%
- one-sided Wilcoxon (variant worse): p = 0.2818
- train time (8-fold bag, this machine): total 1.02x, median per task 1.04x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| Marketing_Campaign | 0.061724 | 0.062404 | +1.10% | 1.01x |
| taiwanese_bankruptcy_prediction | 0.06213 | 0.062727 | +0.96% | 0.96x |
| qsar-biodeg | 0.073971 | 0.074548 | +0.78% | 1.46x |
| QSAR_fish_toxicity | 0.88386 | 0.88993 | +0.69% | 1.12x |
| Fitness_Club | 0.19606 | 0.19716 | +0.56% | 1.14x |
| Is-this-a-good-customer | 0.27157 | 0.27291 | +0.49% | 1.09x |
| seismic-bumps | 0.19466 | 0.19545 | +0.40% | 0.97x |
| anneal | 0.057527 | 0.057728 | +0.35% | 1.02x |
| coil2000_insurance_policies | 0.24594 | 0.24678 | +0.34% | 0.96x |
| APSFailure | 0.0046203 | 0.0046345 | +0.31% | 1.01x |
| superconductivity | 9.196 | 9.2187 | +0.25% | 0.98x |
| credit-g | 0.24359 | 0.24419 | +0.25% | 1.04x |
| wine_quality | 0.59706 | 0.59846 | +0.23% | 1.02x |
| MIC | 0.4987 | 0.49984 | +0.23% | 1.00x |
| houses | 0.20733 | 0.20744 | +0.05% | 1.15x |
| QSAR-TID-11 | 0.84136 | 0.84181 | +0.05% | 0.91x |
| bank-marketing | 0.22512 | 0.22522 | +0.04% | 1.03x |
| Diabetes130US | 0.32152 | 0.32163 | +0.03% | 1.12x |
| miami_housing | 82150 | 82168 | +0.02% | 1.02x |
| credit_card_clients_default | 0.20725 | 0.20728 | +0.02% | 0.96x |
| online_shoppers_intention | 0.071807 | 0.071817 | +0.01% | 1.08x |
| Food_Delivery_Time | 7.4336 | 7.4338 | +0.00% | 1.04x |
| blood-transfusion-service-center | 0.29754 | 0.29754 | +0.00% | 0.97x |
| NATICUSdroid | 0.01398 | 0.01398 | +0.00% | 1.00x |
| hazelnut-spread-contaminant-detection | 0.025587 | 0.025587 | +0.00% | 1.10x |
| website_phishing | 0.22581 | 0.22581 | +0.00% | 1.10x |
| splice | 0.092059 | 0.092059 | +0.00% | 1.02x |
| physiochemical_protein | 3.3605 | 3.3605 | +0.00% | 1.05x |
| in_vehicle_coupon_recommendation | 0.17253 | 0.17253 | +0.00% | 1.07x |
| hiva_agnostic | 0.17392 | 0.17392 | +0.00% | 1.03x |
| healthcare_insurance_expenses | 4105 | 4105 | +0.00% | 1.06x |
| SDSS17 | 0.07748 | 0.07748 | +0.00% | 1.02x |
| Amazon_employee_access | 0.12848 | 0.12848 | +0.00% | 1.02x |
| kddcup09_appetency | 0.17291 | 0.17289 | -0.02% | 1.17x |
| heloc | 0.20255 | 0.20249 | -0.03% | 1.06x |
| GiveMeSomeCredit | 0.13101 | 0.13095 | -0.05% | 1.17x |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.18845 | 0.18836 | -0.05% | 1.01x |
| airfoil_self_noise | 1.3103 | 1.3095 | -0.06% | 1.18x |
| students_dropout_and_academic_success | 0.54784 | 0.54746 | -0.07% | 1.06x |
| E-CommereShippingData | 0.25865 | 0.25839 | -0.10% | 0.94x |
| polish_companies_bankruptcy | 0.032351 | 0.032314 | -0.11% | 1.23x |
| jm1 | 0.23801 | 0.23765 | -0.15% | 1.45x |
| Another-Dataset-on-used-Fiat-500 | 690.59 | 688.98 | -0.23% | 1.16x |
| Bank_Customer_Churn | 0.12597 | 0.12563 | -0.28% | 1.14x |
| customer_satisfaction_in_airline | 0.0053818 | 0.0053664 | -0.29% | 0.97x |
| diamonds | 527.73 | 526.15 | -0.30% | 1.26x |
| churn | 0.066586 | 0.066375 | -0.32% | 1.02x |
| concrete_compressive_strength | 4.3794 | 4.3641 | -0.35% | 1.46x |
| Bioresponse | 0.11002 | 0.10901 | -0.92% | 1.06x |
| maternal_health_risk | 0.42944 | 0.42467 | -1.11% | 1.05x |
| diabetes | 0.16908 | 0.16633 | -1.62% | 0.77x |
