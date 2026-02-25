import pandas as pd
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

import matplotlib.pyplot as plt

# load and split data
DATA_PATH = "data/marketing_AB.csv"
data = pd.read_csv(DATA_PATH)

# Hypothesis: the convertion is increased by 15% with ads
psa_conv_array = data[data['test group'] == 'psa']['converted']
n = len(psa_conv_array) # psa - 4%, ad - 96%
ad_conv_array = data[data['test group'] == 'ad']['converted'].sample(n, random_state=64)


# METRICS
alpha = 0.05
ad_conv = ad_conv_array.sum()
psa_conv = psa_conv_array.sum()
converted = [psa_conv, ad_conv]
nobs = [n, n]
print(f"The converted amount for ads: {ad_conv}; for psa: {psa_conv}; total amount of customers: {n}")

# mean
mean_ad = ad_conv / n # from 0 to 1
mean_psa = psa_conv / n
#0.01785
# z-score, p-value and confidence interval
z_score, p_value, = proportions_ztest(converted, nobs=nobs)
(lower_psa, lower_ad), (upper_psa, upper_ad) = proportion_confint(converted, nobs=nobs, alpha=alpha)
print(f"z-score: {z_score:.4f}")

# plot
variants = ['psa', 'ad']
means = [mean_psa, mean_ad]
error_bar_conf = [[[mean_psa-lower_psa], [upper_psa-mean_psa]], [[mean_ad-lower_ad], [upper_ad-mean_ad]]] # distance from mean to confidence intervals 95%
line_10_perc_more = mean_psa * 1.15 # 15% increase line

plt.figure(figsize=(8, 6))
plt.bar(variants, means, color='grey', capsize=8, alpha=0.9, label='conversion rate') # plot bars with confidence intervals
for i in range(len(variants)):
    plt.errorbar(variants[i], means[i], yerr=error_bar_conf[i], fmt='b-', capsize=5, label='confidence intervals' if i==0 else None)
plt.axhline(line_10_perc_more, color='green', linestyle='--', label = 'hypothesis increase')

plt.title('Conversion rate with confidence intervals')
plt.ylabel('Conversion rate (mean)')
plt.xlabel('Variants')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(loc='upper left')
plt.ylim(0, max([upper_psa, upper_ad]) + 0.02)  # some space above the largest upper bound

plt.show()