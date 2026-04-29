"""
Research Analysis: Impact of Digital Payments and FinTech Applications
on Spending, Saving, and Investment Behavior of Indian Households

Generates all figures and statistical results for the IEEE paper.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
sns.set_theme(style="whitegrid")

# Load datasets
survey = pd.read_csv('survey_data.csv')
rbi = pd.read_csv('rbi_digital_transactions.csv')

print("=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)

# --- Table 1: Demographic Profile ---
print("\n--- TABLE 1: Demographic Profile ---")
for col in ['Gender', 'Age', 'Education', 'Occupation', 'Monthly_Income', 'Location']:
    if col == 'Age':
        bins = [17, 25, 35, 45, 55, 66]
        labels = ['18-25', '26-35', '36-45', '46-55', '56-65']
        survey['Age_Group'] = pd.cut(survey['Age'], bins=bins, labels=labels)
        print(f"\n{col}:")
        print(survey['Age_Group'].value_counts().sort_index())
    else:
        print(f"\n{col}:")
        print(survey[col].value_counts())

# --- Figure 1: RBI Digital Transaction Trends ---
fig, ax1 = plt.subplots(figsize=(10, 5))
x = range(len(rbi))
ax1.bar(x, rbi['Volume (Cr)'], color='#2196F3', alpha=0.7, label='Volume (Cr)')
ax1.set_xlabel('Month/Year')
ax1.set_ylabel('Volume (Crores)', color='#2196F3')
ax1.set_xticks(x)
ax1.set_xticklabels(rbi['Month/Year'], rotation=45, ha='right', fontsize=7)

ax2 = ax1.twinx()
ax2.plot(x, rbi['Value (in Lakh Crores)'], color='#FF5722', marker='o', linewidth=2, label='Value (Lakh Cr)')
ax2.set_ylabel('Value (Lakh Crores)', color='#FF5722')

fig.legend(loc='upper left', bbox_to_anchor=(0.12, 0.95))
plt.title('Growth of Digital Transactions in India (RBI Data)')
plt.tight_layout()
plt.savefig('fig1_rbi_trends.png', bbox_inches='tight')
plt.close()
print("\nFigure 1 saved: fig1_rbi_trends.png")

# --- Figure 2: Digital Payment Adoption by Mode ---
adoption_cols = ['UPI_Usage_Freq', 'Mobile_Wallet_Usage', 'Net_Banking_Usage',
                 'Card_Payment_Usage', 'FinTech_App_Usage']
adoption_labels = ['UPI', 'Mobile Wallet', 'Net Banking', 'Card Payment', 'FinTech Apps']
means = [survey[c].mean() for c in adoption_cols]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(adoption_labels, means, color=['#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#F44336'])
ax.set_xlabel('Mean Usage Score (1-5 Likert Scale)')
ax.set_title('Digital Payment Adoption by Mode')
for bar, val in zip(bars, means):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2, f'{val:.2f}', va='center')
plt.tight_layout()
plt.savefig('fig2_adoption_modes.png', bbox_inches='tight')
plt.close()
print("Figure 2 saved: fig2_adoption_modes.png")

# --- Figure 3: Impact on Spending Behavior ---
spending_cols = ['Spending_Increased', 'Impulse_Buying', 'Budget_Tracking', 'Online_Shopping_Freq']
spending_labels = ['Spending\nIncreased', 'Impulse\nBuying', 'Budget\nTracking', 'Online Shopping\nFrequency']
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for i, (col, label) in enumerate(zip(spending_cols, spending_labels)):
    counts = survey[col].value_counts().sort_index()
    axes[i].bar(counts.index, counts.values, color=sns.color_palette("Blues_d", 5))
    axes[i].set_title(label, fontsize=9)
    axes[i].set_xlabel('Likert Score')
    axes[i].set_ylabel('Count')
plt.suptitle('Impact on Spending Behavior', fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig('fig3_spending_behavior.png', bbox_inches='tight')
plt.close()
print("Figure 3 saved: fig3_spending_behavior.png")

# --- Figure 4: Impact on Saving Behavior ---
saving_cols = ['Digital_Saving_Habit', 'Auto_Debit_Savings', 'Saving_Awareness', 'Emergency_Fund']
saving_labels = ['Digital Saving\nHabit', 'Auto-Debit\nSavings', 'Saving\nAwareness', 'Emergency\nFund']
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for i, (col, label) in enumerate(zip(saving_cols, saving_labels)):
    counts = survey[col].value_counts().sort_index()
    axes[i].bar(counts.index, counts.values, color=sns.color_palette("Greens_d", 5))
    axes[i].set_title(label, fontsize=9)
    axes[i].set_xlabel('Likert Score')
    axes[i].set_ylabel('Count')
plt.suptitle('Impact on Saving Behavior', fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig('fig4_saving_behavior.png', bbox_inches='tight')
plt.close()
print("Figure 4 saved: fig4_saving_behavior.png")

# --- Figure 5: Impact on Investment Behavior ---
invest_cols = ['Investment_Via_Apps', 'Mutual_Fund_SIP', 'Stock_Trading_Apps',
               'Digital_Gold_Investment', 'Crypto_Investment']
invest_labels = ['Investment\nvia Apps', 'Mutual Fund\nSIP', 'Stock Trading\nApps',
                 'Digital Gold', 'Crypto\nInvestment']
fig, ax = plt.subplots(figsize=(8, 5))
inv_means = [survey[c].mean() for c in invest_cols]
colors = ['#4CAF50', '#2196F3', '#FF9800', '#FFD700', '#F44336']
ax.bar(invest_labels, inv_means, color=colors)
ax.set_ylabel('Mean Score (1-5 Likert Scale)')
ax.set_title('Investment Behavior Through Digital Platforms')
for i, v in enumerate(inv_means):
    ax.text(i, v + 0.05, f'{v:.2f}', ha='center')
plt.tight_layout()
plt.savefig('fig5_investment_behavior.png', bbox_inches='tight')
plt.close()
print("Figure 5 saved: fig5_investment_behavior.png")

# --- Figure 6: Correlation Heatmap ---
corr_cols = adoption_cols + spending_cols + saving_cols + invest_cols
corr_labels = adoption_labels + ['Spending Inc.', 'Impulse Buy', 'Budget Track', 'Online Shop'] + \
              ['Digital Save', 'Auto-Debit', 'Save Aware', 'Emergency Fund'] + \
              ['Invest Apps', 'MF SIP', 'Stock Trade', 'Digital Gold', 'Crypto']
corr_matrix = survey[corr_cols].corr()

fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            xticklabels=corr_labels, yticklabels=corr_labels, ax=ax,
            vmin=-0.3, vmax=0.3, center=0, linewidths=0.5)
ax.set_title('Correlation Matrix: Digital Payment Adoption vs Financial Behavior')
plt.xticks(rotation=45, ha='right', fontsize=7)
plt.yticks(fontsize=7)
plt.tight_layout()
plt.savefig('fig6_correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("Figure 6 saved: fig6_correlation_heatmap.png")

# --- Figure 7: Adoption by Demographics ---
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# By Location
loc_means = survey.groupby('Location')[adoption_cols].mean()
loc_means.columns = adoption_labels
loc_means.plot(kind='bar', ax=axes[0, 0], colormap='Set2')
axes[0, 0].set_title('Digital Payment Adoption by Location')
axes[0, 0].set_ylabel('Mean Score')
axes[0, 0].legend(fontsize=7)
axes[0, 0].tick_params(axis='x', rotation=0)

# By Age Group
age_means = survey.groupby('Age_Group')[adoption_cols].mean()
age_means.columns = adoption_labels
age_means.plot(kind='bar', ax=axes[0, 1], colormap='Set2')
axes[0, 1].set_title('Digital Payment Adoption by Age Group')
axes[0, 1].set_ylabel('Mean Score')
axes[0, 1].legend(fontsize=7)
axes[0, 1].tick_params(axis='x', rotation=0)

# By Income
income_order = ['Below 20K', '20K-50K', '50K-1L', '1L-2L', 'Above 2L']
inc_means = survey.groupby('Monthly_Income')[adoption_cols].mean().reindex(income_order)
inc_means.columns = adoption_labels
inc_means.plot(kind='bar', ax=axes[1, 0], colormap='Set2')
axes[1, 0].set_title('Digital Payment Adoption by Income')
axes[1, 0].set_ylabel('Mean Score')
axes[1, 0].legend(fontsize=7)
axes[1, 0].tick_params(axis='x', rotation=30)

# By Education
edu_order = ['High School', 'Undergraduate', 'Postgraduate', 'Doctorate']
edu_means = survey.groupby('Education')[adoption_cols].mean().reindex(edu_order)
edu_means.columns = adoption_labels
edu_means.plot(kind='bar', ax=axes[1, 1], colormap='Set2')
axes[1, 1].set_title('Digital Payment Adoption by Education')
axes[1, 1].set_ylabel('Mean Score')
axes[1, 1].legend(fontsize=7)
axes[1, 1].tick_params(axis='x', rotation=30)

plt.suptitle('Demographic Analysis of Digital Payment Adoption', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('fig7_demographic_analysis.png', bbox_inches='tight')
plt.close()
print("Figure 7 saved: fig7_demographic_analysis.png")

# ============================================================
# STATISTICAL TESTS
# ============================================================
print("\n" + "=" * 60)
print("HYPOTHESIS TESTING")
print("=" * 60)

# Composite scores
survey['Digital_Adoption'] = survey[adoption_cols].mean(axis=1)
survey['Spending_Score'] = survey[spending_cols].mean(axis=1)
survey['Saving_Score'] = survey[saving_cols].mean(axis=1)
survey['Investment_Score'] = survey[invest_cols].mean(axis=1)

# H1: Digital payment adoption positively impacts spending behavior
r1, p1 = stats.pearsonr(survey['Digital_Adoption'], survey['Spending_Score'])
print(f"\nH1: Digital Adoption -> Spending")
print(f"   Pearson r = {r1:.4f}, p-value = {p1:.4f}")
print(f"   Result: {'Significant' if p1 < 0.05 else 'Not Significant'} at 5% level")

# H2: Digital payment adoption positively impacts saving behavior
r2, p2 = stats.pearsonr(survey['Digital_Adoption'], survey['Saving_Score'])
print(f"\nH2: Digital Adoption -> Saving")
print(f"   Pearson r = {r2:.4f}, p-value = {p2:.4f}")
print(f"   Result: {'Significant' if p2 < 0.05 else 'Not Significant'} at 5% level")

# H3: Digital payment adoption positively impacts investment behavior
r3, p3 = stats.pearsonr(survey['Digital_Adoption'], survey['Investment_Score'])
print(f"\nH3: Digital Adoption -> Investment")
print(f"   Pearson r = {r3:.4f}, p-value = {p3:.4f}")
print(f"   Result: {'Significant' if p3 < 0.05 else 'Not Significant'} at 5% level")

# H4: FinTech app usage impacts overall financial behavior
survey['Financial_Behavior'] = (survey['Spending_Score'] + survey['Saving_Score'] + survey['Investment_Score']) / 3
r4, p4 = stats.pearsonr(survey['FinTech_App_Usage'], survey['Financial_Behavior'])
print(f"\nH4: FinTech App Usage -> Overall Financial Behavior")
print(f"   Pearson r = {r4:.4f}, p-value = {p4:.4f}")
print(f"   Result: {'Significant' if p4 < 0.05 else 'Not Significant'} at 5% level")

# ANOVA: Spending by Location
print(f"\n--- ANOVA: Spending Score by Location ---")
groups = [group['Spending_Score'].values for name, group in survey.groupby('Location')]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"   F-statistic = {f_stat:.4f}, p-value = {p_anova:.4f}")

# ANOVA: Investment by Income
print(f"\n--- ANOVA: Investment Score by Income ---")
groups_inc = [group['Investment_Score'].values for name, group in survey.groupby('Monthly_Income')]
f_stat2, p_anova2 = stats.f_oneway(*groups_inc)
print(f"   F-statistic = {f_stat2:.4f}, p-value = {p_anova2:.4f}")

# ============================================================
# REGRESSION ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("REGRESSION ANALYSIS")
print("=" * 60)

# Encode categorical variables
le = LabelEncoder()
survey['Gender_Enc'] = le.fit_transform(survey['Gender'])
survey['Education_Enc'] = le.fit_transform(survey['Education'])
survey['Location_Enc'] = le.fit_transform(survey['Location'])
survey['Income_Enc'] = le.fit_transform(survey['Monthly_Income'])

# Model 1: Digital Adoption -> Spending
X1 = sm.add_constant(survey[['Digital_Adoption', 'Age', 'Gender_Enc', 'Income_Enc', 'Location_Enc']])
y1 = survey['Spending_Score']
model1 = sm.OLS(y1, X1).fit()
print("\n--- Model 1: Predictors of Spending Behavior ---")
print(model1.summary().tables[1])
print(f"R-squared: {model1.rsquared:.4f}, Adj R-squared: {model1.rsquared_adj:.4f}")

# Model 2: Digital Adoption -> Saving
X2 = sm.add_constant(survey[['Digital_Adoption', 'Age', 'Gender_Enc', 'Income_Enc', 'Location_Enc']])
y2 = survey['Saving_Score']
model2 = sm.OLS(y2, X2).fit()
print("\n--- Model 2: Predictors of Saving Behavior ---")
print(model2.summary().tables[1])
print(f"R-squared: {model2.rsquared:.4f}, Adj R-squared: {model2.rsquared_adj:.4f}")

# Model 3: Digital Adoption -> Investment
X3 = sm.add_constant(survey[['Digital_Adoption', 'Age', 'Gender_Enc', 'Income_Enc', 'Location_Enc']])
y3 = survey['Investment_Score']
model3 = sm.OLS(y3, X3).fit()
print("\n--- Model 3: Predictors of Investment Behavior ---")
print(model3.summary().tables[1])
print(f"R-squared: {model3.rsquared:.4f}, Adj R-squared: {model3.rsquared_adj:.4f}")

# --- Figure 8: Regression scatter plots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (y_col, y_label, color) in enumerate([
    ('Spending_Score', 'Spending Score', '#2196F3'),
    ('Saving_Score', 'Saving Score', '#4CAF50'),
    ('Investment_Score', 'Investment Score', '#FF9800')
]):
    axes[i].scatter(survey['Digital_Adoption'], survey[y_col], alpha=0.3, color=color, s=20)
    z = np.polyfit(survey['Digital_Adoption'], survey[y_col], 1)
    p = np.poly1d(z)
    x_line = np.linspace(survey['Digital_Adoption'].min(), survey['Digital_Adoption'].max(), 100)
    axes[i].plot(x_line, p(x_line), color='red', linewidth=2)
    axes[i].set_xlabel('Digital Adoption Score')
    axes[i].set_ylabel(y_label)
    axes[i].set_title(f'Digital Adoption vs {y_label}')

plt.suptitle('Regression Analysis: Digital Adoption Impact', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('fig8_regression_scatter.png', bbox_inches='tight')
plt.close()
print("\nFigure 8 saved: fig8_regression_scatter.png")

# --- Figure 9: Perceived Benefits ---
benefit_cols = ['Ease_of_Use', 'Financial_Literacy_Improved', 'Transparency_in_Transactions', 'Security_Concern']
benefit_labels = ['Ease of Use', 'Financial Literacy\nImproved', 'Transaction\nTransparency', 'Security\nConcern']
benefit_means = [survey[c].mean() for c in benefit_cols]

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
bars = ax.bar(benefit_labels, benefit_means, color=colors)
ax.set_ylabel('Mean Score (1-5 Likert Scale)')
ax.set_title('Perceived Benefits and Concerns of Digital Payments')
for bar, val in zip(bars, benefit_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f'{val:.2f}', ha='center')
ax.set_ylim(0, 5)
plt.tight_layout()
plt.savefig('fig9_perceived_benefits.png', bbox_inches='tight')
plt.close()
print("Figure 9 saved: fig9_perceived_benefits.png")

# --- Reliability Analysis (Cronbach's Alpha) ---
def cronbach_alpha(df):
    items = df.shape[1]
    var_sum = df.var(axis=0, ddof=1).sum()
    total_var = df.sum(axis=1).var(ddof=1)
    return (items / (items - 1)) * (1 - var_sum / total_var)

print("\n" + "=" * 60)
print("RELIABILITY ANALYSIS (Cronbach's Alpha)")
print("=" * 60)
print(f"Digital Adoption Scale: {cronbach_alpha(survey[adoption_cols]):.4f}")
print(f"Spending Behavior Scale: {cronbach_alpha(survey[spending_cols]):.4f}")
print(f"Saving Behavior Scale: {cronbach_alpha(survey[saving_cols]):.4f}")
print(f"Investment Behavior Scale: {cronbach_alpha(survey[invest_cols]):.4f}")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE - All figures saved.")
print("=" * 60)
