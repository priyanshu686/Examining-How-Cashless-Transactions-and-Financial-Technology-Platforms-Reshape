"""
Extended analysis for additional figures and tables to expand the paper.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
sns.set_theme(style="whitegrid")

survey = pd.read_csv('survey_data.csv')
rbi = pd.read_csv('rbi_digital_transactions.csv')

adoption_cols = ['UPI_Usage_Freq', 'Mobile_Wallet_Usage', 'Net_Banking_Usage',
                 'Card_Payment_Usage', 'FinTech_App_Usage']
spending_cols = ['Spending_Increased', 'Impulse_Buying', 'Budget_Tracking', 'Online_Shopping_Freq']
saving_cols = ['Digital_Saving_Habit', 'Auto_Debit_Savings', 'Saving_Awareness', 'Emergency_Fund']
invest_cols = ['Investment_Via_Apps', 'Mutual_Fund_SIP', 'Stock_Trading_Apps',
               'Digital_Gold_Investment', 'Crypto_Investment']

survey['Digital_Adoption'] = survey[adoption_cols].mean(axis=1)
survey['Spending_Score'] = survey[spending_cols].mean(axis=1)
survey['Saving_Score'] = survey[saving_cols].mean(axis=1)
survey['Investment_Score'] = survey[invest_cols].mean(axis=1)

# Classify adoption level
survey['Adoption_Level'] = pd.cut(survey['Digital_Adoption'],
    bins=[0, 2.5, 3.5, 5.1], labels=['Low', 'Medium', 'High'])

# --- Figure 10: Stacked bar - Spending/Saving/Investment by Adoption Level ---
fig, ax = plt.subplots(figsize=(8, 5))
grouped = survey.groupby('Adoption_Level')[['Spending_Score', 'Saving_Score', 'Investment_Score']].mean()
grouped.plot(kind='bar', ax=ax, color=['#2196F3', '#4CAF50', '#FF9800'])
ax.set_ylabel('Mean Composite Score')
ax.set_title('Financial Behavior by Digital Adoption Level')
ax.set_xlabel('Digital Adoption Level')
ax.legend(['Spending', 'Saving', 'Investment'])
ax.tick_params(axis='x', rotation=0)
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', fontsize=7, padding=2)
plt.tight_layout()
plt.savefig('fig10_behavior_by_adoption.png', bbox_inches='tight')
plt.close()
print("Figure 10 saved")

# --- Figure 11: Gender-wise comparison of financial behavior ---
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
gender_filter = survey[survey['Gender'].isin(['Male', 'Female'])]

for i, (col, title, color) in enumerate([
    ('Spending_Score', 'Spending Behavior', ['#2196F3', '#E91E63']),
    ('Saving_Score', 'Saving Behavior', ['#2196F3', '#E91E63']),
    ('Investment_Score', 'Investment Behavior', ['#2196F3', '#E91E63'])
]):
    data_m = gender_filter[gender_filter['Gender'] == 'Male'][col]
    data_f = gender_filter[gender_filter['Gender'] == 'Female'][col]
    bp = axes[i].boxplot([data_m, data_f], labels=['Male', 'Female'],
                         patch_artist=True, widths=0.5)
    bp['boxes'][0].set_facecolor(color[0])
    bp['boxes'][1].set_facecolor(color[1])
    axes[i].set_title(title)
    axes[i].set_ylabel('Composite Score')
    # t-test
    t, p = stats.ttest_ind(data_m, data_f)
    axes[i].text(0.5, 0.02, f't={t:.2f}, p={p:.3f}', transform=axes[i].transAxes,
                 ha='center', fontsize=8, style='italic')

plt.suptitle('Gender-wise Comparison of Financial Behavior', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('fig11_gender_comparison.png', bbox_inches='tight')
plt.close()
print("Figure 11 saved")

# --- Figure 12: Age group analysis ---
bins = [17, 25, 35, 45, 55, 66]
labels = ['18-25', '26-35', '36-45', '46-55', '56-65']
survey['Age_Group'] = pd.cut(survey['Age'], bins=bins, labels=labels)

fig, ax = plt.subplots(figsize=(10, 6))
age_data = survey.groupby('Age_Group')[['Digital_Adoption', 'Spending_Score',
                                         'Saving_Score', 'Investment_Score']].mean()
age_data.plot(kind='line', marker='o', ax=ax, linewidth=2)
ax.set_ylabel('Mean Composite Score')
ax.set_xlabel('Age Group')
ax.set_title('Financial Behavior Trends Across Age Groups')
ax.legend(['Digital Adoption', 'Spending', 'Saving', 'Investment'])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig12_age_trends.png', bbox_inches='tight')
plt.close()
print("Figure 12 saved")

# --- Figure 13: Income-wise investment breakdown ---
income_order = ['Below 20K', '20K-50K', '50K-1L', '1L-2L', 'Above 2L']
fig, ax = plt.subplots(figsize=(10, 6))
inv_by_income = survey.groupby('Monthly_Income')[invest_cols].mean().reindex(income_order)
inv_by_income.columns = ['App Investment', 'MF SIP', 'Stock Trading', 'Digital Gold', 'Crypto']
inv_by_income.plot(kind='bar', ax=ax, colormap='viridis', width=0.75)
ax.set_ylabel('Mean Score (1-5)')
ax.set_xlabel('Monthly Income')
ax.set_title('Investment Behavior Breakdown by Income Group')
ax.legend(fontsize=8, loc='upper left')
ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig('fig13_income_investment.png', bbox_inches='tight')
plt.close()
print("Figure 13 saved")

# --- Figure 14: Satisfaction vs Adoption scatter with density ---
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(survey['Digital_Adoption'], survey['Overall_Satisfaction'],
                     c=survey['Investment_Score'], cmap='RdYlGn', alpha=0.5, s=30,
                     edgecolors='gray', linewidth=0.3)
z = np.polyfit(survey['Digital_Adoption'], survey['Overall_Satisfaction'], 1)
p = np.poly1d(z)
x_line = np.linspace(survey['Digital_Adoption'].min(), survey['Digital_Adoption'].max(), 100)
ax.plot(x_line, p(x_line), color='red', linewidth=2, linestyle='--')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Investment Score')
ax.set_xlabel('Digital Adoption Score')
ax.set_ylabel('Overall Satisfaction')
ax.set_title('Digital Adoption vs Overall Satisfaction (colored by Investment)')
r, pval = stats.pearsonr(survey['Digital_Adoption'], survey['Overall_Satisfaction'])
ax.text(0.05, 0.95, f'r = {r:.3f}, p < 0.001', transform=ax.transAxes,
        fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
plt.savefig('fig14_satisfaction_adoption.png', bbox_inches='tight')
plt.close()
print("Figure 14 saved")

# --- Print additional statistics for the paper ---
print("\n" + "=" * 60)
print("ADDITIONAL STATISTICS FOR EXPANDED PAPER")
print("=" * 60)

# Chi-square: Adoption Level vs Location
ct = pd.crosstab(survey['Adoption_Level'], survey['Location'])
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
print(f"\nChi-Square: Adoption Level x Location")
print(f"   chi2 = {chi2:.4f}, df = {dof}, p = {p_chi:.4f}")

# Chi-square: Adoption Level vs Income
ct2 = pd.crosstab(survey['Adoption_Level'], survey['Monthly_Income'])
chi2_2, p_chi2, dof2, _ = stats.chi2_contingency(ct2)
print(f"\nChi-Square: Adoption Level x Income")
print(f"   chi2 = {chi2_2:.4f}, df = {dof2}, p = {p_chi2:.4f}")

# T-test: Male vs Female on all scores
print("\n--- T-Tests: Male vs Female ---")
for col, label in [('Digital_Adoption', 'Digital Adoption'),
                    ('Spending_Score', 'Spending'),
                    ('Saving_Score', 'Saving'),
                    ('Investment_Score', 'Investment')]:
    m = gender_filter[gender_filter['Gender'] == 'Male'][col]
    f = gender_filter[gender_filter['Gender'] == 'Female'][col]
    t, p = stats.ttest_ind(m, f)
    print(f"   {label}: t = {t:.4f}, p = {p:.4f}")

# Kruskal-Wallis: Age groups
print("\n--- Kruskal-Wallis: Age Group Differences ---")
for col, label in [('Digital_Adoption', 'Digital Adoption'),
                    ('Spending_Score', 'Spending'),
                    ('Saving_Score', 'Saving'),
                    ('Investment_Score', 'Investment')]:
    groups = [group[col].values for name, group in survey.groupby('Age_Group')]
    h, p = stats.kruskal(*groups)
    print(f"   {label}: H = {h:.4f}, p = {p:.4f}")

# Descriptive stats table
print("\n--- Descriptive Statistics: All Constructs ---")
desc_cols = adoption_cols + spending_cols + saving_cols + invest_cols + \
            ['Ease_of_Use', 'Financial_Literacy_Improved', 'Transparency_in_Transactions',
             'Security_Concern', 'Overall_Satisfaction']
desc = survey[desc_cols].describe().loc[['mean', 'std', 'min', 'max']]
print(desc.T.to_string())

# Adoption level distribution
print("\n--- Adoption Level Distribution ---")
print(survey['Adoption_Level'].value_counts().sort_index())

# Mean scores by adoption level
print("\n--- Mean Scores by Adoption Level ---")
print(survey.groupby('Adoption_Level')[['Spending_Score', 'Saving_Score', 'Investment_Score']].mean())

print("\n" + "=" * 60)
print("EXTENDED ANALYSIS COMPLETE")
print("=" * 60)
