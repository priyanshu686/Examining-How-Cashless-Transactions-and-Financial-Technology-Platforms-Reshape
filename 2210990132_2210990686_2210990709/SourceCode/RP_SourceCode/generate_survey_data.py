"""
Generate synthetic survey dataset with realistic correlations simulating
Indian household responses on digital payment adoption and its impact
on spending, saving, and investment behavior.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 500

# Demographics
age = np.random.choice(range(18, 66), size=N)
gender = np.random.choice(['Male', 'Female', 'Other'], size=N, p=[0.52, 0.46, 0.02])
education = np.random.choice(
    ['High School', 'Undergraduate', 'Postgraduate', 'Doctorate'],
    size=N, p=[0.15, 0.40, 0.35, 0.10]
)
occupation = np.random.choice(
    ['Salaried', 'Self-Employed', 'Student', 'Homemaker', 'Retired'],
    size=N, p=[0.40, 0.25, 0.15, 0.12, 0.08]
)
monthly_income = np.random.choice(
    ['Below 20K', '20K-50K', '50K-1L', '1L-2L', 'Above 2L'],
    size=N, p=[0.15, 0.30, 0.30, 0.15, 0.10]
)
location = np.random.choice(
    ['Metro', 'Tier-1', 'Tier-2', 'Rural'],
    size=N, p=[0.35, 0.25, 0.25, 0.15]
)

# Create a latent "digital affinity" factor per respondent
edu_map = {'High School': 0, 'Undergraduate': 1, 'Postgraduate': 2, 'Doctorate': 3}
inc_map = {'Below 20K': 0, '20K-50K': 1, '50K-1L': 2, '1L-2L': 3, 'Above 2L': 4}
loc_map = {'Rural': 0, 'Tier-2': 1, 'Tier-1': 2, 'Metro': 3}

edu_num = np.array([edu_map[e] for e in education])
inc_num = np.array([inc_map[i] for i in monthly_income])
loc_num = np.array([loc_map[l] for l in location])
age_factor = np.clip((65 - age) / 47, 0, 1)  # younger = higher

# Latent digital affinity (0-1 scale)
digital_affinity = 0.25 * (edu_num / 3) + 0.25 * (inc_num / 4) + 0.25 * (loc_num / 3) + 0.25 * age_factor
digital_affinity += np.random.normal(0, 0.12, N)
digital_affinity = np.clip(digital_affinity, 0, 1)

def likert_from_latent(latent, noise=0.3):
    """Convert latent 0-1 score to 1-5 Likert with noise."""
    raw = 1 + 4 * latent + np.random.normal(0, noise, len(latent))
    return np.clip(np.round(raw), 1, 5).astype(int)

# Digital Payment Adoption (driven by digital_affinity)
upi_usage_freq = likert_from_latent(digital_affinity * 1.05, noise=0.5)
mobile_wallet_usage = likert_from_latent(digital_affinity * 0.95, noise=0.55)
net_banking_usage = likert_from_latent(digital_affinity * 0.90, noise=0.6)
card_payment_usage = likert_from_latent(digital_affinity * 0.88, noise=0.6)
fintech_app_usage = likert_from_latent(digital_affinity * 0.98, noise=0.5)

# Composite adoption score
adoption_score = (upi_usage_freq + mobile_wallet_usage + net_banking_usage +
                  card_payment_usage + fintech_app_usage) / 5.0
adoption_latent = (adoption_score - 1) / 4  # normalize to 0-1

# Spending Behavior (positively correlated with adoption)
spending_increased = likert_from_latent(0.6 * adoption_latent + 0.2 * digital_affinity, noise=0.45)
impulse_buying = likert_from_latent(0.5 * adoption_latent + 0.15 * digital_affinity, noise=0.5)
budget_tracking = likert_from_latent(0.55 * adoption_latent + 0.25 * digital_affinity, noise=0.4)
online_shopping_freq = likert_from_latent(0.65 * adoption_latent + 0.2 * digital_affinity, noise=0.4)

# Saving Behavior (moderately correlated with adoption)
digital_saving_habit = likert_from_latent(0.45 * adoption_latent + 0.3 * digital_affinity, noise=0.45)
auto_debit_savings = likert_from_latent(0.40 * adoption_latent + 0.25 * digital_affinity, noise=0.5)
saving_awareness = likert_from_latent(0.50 * adoption_latent + 0.30 * digital_affinity, noise=0.4)
emergency_fund = likert_from_latent(0.35 * adoption_latent + 0.25 * digital_affinity, noise=0.5)

# Investment Behavior (correlated with adoption + income)
inv_boost = 0.15 * (inc_num / 4)
investment_via_apps = likert_from_latent(0.50 * adoption_latent + 0.20 * digital_affinity + inv_boost, noise=0.45)
mutual_fund_sip = likert_from_latent(0.45 * adoption_latent + 0.20 * digital_affinity + inv_boost, noise=0.5)
stock_trading_apps = likert_from_latent(0.40 * adoption_latent + 0.15 * digital_affinity + inv_boost, noise=0.55)
digital_gold_investment = likert_from_latent(0.35 * adoption_latent + 0.10 * digital_affinity, noise=0.6)
crypto_investment = likert_from_latent(0.25 * adoption_latent + 0.05 * digital_affinity, noise=0.7)

# Perceived Benefits (correlated with adoption)
ease_of_use = likert_from_latent(0.55 * adoption_latent + 0.35 * digital_affinity, noise=0.35)
financial_literacy_improved = likert_from_latent(0.50 * adoption_latent + 0.30 * digital_affinity, noise=0.4)
transparency_in_transactions = likert_from_latent(0.50 * adoption_latent + 0.30 * digital_affinity, noise=0.4)
security_concern = likert_from_latent(0.20 * (1 - adoption_latent) + 0.3, noise=0.6)

# Overall Satisfaction
overall_satisfaction = likert_from_latent(0.50 * adoption_latent + 0.30 * digital_affinity, noise=0.35)

# Build DataFrame
df = pd.DataFrame({
    'Respondent_ID': range(1, N+1),
    'Age': age,
    'Gender': gender,
    'Education': education,
    'Occupation': occupation,
    'Monthly_Income': monthly_income,
    'Location': location,
    'UPI_Usage_Freq': upi_usage_freq,
    'Mobile_Wallet_Usage': mobile_wallet_usage,
    'Net_Banking_Usage': net_banking_usage,
    'Card_Payment_Usage': card_payment_usage,
    'FinTech_App_Usage': fintech_app_usage,
    'Spending_Increased': spending_increased,
    'Impulse_Buying': impulse_buying,
    'Budget_Tracking': budget_tracking,
    'Online_Shopping_Freq': online_shopping_freq,
    'Digital_Saving_Habit': digital_saving_habit,
    'Auto_Debit_Savings': auto_debit_savings,
    'Saving_Awareness': saving_awareness,
    'Emergency_Fund': emergency_fund,
    'Investment_Via_Apps': investment_via_apps,
    'Mutual_Fund_SIP': mutual_fund_sip,
    'Stock_Trading_Apps': stock_trading_apps,
    'Digital_Gold_Investment': digital_gold_investment,
    'Crypto_Investment': crypto_investment,
    'Ease_of_Use': ease_of_use,
    'Financial_Literacy_Improved': financial_literacy_improved,
    'Transparency_in_Transactions': transparency_in_transactions,
    'Security_Concern': security_concern,
    'Overall_Satisfaction': overall_satisfaction,
})

df.to_csv('survey_data.csv', index=False)
print(f"Survey dataset generated: {df.shape[0]} respondents, {df.shape[1]} variables")
print(f"Saved to survey_data.csv")
