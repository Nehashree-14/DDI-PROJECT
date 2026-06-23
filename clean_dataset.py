import pandas as pd

# Load your dataset
df = pd.read_csv("final_drug_data.csv")

# 👉 Keep only rows with SMILES (chemical structure)
df_clean = df[df['SMILES'].notna()]

# 👉 Optional: remove duplicates
df_clean = df_clean.drop_duplicates(subset=['Drug_Name_x'])

# Save new clean dataset
df_clean.to_csv("final_drug_data_clean.csv", index=False)

print("✅ Clean dataset created!")
print("Total drugs after cleaning:", len(df_clean))