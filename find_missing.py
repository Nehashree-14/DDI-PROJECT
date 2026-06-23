import pandas as pd

drug_names = pd.read_csv("drug_names.csv")
final_data = pd.read_csv("final_drug_data.csv")

all_drugs = set(drug_names['Drug_Name'].str.lower())
final_drugs = set(final_data['Drug_Name_x'].str.lower())

missing = all_drugs - final_drugs

print("Missing:", len(missing))

missing_df = pd.DataFrame(missing, columns=["drug_name"])
missing_df.to_csv("missing_drugs.csv", index=False)