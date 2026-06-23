import pandas as pd

# Load dataset mapping
node_map = pd.read_csv("drug_id_mapping.csv")

# Rename columns from your dataset
node_map = node_map.rename(columns={
    "node idx": "node_idx",
    "drug id": "drug_id"
})

# Load DrugBank vocabulary
drugbank = pd.read_csv("drugbank vocabulary.csv")

# Rename DrugBank columns
drugbank = drugbank.rename(columns={
    "DrugBank ID": "drug_id",
    "Common name": "Drug_Name"
})

# Merge both datasets
merged = node_map.merge(drugbank[["drug_id", "Drug_Name"]], on="drug_id", how="left")

# Final mapping
final = merged[["node_idx", "Drug_Name"]]

final.columns = ["Drug_ID", "Drug_Name"]

# Save file
final.to_csv("drug_names.csv", index=False)

print("Drug names mapping created successfully!")
print(final.head())