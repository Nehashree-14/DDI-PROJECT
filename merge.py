import pandas as pd

# Load files
mapping_df = pd.read_csv("drug_id_mapping.csv")
names_df = pd.read_csv("drug_names.csv")
structures_df = pd.read_csv("drug_structures.csv")

# 🔥 Rename columns (VERY IMPORTANT)
mapping_df.columns = ["node_idx", "drug_id"]

# Clean values
mapping_df["drug_id"] = mapping_df["drug_id"].astype(str).str.strip()
structures_df["Drug_ID"] = structures_df["Drug_ID"].astype(str).str.strip()

# -------------------------
# STEP 1: mapping + structure
# -------------------------
merged1 = pd.merge(
    mapping_df,
    structures_df,
    left_on="drug_id",     # DrugBank_ID
    right_on="Drug_ID"
)

# -------------------------
# STEP 2: add drug names
# -------------------------
final_df = pd.merge(
    names_df,
    merged1,
    left_on="Drug_ID",     # node_idx
    right_on="node_idx"
)

# Save final file
final_df.to_csv("final_drug_data.csv", index=False)

print("✅ FINAL DATA READY")
print(final_df.head())