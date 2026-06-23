from rdkit import Chem
import pandas as pd

sdf_file = "drugbank_all_open_structures.sdf/open structures.sdf"   # your file
supplier = Chem.SDMolSupplier(sdf_file)

data = []

for mol in supplier:
    if mol is not None:
        drug_id = mol.GetProp("DRUGBANK_ID") if mol.HasProp("DRUGBANK_ID") else ""

        # ✅ Only real names
        if mol.HasProp("GENERIC_NAME"):
            name = mol.GetProp("GENERIC_NAME")
        elif mol.HasProp("NAME"):
            name = mol.GetProp("NAME")
        else:
            name = ""

        smiles = Chem.MolToSmiles(mol)

        data.append({
            "Drug_ID": drug_id,
            "Drug_Name": name,
            "SMILES": smiles
        })

df = pd.DataFrame(data)
df.to_csv("drug_structures.csv", index=False)

print("✅ Converted to CSV")