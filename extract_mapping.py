import pandas as pd

file_path = "dataset/ogbl_ddi/mapping/nodeidx2drugid.csv.gz"

df = pd.read_csv(file_path, compression="gzip")

print(df.head())

df.to_csv("drug_id_mapping.csv", index=False)

print("Mapping file extracted successfully!")