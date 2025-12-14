import pandas as pd
import os

input_folder = 'D:/ICLuizao/Justiceiro/concatenar'
output_file = 'D:/ICLuizao/Justiceiro/concatenar/concatenado.csv'

csv_files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]
print(csv_files)

dataframes = []
for file in csv_files:
    file_path = os.path.join(input_folder, file)
    df = pd.read_csv(file_path, sep=';')
    dataframes.append(df)

df_concat = pd.concat(dataframes, ignore_index=True)
df_concat.to_csv(output_file, index=False, sep=';')
print(f"Concatenated {len(dataframes)} files into {output_file}.")

