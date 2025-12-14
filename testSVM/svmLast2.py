import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from joblib import Parallel, delayed 
import joblib
import warnings

warnings.filterwarnings('ignore')

def carregar_e_preparar_dados(caminho_arquivo):

    print(f"Carregando dados de: {caminho_arquivo}...")
    try:
        df = pd.read_csv(caminho_arquivo)
    except FileNotFoundError:
        print(f"Erro: O arquivo '{caminho_arquivo}' não foi encontrado.")
        print("Verifique se o nome do arquivo e o caminho estão corretos.")
        exit()

    df.columns = df.columns.str.strip()
    if 'Label' not in df.columns:
        print("Erro: A coluna 'Label' não foi encontrada no dataset.")
        exit()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    X = df.drop('Label', axis=1)
    y = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
    
    print("\n--- Distribuição das Classes ---")
    print(y.value_counts())
    print("--------------------------------\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    joblib.dump(scaler, os.path.join(PASTA_SAIDA, 'normalizador_scaler.joblib'))
    print("Dados preparados e normalizador salvo.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def treinar_e_avaliar_modelo(params, X_train, y_train, X_test, y_test, pasta_saida_individual):
    nome_base_arquivo = f"C_{params['C']}_kernel_{params['kernel']}"
    
    print(f"-> Iniciando: {nome_base_arquivo}")

    modelo = SVC(**params, gamma='auto', random_state=42, probability=True)
    modelo.fit(X_train, y_train)


    y_pred = modelo.predict(X_test)
    report_dict = classification_report(y_test, y_pred, target_names=['Benigno', 'Ataque'], output_dict=True)
    report_str = classification_report(y_test, y_pred, target_names=['Benigno', 'Ataque'])
    
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=['Real Benigno', 'Real Ataque'], columns=['Previsto Benigno', 'Previsto Ataque'])


    caminho_txt_report = os.path.join(pasta_saida_individual, f'relatorio_{nome_base_arquivo}.txt')
    with open(caminho_txt_report, 'w') as f:
        f.write(f"Parâmetros: {params}\n\n")
        f.write(report_str)

    caminho_csv_cm = os.path.join(pasta_saida_individual, f'matriz_confusao_{nome_base_arquivo}.csv')
    cm_df.to_csv(caminho_csv_cm)
    
    caminho_modelo = os.path.join(pasta_saida_individual, f'modelo_{nome_base_arquivo}.joblib')
    joblib.dump(modelo, caminho_modelo)
    
    print(f"-> Finalizado: {nome_base_arquivo}")

    return {
        'C': params['C'],
        'kernel': params['kernel'],
        'accuracy': report_dict['accuracy'],
        'f1_weighted': report_dict['weighted avg']['f1-score'],
        'precision_weighted': report_dict['weighted avg']['precision'],
        'recall_weighted': report_dict['weighted avg']['recall']
    }


CAMINHO_DATASET = './concatenado.csv' 
PASTA_SAIDA = 'resultados_svm_cicids2017'
PASTA_RELATORIOS_INDIVIDUAIS = os.path.join(PASTA_SAIDA, 'relatorios_individuais')


if __name__ == "__main__":
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    os.makedirs(PASTA_RELATORIOS_INDIVIDUAIS, exist_ok=True)

    X_train, X_test, y_train, y_test = carregar_e_preparar_dados(CAMINHO_DATASET)

    param_grid_dict = {
        'C': [0.1, 1, 5],
        'kernel': ['linear', 'rbf'],
    }
    
    param_grid = list(ParameterGrid(param_grid_dict))


    resultados_gerais = Parallel(n_jobs=-1, verbose=10)(
        delayed(treinar_e_avaliar_modelo)(
            params, X_train, y_train, X_test, y_test, PASTA_RELATORIOS_INDIVIDUAIS
        ) for params in param_grid
    )
    
    print("\n--------------------------------------------------")
    print("Todos os modelos foram treinados e avaliados em paralelo.")


    df_resultados_gerais = pd.DataFrame(resultados_gerais)
    df_resultados_gerais = df_resultados_gerais.sort_values(by='f1_weighted', ascending=False).reset_index(drop=True)
    
    caminho_csv_resumo = os.path.join(PASTA_SAIDA, 'resumo_geral_modelos.csv')
    df_resultados_gerais.to_csv(caminho_csv_resumo, index=False)
    
    print("\n--- Resumo Geral dos Modelos (ordenado por F1-Score) ---")
    print(df_resultados_gerais)
    print(f"\nResumo geral salvo em: {caminho_csv_resumo}")

    melhores_parametros = df_resultados_gerais.iloc[0].to_dict()
    print("\n--- Melhor Modelo Encontrado ---")
    print(f"Parâmetros: C={melhores_parametros['C']}, Kernel='{melhores_parametros['kernel']}'")
    print(f"F1-Score (Weighted): {melhores_parametros['f1_weighted']:.4f}")
    
    print(f"\nO modelo correspondente e seus relatórios estão no diretório '{PASTA_RELATORIOS_INDIVIDUAIS}'")
    print("\nProcesso concluído com sucesso!")