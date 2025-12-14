import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from joblib import Parallel, delayed
import joblib
import warnings

warnings.filterwarnings('ignore')

def carregar_e_preparar_dados(caminho_arquivo, pasta_saida_principal):
    try:
        df = pd.read_csv(caminho_arquivo)
    except FileNotFoundError:
        print(f"Erro: O arquivo '{caminho_arquivo}' não foi encontrado.")
        exit()

    df.columns = df.columns.str.strip()
    if 'Label' not in df.columns:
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
    

    caminho_scaler = os.path.join(pasta_saida_principal, 'normalizador_scaler.joblib')
    joblib.dump(scaler, caminho_scaler)
    print(f"Dados preparados e normalizador salvo em: {caminho_scaler}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def treinar_avaliar_worker(modelo_class, params, model_name, X_train, y_train, X_test, y_test, pasta_saida_individual):
    nome_base_arquivo = f"{model_name}_" + "_".join([f"{k}_{v}" for k, v in params.items()])
    
    print(f"-> Iniciando: {nome_base_arquivo}")

    try:
        if model_name in ['RandomForest']:
            modelo = modelo_class(**params, random_state=42, n_jobs=-1)
        else: 
            modelo = modelo_class(**params, random_state=42, n_jobs=-1, max_iter=1000) 

        modelo.fit(X_train, y_train)

        y_pred = modelo.predict(X_test)
        report_dict = classification_report(y_test, y_pred, target_names=['Benigno', 'Ataque'], output_dict=True)
        report_str = classification_report(y_test, y_pred, target_names=['Benigno', 'Ataque'])
        
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm, index=['Real Benigno', 'Real Ataque'], columns=['Previsto Benigno', 'Previsto Ataque'])

        with open(os.path.join(pasta_saida_individual, f'relatorio_{nome_base_arquivo}.txt'), 'w') as f:
            f.write(f"Modelo: {model_name}\n")
            f.write(f"Parâmetros: {params}\n\n")
            f.write(report_str)

        cm_df.to_csv(os.path.join(pasta_saida_individual, f'matriz_confusao_{nome_base_arquivo}.csv'))
        joblib.dump(modelo, os.path.join(pasta_saida_individual, f'modelo_{nome_base_arquivo}.joblib'))
        
        print(f"-> Finalizado: {nome_base_arquivo}")

        return {
            'modelo': model_name,
            'parametros': str(params),
            'accuracy': report_dict['accuracy'],
            'f1_weighted': report_dict['weighted avg']['f1-score'],
            'precision_weighted': report_dict['weighted avg']['precision'],
            'recall_weighted': report_dict['weighted avg']['recall']
        }
    except Exception as e:
        print(f"ERRO ao treinar o modelo {nome_base_arquivo}: {e}")
        return None 

def executar_pipeline_completo(model_name, modelo_class, param_grid_dict, X_train, X_test, y_train, y_test, pasta_saida_principal):


    print(f"INICIANDO PIPELINE PARA O MODELO: {model_name.upper()}")

    pasta_saida_modelo = os.path.join(pasta_saida_principal, f'resultados_{model_name.lower().replace(" ", "_")}')
    pasta_relatorios_individuais = os.path.join(pasta_saida_modelo, 'relatorios_individuais')
    os.makedirs(pasta_relatorios_individuais, exist_ok=True)
    
    param_grid = list(ParameterGrid(param_grid_dict))


    resultados_gerais = Parallel(n_jobs=-1, verbose=10)(
        delayed(treinar_avaliar_worker)(
            modelo_class, params, model_name, X_train, y_train, X_test, y_test, pasta_relatorios_individuais
        ) for params in param_grid
    )
    

    resultados_gerais = [r for r in resultados_gerais if r is not None]


    print("\n--------------------------------------------------")
    print(f"Todos os modelos {model_name} foram treinados e avaliados.")

    df_resultados = pd.DataFrame(resultados_gerais)
    df_resultados = df_resultados.sort_values(by='f1_weighted', ascending=False).reset_index(drop=True)
    
    caminho_csv_resumo = os.path.join(pasta_saida_modelo, f'resumo_geral_{model_name.lower()}.csv')
    df_resultados.to_csv(caminho_csv_resumo, index=False)
    
    print(f"\n--- Resumo Geral dos Modelos {model_name} (ordenado por F1-Score) ---")
    print(df_resultados)
    print(f"\nResumo geral salvo em: {caminho_csv_resumo}")

    melhores_parametros = df_resultados.iloc[0]
    print(f"\n--- Melhor Modelo {model_name} Encontrado ---")
    print(f"Parâmetros: {melhores_parametros['parametros']}")
    print(f"F1-Score (Weighted): {melhores_parametros['f1_weighted']:.4f}")
    
    print(f"\nO modelo correspondente e seus relatórios estão no diretório '{pasta_relatorios_individuais}'")
    print(f"\nPIPELINE PARA {model_name.upper()} CONCLUÍDO!")



if __name__ == "__main__":

    CAMINHO_DATASET = './concatenado.csv' 
    PASTA_SAIDA_PRINCIPAL = 'resultados_gerais_classificacao'
    os.makedirs(PASTA_SAIDA_PRINCIPAL, exist_ok=True)
    

    X_train, X_test, y_train, y_test = carregar_e_preparar_dados(CAMINHO_DATASET, PASTA_SAIDA_PRINCIPAL)


    modelos_a_treinar = {
        "RandomForest": {
            "class": RandomForestClassifier,
            "params": {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_leaf': [1, 2]
            }
        },
        "RegressaoLogistica": {
            "class": LogisticRegression,
            "params": {
                'C': [0.1, 1.0, 10.0],
                'solver': ['liblinear', 'saga'] 
            }
        },
    }

    for model_name, config in modelos_a_treinar.items():
        executar_pipeline_completo(
            model_name=model_name,
            modelo_class=config["class"],
            param_grid_dict=config["params"],
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            pasta_saida_principal=PASTA_SAIDA_PRINCIPAL
        )

    print(f"Resultados finais salvos no diretório: '{PASTA_SAIDA_PRINCIPAL}'")
