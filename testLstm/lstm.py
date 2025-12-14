import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import warnings
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Suprime logs informativos do TensorFlow


def carregar_e_preparar_dados_lstm(caminho_arquivo, pasta_saida):
    """
    Carrega e prepara os dados, e os remodela para o formato 3D esperado pela LSTM.
    """
    print(f"Carregando dados de: {caminho_arquivo}...")
    try:
        df = pd.read_csv(caminho_arquivo)
    except FileNotFoundError:
        print(f"Erro: O arquivo '{caminho_arquivo}' não foi encontrado.")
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
    
    joblib.dump(scaler, os.path.join(pasta_saida, 'normalizador_scaler.joblib'))
    print("Dados preparados e normalizador salvo.")

    X_train_reshaped = np.reshape(X_train_scaled, (X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    X_test_reshaped = np.reshape(X_test_scaled, (X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
    print(f"Formato dos dados de treino alterado para 3D: {X_train_reshaped.shape}")
    
    return X_train_reshaped, X_test_reshaped, y_train, y_test, X_train_reshaped.shape[2]

def criar_modelo_lstm(lstm_units, dropout_rate, learning_rate, n_features):

    model = Sequential()
    model.add(Input(shape=(1, n_features)))
    model.add(LSTM(units=int(lstm_units)))
    model.add(Dropout(rate=dropout_rate))
    model.add(Dense(1, activation='sigmoid'))

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    
    return model


CAMINHO_DATASET = './concatenado.csv' 
PASTA_SAIDA = 'resultados_lstm_cicids2017'

if __name__ == "__main__":
    os.makedirs(PASTA_SAIDA, exist_ok=True)

    X_train, X_test, y_train, y_test, n_features = carregar_e_preparar_dados_lstm(CAMINHO_DATASET, PASTA_SAIDA)


    param_grid_lstm = {
        'lstm_units': [32, 64],
        'dropout_rate': [0.2, 0.4],
        'learning_rate': [0.001, 0.01],
        'batch_size': [64, 128],
        'epochs': [50] 
    }
    
    param_grid = list(ParameterGrid(param_grid_lstm))
    resultados_gerais = []

    print(f"\n{'='*80}")
    print(f"INICIANDO TREINAMENTO E AVALIAÇÃO DE {len(param_grid)} MODELOS LSTM (SEQUENCIALMENTE)")
    print("AVISO: Este processo pode ser muito demorado.")
    print(f"{'='*80}\n")


    for i, params in enumerate(param_grid):
        print(f"\n--- INICIANDO TESTE {i+1}/{len(param_grid)} ---")
        print(f"Parâmetros: {params}")


        nome_run = f"run_{i+1}_lstm_{params['lstm_units']}_dr_{params['dropout_rate']}_lr_{params['learning_rate']}_bs_{params['batch_size']}"
        pasta_run_atual = os.path.join(PASTA_SAIDA, nome_run)
        os.makedirs(pasta_run_atual, exist_ok=True)
        

        modelo = criar_modelo_lstm(
            lstm_units=params['lstm_units'],
            dropout_rate=params['dropout_rate'],
            learning_rate=params['learning_rate'],
            n_features=n_features
        )
        modelo.summary()

    
        caminho_melhor_modelo = os.path.join(pasta_run_atual, 'melhor_modelo.keras')
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, verbose=1, mode='min')
        model_checkpoint = ModelCheckpoint(caminho_melhor_modelo, monitor='val_loss', save_best_only=True, verbose=1, mode='min')

 
        history = modelo.fit(
            X_train, y_train,
            epochs=params['epochs'],
            batch_size=int(params['batch_size']),
            validation_split=0.2,
            callbacks=[early_stopping, model_checkpoint],
            verbose=1
        )


        print(f"\nCarregando melhor modelo de '{caminho_melhor_modelo}' para avaliação final...")
        melhor_modelo = tf.keras.models.load_model(caminho_melhor_modelo)


        y_pred_prob = melhor_modelo.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int) 

        report_dict = classification_report(y_test, y_pred, target_names=['Benigno', 'Ataque'], output_dict=True)
        report_str = classification_report(y_test, y_pred, target_names=['Benigno', 'Ataque'])
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm, index=['Real Benigno', 'Real Ataque'], columns=['Previsto Benigno', 'Previsto Ataque'])
        
        
        with open(os.path.join(pasta_run_atual, 'relatorio_classificacao.txt'), 'w') as f:
            f.write(f"Parâmetros: {params}\n\n")
            f.write(report_str)
        cm_df.to_csv(os.path.join(pasta_run_atual, 'matriz_confusao.csv'))
        
        print("\n--- Relatório de Classificação ---")
        print(report_str)

        resultados_gerais.append({
            'run_id': nome_run,
            'parametros': str(params),
            'accuracy': report_dict['accuracy'],
            'f1_weighted': report_dict['weighted avg']['f1-score'],
            'precision_weighted': report_dict['weighted avg']['precision'],
            'recall_weighted': report_dict['weighted avg']['recall'],
            'epochs_executadas': len(history.history['loss']) - early_stopping.patience
        })



    if resultados_gerais:
        df_resultados_gerais = pd.DataFrame(resultados_gerais)
        df_resultados_gerais = df_resultados_gerais.sort_values(by='f1_weighted', ascending=False).reset_index(drop=True)
        
        caminho_csv_resumo = os.path.join(PASTA_SAIDA, 'resumo_geral_modelos_lstm.csv')
        df_resultados_gerais.to_csv(caminho_csv_resumo, index=False)
        
        print("\n--- Resumo Geral dos Modelos (ordenado por F1-Score) ---")
        print(df_resultados_gerais)
        print(f"\nResumo geral salvo em: {caminho_csv_resumo}")

        melhores_parametros = df_resultados_gerais.iloc[0]
        print("\n--- Melhor Modelo Encontrado ---")
        print(f"ID da Run: {melhores_parametros['run_id']}")
        print(f"Parâmetros: {melhores_parametros['parametros']}")
        print(f"F1-Score (Weighted): {melhores_parametros['f1_weighted']:.4f}")
        
        print(f"\nO melhor modelo e seus relatórios estão no diretório '{os.path.join(PASTA_SAIDA, melhores_parametros['run_id'])}'")
    
    print("\nProcesso concluído com sucesso!")
