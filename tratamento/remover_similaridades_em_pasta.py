# -*- coding: utf-8 -*-
# ======================================================================
# O mesmo filtro para todos os JSONs de uma pasta, preservando os originais.
# ======================================================================
"""
Script para remover exemplos similares de MÚLTIPLOS datasets JSON na pasta.
Processa arquivos conforme regras de nome (filtrado, tratado, outro).
"""

import json
import os
import shutil
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from tqdm import tqdm
import glob

# --- CONFIGURAÇÕES DE PASTA ---
INPUT_DIR = "generated_ina_chunks"  # Pasta onde estão os JSONs para análise
BACKUP_DIR = "generated_ina_chunls_copy"  # Pasta para onde os originais (não filtrados) serão movidos
# ------------------------------

def carregar_dataset(file_path):
    """Carrega dataset JSON"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ Erro ao carregar {file_path}: {e}")
        return None

def salvar_dataset(dataset, file_path):
    """Salva dataset JSON"""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        print(f"✅ Arquivo salvo com sucesso: {file_path}")
    except Exception as e:
        print(f"❌ Erro ao salvar {file_path}: {e}")

def remover_similares(dataset, threshold=0.85, campo='both'):
    """
    Remove exemplos com similaridade acima do threshold.
    (Função mantida igual, só adaptada para rodar em loop)
    """
    # Usar um cache simples para evitar recarregar o modelo a cada arquivo
    if not hasattr(remover_similares, 'model'):
        print(f"🔍 Carregando modelo de embeddings (apenas uma vez)...")
        remover_similares.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    
    model = remover_similares.model

    print(f"📝 Gerando embeddings de {len(dataset)} exemplos...")
    
    # Escolher o que comparar
    if campo == 'instruction':
        textos = [d['instruction'] for d in dataset]
    elif campo == 'response':
        textos = [d['response'] for d in dataset]
    else:  # 'both'
        # Adiciona um espaço para garantir separação
        textos = [d.get('instruction', '') + " " + d.get('response', '') for d in dataset]
    
    embeddings = model.encode(textos, show_progress_bar=True, batch_size=32)
    
    print(f"🧮 Calculando matriz de similaridade...")
    similarity_matrix = cosine_similarity(embeddings)
    
    print(f"🔎 Identificando duplicatas (threshold={threshold})...")
    indices_to_keep = set()
    indices_removed = []
    
    for i in tqdm(range(len(dataset))):
        if i in indices_removed:
            continue
        
        indices_to_keep.add(i)
        
        for j in range(i + 1, len(dataset)):
            if j in indices_removed:
                continue
                
            if similarity_matrix[i][j] > threshold:
                indices_removed.append(j)
    
    # Criar dataset filtrado
    dataset_filtrado = [dataset[i] for i in sorted(indices_to_keep)]
    
    print(f"\n✅ Processo de filtragem concluído!")
    print(f"📊 Original: {len(dataset)} exemplos | 🗑️ Removidos: {len(indices_removed)} | ✨ Final: {len(dataset_filtrado)}")
    
    return dataset_filtrado

# ============================================================
# EXECUÇÃO PRINCIPAL EM MÚLTIPLOS ARQUIVOS
# ============================================================

if __name__ == "__main__":
    # Garantir que as pastas existam
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(BACKUP_DIR, exist_ok=True)
    
    print("=" * 70)
    print(f"💻 INÍCIO DA LIMPEZA DE DATASETS NA PASTA: {INPUT_DIR}")
    print("=" * 70)

    # Configurações de filtragem
    THRESHOLD = 0.85
    CAMPO = 'instruction' # Definindo o campo para comparação

    # Listar todos os arquivos JSON na pasta de entrada
    json_files = glob.glob(os.path.join(INPUT_DIR, "*.json"))
    
    if not json_files:
        print(f"⚠️ Nenhum arquivo JSON encontrado na pasta '{INPUT_DIR}'. Crie os arquivos primeiro!")
    
    for full_path in json_files:
        filename = os.path.basename(full_path)
        print("\n" + "-" * 40)
        print(f"🔄 Processando arquivo: {filename}")
        
        # --- REGRA 1: ARQUIVOS COM 'tratado' NO NOME ---
        if "tratado" in filename:
            print("🚫 Arquivo contém 'tratado'. Pulando a análise por ser finalizado.")
            continue
            
        dataset = carregar_dataset(full_path)
        if dataset is None:
            continue
        
        dataset_filtrado = remover_similares(
            dataset,
            threshold=THRESHOLD,
            campo=CAMPO
        )
        
        # --- REGRA 2: ARQUIVOS COM 'filtrado' NO NOME ---
        if "filtrado" in filename:
            # Sobrescrever com o resultado filtrado
            print("💾 Arquivo contém 'filtrado'. Sobrescrevendo o original...")
            salvar_dataset(dataset_filtrado, full_path)
            
        # --- REGRA 3: OUTROS ARQUIVOS (SEM 'filtrado' OU 'tratado') ---
        else:
            # Salvar o resultado com '-filtrado'
            base_name, ext = os.path.splitext(filename)
            output_filename = f"{base_name}-filtrado{ext}"
            output_path = os.path.join(INPUT_DIR, output_filename)
            
            print(f"💾 Arquivo original. Salvando filtrado como: {output_filename}")
            salvar_dataset(dataset_filtrado, output_path)
            
            # Mover o arquivo original para a pasta de backup
            backup_path = os.path.join(BACKUP_DIR, filename)
            print(f"📂 Movendo original ({filename}) para o backup: {BACKUP_DIR}/")
            try:
                shutil.move(full_path, backup_path)
                print("✅ Original movido com sucesso.")
            except Exception as e:
                print(f"❌ Erro ao mover o arquivo original: {e}")

    print("\n" + "=" * 70)
    print("✨ PROCESSAMENTO DE TODOS OS DATASETS CONCLUÍDO! ✨")
    print("=" * 70)