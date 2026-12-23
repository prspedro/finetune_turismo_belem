# -*- coding: utf-8 -*-
# ======================================================================
# Remove exemplos muito parecidos (similaridade de embeddings) de UM arquivo.
# ======================================================================
"""
Script para remover exemplos similares do dataset de Belém
Reduz dataset grande mantendo diversidade
"""

import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from tqdm import tqdm

def carregar_dataset(file_path):
    """Carrega dataset JSON"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def salvar_dataset(dataset, file_path):
    """Salva dataset JSON"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

def remover_similares(dataset, threshold=0.85, campo='both'):
    """
    Remove exemplos com similaridade acima do threshold.
    
    Args:
        dataset: Lista de dicionários
        threshold: Similaridade mínima para remover (0-1)
                  0.85 = remove se 85%+ similar
        campo: Campo para comparar ('instruction', 'response', ou 'both')
    
    Returns:
        Dataset filtrado
    """
    print(f"🔍 Carregando modelo de embeddings...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    
    print(f"📝 Gerando embeddings de {len(dataset)} exemplos...")
    
    # Escolher o que comparar
    if campo == 'instruction':
        textos = [d['instruction'] for d in dataset]
    elif campo == 'response':
        textos = [d['response'] for d in dataset]
    else:  # 'both'
        textos = [d['instruction'] + " " + d['response'] for d in dataset]
    
    embeddings = model.encode(textos, show_progress_bar=True, batch_size=32)
    
    print(f"🧮 Calculando matriz de similaridade...")
    similarity_matrix = cosine_similarity(embeddings)
    
    print(f"🔎 Identificando duplicatas (threshold={threshold})...")
    indices_to_keep = set()
    indices_removed = []
    
    for i in tqdm(range(len(dataset))):
        # Se já foi marcado para remover, pular
        if i in indices_removed:
            continue
        
        # Manter este exemplo
        indices_to_keep.add(i)
        
        # Verificar exemplos seguintes
        for j in range(i + 1, len(dataset)):
            if j in indices_removed:
                continue
                
            # Se muito similar, marcar para remoção
            if similarity_matrix[i][j] > threshold:
                indices_removed.append(j)
    
    # Criar dataset filtrado
    dataset_filtrado = [dataset[i] for i in sorted(indices_to_keep)]
    
    print(f"\n✅ Processo concluído!")
    print(f"📊 Dataset original: {len(dataset)} exemplos")
    print(f"🗑️  Removidos: {len(indices_removed)} exemplos ({len(indices_removed)/len(dataset)*100:.1f}%)")
    print(f"✨ Dataset final: {len(dataset_filtrado)} exemplos")
    
    return dataset_filtrado, indices_removed


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == "__main__":
    # Configurações
    INPUT_FILE = "Metropolização_e_turismo_um_estudo_sobre_a_Ilha_de_cotijuba.json"
    OUTPUT_FILE = "Metropolização_e_turismo_um_estudo_sobre_a_Ilha_de_cotijuba-filtrado.json"
    THRESHOLD = 0.85  # Ajuste conforme necessário
    
    print("=" * 60)
    print("🧹 LIMPEZA DE DATASET - REMOÇÃO DE SIMILARES")
    print("=" * 60)
    
    # 1. Carregar dataset
    print(f"\n📂 Carregando dataset: {INPUT_FILE}")
    dataset = carregar_dataset(INPUT_FILE)
    print(f"✅ Carregados {len(dataset)} exemplos")
    
    # 2. Remover similares
    print(f"\n🚀 Removendo exemplos similares...")
    dataset_filtrado, removidos = remover_similares(
        dataset, 
        threshold=THRESHOLD,
        campo='instruction'
    )
    
    # 3. Salvar resultado
    print(f"\n💾 Salvando dataset filtrado: {OUTPUT_FILE}")
    salvar_dataset(dataset_filtrado, OUTPUT_FILE)
    
    # 4. Estatísticas finais
    print(f"\n" + "=" * 60)
    print("✅ PROCESSO CONCLUÍDO!")
    print("=" * 60)
    print(f"📥 Dataset original: {len(dataset)} exemplos")
    print(f"📤 Dataset filtrado: {len(dataset_filtrado)} exemplos")
    print(f"🗑️  Total removido: {len(dataset) - len(dataset_filtrado)} exemplos")
    print(f"📊 Redução: {(1 - len(dataset_filtrado)/len(dataset))*100:.1f}%")
    print(f"💾 Arquivo salvo: {OUTPUT_FILE}")
    print("=" * 60)