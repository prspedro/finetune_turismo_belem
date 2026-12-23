# -*- coding: utf-8 -*-
# ======================================================================
# SCRIPT PRINCIPAL da geração do dataset com RAG.
#
# Para cada URL: extrai o texto, divide em trechos, indexa com FAISS e pede ao
# Gemini pares instruction/input/response. Saída em generated_ina_chunks/.
#
# Rodar de dentro de pipeline/ com a variável GEMINI_API_KEYS definida
# (uma ou mais chaves separadas por vírgula).
# ======================================================================
"""
Created on Tue Sep 30 16:36:56 2025

@author: prspe
"""


import time
from tqdm import tqdm
from typing import Optional
import numpy as np
import os
import json
# Importa módulos locais
from url_logic import get_url_to_topic_mapping, get_url_list_flat, get_urls_to_process
from scraping_logic import scrape_text_from_url
from rag_logic import chunk_text, create_faiss_index, retrieve_context, generate_ina_from_chunk_rag, QuotaExceededError
from file_logic import find_partial_file, get_source_prefix, OUTPUT_DIR, get_unique_filename

# Importações de terceiros
from sentence_transformers import SentenceTransformer
import faiss

# Importação correta do Google GenAI SDK e das classes de erro
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    print("❌ Erro: Instale o SDK gemini")
    exit()

# === CONFIGURAÇÕES GERAIS ===
URL_TO_TOPIC_MAPPING = get_url_to_topic_mapping() 
URL_LIST = get_url_list_flat()

#START_URL_INDEX = 369
#START_URL_INDEX = 44 

# Índice da URL onde a execução começa (permite retomar). Use 0 para começar do início.
START_URL_INDEX = 783
#START_URL_INDEX = 0       
MAX_CHUNK_SIZE_SPLITTER = 600 # Tamanho do chunk para a busca (FAISS)
CHUNK_OVERLAP = 50
RAG_K_NEIGHBORS = 4 # Número de chunks vizinhos para buscar

# === CONFIGURAÇÃO DA API GEMINI ===
GEMINI_API = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]

# Variável de estado global para rastrear a chave atual
CURRENT_GEMINI_API_KEY_INDEX = 0

MODEL_NAME = 'gemini-2.5-flash'

# === CONFIGURAÇÃO DO MODELO DE EMBEDDING (HuggingFace) ===
EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"
embedding_model: Optional[SentenceTransformer] = None # Será inicializado na função main()

def initialize_gemini_client(api_key: str):
    """Inicializa o cliente Gemini com uma chave de API específica."""
    if not GENAI_AVAILABLE:
        print("❌ SDK do Google GenAI não está disponível")
        return None
    try:
        # Manipula a variável de ambiente para o cliente usar
        os.environ['GEMINI_API_KEY'] = api_key
        client = genai.Client() 
        return client
    except Exception as e:
        print(f"❌ Erro ao inicializar cliente Gemini: {e}")
        return None

# ==============================================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================================

def main():
    global embedding_model, CURRENT_GEMINI_API_KEY_INDEX
    
    print("🚀 Iniciando geração de dataset sobre Belém do Pará com RAG.")
    print("=" * 60)
    
    # 1. Inicialização do Cliente Gemini e Modelo de Embedding
    print(f"🔑 Tentando chave inicial (Índice: {CURRENT_GEMINI_API_KEY_INDEX})")
    client = initialize_gemini_client(GEMINI_API[CURRENT_GEMINI_API_KEY_INDEX])
    
    if not client:
        print("\n❌ FALHA CRÍTICA: Não foi possível inicializar o cliente Gemini.")
        return
        
    try:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print(f"✅ Modelo de Embedding '{EMBEDDING_MODEL_NAME}' carregado.")
    except Exception as e:
        print(f"❌ Erro ao carregar modelo de embedding: {e}")
        return
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # 2. Configuração de Retomada
    resumption_state = find_partial_file()
    
    if resumption_state:
        resuming_url = resumption_state['source_url']
        start_url_index_local = resumption_state['url_index']
        urls_to_process_list = get_urls_to_process(URL_LIST, start_url_index_local)
        print(f"✅ Retomando processo a partir da URL: {resuming_url} (Índice: {start_url_index_local})")
    else:
        start_url_index_local = START_URL_INDEX
        urls_to_process_list = get_urls_to_process(URL_LIST, START_URL_INDEX)
        resuming_url = None 
    
    
    if not urls_to_process_list:
        print("❌ Nenhuma URL para processar.")
        return
    
    
    total_ina_generated = 0
    url_pbar = tqdm(urls_to_process_list, desc="Processando URLs")
    
    # Variáveis para o bloco except (salvamento parcial)
    url_ina_data = []
    URL_ATUAL = ""
    current_url_index = start_url_index_local
    
    # Envolve o loop principal com o try/except para salvar o progresso
    try:
        for i, url in enumerate(url_pbar):
            current_url_index = start_url_index_local + i
            URL_ATUAL = url
            
            TOPICO_PRINCIPAL_DO_URL = URL_TO_TOPIC_MAPPING.get(URL_ATUAL)
            if not TOPICO_PRINCIPAL_DO_URL: continue
            
            domain_name = get_source_prefix(URL_ATUAL)
            url_pbar.set_description(f"Processando URL {current_url_index}: {domain_name}")
            
            # CHAMA O MÓDULO DE WEB SCRAPING
            raw_text = scrape_text_from_url(URL_ATUAL)
           
            if not raw_text or len(raw_text) < 200: continue
            #if not raw_text: continue
            
            # CHAMA O MÓDULO DE RAG (CHUNK)
            chunks = chunk_text(raw_text, MAX_CHUNK_SIZE_SPLITTER, CHUNK_OVERLAP)
            if not chunks: continue
                
            # CHAMA O MÓDULO DE RAG (INDEXAÇÃO)
          
            index, chunks_for_index = create_faiss_index(chunks, embedding_model)
            
            # === LÓGICA DE RETOMADA DE CHUNK ===
            start_chunk_from = 0 
            url_ina_data = [] # Reinicia a coleta para a nova URL
            
            if resumption_state and URL_ATUAL == resuming_url:
                start_chunk_from = resumption_state['next_chunk_index']
                url_ina_data = resumption_state['partial_data']
                total_ina_generated = resumption_state['total_ina_colected']
                resumption_state = None 
            # ===============================================

            print(f"\n  -> URL: {URL_ATUAL} | Chunks Indexados: {len(chunks)}. Começando do Chunk {start_chunk_from}")
            print("chunk_pbar")
            chunk_pbar = tqdm(enumerate(chunks), total=len(chunks), desc=f"  -> Chunks (I&A: {len(url_ina_data)})", leave=False)
            
            for chunk_idx, chunk in chunk_pbar:
                
                if chunk_idx < start_chunk_from: continue 
                
                attempts = 0
                max_attempts = 3
                
                while True: 
                    attempts += 1
                    
                    try:
                        # CHAMA O MÓDULO DE RAG (CONTEXTO)
                        contexto_aumentado = retrieve_context(index, chunks_for_index, chunk, embedding_model, k=RAG_K_NEIGHBORS)
                        
                        # CHAMA O MÓDULO DE RAG (GERAÇÃO)
                        ina_pairs = generate_ina_from_chunk_rag(
                            chunk, 
                            contexto_aumentado,
                            TOPICO_PRINCIPAL_DO_URL,
                            client,
                            CURRENT_GEMINI_API_KEY_INDEX,
                            MODEL_NAME,
                            chunk_idx
                        )
                        time.sleep(6.5) #limite de tempo da api do gemini
                        if ina_pairs:
                            for ina in ina_pairs:
                                url_ina_data.append({
                                    **ina,
                                    'source_url': URL_ATUAL,
                                    #'source_url': "gemini",
                                    'chunk_index': f"{current_url_index}.{chunk_idx}",
                                    'topic': TOPICO_PRINCIPAL_DO_URL 
                                })
                            
                            chunk_pbar.set_description(f"  -> Chunks (I&A: {len(url_ina_data)})")
                            break # Sai do loop 'while True' se a chamada for bem-sucedida
                        elif attempts < max_attempts:
                            print(f"\n⚠️ Falha ao gerar I&A (JSON inválido/vazio) no Chunk {chunk_idx}. Tentando novamente em 3 segundos...")
                            print(chunk)
                            time.sleep(3)
                        else:
                            print(f"\n❌ Falha persistente (JSON inválido/vazio) após {max_attempts} tentativas no Chunk {chunk_idx}. Pulando chunk.")
                            break
                    except QuotaExceededError:
                        print(f"\n🛑 Chave {CURRENT_GEMINI_API_KEY_INDEX} atingiu o limite. Tentando a próxima...")
                        CURRENT_GEMINI_API_KEY_INDEX += 1
                        
                        if CURRENT_GEMINI_API_KEY_INDEX >= len(GEMINI_API):
                            raise StopIteration("Todas as chaves da API esgotadas. Salvando progresso.")
                        
                        # Tenta inicializar o cliente com a próxima chave
                        client = initialize_gemini_client(GEMINI_API[CURRENT_GEMINI_API_KEY_INDEX])
                        print(f"🔑 Trocando para a chave {CURRENT_GEMINI_API_KEY_INDEX}...")

                        if not client:
                            raise StopIteration(f"Falha ao inicializar com a chave {CURRENT_GEMINI_API_KEY_INDEX}. Salvando progresso.")
                        
                        # Continua o loop 'while True' para tentar o mesmo chunk com a nova chave

            # Fim do loop de chunks
            
            # === SALVAMENTO PÓS-SUCESSO (URL COMPLETA) ===
            if url_ina_data:
                #base_filename = f"{domain_name}.json"
                #unique_filename = get_unique_filename(base_filename, OUTPUT_DIR)
                unique_filename = get_unique_filename(URL_ATUAL, OUTPUT_DIR)
                filename = os.path.join(OUTPUT_DIR, unique_filename)
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(url_ina_data, f, ensure_ascii=False, indent=2)
                
                # Remove o arquivo parcial, se existir
                partial_prefix = get_source_prefix(URL_ATUAL)
                filename_partial = os.path.join(OUTPUT_DIR, f"{partial_prefix}.partial.json")
                if os.path.exists(filename_partial):
                    os.remove(filename_partial)
                    print(f"🧹 Arquivo parcial removido: {filename_partial}")
                    
                total_ina_generated += len(url_ina_data)
                print(f"✅ URL CONCLUÍDA! Arquivo salvo: {filename} ({len(url_ina_data)} pares I&A)")
                
    except StopIteration as e:
        print(f"\n\n🛑 PROCESSO INTERROMPIDO: {e}")
        
        # === SALVAMENTO DE CONTINGÊNCIA: SALVAR DADOS INCOMPLETOS DA URL ATUAL ===
        if url_ina_data: 
            partial_prefix = get_source_prefix(URL_ATUAL)
            filename_partial = os.path.join(OUTPUT_DIR, f"{partial_prefix}.partial.json")
            with open(filename_partial, 'w', encoding='utf-8') as f:
                json.dump(url_ina_data, f, ensure_ascii=False, indent=2)
            
            print(f"⚠️ DADOS INCOMPLETOS SALVOS: {filename_partial} ({len(url_ina_data)} pares I&A)")
            total_ina_generated += len(url_ina_data)
            current_url_index-=1
            
    except Exception as e:
        print(f"\n\n❌ ERRO INESPERADO no loop principal. Processo interrompido: {e}")

    finally:
        # 4. Sumário Final
        final_index = current_url_index 
        print(f"\n{'=' * 60}")
        print("FIM DO PROCESSO")
        print(f"Total de URLs processadas nesta rodada: {final_index - start_url_index_local + 1}")
        print(f"Total ACUMULADO de pares I&A gerados: {total_ina_generated}")
        print(f"Arquivos JSON salvos no diretório: {OUTPUT_DIR}/")
        print(f"⭐ Próximo START_URL_INDEX para continuar: {final_index + 1}")
        print("=" * 60)
        
if __name__ == "__main__":
    main()