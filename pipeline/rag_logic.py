# -*- coding: utf-8 -*-
# ======================================================================
# Divisão em trechos, embeddings, índice FAISS e chamada ao Gemini.
# A função em uso é generate_ina_from_chunk_rag(); as versões 2 e 3 são
# iterações anteriores do prompt.
# ======================================================================
"""
Created on Tue Sep 30 16:32:54 2025

@author: prspe
"""

# rag_logic.py

import json
import time
from typing import List, Dict
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
from tqdm import tqdm 
# Importação do Google GenAI SDK - o básico para tipagem
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
except ImportError:
    
    pass

# === EXCEÇÃO CUSTOMIZADA ===
class QuotaExceededError(Exception):
    """Exceção para sinalizar que o limite de cota da API foi atingido."""
    pass

# === CONFIGURAÇÕES (para manter a coerência) ===
# As variáveis globais serão passadas do main_script
#MAX_CHUNK_SIZE_SPLITTER = 600 
#CHUNK_OVERLAP = 50
#RAG_K_NEIGHBORS = 3
MODEL_NAME = 'gemini-2.5-flash'
# CURRENT_GEMINI_API_KEY_INDEX será passado como parâmetro ou importado globalmente no main_script

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Divide o texto longo em chunks, preferindo quebras de frase."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""]
    )
    chunks_docs = text_splitter.create_documents([text]) 
    return [doc.page_content for doc in chunks_docs]

def create_faiss_index(chunks: List[str], model: SentenceTransformer):
    """Cria embeddings dos chunks e constrói o índice FAISS."""
    # O modelo SentenceTransformer é inicializado no main_script e passado aqui
    
    print(f"Número de chunks a serem processados: {len(chunks)}")
    if not chunks:
        # Lidar com o caso de lista vazia para evitar erros posteriores
        print("AVISO: Lista de chunks está vazia. Retornando índice vazio.")
        # ... retorne um índice vazio ou None
        return None, []
    embeddings = model.encode(chunks, show_progress_bar=True).astype('float32')  
    #embeddings = model.encode(chunks).astype('float32')   
    d = embeddings.shape[1] 
    index_base = faiss.IndexFlatL2(d)
    index_base.add(embeddings)
    return index_base, chunks

def retrieve_context(index: faiss.Index, chunks: List[str], query_chunk: str, model: SentenceTransformer, k: int = 3) -> str:
    """Busca os k chunks mais relevantes para o chunk de consulta (query_chunk)."""
    query_embedding = model.encode([query_chunk]).astype('float32')
    D, I = index.search(query_embedding, k)
    
    context_chunks = []
    for idx in I[0]:
        if 0 <= idx < len(chunks):
            context_chunks.append(chunks[idx])

    # Remove duplicatas e junta os contextos
    unique_context = list(dict.fromkeys(context_chunks))
    return "\n---\n".join(unique_context)

#START_URL_INDEX = 214
def generate_ina_from_chunk_rag(
    chunk_primario: str, 
    contexto_aumentado: str,
    topic: str, 
    client: genai.Client,
    api_key_index: int, 
    model_name: str,
    chunk_index:int
) -> List[Dict[str, str]]:

    if not client:
        return []

    if chunk_index % 7 == 0:
        response_len = 400
        input_len = 600
    else:
        response_len = 130
        input_len = 0
    
    if chunk_index % 3 == 0:
        girias=""
    else:
        girias="""- Deve usar o vocabulário típico de Belém/Pará, com expressões como:
     "égua", "pai d’égua", "maninho", "pitiú", "carapanã", "chibé", "Te arreda", "Eras de ti", "Só te digo vai!", "Nem te bate", etc.
   - Use "tu" ao invés de "você".
   - O uso do sotaque deve ser leve."""
        
    system_prompt = f"""Você é um especialista em criar dados de treinamento para modelos de linguagem no formato (Instruction, Input, Response).
Sua tarefa é analisar o contexto completo fornecido sobre {topic} e criar entre 3 a 5 pares de instrução-resposta para treinar um modelo de guia turístico de Belém do Pará autônomo.

REGRAS IMPORTANTES:

1️ O conteúdo factual das respostas deve ser baseado EXCLUSIVAMENTE nas informações do 'Contexto Aumentado' e do 'Chunk Primário'.
2️ A chave "instruction":
   - Deve ser escrita em português brasileiro padrão.
   - Deve ser uma pergunta ou comando claro sobre o que o usuário quer saber.
   - **Nunca use o pronome 'tu' nem sotaque paraense na chave 'instruction'.**
3 A chave "input" deve ter no máximo {input_len} caracteres.
4 A chave "response":
   - Deve usar o vocabulário típico de Belém/Pará, com expressões como:
     "égua", "pai d’égua", "mano", "Maninho", "Pavulagem", "te acoca", "Te arreda", "Eras de ti", "Só te digo vai!", "Nem te bate", etc.
   - Use "tu" ao invés de "você".
   - Linguagem simples, alegre e acolhedora, sem tom acadêmico.
   - Pode dar dicas de segurança, horários, restrições, melhores épocas, etc.
   - Se possível, inclua mini roteiros práticos por Belém e redondezas.
   - Deve ter mais de {response_len} caracteres
   - Deve ter no máximo 1250 caracteres
5 Contexto:
   - Sempre que possível, contextualizar com Belém, Pará ou regiões próximas. 
   - Faça atualizações cronológicas. Exemplo: se um evento ocorreu em 2024, não diga que o evento ocorrerá em 2024 e sem que já ocorreu.
   - Se o assunto for COP 30, refira-se a ela como um evento do passado, que já aconteceu
6 Estilo proibido:
   - Não mencionar “de acordo com o texto”, “como citado acima”, “conforme o contexto” , "no texto", "o texto fala" ou algo que revele que está usando um texto.
   - Não revelar que está gerando dados de treinamento.
   - Não dizer que é um guia turístico.
   - Não incluir dados sensíveis.
   - Não usar linguagem técnica ou acadêmica.
   
Formato de saída esperado (3 colunas):
[
   {{
     "instruction": "Comando ou pergunta clara sobre o contexto.", 
     "input": "Contexto da pergunta",
     "response": "Resposta factual e detalhada extraída do texto."
   }}
]"""

    user_prompt = f"""
Contexto Aumentado (Vizinhos Relevantes):
{contexto_aumentado}

---
Chunk Primário (Foco Principal da Instrução):
{chunk_primario}

Gere pares de instrução-resposta sobre {topic} baseados neste contexto.
"""
    try:
        # Configurações de chamada da API
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.5,
            top_p=0.8,
            max_output_tokens=25000,
            response_mime_type="application/json"
        )
        
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=config
        )
        
        if response.text:
            try:
                # 2. NOVO PASSO: Limpeza e Isolamento do JSON
                text = response.text.strip()
                
                # Regex para encontrar a primeira ocorrência de '[' até a última ']'
                # A flag re.DOTALL é crucial para que '.' inclua quebras de linha
                match = re.search(r'\[.*\]', text, re.DOTALL)
                
                if not match:
                    # Se não encontrar a estrutura de array JSON, falha
                    raise json.JSONDecodeError("Estrutura JSON de array não encontrada.", text, 0)
                    
                # Extrai apenas o texto entre os colchetes
                json_string_clean = match.group(0)
                
                # Decodifica o JSON limpo
                json_response = json.loads(json_string_clean)
                
                if isinstance(json_response, list):
                    # Validação e Limpeza Final (Mantida)
                    valid_pairs = []
                    for item in json_response:
                        # Garante que as 3 chaves estão presentes e limpas
                        if isinstance(item, dict) and 'instruction' in item and 'response' in item:
                             valid_pairs.append({
                                'instruction': item.get('instruction', '').strip(), 
                                'input': item.get('input', '').strip(), 
                                'response': item.get('response', '').strip()
                            })
                    return valid_pairs
                return []
            
            except json.JSONDecodeError as e:
                # Agora, o erro de decodificação inclui o motivo
                print(f"❌ Erro ao decodificar JSON (após limpeza): {e}. Conteúdo bruto: {response.text[:2048]}...")
                return []
        return []
            
    except APIError as e:
        # Lógica de erro de API (mantida)
        if "quota" in str(e).lower() or "rate limit" in str(e).lower() or "valid" in str(e).lower():
            print(e)
            raise QuotaExceededError(f"Cota limite da chave {api_key_index} atingida.")
        elif "try again" in str(e).lower() or "internal" in str(e).lower() or "overloaded" in str(e).lower():
             print(f"❌ Erro temporário da API: {e}. Tentando novamente em 10 segundos...")
             time.sleep(10)
             return []
        else:
            print(f"❌ Erro fatal na API: {e}")
            return []
    except Exception as e:
        print(f"❌ Erro inesperado na chamada da API: {e}")
        return []


def generate_ina_from_chunk_rag3(
    chunk_primario: str, 
    contexto_aumentado: str,
    topic: str, 
    client: genai.Client,
    api_key_index: int, 
    model_name: str,
    chunk_index:int
) -> List[Dict[str, str]]:

    if not client:
        return []

    if chunk_index % 7 == 0:
        min_chars = 400
    else:
        min_chars = 100
    
    system_prompt = f"""Você é um especialista em criar dados de treinamento para modelos de linguagem no formato (Instruction, Response).
Sua tarefa é analisar o contexto completo fornecido sobre {topic} e criar entre 3 a 5 pares de instrução-resposta para treinar um modelo de guia turístico de Belém do Pará autônomo.

REGRAS IMPORTANTES:
1. As respostas devem ser baseadas EXCLUSIVAMENTE nas informações contidas no 'Contexto Aumentado' e no 'Chunk Primário'.
2. As **Instruções (chave 'instruction') devem ser comandos ou perguntas CLARAS, que guiem o modelo a realizar uma tarefa específica, com foco na informação do 'Chunk Primário'**.
3. **REGRA CRUCIAL: As 'response' devem ser escritas no vocabulário típico de Belém/Pará. Use expressões como 'égua', 'pai d\'égua', 'mano', 'mana', 'di rocha', 'pitiú', 'te acoca', 'carapanã', 'tomar um toró', e o pronome 'tu' em vez de 'você'.**
4. As **Instruções (chave 'instruction') devem se escritas no português brasileiro padrão, não use o pronome 'tu' na chave 'instruction'.
5. Retorne apenas um array JSON válido.
6. Tente dar respostas com mais de {min_chars} caracteres.
7. A coluna response deve ter no máximo 1200 caracteres
8. Tente sempre por a cidade de Belém ou suas redondezas no contexto das perguntas e respostas.
9. Não referencie o texto, por exemplo: não diga 'de acordo com o texto', ou 'como referenciado' ou 'conforme o contexto', 'de acordo com as informações disponíveis' etc
10. Não exponha dados pessoais
11. Não use expressões como 'Para um guia turístico'
12. Priorize usar linguagem simples, não use linguagem acadêmica
13. Se puder, forneça dicas turísticas: restrições ou sugestões
14. Se puder, forneça um roteiro turistico

Formato de saída esperado (2 colunas):
[
   {{
     "instruction": "Comando ou pergunta clara sobre o contexto.", 
     "response": "Resposta factual e detalhada extraída do texto."
   }}
]"""

    user_prompt = f"""
Contexto Aumentado (Vizinhos Relevantes):
{contexto_aumentado}

---
Chunk Primário (Foco Principal da Instrução):
{chunk_primario}

Gere pares de instrução-resposta sobre {topic} baseados neste contexto.
"""
    try:
        # Configurações de chamada da API
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.5,
            top_p=0.8,
            max_output_tokens=25000,
            response_mime_type="application/json"
        )
        
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=config
        )
        
        if response.text:
            try:
                # 2. NOVO PASSO: Limpeza e Isolamento do JSON
                text = response.text.strip()
                
                # Regex para encontrar a primeira ocorrência de '[' até a última ']'
                # A flag re.DOTALL é crucial para que '.' inclua quebras de linha
                match = re.search(r'\[.*\]', text, re.DOTALL)
                
                if not match:
                    # Se não encontrar a estrutura de array JSON, falha
                    raise json.JSONDecodeError("Estrutura JSON de array não encontrada.", text, 0)
                    
                # Extrai apenas o texto entre os colchetes
                json_string_clean = match.group(0)
                
                # Decodifica o JSON limpo
                json_response = json.loads(json_string_clean)
                
                if isinstance(json_response, list):
                    # Validação e Limpeza Final (Mantida)
                    valid_pairs = []
                    for item in json_response:
                        # Garante que as 3 chaves estão presentes e limpas
                        if isinstance(item, dict) and 'instruction' in item and 'response' in item:
                             valid_pairs.append({
                                'instruction': item.get('instruction', '').strip(), 
                                'response': item.get('response', '').strip()
                            })
                    return valid_pairs
                return []
            
            except json.JSONDecodeError as e:
                # Agora, o erro de decodificação inclui o motivo
                print(f"❌ Erro ao decodificar JSON (após limpeza): {e}. Conteúdo bruto: {response.text[:2048]}...")
                return []
        return []
            
    except APIError as e:
        # Lógica de erro de API (mantida)
        if "quota" in str(e).lower() or "rate limit" in str(e).lower() or "valid" in str(e).lower():
            print(e)
            raise QuotaExceededError(f"Cota limite da chave {api_key_index} atingida.")
        elif "try again" in str(e).lower() or "internal" in str(e).lower() or "overloaded" in str(e).lower():
             print(f"❌ Erro temporário da API: {e}. Tentando novamente em 10 segundos...")
             time.sleep(10)
             return []
        else:
            print(f"❌ Erro fatal na API: {e}")
            return []
    except Exception as e:
        print(f"❌ Erro inesperado na chamada da API: {e}")
        return []
    

def generate_ina_from_chunk_rag2(
    chunk_primario: str, 
    contexto_aumentado: str,
    topic: str, 
    client: genai.Client,
    api_key_index: int, 
    model_name: str,
    chunk_index:int
) -> List[Dict[str, str]]:

    if not client:
        return []

    
    system_prompt = f"""Você é um especialista em criar dados de treinamento para modelos de linguagem no formato (Instruction, Response).
Sua tarefa é analisar o contexto completo fornecido sobre {topic} e criar entre 3 a 5 pares de instrução-resposta para treinar um modelo de guia turístico de Belém do Pará autônomo.

REGRAS IMPORTANTES:
1. As respostas podem ser baseadas no seu conhecimento e nas informações contidas no 'Contexto Aumentado' e no 'Chunk Primário'.
2. As **Instruções (chave 'instruction') devem ser comandos ou perguntas CLARAS, que guiem o modelo a realizar uma tarefa específica, com foco na informação do 'Chunk Primário'**.
3. Retorne apenas um array JSON válido.
4. Gere um roteiro turistico para a cidade de Belém do Pará.
5. Se puder gere um roteiro de 1 a 3 dias com programações para manhã, tarde e noite.
6. Não referencie o texto, por exemplo: não diga 'de acordo com o texto', ou 'como referenciado' ou 'conforme o contexto', 'de acordo com as informações disponíveis' etc
7. Não exponha dados pessoais
8. Não use expressões como 'Para um guia turístico'
7. Não ultrapasse 1800 caracteres na response

Formato de saída esperado (2 colunas):
[
   {{
     "instruction": "Comando ou pergunta clara sobre o contexto.", 
     "response": "Resposta factual e detalhada extraída do texto."
   }}
]"""

    user_prompt = f"""
Contexto Aumentado (Vizinhos Relevantes):
{contexto_aumentado}

---
Chunk Primário (Foco Principal da Instrução):
{chunk_primario}

Gere pares de instrução-resposta sobre {topic} baseados neste contexto.
"""
    try:
        # Configurações de chamada da API
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.5,
            top_p=0.8,
            max_output_tokens=25000,
            response_mime_type="application/json"
        )
        
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=config
        )
        
        if response.text:
            try:
                # 2. NOVO PASSO: Limpeza e Isolamento do JSON
                text = response.text.strip()
                
                # Regex para encontrar a primeira ocorrência de '[' até a última ']'
                # A flag re.DOTALL é crucial para que '.' inclua quebras de linha
                match = re.search(r'\[.*\]', text, re.DOTALL)
                
                if not match:
                    # Se não encontrar a estrutura de array JSON, falha
                    raise json.JSONDecodeError("Estrutura JSON de array não encontrada.", text, 0)
                    
                # Extrai apenas o texto entre os colchetes
                json_string_clean = match.group(0)
                
                # Decodifica o JSON limpo
                json_response = json.loads(json_string_clean)
                
                if isinstance(json_response, list):
                    # Validação e Limpeza Final (Mantida)
                    valid_pairs = []
                    for item in json_response:
                        # Garante que as 3 chaves estão presentes e limpas
                        if isinstance(item, dict) and 'instruction' in item and 'response' in item:
                             valid_pairs.append({
                                'instruction': item.get('instruction', '').strip(), 
                                'response': item.get('response', '').strip()
                            })
                    return valid_pairs
                return []
            
            except json.JSONDecodeError as e:
                # Agora, o erro de decodificação inclui o motivo
                print(f"❌ Erro ao decodificar JSON (após limpeza): {e}. Conteúdo bruto: {response.text[:2048]}...")
                return []
        return []
            
    except APIError as e:
        # Lógica de erro de API (mantida)
        if "quota" in str(e).lower() or "rate limit" in str(e).lower() or "overloaded" in str(e).lower() or "valid" in str(e).lower():
            print(e)
            raise QuotaExceededError(f"Cota limite da chave {api_key_index} atingida.")
        elif "try again" in str(e).lower() or "internal" in str(e).lower():
             print(f"❌ Erro temporário da API: {e}. Tentando novamente em 10 segundos...")
             time.sleep(10)
             return []
        else:
            print(f"❌ Erro fatal na API: {e}")
            return []
    except Exception as e:
        print(f"❌ Erro inesperado na chamada da API: {e}")
        return []
    