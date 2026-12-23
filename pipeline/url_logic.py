# -*- coding: utf-8 -*-
# ======================================================================
# Carrega os tópicos e URLs de topic_urls_refinada.json.
# Algumas entradas apontam para PDFs locais (file://) que precisam ser ajustados.
# ======================================================================
"""
Created on Sat Sep 27 14:45:53 2025

@author: prspe
"""

# Seu novo dicionário de tópicos para substituir a lista 'urls'
from typing import List, Dict, Any
import json

JSON_FILE_PATH = "topic_urls_refinada.json"
#JSON_FILE_PATH = "restaurantes.json"
URL_LIST_FLAT = []


def load_topic_urls(file_path: str) -> Dict[str, Dict[str, Any]]:
    """Carrega os dados dos tópicos e URLs a partir de um arquivo JSON."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            # json.load() lê o arquivo e o converte em um dicionário Python
            data = json.load(f)
            return data
    except FileNotFoundError:
        print(f"ERRO: Arquivo JSON não encontrado em {file_path}. Retornando dicionário vazio.")
        return {}
    except json.JSONDecodeError:
        print(f"ERRO: Conteúdo inválido no JSON em {file_path}. Retornando dicionário vazio.")
        return {}

# Definição do dicionário de tópicos (TOPIC_URLS)
TOPIC_URLS: Dict[str, Dict[str, Any]] = load_topic_urls(JSON_FILE_PATH)

def create_url_to_topic_map(topic_urls_dict: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Cria o mapeamento reverso de URL -> Nome Completo do Tópico."""
    url_to_topic_map = {}
    
    for topic_data in topic_urls_dict.values():
        topic_name = topic_data["topic_name"]
        for url in topic_data.get("urls", []):
            url_to_topic_map[url] = topic_name
            
    return url_to_topic_map


def get_all_urls_from_topics(topic_urls_dict: Dict[str, Dict[str, List[str]]]) -> List[str]:
    """Extrai todas as URLs do dicionário para uma lista plana."""
    all_urls = []
    for topic_data in topic_urls_dict.values():
        all_urls.extend(topic_data.get("urls", []))
    return all_urls


def get_topic_name_by_url(url: str, url_to_topic_map: Dict[str, str]):
    """
    Retorna o nome completo do tópico (TOPICO_PRINCIPAL) para a URL fornecida.
    
    Args:
        url: A URL para buscar (e.g., URL_LIST_FLAT[0]).
        url_to_topic_map: O dicionário de mapeamento URL -> Tópico.
        
    Returns:
        O nome completo do tópico (str) ou None.
    """
    return url_to_topic_map.get(url)


def get_url_list_flat():
    # 1. Geração da Lista Plana (Para indexação)
    global URL_LIST_FLAT
    URL_LIST_FLAT = get_all_urls_from_topics(TOPIC_URLS)
    print(f"Total de URLs na lista plana: {len(URL_LIST_FLAT)}")
    return URL_LIST_FLAT

def get_url_to_topic_mapping():      
    # 2. Geração do Mapeamento (Apenas uma vez)
    return create_url_to_topic_map(TOPIC_URLS)


def get_urls_to_process(url_list: List[str], start_index: int) -> List[str]:
    """Retorna a lista de URLs a processar a partir do índice de início."""
    if start_index >= len(url_list):
        print(f"⚠️ Índice de início ({start_index}) fora do limite do array. Retornando lista vazia.")
        return []
    return url_list[start_index:]

def get_url_position_flat(url_to_find: str) -> int:
    """
    Retorna a posição (índice base 0) de uma URL fornecida na lista plana
    de todas as URLs de todos os tópicos.

    Args:
        url_to_find: A URL que se deseja encontrar a posição.

    Returns:
        A posição da URL (int, base 0) ou -1 se a URL não for encontrada.
    """
    global URL_LIST_FLAT # Utiliza a lista plana gerada globalmente

    try:
        # Usa o método index() de listas Python para encontrar a posição
        position = URL_LIST_FLAT.index(url_to_find)
        return position
    except ValueError:
        # Ocorre se a URL não estiver na lista
        return -1

"""
URL_LIST_FLAT = get_all_urls_from_topics(TOPIC_URLS)
pos1 = get_url_position_flat("https://exemplo.com/pagina")
print(f"URL 1: Posição {pos1}") 
"""