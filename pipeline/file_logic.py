# -*- coding: utf-8 -*-
# ======================================================================
# Nomes dos arquivos de saída e retomada a partir de arquivos .partial.json.
# ======================================================================
"""
Created on Tue Sep 30 16:41:58 2025

@author: prspe
"""
import re
import os
from typing import List, Dict, Optional
import json
from urllib.parse import urlparse, unquote # Necessário para análise de URLs
from url_logic import get_url_list_flat

OUTPUT_DIR = "generated_ina_chunks"
URL_LIST = get_url_list_flat()
MAX_PREFIX_LENGTH = 90 

# --- FUNÇÃO AUXILIAR PARA URLs LOCAIS (IMPLEMENTAÇÃO ADICIONADA) ---
def _extract_filename_from_file_url(file_url: str) -> str:
    """
    Extrai o nome do arquivo (sem extensão) de uma URL file://.
    """
    parsed = urlparse(file_url)
    path_decoded = unquote(parsed.path) 

    # Trata paths do Windows (remove a barra inicial extra)
    if os.name == 'nt' and path_decoded.startswith('/'):
        local_path = path_decoded[1:]
    else:
        local_path = path_decoded

    filename_with_ext = os.path.basename(local_path)
    filename_only = os.path.splitext(filename_with_ext)[0]
    
    # Limpa e normaliza o nome
    # Remove caracteres que não são letras, números, hífen ou espaço e substitui espaço por underscore
    clean_name = re.sub(r'[^\w\s-]', '', filename_only).replace(' ', '_').strip()
    return clean_name if clean_name else "local_file_unknown"
# --- FIM DA FUNÇÃO AUXILIAR ---

def get_source_prefix(url: str) -> str:
    """
    Retorna um nome de arquivo descritivo da URL COMPLETA para uso como prefixo.
    (Atualizada para usar a nova lógica _clean_url_path_to_filename)
    """
    if url.lower().startswith('file://'):
        # Lógica para URLs file:// existente (mantida para consistência)
        return _extract_filename_from_file_url(url)
        
    try:

        parsed_url = urlparse(url)
        
        # 1. Limpa o Domínio: 'dominio.com.br' -> 'dominio_com_br'
        domain_part = parsed_url.netloc.replace('www.', '').replace('.', '_')
        
        # 2. Limpa o Caminho: '/seccao/pagina/artigo1.html' -> 'seccao/pagina/artigo1'
        # Remove a barra inicial/final e a extensão do arquivo (se houver)
        path = parsed_url.path.strip('/')
        path_without_extension = os.path.splitext(path)[0]
        
        # 3. Substitui caracteres não seguros por underscores:
        # Troca barras, hífens e outros separadores por underscore
        clean_path_part = re.sub(r'[^\w\d-]', '_', path_without_extension).strip('_')
        
        # 4. Combina domínio e caminho
        if not clean_path_part:
            # Se a URL for apenas o domínio, retorna apenas o domínio
            base_name = domain_part
        else:
            base_name = f"{domain_part}_{clean_path_part}"
            
        # 5. Remove underscores repetidos (ex: a___b -> a_b)
        base_name = re.sub(r'_+', '_', base_name).strip('_')
        
        # 6. Truncamento (Ajuste o MAX_PREFIX_LENGTH se quiser nomes mais longos)
        if len(base_name) > MAX_PREFIX_LENGTH:
            return base_name[:MAX_PREFIX_LENGTH].rstrip('_') + "_T" # _T para indicar Truncado
        
        return base_name

    except Exception:
        # Fallback de segurança para URLs inválidas
        return f"source_{abs(hash(url))}"


def get_unique_filename(url: str, output_dir: str) -> str:
    """
    Gera um nome de arquivo JSON único baseado na URL, garantindo unicidade.
    (Lógica mantida para unicidade, mas o prefixo é o nome completo da URL)
    """
    
    # 1. Obtém o prefixo (agora com o caminho da URL)
    source_prefix = get_source_prefix(url) 
    
    base_name = source_prefix
    
    # Nome de arquivo inicial (sem contador)
    base_filename = f"{base_name}.json"
    
    full_path = os.path.join(output_dir, base_filename)
    
    # Se não existir ou for parcial, retorna o nome base
    if not os.path.exists(full_path) or full_path.endswith('.partial.json'):
        return base_filename

    # 3. Lógica de Contagem para Unicidade
    counter = 2
    while True:
        # Usa um underscore para separar o nome base do contador
        new_filename = f"{base_name}_{counter}.json" 
        new_full_path = os.path.join(output_dir, new_filename)
        
        if not os.path.exists(new_full_path):
            print(f"⚠️ Aviso: Arquivo '{base_filename}' já existe. Usando '{new_filename}'.")
            return new_filename
        
        counter += 1

def find_partial_file() -> Optional[Dict]:
    """Tenta encontrar um arquivo parcial para retomar o progresso."""
    partial_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.partial.json')]
    
    if not partial_files:
        return None

    partial_filename = partial_files[0]
    full_path = os.path.join(OUTPUT_DIR, partial_filename)
    
    print(f"\n🔄 ARQUIVO PARCIAL ENCONTRADO: {partial_filename}")
    
    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not data:
            return None

        last_item = data[-1]
        source_url = last_item['source_url']
        
        url_idx_str, chunk_idx_str = last_item['chunk_index'].split('.')
        last_processed_chunk_index = int(chunk_idx_str)
        
        try:
            url_list_index = URL_LIST.index(source_url)
        except ValueError:
            print(f"⚠️ URL '{source_url}' do arquivo parcial não encontrada na URL_LIST. Continuando do START_URL_INDEX.")
            return None
        
        print(f"    -> URL: {source_url}")
        print(f"    -> Último chunk processado: {last_processed_chunk_index}")
        print(f"    -> Total de Q&A coletados: {len(data)}")

        return {
            "partial_data": data,
            "url_index": url_list_index,
            "next_chunk_index": last_processed_chunk_index + 1,
            "partial_filename": full_path,
            "source_url": source_url,
            "total_ina_colected": len(data)
        }

    except Exception as e:
        print(f"❌ Erro ao ler ou processar arquivo parcial {partial_filename}: {e}")
        return None


