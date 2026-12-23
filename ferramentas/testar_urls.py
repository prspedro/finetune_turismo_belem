# -*- coding: utf-8 -*-
# ======================================================================
# Testa a extração de texto de uma lista de URLs e salva em belem_data/.
# Importa scraping_logic: rode com PYTHONPATH=../pipeline.
# ======================================================================
from urllib.parse import urlparse
import unicodedata
import re
import os
from typing import List
import time
import web_scraping

urls = [
    "https://exemplo.com/pagina",  # coloque aqui as URLs a testar
]
def normalize_filename(url: str) -> str:
    """Cria um nome de arquivo seguro a partir da URL."""
    # 1. Pega o caminho sem o esquema (https://...) e o domínio
    parsed = urlparse(url)
    # 2. Pega o caminho e o remove barras, deixando apenas o hostname + path
    name = parsed.netloc + parsed.path
    
    # 3. Remove acentos e caracteres especiais
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode('utf-8')
    
    # 4. Substitui caracteres não alfanuméricos por underline
    name = re.sub(r'[^a-zA-Z0-9_-]', '_', name).strip('_')
    
    # 5. Limita o tamanho e garante que não comece/termine com underline
    return name[:150]


def main(url_list: List[str], output_folder: str = "scraped_content"):
    """
    Roda a raspagem para todas as URLs e salva o conteúdo em arquivos TXT.
    """
    # 1. Cria a pasta de saída se ela não existir
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Criada a pasta de saída: {output_folder}")
        
    total_urls = len(url_list)
    successful_scrapes = 0

    for i, url in enumerate(url_list):
        print(f"\n--- Processando {i+1}/{total_urls}: {url} ---")
        
        # 2. Tenta raspar o conteúdo
        content = web_scraping.scrape_text_from_url(url)
        
        if content:
            # 3. Gera um nome de arquivo limpo
            filename_base = normalize_filename(url)
            filename = os.path.join(output_folder, f"{filename_base}.txt")
            
            # 4. Salva o conteúdo no arquivo TXT
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    # Adiciona a URL no topo do arquivo para referência
                    f.write(f"URL Original: {url}\n\n")
                    f.write(content)
                print(f"✨ Conteúdo salvo com sucesso em: {filename}")
                successful_scrapes += 1
            except IOError as e:
                print(f"❌ Erro ao salvar o arquivo {filename}: {e}")
        else:
            print(f"🚫 Não foi possível extrair conteúdo substancial de: {url}")
            
        # 5. Pausa curta para não sobrecarregar os servidores
        time.sleep(2) 

    print(f"\n\n==================================================================")
    print(f"✅ Processamento Concluído!")
    print(f"Total de URLs: {total_urls}")
    print(f"Conteúdos Salvos: {successful_scrapes}")
    print(f"Pasta de Saída: {os.path.abspath(output_folder)}")
    print(f"==================================================================")


# Bloco de execução principal
if __name__ == "__main__":
    # Execute o script passando a lista de URLs e a pasta de saída desejada
    main(urls, output_folder="belem_data") 