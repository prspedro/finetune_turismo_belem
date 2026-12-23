# -*- coding: utf-8 -*-
# ======================================================================
# Extração de texto: Wikipédia (mwclient), páginas estáticas (requests),
# páginas dinâmicas (Selenium, como segunda tentativa) e PDFs locais.
# A função de entrada é scrape_text_from_url().
# ======================================================================
"""
Created on Tue Sep 30 16:32:26 2025

@author: prspe
"""

# web_scraping.py

import requests
import re
from typing import List
import time
# --- Para scraping de outras páginas
from bs4 import BeautifulSoup, Tag, NavigableString, Comment  
# --- Para wikipedia
import mwclient
from urllib.parse import unquote
import mwparserfromhell
# --- IMPORTAÇÕES NECESSÁRIAS PARA RASPAGEM DINÂMICA (SELENIUM) ---
from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
# --- Para extração de PDF ---
from urllib.parse import urlparse, unquote # Necessário para parsear URLs file://
import PyPDF2 
import os
import pdfplumber
# ================================================================
# 🔹 FUNÇÕES PARA EXTRAIR LEGALMENTE DA WIKIPEDIA
# ================================================================
WIKIPEDIA_LANG = 'pt'
WIKIPEDIA_DOMAIN = f'{WIKIPEDIA_LANG}.wikipedia.org' # pt.wikipedia.org
WIKIPEDIA_URL_PATTERN = re.compile(
    rf'https://{re.escape(WIKIPEDIA_DOMAIN)}/wiki/', 
    re.IGNORECASE
)

def _is_wikipedia_url(url: str) -> bool:
    """Verifica se a URL é da Wikipedia em Português."""
    return WIKIPEDIA_URL_PATTERN.search(url) is not None


def _extrair_titulo_da_url(url: str) -> str | None:
    """Função auxiliar para extrair o título do artigo da URL."""
    match = re.search(r'/wiki/([^/]+)', url)
    if match:
        return match.group(1)
    return None

def _wikitable_to_markdown(wikicode: mwparserfromhell.wikicode.Wikicode) -> str:
    """
    Converte uma tabela de Wikitext (lida pelo mwparserfromhell) para Markdown.
    A lógica é adaptada para extrair os dados de células (|| e |).
    """
    table_data = []
    
    # Processa linha a linha, buscando por células (iniciadas com | ou !|!)
    for line in str(wikicode).split('\n'):
        line = line.strip()
        
        # Ignora linhas de controle de tabela
        if line.startswith(('{|', '|}', '|-')):
            continue
        
        # Encontra células de cabeçalho (!) ou células de dados (|)
        if line.startswith(('|', '!', '!!')):
            # Divide as células. O separador é '!!' para cabeçalho ou '||' para dados
            if '!!' in line:
                cells = [c.strip() for c in line.split('!!')]
            elif '||' in line:
                cells = [c.strip() for c in line.split('||')]
            else:
                # Remove o primeiro caractere (| ou !)
                cells = [c.strip() for c in line[1:].split('|')]
            
            # Limpa o conteúdo das células (remove links internos e quebras de linha)
            cleaned_cells = []
            for cell in cells:
                # Remove links [[Link|Texto]] -> Texto
                cell = re.sub(r'\[\[[^|]+\|([^\]]+)\]\]', r'\1', cell)
                # Remove links [[Link]] -> Link
                cell = re.sub(r'\[\[([^\]]+)\]\]', r'\1', cell)
                # Remove quebras de linha (<br />) e tags
                cell = re.sub(r'<br\s*/?>', ' ', cell, flags=re.IGNORECASE)
                cell = re.sub(r'\{\{.*?\}\}', '', cell, flags=re.DOTALL) # Remove templates
                
                cleaned_cells.append(cell.strip())
            
            if cleaned_cells:
                table_data.append(cleaned_cells)

    if not table_data:
        return ""

    header = table_data[0]
    header_line = "| " + " | ".join(header) + " |"
    separator = "| " + " | ".join(["---"] * len(header)) + " |"
    data_lines = ["| " + " | ".join(r) + " |" for r in table_data[1:]]
    
    return "[TABELA INÍCIO]\n" + "\n".join([header_line, separator] + data_lines) + "\n[TABELA FIM]"


def _clean_wikitext(wikitext: str) -> str:
    """
    Função principal que limpa o Wikitext e converte tabelas para Markdown.
    """

    wikitext = re.sub(r'<br\s*/?>', ' ', wikitext, flags=re.IGNORECASE)
    wikitext = re.sub(r'<div[^>]*>(.*?)</div>', r'\1', wikitext, flags=re.DOTALL | re.IGNORECASE)
    wikitext = re.sub(r'\{\{formatnum\s*\|\s*([^}]+)\}\}', r'\1', wikitext, flags=re.DOTALL)
    wikitext = re.sub(r'\{\{fmtn\s*\|\s*([^}]+)\}\}', r'\1', wikitext, flags=re.DOTALL)
    code = mwparserfromhell.parse(wikitext)
    parts = []

    # 1. Processa a lista de objetos do Wikicode
    for node in code.nodes:
        if isinstance(node, mwparserfromhell.nodes.Template):
            # Ignora templates de ruído (como infoboxes e navegação)
            template_name = str(node.name).strip().lower()
            if 'infobox' in template_name or 'navbox' in template_name:
                continue
            # Se for um template que insere dados (como citação), deixa o texto
            parts.append(str(node)) 

        elif isinstance(node, mwparserfromhell.nodes.Tag) and node.tag == 'table':
            # 2. Converte tabelas para Markdown
            md_table = _wikitable_to_markdown(node.contents)
            parts.append("\n\n" + md_table + "\n\n")

        elif isinstance(node, mwparserfromhell.nodes.Heading):
            # Converte cabeçalhos para Markdown (== Título == vira ## Título)
            level = node.level
            text = node.title.strip()
            parts.append("\n" + "#" * level + " " + text + "\n")
            
        else:
            # 3. Limpa o texto remanescente (links internos, referências)
            text = str(node.strip())
            
            # Remove referências (<ref>...</ref>)
            text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
            # Remove templates remanescentes
            text = re.sub(r'\{\{.*?\}\}', '', text, flags=re.DOTALL) 
            

            # Remove tags de categoria
            text = re.sub(r'\[\[Categoria:.*?\]\]', '', text) 
            # Remove [[]]
            text = re.sub(r'\[\[[^|]+\|([^\]]+)\]\]', r'\1', text)
            text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
            
            # Remove tags como <ref name=":" />
            text = re.sub(r'<ref[^>]*\/>', '', text) 
            
            if text.strip():
                parts.append(text)

    # Junta tudo
    final_text = "\n".join(parts)
    
    # Limpeza final: remove links internos [[Link|Texto]] -> Texto
    #final_text = re.sub(r'\[\[[^|]+\|([^\]]+)\]\]', r'\1', final_text)
    #final_text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', final_text) # Remove links simples
    
    final_text = re.sub(r'\s+', ' ', final_text).strip()
    
    return final_text

def _scrape_mwclient_content(url: str) -> str:
    """
    Extrai o conteúdo via API (mwclient) e usa mwparserfromhell para limpar
    o Wikitext, resultando em uma saída limpa e em Markdown, ideal para LLMs.
    """
    
    titulo_codificado = _extrair_titulo_da_url(url)
    if not titulo_codificado:
        print("Erro MWClient: Não foi possível extrair um título da URL.")
        return ""
    
    titulo_decodificado_underscores = unquote(titulo_codificado)
    titulo_para_mwclient = titulo_decodificado_underscores.replace('_', ' ')
    
    user_agent = 'LLMProjectBelem/1.0 (prspedro@uol.com.br)'
    
    try:
        # Conexão MWClient (Sintaxe Posicional Corrigida)
        site = mwclient.Site(
            WIKIPEDIA_DOMAIN, 
            scheme='https', 
            clients_useragent=user_agent
        )
        
        # 1. Coleta o Wikitext Bruto
        page = site.pages[titulo_para_mwclient] 
        
        if not page.exists:
             print(f"Erro MWClient: Página '{titulo_para_mwclient}' não encontrada.")
             return ""

        conteudo_wikitext = page.text()
        
        # 2. Processa e Limpa o Wikitext
        conteudo_limpo_markdown = _clean_wikitext(conteudo_wikitext)
        
        # 3. Pausa de cortesia
        time.sleep(2) 
        
        return conteudo_limpo_markdown.strip()

    except Exception as e:
        # Se ocorrer um erro no mwclient ou no parsing, o Web Scraping ainda será o fallback.
        print(f"Ocorreu um erro no mwclient/mwparserfromhell: {e}")
        return ""
# ================================================================
# EXTRAÇÃO DE PDF LOCAL
# ================================================================

def _get_local_path_from_file_url(file_url: str) -> str:
    """
    Converte uma URL no formato file:///C:/path/to/file.pdf em um caminho de arquivo local.
    """
    parsed = urlparse(file_url)
    
    # Decodifica a URL (substitui %20 por espaço, etc.)
    path_decoded = unquote(parsed.path) 

    # No Windows, remove a barra inicial extra do path, mantendo a unidade (e.g., /C:/ -> C:/)
    # No Linux/macOS, mantém o path (e.g., /home/ -> /home/)
    if os.name == 'nt' and path_decoded.startswith('/'):
        return path_decoded[1:]
    
    return path_decoded

def clean_page_artifacts(text: str) -> str:
    """
    Remove padrões comuns de cabeçalhos, rodapés, ISSN e texto solto/ilegível.
    """
    if not text:
        return ""
    
    # Lista de padrões a remover:
    patterns = [
        r'[A-Za-z]\s[A-Za-z]\s[A-Za-z]\s[A-Za-z]\s[A-Za-z]\s[A-Za-z]\s[A-Za-z]\s[A-Za-z].*?\.b r\/?',
        # 2. ISSN, datas e numeração de página soltas (4 dígitos no início da linha)
        r'^\s*\d{4}\s*$',
        r'I S S N : \s*(\d{4}\s*-\s*\d{4})'
    ]
    
    cleaned_text = text
    for pattern in patterns:
        # Use re.IGNORECASE e re.MULTILINE (para ^ e $)
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.MULTILINE)
        
    return cleaned_text.strip()

def _list_to_markdown_table(data: List[List[str]]) -> str:
    """
    Converte uma lista de listas (tabela bruta) em formato Markdown, 
    aplicando limpeza e filtragem para evitar falsos positivos de tabelas.
    """
    if not data or not data[0]:
        return ""

    # Define o padrão de limpeza para texto fatiado (ex: 'a m l a a')
    def is_fatiado_text(cell_value: str) -> bool:
        """Verifica se o texto parece ser ruído de eixo de gráfico."""
        # Padrão: 3 ou mais pares de [letra/número + espaço]
        return bool(re.search(r'(\w\s){3,}', cell_value.strip()))

    # --- Nível 1: Limpeza e Normalização por Célula ---
    cleaned_data = []
    for row in data:
        cleaned_row = []
        for cell in row:
            # 1. Converte para string e limpa
            cell_str = str(cell).strip() if cell is not None else ""
            
            # 2. Se detectar o padrão fatiado, zera a célula
            if is_fatiado_text(cell_str):
                cell_str = ""
            
            # Remove múltiplos espaços em branco
            cell_str = re.sub(r'\s{2,}', ' ', cell_str)
            
            cleaned_row.append(cell_str)
        cleaned_data.append(cleaned_row)
        
    # Remove linhas vazias
    cleaned_data = [row for row in cleaned_data if any(cell.strip() for cell in row)]
    
    if not cleaned_data:
        return ""

    # --- Nível 2: Filtro de Falso Positivo (Texto Corrido) ---
    
    num_rows = len(cleaned_data)
    num_cols = len(cleaned_data[0])
    
    # 💡 NOVO CRITÉRIO: Contagem de Colunas Preenchidas
    
    # Se a "tabela" tiver poucas linhas, pode ser uma tabela real. Se for longa, suspeitamos.
    if num_rows >= 3:
        # Conta quantas linhas têm apenas uma célula preenchida
        single_column_rows = 0
        
        for row in cleaned_data:
            # Conta quantas células na linha têm conteúdo
            filled_cells = sum(1 for cell in row if cell.strip())
            
            # Se a linha tem apenas 1 ou 2 células preenchidas (em um contexto de muitas colunas)
            if filled_cells <= 2:
                single_column_rows += 1
                
        # Se mais de 80% das linhas têm apenas 1 ou 2 células preenchidas, é texto corrido
        if single_column_rows / num_rows >= 0.8:
            # Retorna uma string que NÃO começa com '|', sinalizando que não é Markdown
            return "\n".join([" ".join(row) for row in cleaned_data])
    
    # --- Nível 3: Formatação Markdown (Se passar nos filtros) ---
    
    # 1. Cabeçalho
    header = "| " + " | ".join(cleaned_data[0]) + " |"
    
    # 2. Separador de cabeçalho
    separator = "| " + " | ".join(["---"] * num_cols) + " |"
    
    # 3. Linhas de dados
    rows = []
    for row in cleaned_data[1:]:
        padded_row = (row + [''] * num_cols)[:num_cols]
        rows.append("| " + " | ".join(padded_row) + " |")
    
    return "\n".join([header, separator] + rows)

def extract_text_from_pdf_local(pdf_path: str) -> str:
    """
    Extrai o texto e tabelas na ordem sequencial de um arquivo PDF local usando pdfplumber.
    A função é robusta contra páginas e PDFs malformados que retornam None ou ruído.
    """
    if not os.path.exists(pdf_path):
        print(f"❌ Erro PDF: Arquivo não encontrado no caminho: {pdf_path}")
        return ""

    all_content: List[str] = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            print(f"✅ Processando PDF com {len(pdf.pages)} páginas...")
            
            for page_num, page in enumerate(pdf.pages):
                
                try:
                    # 1. Extrair o texto da página
                    text = page.extract_text(x_tolerance=1, y_tolerance=3)
                    
                    # Tratamento Nível 1: Substitui None por string vazia
                    text_to_add = text if text is not None else ""
                    
                    # Adiciona o texto
                    all_content.append(text_to_add)

                    # 2. Extrair as tabelas da página
                    tables = page.extract_tables()
                    
                    if tables:
               
                        for table_idx, raw_table in enumerate(tables):
                            
                            markdown_content = _list_to_markdown_table(raw_table)
                            
                            # VERIFICAÇÃO DE NOVO: Se a auxiliar não retornou Markdown válido, 
                            # significa que era um falso positivo (texto corrido).
                            if not markdown_content.startswith('|'):
                                # Trata como texto corrido e adiciona ao conteúdo.
                                # O clean_page_artifacts lidará com a formatação posteriormente.
                                all_content.append(markdown_content)
                                continue
                                
                            # Se for uma tabela Markdown válida, insira o marcador:
                            table_marker = f"\n\n[INÍCIO DA TABELA P{page_num+1}-T{table_idx+1}]\n"
                            table_marker += markdown_content 
                            table_marker += f"\n[FIM DA TABELA P{page_num+1}-T{table_idx+1}]\n\n"
                            
                            # Adiciona a tabela logo após o texto da página
                            all_content.append(table_marker)
                    
                    # 3. Marcador de fim de página
                    all_content.append(f"\n\n[FIM DA PÁGINA {page_num + 1}]\n\n")
                    
                except Exception as page_e:
                    # Tratamento Nível 2: Ignora erros de páginas individuais, mas registra
                    print(f"⚠️ Aviso: Erro ao processar Página {page_num + 1}. Pulando: {page_e}")
                    all_content.append(f"\n\n[ERRO NA PÁGINA {page_num + 1} - CONTEÚDO IGNORADO]\n\n")


        # 4. Limpeza Final
        
        # Tratamento Nível 3: Garante que só há strings válidas
        cleaned_content = [item for item in all_content if isinstance(item, str) and item is not None]
        
        text_content = "".join(cleaned_content).strip()
        
        # Chama a função de remoção de rodapés e cabeçalhos (clean_page_artifacts deve ser definida)
        # text_content = clean_page_artifacts(text_content) # Deixado como comentário, pois é uma função externa
        
        # Limpa espaços e quebras de linha excessivas
        text_content = re.sub(r'\s{2,}', ' ', text_content) 
        text_content = re.sub(r'([.?!])\s+([A-ZÁÉÍÓÚ])', r'\1\n\n\2', text_content)
        text_content = re.sub(r'(\n\n\n+)', '\n\n', text_content)
        text_content = re.sub(r'\s+', ' ', text_content)

        return text_content
        
    except Exception as e:
        # Erro Crítico: Falha ao abrir ou ler o arquivo
        print(f"❌ Erro CRÍTICO ao abrir ou ler o PDF em {pdf_path}: {e}")
        return ""


def extract_text_from_pdf_local2(pdf_path: str) -> str:
    """
    Extrai o texto de todas as páginas de um arquivo PDF local.

    Args:
        pdf_path: O caminho local completo para o arquivo PDF.

    Returns:
        O texto completo extraído do PDF.
    """
    if not os.path.exists(pdf_path):
        print(f"❌ Erro PDF: Arquivo não encontrado no caminho: {pdf_path}")
        return ""

    full_text = []
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            
            # Itera sobre todas as páginas e extrai o texto
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    # Adiciona uma quebra de página clara para o LLM
                    full_text.append(text + "\n\n[FIM DA PÁGINA]\n\n")

        # Limpa espaços extras e retorna o texto completo
        text_content = "".join(full_text).strip()
        text_content = re.sub(r'\s+', ' ', text_content)
        return text_content
        
    except Exception as e:
        print(f"❌ Erro ao ler o PDF em {pdf_path}: {e}")
        return ""   
# ================================================================
# 🔹 Funções para webscraping de outras páginas
# ================================================================
#Converte uma <table> em Markdown
def _table_to_markdown(table: Tag) -> str:
    rows = table.find_all("tr")
    table_data = []

    for row in rows:
        cells = []
        for cell in row.find_all(["th", "td"]):
            # Extrai texto mantendo espaços internos e separadores
            text = cell.get_text(separator=" ", strip=True)
            # Substitui múltiplos espaços por um único
            text = re.sub(r"\s+", " ", text)
            cells.append(text)
        if cells:
            table_data.append(cells)

    if not table_data:
        return ""

    header = table_data[0]
    header_line = "| " + " | ".join(header) + " |"
    separator = "| " + " | ".join(["---"] * len(header)) + " |"
    data_lines = ["| " + " | ".join(r) + " |" for r in table_data[1:]]
    #return "\n".join([header_line, separator] + data_lines)
    return "[TABELA INÍCIO]\n" + "\n".join([header_line, separator] + data_lines) + "\n[TABELA FIM]"


#Função principal de limpeza + integração das tabelas inline
def _clean_and_extract_text(main_element, main_container_selector) -> str:
    """Extrai o texto e insere as tabelas no ponto correto do conteúdo."""

    # Aviso se o seletor não for encontrado
    if main_element.name == "body" and main_container_selector not in ["body", "html"]:
        print(f"⚠️ Aviso: seletor '{main_container_selector}' não encontrado. Usando <body>.")

    #print(main_element)

    # Remover ruídos
    for tag in ["script", "style", "header", "footer", "nav", "aside", "form",
                  "iframe", "noscript", "svg", "button", "input", ".ad-container", ".sidebar"]:
        for el in main_element.find_all(tag):
            el.decompose()

    # Classes de ruído
    for class_name in [
       'plainlinks', 'metadata', 'infobox', 'toc', 'navbox','noprint',
       'navigation-box', 'catlinks', 'printfooter', 'reflist','item-noticia-vejamais'
    ]:
        for el in main_element.find_all(class_=class_name):
            el.decompose()

    for comment in main_element.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    content_parts = []

    # Percorre o conteúdo mantendo a ordem dos elementos
    for element in main_element.descendants:
        if isinstance(element, NavigableString):
            text = element.strip()
            if text:
                content_parts.append(text)
        elif isinstance(element, Tag) and element.name == "table":
            md_table = _table_to_markdown(element)
            if md_table:
                # adiciona uma quebra antes e depois para clareza
                content_parts.append("\n\n" + md_table + "\n\n")

    # Junta tudo e limpa
    text = " ".join(content_parts)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\.){2,}", ". ", text)
    text = re.sub(r"Compartilhar.*$", "", text, flags=re.IGNORECASE)

    return text.strip()


def _get_main_element(soup: BeautifulSoup, main_container_selector: str):
    """Lógica de seleção do contêiner principal, compartilhada entre raspagem estática e dinâmica."""
    
    main_element = None

    # Prioridade: Tags padrão (main, section, etc.)
    for tag_name in ['main', 'article']: # Adicionei article para aumentar a chance
        if not main_element:
            main_element = soup.find(tag_name)
    
    # Prioridade: Seletor personalizado (ID, Classe, ou Tag)
    if not main_element and main_container_selector != 'body':
        if '#' in main_container_selector: # É um ID
            main_element = soup.find(id=main_container_selector.replace('#', ''))
        elif '.' in main_container_selector: # É uma classe
            main_element = soup.find(class_=main_container_selector.replace('.', ''))
        else: # É uma tag simples (body, article, etc.)
            main_element = soup.find(main_container_selector)

    # Fallback: Body
    if not main_element:
        main_element = soup.body if soup.body else soup
    
    
    return main_element


def scrape_static_content(url: str, main_container_selector: str = 'body') -> str:
    """Primeira tentativa: Raspa o texto de forma estática usando requests."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'pt-BR,pt;q=0.8,en-US;q=0.5,en;q=0.3',
            'Connection': 'keep-alive',
            'Referer': 'https://www.google.com/'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        main_element = _get_main_element(soup, main_container_selector)
        
        # Chamada para a lógica de limpeza e extração
        return _clean_and_extract_text(main_element, main_container_selector)
        
    except requests.exceptions.RequestException as e:
        # Tratamento de erro de requisição (timeout, 404, etc.)
        print(f"Erro de Requisição Estática em {url}: {e}")
        return ""
    except Exception as e:
        print(f"Erro Geral no Scraper Estático em {url}: {e}")
        return ""
    
def scrape_dynamic_content(url: str, main_container_selector: str = 'body') -> str:
    """Segunda tentativa: Raspa o texto de forma dinâmica usando Selenium."""
    print(f"🔄 Tentativa Dinâmica: Renderizando JS em {url}...")
    
    # Se o seletor for 'body', o Selenium não tem como saber o que esperar,
    # então usaremos o seletor mais específico que for passado.
    # Caso seja 'body', um tempo de espera fixo é necessário.
    
    # Instala o driver e configura o navegador headless
    options = webdriver.ChromeOptions()
    options.add_argument('--headless') 
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    driver = webdriver.Chrome(
        service=ChromeService(ChromeDriverManager().install()),
        options=options 
        )
    
    try:
        driver.get(url)
        
        # Estratégia de Espera: Espera o elemento principal aparecer
        # O seletor CSS do Selenium é ligeiramente diferente (usa '#id' e '.class').
        css_selector = main_container_selector
        if css_selector == 'body':
             # Se for 'body', esperamos um tempo fixo para o JS terminar
             time.sleep(5) 
        else:
             # Se for um seletor específico, esperamos que ele esteja presente
             WebDriverWait(driver, 15).until(
                 EC.presence_of_element_located((By.CSS_SELECTOR, css_selector))
             )

        # Pega o HTML COMPLETO DEPOIS da execução do JavaScript
        html_content = driver.page_source
        
        # Processa o HTML com Beautiful Soup e a lógica de seleção
        soup = BeautifulSoup(html_content, 'html.parser')
        main_element = _get_main_element(soup, main_container_selector)
        
        # Chamada para a lógica de limpeza e extração
        return _clean_and_extract_text(main_element, main_container_selector)

    except Exception as e:
        print(f"Erro no Scraper Dinâmico (Selenium) em {url}: {e}")
        return ""
    finally:
        driver.quit() # Garante que o navegador seja fechado, mesmo em caso de erro

def scrape_text_from_url(url: str, main_container_selector: str = 'body') -> str:
    """
    Função principal que tenta a raspagem estática e, se falhar (retornar string vazia), 
    tenta a raspagem dinâmica com Selenium.
    """
    # 1. Se for wikipedia usa o mwclient
    #if _is_wikipedia_url(url):
        #time.sleep(2) 
        #return _scrape_mwclient_content(url)

     # Verifica se é um arquivo local (URL file://)
    if url.lower().startswith('file://'):
        print(f"📚 Detectado arquivo local: {url}")
        
        # Converte a URL file:// para um caminho de sistema operacional
        local_path = _get_local_path_from_file_url(url)
        
        # Chama a nova função de extração de PDF
        text = extract_text_from_pdf_local(local_path)
        
        if text:
            print(f"✅ Sucesso na extração do PDF ({len(text)} caracteres).")
        return text
    
    print(f"🚀 Tentativa Estática (requests) para {url}...")
    
    # 2. Primeira Tentativa: Raspagem Estática
    static_text = scrape_static_content(url, main_container_selector)
    
    # Define o limite de caracteres
    CHAR_LIMIT = 500
    
    # Condição de Falha: Texto estático vazio OU texto estático muito curto
    if not static_text or len(static_text) < CHAR_LIMIT:
        
        if not static_text:
            print("❌ Falha na raspagem estática (string vazia).")
        else:
            print(f"⚠️ Raspagem estática resultou em {len(static_text)} caracteres (< {CHAR_LIMIT}). Tentando dinâmica...")

        # 3. Segunda Tentativa: Raspagem Dinâmica (Fallback)
        dynamic_text = scrape_dynamic_content(url, main_container_selector)
        
        if dynamic_text:
            print("✅ Sucesso na raspagem dinâmica.")
            return dynamic_text
        else:
            print("❌ Falha na raspagem dinâmica. Retornando o texto estático (mesmo que curto) ou vazio.")
            return static_text
            
    else:
        # Condição de Sucesso: Texto estático com tamanho adequado
        print(f"✅ Sucesso na raspagem estática ({len(static_text)} caracteres).")
        return static_text