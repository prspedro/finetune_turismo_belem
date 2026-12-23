# ======================================================================
# Anexa o conteúdo de vários JSONs a um arquivo de destino.
# Ajuste PASTA_ORIGEM e ARQUIVO_DESTINO antes de usar.
# ======================================================================
import json
import os
import glob # Usaremos 'glob' para encontrar os arquivos JSON

# --- Configurações ---
PASTA_ORIGEM = r'C:\Users\prspe\Documents\machine learning\llm\llm-pretreined\llama-1B\supervisionado\dataset\generated_qnd_chunls_copy'
ARQUIVO_DESTINO = r'C:\Users\prspe\Documents\machine learning\llm\llm-pretreined\llama-1B\supervisionado\dataset\generated_qna_chunls\gemini-restaurantes.json'
# ---------------------

def ler_e_combinar_jsons(pasta_origem, arquivo_destino):
    """
    Lê o conteúdo (listas de objetos) de todos os arquivos JSON na pasta de origem,
    e anexa esse conteúdo ao array existente no arquivo JSON de destino.
    """
    
    # 1. Inicializa a lista principal de dados para anexo
    novos_dados_para_anexar = []
    
    # 2. Encontra todos os arquivos JSON na pasta de origem
    # A expressão f'{pasta_origem}/*.json' busca por todos os arquivos que terminam em .json
    # dentro da pasta especificada.
    arquivos_json_origem = glob.glob(os.path.join(pasta_origem, '*.json'))
    
    if not arquivos_json_origem:
        print(f"Aviso: Não foram encontrados arquivos JSON em '{pasta_origem}'.")
        return

    print(f"Arquivos JSON encontrados para processamento: {arquivos_json_origem}")

    # 3. Itera sobre os arquivos JSON de origem e carrega o conteúdo
    for caminho_arquivo in arquivos_json_origem:
        try:
            with open(caminho_arquivo, 'r', encoding='utf-8') as f:
                dados_do_arquivo = json.load(f)
            
            # Garante que o conteúdo lido é uma lista (o formato esperado)
            if isinstance(dados_do_arquivo, list):
                # Estende (anexa) a lista de novos dados com o conteúdo do arquivo atual
                novos_dados_para_anexar.extend(dados_do_arquivo)
                print(f"Sucesso: Adicionados {len(dados_do_arquivo)} itens de '{os.path.basename(caminho_arquivo)}'.")
            else:
                print(f"Aviso: O arquivo '{os.path.basename(caminho_arquivo)}' não está no formato de lista JSON esperado e foi ignorado.")

        except json.JSONDecodeError as e:
            print(f"Erro ao decodificar o JSON em '{os.path.basename(caminho_arquivo)}': {e}. Arquivo ignorado.")
        except FileNotFoundError:
            print(f"Erro: Arquivo não encontrado '{caminho_arquivo}'.")
        except Exception as e:
            print(f"Ocorreu um erro inesperado ao processar '{caminho_arquivo}': {e}")
            
    if not novos_dados_para_anexar:
        print("Nenhum dado válido foi carregado para anexo.")
        return

    # 4. Processa o arquivo JSON de destino
    
    # Tenta carregar os dados existentes
    dados_destino = []
    if os.path.exists(arquivo_destino):
        try:
            with open(arquivo_destino, 'r', encoding='utf-8') as f:
                dados_destino = json.load(f)
            
            # Verifica se o destino já é uma lista, caso contrário, inicializa-o como uma lista vazia
            if not isinstance(dados_destino, list):
                print(f"Aviso: O arquivo de destino '{os.path.basename(arquivo_destino)}' não é uma lista JSON e será substituído por uma nova lista contendo o conteúdo combinado.")
                dados_destino = []
            
            print(f"Sucesso: Carregados {len(dados_destino)} itens existentes do arquivo de destino.")
            
        except json.JSONDecodeError as e:
            print(f"Aviso: O arquivo de destino '{os.path.basename(arquivo_destino)}' é inválido ou está vazio ({e}). Um novo conteúdo será criado.")
            dados_destino = []
        except Exception as e:
             print(f"Erro ao ler o arquivo de destino: {e}. Um novo conteúdo será criado.")
             dados_destino = []
    else:
        # Garante que a pasta de destino exista
        os.makedirs(os.path.dirname(arquivo_destino), exist_ok=True)
        print(f"O arquivo de destino '{os.path.basename(arquivo_destino)}' não existe. Ele será criado.")


    # 5. Combina os dados (anexa os novos dados ao final dos dados existentes)
    total_antes = len(dados_destino)
    dados_destino.extend(novos_dados_para_anexar)
    total_depois = len(dados_destino)

    # 6. Salva o conteúdo combinado no arquivo de destino
    try:
        with open(arquivo_destino, 'w', encoding='utf-8') as f:
            # Usamos indent=4 para um JSON formatado e mais legível
            json.dump(dados_destino, f, indent=4, ensure_ascii=False)
            
        print("-" * 30)
        print("Processo concluído com sucesso!")
        print(f"Itens lidos dos arquivos de origem: {len(novos_dados_para_anexar)}")
        print(f"Itens totais no arquivo de destino após a combinação: {total_depois}")
        print(f"Arquivo de destino salvo em: {arquivo_destino}")

    except Exception as e:
        print(f"Erro ao salvar o arquivo de destino: {e}")

# Executa a função principal
if __name__ == "__main__":
    # Cria as pastas de exemplo se não existirem (apenas para teste)
    os.makedirs(PASTA_ORIGEM, exist_ok=True)
    os.makedirs(os.path.dirname(ARQUIVO_DESTINO), exist_ok=True)
    
    print(f"Pasta de origem: {PASTA_ORIGEM}")
    print(f"Arquivo de destino: {ARQUIVO_DESTINO}")
    print("-" * 30)
    
    # Você deve garantir que seus arquivos JSON estejam nas pastas especificadas
    # Por exemplo, './jsons_origem/file1.json', './jsons_origem/file2.json', etc.
    
    ler_e_combinar_jsons(PASTA_ORIGEM, ARQUIVO_DESTINO)