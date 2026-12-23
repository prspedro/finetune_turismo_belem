# ======================================================================
# Substitui o campo source_url de todos os registros de um arquivo.
# ======================================================================
import json
import os

# ----------------- CONFIGURAÇÃO -----------------
# Nome do arquivo de entrada que contém os chunks
NOME_ARQUIVO_ENTRADA = 'belem_dataset_gemini1.json'

# Nome do arquivo de saída com as URLs atualizadas
NOME_ARQUIVO_SAIDA = 'belem_dataset_gemini.json'

# Valor a ser inserido no campo "source_url"
NOVA_SOURCE_URL = 'gemini'
# ------------------------------------------------

def atualizar_source_url(arquivo_entrada, arquivo_saida, nova_url):
    """
    Lê um arquivo JSON, atualiza o campo 'source_url' de cada registro
    e salva o resultado em um novo arquivo.
    """
    try:
        # 1. Tenta abrir e ler o arquivo de entrada
        with open(arquivo_entrada, 'r', encoding='utf-8') as f:
            data = json.load(f)

    except FileNotFoundError:
        print(f"Erro: O arquivo '{arquivo_entrada}' não foi encontrado.")
        return
    except json.JSONDecodeError:
        print(f"Erro: O arquivo '{arquivo_entrada}' não está em um formato JSON válido.")
        return
    except Exception as e:
        print(f"Ocorreu um erro ao ler o arquivo: {e}")
        return

    # Verifica se o JSON lido é uma lista (o formato dos seus chunks)
    if not isinstance(data, list):
        print("Atenção: O conteúdo do arquivo JSON não é uma lista. A atualização será ignorada.")
        return

    # 2. Processa a lista de chunks
    chunks_atualizados = 0
    for chunk in data:
        # Verifica se é um dicionário e se contém o campo 'source_url'
        # ou se o campo pode ser adicionado.
        if isinstance(chunk, dict):
            chunk['source_url'] = nova_url
            chunks_atualizados += 1

    # 3. Salva os dados atualizados no novo arquivo
    try:
        with open(arquivo_saida, 'w', encoding='utf-8') as f:
            # Usa 'indent=4' para salvar o JSON formatado e fácil de ler
            json.dump(data, f, indent=4, ensure_ascii=False)
        
        print(f"\n✅ Sucesso! {chunks_atualizados} chunks foram atualizados.")
        print(f"O arquivo '{arquivo_saida}' foi criado com as alterações.")
        print(f"Campo 'source_url' definido como: '{nova_url}'")
    
    except Exception as e:
        print(f"\n❌ Erro ao escrever no arquivo de saída: {e}")

# Executa a função principal
if __name__ == "__main__":
    # Cria um arquivo de exemplo se o principal não existir
    if not os.path.exists(NOME_ARQUIVO_ENTRADA):
        exemplo_data = [
            {
                "instruction": "Exemplo 1",
                "response": "Resposta 1.",
                "chunk_index": "0.1",
                "topic": "Teste",
                "source_url": "antiga_fonte"
            },
            {
                "instruction": "Exemplo 2",
                "response": "Resposta 2.",
                "chunk_index": "0.2",
                "topic": "Teste",
                "source_url": "antiga_fonte"
            }
        ]
        with open(NOME_ARQUIVO_ENTRADA, 'w', encoding='utf-8') as f:
            json.dump(exemplo_data, f, indent=4, ensure_ascii=False)
        print(f"Arquivo de exemplo '{NOME_ARQUIVO_ENTRADA}' criado para teste.")

    # Chama a função para processar
    atualizar_source_url(NOME_ARQUIVO_ENTRADA, NOME_ARQUIVO_SAIDA, NOVA_SOURCE_URL)