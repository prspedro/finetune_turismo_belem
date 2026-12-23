# ======================================================================
# Junta os JSONs de uma pasta em um único dataset e mostra estatísticas.
# ======================================================================
import os
import json
from pathlib import Path

def consolidar_jsons(pasta_entrada, nome_arquivo_saida="dados_consolidados.json"):
    """
    Lê todos os arquivos JSON em uma pasta, consolida seus dados em uma lista única,
    salva em um novo arquivo JSON e realiza contagens estatísticas.

    Args:
        pasta_entrada (str): O caminho para a pasta contendo os arquivos JSON de entrada.
        nome_arquivo_saida (str): O nome do arquivo JSON de saída.
    """
    
    # 1. Configuração de Caminhos
    caminho_entrada = Path(pasta_entrada)
    caminho_saida = Path(nome_arquivo_saida)
    
    dados_consolidados = []
    arquivos_processados = 0
    total_pares_instrucao_resposta = 0
    pares_maiores_que_1024 = 0
    
    print(f"Iniciando a consolidação de arquivos na pasta: {caminho_entrada}")
    
    if not caminho_entrada.is_dir():
        print(f"\nERRO: A pasta de entrada '{pasta_entrada}' não foi encontrada.")
        print("Certifique-se de que a pasta existe e o caminho está correto.")
        return

    # 2. Leitura e Consolidação dos Arquivos JSON
    for arquivo_json in caminho_entrada.glob('*.json'):
        arquivos_processados += 1
        print(f"  > Processando arquivo: {arquivo_json.name}")
        
        try:
            with open(arquivo_json, 'r', encoding='utf-8') as f:
                # Carrega o conteúdo do JSON. Espera-se que seja uma lista de objetos.
                dados = json.load(f)
                
                if isinstance(dados, list):
                    for item in dados:
                        # Verifica se o item tem as chaves necessárias
                        if all(k in item for k in ["instruction", "response"]):
                            dados_consolidados.append(item)
                            total_pares_instrucao_resposta += 1
                            
                            # 3. Contagem de Pares Maiores que 1024 caracteres
                            # Concatena a instrução e a resposta para calcular o tamanho
                            texto_completo = item["instruction"] + item["response"]
                            if len(texto_completo) > 2040:
                                pares_maiores_que_1024 += 1
                        else:
                            print(f"    [AVISO] Item ignorado em {arquivo_json.name}: Formato inválido.")
                else:
                    print(f"    [AVISO] Arquivo {arquivo_json.name} não contém uma lista de objetos JSON.")
                    
        except json.JSONDecodeError:
            print(f"    [ERRO] Falha ao decodificar JSON em {arquivo_json.name}. Arquivo ignorado.")
        except Exception as e:
            print(f"    [ERRO] Ocorreu um erro inesperado ao ler {arquivo_json.name}: {e}")

    # 4. Salvamento do Arquivo Consolidado
    if dados_consolidados:
        try:
            with open(caminho_saida, 'w', encoding='utf-8') as f:
                # Salva o resultado em um único arquivo, formatado para melhor leitura
                json.dump(dados_consolidados, f, ensure_ascii=False, indent=2)
            print("-" * 50)
            print(f"SUCESSO! Dados consolidados salvos em: {caminho_saida}")
        except Exception as e:
            print(f"\nERRO: Falha ao salvar o arquivo consolidado: {e}")
            return
    else:
        print("-" * 50)
        print("AVISO: Nenhuma instrução/resposta válida foi encontrada para consolidar.")
        return

    # 5. Apresentação dos Resultados
    print("\n--- Estatísticas Finais ---")
    print(f"Total de arquivos JSON lidos: {arquivos_processados}")
    print(f"Total de pares (instruction/response) coletados: {total_pares_instrucao_resposta}")
    print(f"Pares com instrução + resposta > 1024 caracteres: {pares_maiores_que_1024}")
    print("--------------------------")

# --- EXECUÇÃO DO SCRIPT ---
if __name__ == "__main__":
    # Nome da pasta onde seus JSONs estão. Altere se necessário.
    PASTA_DE_ENTRADA = "generated_qna_chunks"
    
    # Nome do arquivo de saída.
    ARQUIVO_DE_SAIDA = "belem-10-2025.json"
    
    consolidar_jsons(PASTA_DE_ENTRADA, ARQUIVO_DE_SAIDA)