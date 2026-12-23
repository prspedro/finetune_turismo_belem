# ======================================================================
# Mostra linha e coluna do erro em um JSON inválido.
# ======================================================================
import json
import os

def diagnosticar_erro_json(caminho_arquivo):
    """
    Tenta carregar um arquivo JSON. Se falhar, captura o erro e
    exibe a mensagem, linha e coluna exatas do problema.
    """
    if not os.path.exists(caminho_arquivo):
        print(f"❌ Erro: O arquivo '{caminho_arquivo}' não foi encontrado.")
        return

    print(f"🔬 Tentando ler o arquivo: {caminho_arquivo}")
    
    try:
        with open(caminho_arquivo, 'r', encoding='utf-8') as f:
            # Tenta carregar o JSON
            dados = json.load(f)
            
        print("\n✅ Sucesso! O arquivo JSON é válido e foi carregado corretamente.")
        # Se quiser, pode inspecionar os dados aqui (ex: len(dados))

    except json.JSONDecodeError as e:
        # Captura o erro específico de formatação JSON
        print("\n❌ ERRO DE FORMATAÇÃO JSON ENCONTRADO!")
        print("------------------------------------------")
        print(f"Mensagem do Erro: {e.msg}")
        print(f"Linha do Erro:    {e.lineno}")
        print(f"Coluna do Erro:   {e.colno}")
        print("------------------------------------------")

        # Tenta mostrar o trecho de código com erro (opcional, mas muito útil)
        try:
            with open(caminho_arquivo, 'r', encoding='utf-8') as f:
                linhas = f.readlines()
                # A linha do erro é e.lineno, mas as listas em Python são base 0, então subtraímos 1
                linha_com_erro = linhas[e.lineno - 1].rstrip('\n') 
                
            print("\nTrecho do Código na Linha do Erro:")
            print(f">>> {linha_com_erro}")
            # Cria uma marcação para a coluna exata
            print(" " * (e.colno + 2) + "^ AQUI ESTÁ O PROBLEMA")
            
        except IndexError:
            # Acontece se o erro for no final do arquivo e o readlines() não capturar
            print("Não foi possível exibir o trecho de código. O erro pode estar no final do arquivo (EOF).")
        except Exception:
            # Outros erros ao tentar ler as linhas (ex: permissão)
            pass

    except Exception as e:
        # Captura qualquer outro erro (ex: PermissionError)
        print(f"\n⚠️ Ocorreu um erro inesperado: {type(e).__name__}: {e}")

# --- Execução do Script ---
INPUT_FILE = "Belle_ÉpoqueEsportiva-filtrado-tratado.json" # <<<<< Mude para o nome do seu arquivo!

diagnosticar_erro_json(INPUT_FILE)