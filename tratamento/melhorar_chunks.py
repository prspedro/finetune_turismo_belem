# -*- coding: utf-8 -*-
# ======================================================================
# Revisa com o Gemini as respostas de um dataset já gerado.
# Ajuste INPUT_JSON e OUTPUT_JSON. Requer GEMINI_API_KEYS.
# ======================================================================
"""
Script para revisar/melhorar a resposta existente em cada item de um dataset JSON,
usando instruction + input do próprio JSON. Mantém a lógica de troca de chaves
igual ao código principal de geração de dataset.

@author:
"""

import json
import os
import time
import re

from typing import Any, Dict, List

# Gemini SDK
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    GENAI_AVAILABLE = True
except:
    GENAI_AVAILABLE = False
    print("❌ Instale com: pip install google-genai")
    exit()

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

GEMINI_API = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]

INPUT_JSON = "generated_ina_chunks/gemini-sugestoes-filtrado.json"
OUTPUT_JSON = "gemini-sugestoes-filtrado2.json"

MODEL_NAME = "gemini-2.5-flash"

CURRENT_KEY_INDEX = 0


# ==========================================================
# ERROS PERSONALIZADOS
# ==========================================================

class QuotaExceededError(Exception):
    """Erro customizado para quando a chave atinge limite."""
    pass


# ==========================================================
# INICIALIZA CLIENTE
# ==========================================================

def initialize_gemini_client(api_key: str):
    try:
        os.environ["GEMINI_API_KEY"] = api_key
        return genai.Client()
    except Exception as e:
        print(f"❌ Falha ao inicializar cliente da chave: {e}")
        return None

def revisar_resposta(
    item: Dict[str, Any],
    client: Any,
    api_key_index: int
) -> Dict[str, Any]:

    instruction = item.get("instruction", "")
    resposta_original = item.get("response", "")


    system_prompt = """
Você é um modelo encarregado de revisar, melhorar e corrigir respostas sobre um dataset de Belém do Pará.
Tua tarefa é melhorar a resposta existente SEM alterar a instrução.

Regras obrigatórias:
- Usar sotaque paraense leve
- Usar o pronome tu
- Não usar palavras como: saca, galera, te acoca, Di Rocha, babados, rolaram, rolou, massa, vibe
- Corrigir erros factuais
- Deixar mais claro
- Até 1900 caracteres
- Não usar tabela
"""

    user_prompt = f"""
Revise a resposta abaixo mantendo o sentido original, mas melhorando clareza,
correção e fluidez, se puder acrescente informação ou corrija. Mantenha sotaque paraense leve.
Instrução:

{instruction}

Resposta original:

{resposta_original}

Retorne apenas a resposta
"""

    try:
        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.7,
            max_output_tokens=4000,
            response_mime_type="text/plain"
        )

        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_prompt,
            config=cfg
        )

        txt = resp.text.strip()

        # Construir novo objeto mantendo os campos originais
        novo_item = {
            "instruction": item.get("instruction", ""),
            "input": item.get("input", ""),
            "response": txt,
            "chunk_index": item.get("chunk_index", ""),
            "topic": item.get("topic", ""),
            "source_url": item.get("source_url", "Gemini")
        }

        return novo_item

    except APIError as e:
        msg = str(e).lower()
        if "quota" in msg or "rate limit" in msg:
            raise QuotaExceededError(f"Chave {api_key_index} atingiu limite.")
        elif "try again" in msg or "internal" in msg or "overloaded" in msg:
            time.sleep(10)
        print("❌ API Error:", e)
        return item

    except Exception as e:
        print("❌ Erro inesperado:", e)
        return item


# ==========================================================
# MAIN
# ==========================================================

def main():
    global CURRENT_KEY_INDEX

    if not GENAI_AVAILABLE:
        print("❌ Gemini SDK não carregado.")
        return

    if not os.path.exists(INPUT_JSON):
        print(f"❌ Arquivo não encontrado: {INPUT_JSON}")
        return

    # carregar dataset
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    total = len(data)
    print(f"📂 Total de itens: {total}")

    # inicializar primeira chave
    client = initialize_gemini_client(GEMINI_API[CURRENT_KEY_INDEX])

    resultado = []

    for i, item in enumerate(data):
        print(f"🔧 Revisando {i+1}/{total}...")

        tentativas = 0
        max_tries = 3

        while tentativas < max_tries:
            try:
                novo = revisar_resposta(item, client, CURRENT_KEY_INDEX)
                resultado.append(novo)
                break

            except QuotaExceededError:
                print(f"⚠️ Chave {CURRENT_KEY_INDEX} esgotada. Trocando...")

                CURRENT_KEY_INDEX += 1
                if CURRENT_KEY_INDEX >= len(GEMINI_API):
                    print("❌ TODAS as chaves esgotadas. Salvando progresso parcial.")
                    with open("parcial_revisado.json", "w", encoding="utf-8") as f:
                        json.dump(resultado, f, ensure_ascii=False, indent=2)
                    return

                client = initialize_gemini_client(GEMINI_API[CURRENT_KEY_INDEX])

            except Exception as e:
                print("⚠️ Erro inesperado:", e)
                tentativas += 1
                time.sleep(3)

        time.sleep(1.4)  # evitar rate limit

    # salvar final
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)

    print("\n✅ Finalizado!")
    print(f"💾 Arquivo salvo: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
