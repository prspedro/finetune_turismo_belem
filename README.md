# LLM de turismo para Belém do Pará

Geração de um dataset sobre Belém (turismo, cultura, gastronomia, linguajar paraense) e
fine-tuning LoRA de um Llama 3.1 8B.

## Fluxo principal

1. `pipeline/generate_chunks_from_urls.py`: coleta as páginas e gera os pares com RAG + Gemini.
2. `tratamento/remover_similaridades_em_pasta.py`: remove exemplos repetidos.
3. `tratamento/melhorar_chunks.py`: revisa as respostas.
4. `tratamento/consolidar_jsons.py`: monta o dataset único.
5. `treino/finetune_llama.ipynb`: fine-tuning no Colab.

```bash
pip install -r requirements.txt
export GEMINI_API_KEYS="chave1,chave2"    # PowerShell: $env:GEMINI_API_KEYS="chave1,chave2"
cd pipeline
python generate_chunks_from_urls.py
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `pipeline/` | Coleta, RAG e geração |
| `tratamento/` | Limpeza e consolidação |
| `ferramentas/` | Teste de URLs |
| `treino/` | Notebook e histórico de treino |
| `dados/` | Links para os datasets no Google Drive |

## Estado atual

- O notebook de treino ainda usa `wikitext-2`; falta ligá-lo ao dataset de Belém.
- O `train_history.json` registra só o passo 50 (época 0,03): não há treino completo salvo.
- Alguns JSONs dos datasets estão com erro de sintaxe (use `tratamento/diagnosticar_erro_json.py`).

## Licença e autoria

© 2026 Pedro Rodrigues Soares. O trabalho de autoria própria deste repositório está sob a licença
[Creative Commons Atribuição 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.pt-br).
Você pode usar, copiar e adaptar, **desde que dê o crédito ao autor**, indique a licença e informe se fez mudanças.

Como citar: *Pedro Rodrigues Soares, "finetune_turismo_belem", https://github.com/prspedro/finetune_turismo_belem, CC BY 4.0.*

## Fontes dos documentos

O dataset foi gerado a partir de páginas e PDFs sobre Belém, incluindo a Wikipédia em português
(CC BY-SA 4.0). A lista de fontes não é publicada neste repositório.
Para rodar a coleta, crie `pipeline/topic_urls_refinada.json` no formato de `topic_urls.exemplo.json`.

**A licença CC BY 4.0 deste repositório não se aplica aos documentos de origem, nem aos trechos deles
presentes nos datasets.** Cada um segue a licença ou os direitos do autor original.
O modelo Llama 3.1 segue a licença da Meta.
