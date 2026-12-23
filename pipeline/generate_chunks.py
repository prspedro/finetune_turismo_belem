# -*- coding: utf-8 -*-
# ======================================================================
# Geração alternativa SEM RAG: o Gemini cria pares a partir de uma lista de
# tópicos sobre Belém, alternando de tópico durante a execução.
# Saída em dataset_belem_no_rag/. Requer GEMINI_API_KEYS.
#
# TOPICOS_E_PROMPTS_BELEM é definido três vezes; vale apenas a última.
# ======================================================================
"""
Script Principal para Gerar Dataset de Belém do Pará com Gemini,
alternando de tópico a cada 200 chunks (sem RAG).

@author: Gemini
"""

import time
import json
import random
import re
import os
from typing import List, Dict, Any

# Importações NECESSÁRIAS do Google GenAI SDK
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    print("❌ Erro: Instale o SDK gemini com 'pip install google-genai'")
    exit()

# ==============================================================================
# CONFIGURAÇÕES GERAIS E DADOS (Tu precisas preencher)
# ==============================================================================

# CHAVES DE API (PREENCHA COM AS SUAS CHAVES REAIS!)
GEMINI_API = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
MODEL_NAME = 'gemini-2.5-flash'
OUTPUT_DIR = "dataset_belem_no_rag"
CURRENT_GEMINI_API_KEY_INDEX = 0
MAX_PAIRS_PER_CHUNK_CALL = 10 # O máximo que o Gemini deve gerar por chamada

# VARIÁVEIS DE CONTROLE
CHUNK_SWITCH_TOPIC = 150 # Troca de tópico a cada 200 PARES GERADOS (ajustado para ser mais preciso)
TOTAL_PAIRS_GOAL = 4950 # Meta total de pares I&A a serem gerados

# LISTAS DE TÓPICOS E PROMPTS BASE (Essenciais para a geração)
TOPICOS_E_PROMPTS_BELEM = [
    {
        "topic": "Círio de Nazaré: História e Cultura",
        "prompt_base": "Descreva a procissão do Círio, a importância da berlinda, as romarias fluviais e a festa do almoço, focando nas tradições e na fé do povo paraense."
    },
    {
        "topic": "Gastronomia Paraense: Açaí, Tucupi e Jambu, Pato no tucupí, Tacacá e Maniçoba",
        "prompt_base": "Fale sobre a culinária icônica: o açaí consumido com farinha d'água e peixe, a preparação ácida do tucupi, o efeito do jambu (que treme a boca) e a complexidade da maniçoba. Dê dicas de onde comer."
    },
    {
        "topic": "Arquitetura e História Colonial",
        "prompt_base": "Detalhe o Complexo Feliz Lusitânia, incluindo o Forte do Presépio, a Catedral da Sé e a Casa das Onze Janelas. Descreva o estilo colonial e neoclássico dos bairros antigos (Batista Campos, Nazaré)."
    },
    {
        "topic": "Mercado Ver-o-Peso: Comércio e Cultura",
        "prompt_base": "Explique o funcionamento do Ver-o-Peso, o maior mercado a céu aberto da América Latina. Cite os boxes de ervas medicinais (banhos de cheiro), o setor de peixes e os produtos amazônicos vendidos pelas 'eraveiras'."
    },
    {
        "topic": "Ilha do Combu e Turismo Fluvial",
        "prompt_base": "Descreva o acesso à Ilha do Combu por 'popopô', as casas sobre palafitas e o turismo ecológico. Mencione o chocolate artesanal feito na ilha e os restaurantes de comida típica nas margens do rio Guamá."
    },
    {
        "topic": "Ilha de Mosqueiro e Turismo",
        "prompt_base": "Descreva as praias de água doce de Mosqueiro. "
    },
    {
        "topic": "Lazer e Vida Noturna",
        "prompt_base": "Fale sobre a vida noturna em Belém. Bares, Casas de Show, Boates, etc."
    },
    {
        "topic": "Mangal das Garças: Lazer e Natureza Urbana",
        "prompt_base": "Descreva as atrações do Mangal das Garças: o borboletário, o farol, o viveiro de pássaros, e a importância das garças que habitam o local, tudo em um contexto de lazer familiar no centro da cidade."
    },
    {
        "topic": "Arte e Cultura: Theatro da Paz e Espaços Culturais",
        "prompt_base": "Fale sobre a história do Theatro da Paz, sua arquitetura no Ciclo da Borracha e sua importância para a ópera e espetáculos no Norte do Brasil. Mencione outros espaços como o Centur e museus de arte."
    },
    {
        "topic": "Pontos Turísticos de Belém",
        "prompt_base": "Fale sobre vários pontos turísticos de Belém: Palacetes, Museus, Portal da amazônia, Novo mercado de São Brás, Parque da cidade, Nova Doca, Porto Futuro II, etc"
    },
    {
        "topic": "Basílica Santuário de Nazaré e Praça",
        "prompt_base": "Detalhe a arquitetura da Basílica de Nazaré, o interior e as obras de arte. Descreva a Praça Santuário como ponto de encontro e o local central da celebração do Círio (exceto a procissão principal)."
    },
    {
        "topic": "Clima, Estações e Melhores Épocas para Visitar Belém",
        "prompt_base": "Explique as 'estações' do ano em Belém (verão e inverno amazônico), a alta umidade e a melhor época para o turismo, considerando o período de chuvas e grandes eventos como o Círio."
    },
    {
        "topic": "Transporte e Mobilidade Urbana (Ônibus e Barcos)",
        "prompt_base": "Descreva como funciona o transporte público em Belém. Fale sobre as linhas de ônibus principais, os táxis e, principalmente, a importância do transporte fluvial (barcos e rabetas) para acesso a ilhas e cidades vizinhas."
    },
    {
        "topic": "Manifestações Culturais: Carimbó, Guitarrada, Tecnobrega e Aparelhagens",
        "prompt_base": "Aprofunde na cultura musical. Descreva o ritmo e a dança do Carimbó (patrimônio imaterial), e explique a cultura moderna das 'aparelhagens', com seus DJs e a evolução do ritmo tecnobrega."
    },
    {
        "topic": "Parque Estadual do Utinga 'Camillo Vianna'",
        "prompt_base": "Detalhe o Parque do Utinga como uma área de conservação e lazer. Mencione as trilhas, os lagos e a importância do parque para o abastecimento de água da cidade e para a prática de esportes ao ar livre."
    },
    {
        "topic": "Educação e Ciência: UFPA e Museu Emílio Goeldi",
        "prompt_base": "Fale sobre o Museu Paraense Emílio Goeldi (sua importância científica, o parque zoobotânico e o aquário). Mencione também a Universidade Federal do Pará (UFPA) como polo de pesquisa na Amazônia."
    },
    {
        "topic": "Bairros Históricos e Comerciais (Batista Campos e Nazaré)",
        "prompt_base": "Descreva os bairros mais nobres e antigos de Belém (Batista Campos, Nazaré e Reduto). Fale sobre as praças, as mansões históricas e o comércio de luxo da Avenida Visconde de Souza Franco (Doca)."
    },
    {
        "topic": "Pratos Típicos: Pato no Tucupi e Maniçoba (Detalhes de Preparo)",
        "prompt_base": "Forneça detalhes de preparo, tempo de cozimento e importância cultural dos pratos complexos: Pato no Tucupi (com jambu) e a Maniçoba (cozimento de 7 dias da folha de mandioca brava), dando dicas de segurança alimentar."
    },
    {
        "topic": "Dicas de Segurança e Precauções Urbanas em Belém",
        "prompt_base": "Gere um guia de segurança para turistas em Belém. Fale sobre cuidados com celulares e bolsas em locais movimentados (Ver-o-Peso, ônibus), a importância de usar táxis ou apps à noite, e dê conselhos práticos sobre caminhar em bairros do centro e periferia."
    },
    {
        "topic": "Segurança no Turismo Fluvial e em Mercados de Rua",
        "prompt_base": "Fale sobre a segurança específica em transportes fluviais ('popopô'), atenção ao embarcar e desembarcar de barcos. Dê dicas sobre como lidar com o comércio informal e as multidões no Mercado Ver-o-Peso, e quais precauções tomar ao comprar ervas ou alimentos."
    },
    {
        "topic": "Roteiro de 24h em Belém: Histórico e Gastronômico",
        "prompt_base": "Crie um roteiro de um dia (24 horas) que combine o lado histórico e a culinária de Belém."
    },
    {
        "topic": "Roteiro de Final de Semana: Natureza, Música e Cultura Amazônica",
        "prompt_base": "Crie um roteiro de dois dias (sábado e domingo) focado em natureza e cultura. O roteiro deve incluir manhã, tarde e noite."
    }
]

TOPICOS_E_PROMPTS_BELEM = [
    # ========== FAUNA E FLORA ==========
    {
        "topic": "Fauna Urbana e em Parques de Belém",
        "prompt_base": "Descreva os animais que podem ser vistos em Belém: aves (garças, tucanos, araras), mamíferos (preguiças, macacos), répteis (jacarés, iguanas) e onde avistá-los (Mangal das Garças, Bosque Rodrigues Alves, Museu Goeldi, Parque do Utinga). Inclua dicas de horários e melhores épocas."
    },
    {
        "topic": "Flora Amazônica: Árvores e Plantas Típicas de Belém",
        "prompt_base": "Explique sobre as principais árvores e plantas vistas em Belém: açaizeiro, cupuaçuzeiro, mangueiras, castanheiras, vitória-régia, bromélias e orquídeas. Descreva características, onde encontrá-las e suas utilidades (alimentação, artesanato, medicina)."
    },
    {
        "topic": "Observação de Aves (Birdwatching) em Belém",
        "prompt_base": "Forneça um guia para observação de aves em Belém: espécies comuns (martin-pescador, bem-te-vi amazônico, jaçanã, biguá), melhores locais (Utinga, Combu, Mangal), horários ideais, equipamentos necessários e guias especializados disponíveis."
    },
    {
        "topic": "Peixes Amazônicos: Da Natureza ao Prato",
        "prompt_base": "Descreva os principais peixes da região (pirarucu, tambaqui, filhote, pescada, tucunaré, dourada), suas características, habitat, e como são preparados na culinária local. Inclua curiosidades ecológicas e importância econômica."
    },
    {
        "topic": "Ecossistemas de Belém: Mangues, Igapós e Igarapés",
        "prompt_base": "Explique os diferentes ecossistemas encontrados em Belém e arredores: manguezais (fauna, flora, importância ecológica), igapós (florestas alagadas), igarapés (córregos), e várzeas. Mencione onde observá-los e tours ecológicos disponíveis."
    },
    
    # ========== LENDAS E FOLCLORE ==========
    {
        "topic": "Lendas Amazônicas Completas: Boto, Matinta, Curupira, Cobra Grande",
        "prompt_base": "Conte detalhadamente as principais lendas amazônicas populares em Belém: Boto Cor-de-Rosa (sedutor de moças), Matinta Perera (bruxa assoviadora), Curupira (protetor da floresta com pés invertidos), Cobra Grande/Boiúna (serpente gigante dos rios). Inclua variações locais e significado cultural."
    },
    {
        "topic": "Lendas Amazônicas: Iara, Mapinguari, Uirapuru e Saci",
        "prompt_base": "Descreva outras lendas importantes: Iara/Mãe d'Água (sereia dos rios), Mapinguari (monstro peludo), Uirapuru (pássaro de canto mágico), e a versão amazônica do Saci. Explique como essas histórias são contadas em Belém e seu papel educativo."
    },
    {
        "topic": "Crendices e Superstições Populares em Belém",
        "prompt_base": "Explique crendices locais: mau-olhado, benzedeiras, banhos de cheiro (ervas do Ver-o-Peso), simpatias amazônicas, pajelança, e a mistura de catolicismo com crenças indígenas e africanas. Mencione onde encontrar erveiros e benzedores respeitados."
    },
    
    # ========== PRAIAS E BALNEÁRIOS ==========
    {
        "topic": "Praias Próximas a Belém: Mosqueiro, Outeiro, Caratateua",
        "prompt_base": "Descreva todas as praias acessíveis a partir de Belém: Ilha de Mosqueiro (18 praias, principais: Farol, Murubira, Paraíso), Ilha de Outeiro (Brasília, Amor), Caratateua/Outeiro. Inclua distâncias, como chegar, infraestrutura e características das águas."
    },
    {
        "topic": "Balneários Distantes: Algodoal, Salinópolis e Marajó",
        "prompt_base": "Detalhe destinos de praia mais distantes: Ilha de Algodoal/Maiandeua (ecológica, sem carros, 180km+barco), Salinópolis/Salinas (praias oceânicas, 220km), e praias da Ilha de Marajó (Soure, Salvaterra). Forneça dicas de transporte, hospedagem e tempo necessário."
    },
    {
        "topic": "Rios e Praias Fluviais: Diferenças e Cuidados",
        "prompt_base": "Explique as características únicas das praias de água doce amazônicas: temperatura, correntes, fauna aquática, diferenças visuais. Dê dicas de segurança (piranhas mito vs realidade, arraias, correntezas) e melhor época para banho."
    },
    
    # ========== INFORMAÇÕES PRÁTICAS ==========
    {
        "topic": "Logística: Aeroporto, Rodoviária e Chegando em Belém",
        "prompt_base": "Forneça informações completas sobre chegada: Aeroporto Internacional de Belém (distância do centro, transporte - táxi, Uber, ônibus), Terminal Rodoviário (localização, empresas), Porto para cruzeiros. Inclua preços médios e tempo de deslocamento."
    },
    {
        "topic": "Transporte em Belém: Apps, Táxis, Ônibus e Barcos",
        "prompt_base": "Explique detalhadamente o transporte urbano: apps (Uber, 99), táxis (cooperativas confiáveis, tarifas), ônibus urbanos (principais linhas, BRT, cartão Passa Fácil), e transporte fluvial (portos, destinos, preços, segurança em 'popopôs')."
    },
    {
        "topic": "Custos e Orçamento: Quanto Gastar em Belém",
        "prompt_base": "Forneça estimativas de custos: hospedagem (econômica/média/luxo), refeições (comida de rua, restaurantes populares, alta gastronomia), transporte, ingressos de atrações, passeios. Crie exemplos de orçamento diário para diferentes perfis (mochileiro/família/luxo)."
    },
    {
        "topic": "Horários de Funcionamento e Melhores Horários para Visitar",
        "prompt_base": "Liste horários típicos de funcionamento: Ver-o-Peso (madrugada às 18h), museus (terça a domingo), restaurantes, shoppings. Dê dicas de melhores horários para evitar multidões e calor intenso em cada atração principal."
    },
    {
        "topic": "Documentação, Vacinas e Saúde para Visitar Belém",
        "prompt_base": "Informe sobre exigências e recomendações: documentos necessários (RG/passaporte para estrangeiros), vacinas (febre amarela - obrigatória?, outras recomendadas), dengue e malária (incidência), hospitais principais, farmácias 24h, e números de emergência."
    },
    {
        "topic": "Internet, Telefonia e Conectividade em Belém",
        "prompt_base": "Explique sobre conectividade: operadoras móveis (cobertura, chips pré-pagos), WiFi público (aeroporto, shoppings, hotéis), aplicativos úteis (transporte, delivery, mapas offline), e acesso em ilhas/áreas remotas."
    },
    {
        "topic": "Idioma: Expressões Locais, Gírias e Sotaque Paraense",
        "prompt_base": "Ensine o vocabulário local essencial: 'maninho/mana' (tratamento), 'égua' (interjeição), uso de 'tu' em vez de 'você', 'bora', 'ripa', 'azuou', 'açaí de vinho/médio/fino', 'eraveira', 'regatão'. Explique o sotaque paraense e diferenças de pronúncia."
    },
    
    # ========== COMPRAS E ARTESANATO ==========
    {
        "topic": "Artesanato Local: O Que Comprar em Belém",
        "prompt_base": "Detalhe os melhores souvenirs: cerâmica marajoara, cuias pintadas, biojoias (sementes de açaí), redes, bordados, cestaria indígena, esculturas em madeira. Explique a autenticidade, onde comprar (Ver-o-Peso, Estação das Docas, Icoaraci) e faixas de preço."
    },
    {
        "topic": "Produtos Regionais: Alimentos e Cosméticos para Levar",
        "prompt_base": "Liste produtos típicos para levar: tucupi, jambu desidratado, castanhas, chocolate artesanal, cachaças regionais, óleos vegetais (andiroba, copaíba), cosméticos amazônicos. Indique lojas especializadas e dicas de transporte (líquidos em bagagem)."
    },
    {
        "topic": "Shoppings e Comércio Moderno em Belém",
        "prompt_base": "Descreva os principais shoppings: Pátio Belém, Boulevard, Castanheira, Parque Shopping. Compare preços (nacional vs. local), marcas disponíveis, praças de alimentação, cinemas, e serviços (câmbio, bagagem)."
    },
    {
        "topic": "Feira de Artesanato Icoaraci e Cerâmica Marajoara",
        "prompt_base": "Explique em detalhes o bairro de Icoaraci como polo ceramista: história da cerâmica marajoara, ateliês visitáveis, técnicas de produção, padrões indígenas, como chegar, e diferença entre peças turísticas e artesanais autênticas."
    },
    
    # ========== HOSPEDAGEM ==========
    {
        "topic": "Onde Se Hospedar: Melhores Bairros e Regiões",
        "prompt_base": "Analise as melhores áreas para hospedagem: Nazaré/Batista Campos (próximo a tudo, seguro), Umarizal (residencial), Cidade Velha (histórico mas cuidado à noite), Marco/Pedreira (hotéis de rede), Outeiro/Mosqueiro (praias). Compare segurança, conveniência e preços."
    },
    {
        "topic": "Tipos de Hospedagem: Hotéis, Pousadas e Airbnb",
        "prompt_base": "Descreva opções de hospedagem: hotéis de luxo (Radisson, Grand Mercure), hotéis médios (Ibis, Soft Inn), pousadas familiares, hostels (opções, perfil), Airbnb (vantagens/desvantagens). Dê faixas de preço e recomendações por perfil de viajante."
    },
    
    # ========== FOTOGRAFIA ==========
    {
        "topic": "Melhores Pontos para Fotografia em Belém",
        "prompt_base": "Liste os melhores locais para fotos: pôr do sol na Estação das Docas, Casa das Onze Janelas, Farol do Mangal das Garças, Ver-o-Peso (cores e movimento), Theatro da Paz, Basílica de Nazaré. Dê dicas de luz, horários e ângulos."
    },
    {
        "topic": "Fotografia de Natureza: Fauna, Flora e Paisagens",
        "prompt_base": "Oriente fotógrafos de natureza: equipamentos recomendados (lentes, tripés), melhores locais (Utinga, Combu, Bosque Rodrigues Alves), como fotografar animais selvagens sem perturbá-los, e dicas para capturar a luz amazônica."
    },
    
    # ========== EVENTOS E FESTIVIDADES ==========
    {
        "topic": "Calendário de Eventos Anuais em Belém (Além do Círio)",
        "prompt_base": "Liste eventos importantes ao longo do ano: Carnabelém (fevereiro), Festival de Ópera (julho/agosto), Feira Pan-Amazônica do Livro (maio), São João Paraense, Semana Farroupilha, Festival de Cinema, eventos culturais no Centur. Inclua datas aproximadas e destaques."
    },
    {
        "topic": "Festividades Juninas em Belém: Arraiais e Quadrilhas",
        "prompt_base": "Descreva como são as festas juninas paraenses: diferenças do Nordeste, comidas típicas (pato, arroz de pato), bebidas (gengibirra, tacaca quente), arraiais famosos, competições de quadrilhas, e onde participar."
    },
    {
        "topic": "Carnaval em Belém: Blocos, Escolas de Samba e Carnabelém",
        "prompt_base": "Explique o carnaval belenense: tradição mais modesta que RJ/Salvador, Carnabelém (evento oficial), blocos de rua, escolas de samba, Carnapauxis (festa LGBTQIA+), e comparação com carnaval tradicional."
    },
    
    # ========== GASTRONOMIA DETALHADA ==========
    {
        "topic": "Gastronomia de Rua: Tacacazeiras e Vendedores Ambulantes",
        "prompt_base": "Detalhe a comida de rua: tacacazeiras (pontos famosos, etiqueta ao comer, preços), açaí das barracas, tapioqueiras, churrasquinho de búfalo, espetinhos de tucunaré, sorvetes de frutas regionais. Dê dicas de higiene e segurança alimentar."
    },
    {
        "topic": "Frutas Amazônicas: Guia Completo de Sabores",
        "prompt_base": "Crie um guia detalhado de frutas: açaí, cupuaçu, bacuri, taperebá, murici, pupunha, tucumã, buriti, graviola, ingá, pajurá, uxi, abiu, cacau. Descreva sabor, textura, como consumir, onde encontrar, e benefícios nutricionais."
    },
    {
        "topic": "Bebidas Regionais: Sucos, Cervejas e Destilados",
        "prompt_base": "Descreva bebidas típicas: sucos de frutas amazônicas (onde provar), cervejarias artesanais (Amazon Beer, outros), cachaças regionais, licores de frutas, gengibirra, vinho de açaí, chicha. Inclua dicas de degustação e locais especializados."
    },
    {
        "topic": "Restaurantes Recomendados por Categoria e Preço",
        "prompt_base": "Organize recomendações de restaurantes: comida típica econômica (Point do Açaí, lanchonetes), média (Lá em Casa, Estação das Docas), alta gastronomia (Remanso do Bosque, Lá em Casa Fine), internacional, vegetariana/vegana. Inclua faixas de preço, localizações e pratos destaque."
    },
    {
        "topic": "Etiqueta e Costumes à Mesa: Como Comer Como um Belenense",
        "prompt_base": "Ensine costumes locais: como pedir açaí ('vinho', 'médio' ou 'fino'), acompanhamentos corretos (farinha, peixe - NUNCA doce), como comer tacacá (na cuia, com colher de pau), uso generoso de pimenta, e horários de refeições típicos."
    },
    
    # ========== ESPORTES E ATIVIDADES ==========
    {
        "topic": "Atividades ao Ar Livre: Trilhas, Canoagem e Ciclismo",
        "prompt_base": "Descreva atividades esportivas: trilhas ecológicas (Utinga, Mosqueiro), stand-up paddle na baía, canoagem em igarapés, ciclismo (ciclovias, grupos), corrida (Parque da Cidade, Utinga), e operadoras de ecoturismo."
    },
    {
        "topic": "Futebol em Belém: Clubes, Estádios e Cultura Esportiva",
        "prompt_base": "Explique a paixão por futebol: principais times (Paysandu, Remo - Re-Pa é o clássico), estádios (Mangueirão, Baenão), como comprar ingressos, segurança em dias de jogo, e experiência de assistir uma partida local."
    },
    
    # ========== RELIGIOSIDADE ==========
    {
        "topic": "Religiões Afro-Brasileiras em Belém: Tambor de Mina",
        "prompt_base": "Explique a presença do Tambor de Mina (religião afro-brasileira paraense), terreiros importantes, a mistura com pajelança indígena, festas de santo, e respeito ao visitar. Compare com umbanda e candomblé."
    },
    {
        "topic": "Igrejas Históricas Além da Basílica",
        "prompt_base": "Descreva outras igrejas importantes: Catedral Metropolitana (Sé), Igreja de Santo Alexandre (barroco), Igreja do Carmo, São João Batista. Inclua estilos arquitetônicos, horários de visitação e missas turísticas."
    },
    
    # ========== ACESSIBILIDADE ==========
    {
        "topic": "Belém Acessível: Turismo para Pessoas com Deficiência",
        "prompt_base": "Avalie acessibilidade: calçadas (problemas comuns), transportes adaptados, atrações acessíveis (Mangal das Garças, museus), hotéis preparados, e desafios específicos (Ver-o-Peso, transporte fluvial). Dê dicas práticas."
    },
    
    # ========== ROTEIROS ESPECÍFICOS ==========
    {
        "topic": "Roteiro Econômico: Belém com Pouco Dinheiro",
        "prompt_base": "Crie um roteiro completo para orçamento limitado: atrações gratuitas (praças, Ver-o-Peso, Mangal em dias grátis), comida barata (açaí de barraca, mercados), transporte público, hospedagem econômica (hostels). Estime custo total."
    },
    {
        "topic": "Roteiro Luxo: Belém Premium",
        "prompt_base": "Elabore um roteiro de luxo: hotéis 5 estrelas, jantares em alta gastronomia, passeios privativos (barco exclusivo para Combu), spa, compras em boutiques, transfer privativo, guias especializados. Estime investimento."
    },
    {
        "topic": "Roteiro para Idosos: Conforto e Segurança",
        "prompt_base": "Planeje roteiro adequado para terceira idade: atrações acessíveis, ritmo tranquilo, evitar caminhadas longas, restaurantes com ar-condicionado, transporte confortável, horários com menos calor, cuidados de saúde."
    },
    {
        "topic": "Belém LGBTQIA+: Espaços e Vida Noturna",
        "prompt_base": "Descreva a cena LGBTQIA+ em Belém: bares e boates (Açougue, outros), eventos (Carnapauxis), locais friendly, nível de aceitação, precauções, e comunidade local."
    }
]


TOPICOS_E_PROMPTS_BELEM = [
    # ========== LITERATURA ==========
    {
        "topic": "Literatura paraense e de Belém do Pará",
        "prompt_base": "Cite obras literárias famosas de Belém do Pará, dê dicas de livros, informe a data das obras, autores famosos, etc"
    },
    # ========== Indígenas ==========
    {
        "topic": "Povos indígenas perto de Belém do Pará",
        "prompt_base": "Cite as principais etnias indígenas próximas a Belém, a Terra Indígena mais acessível, e explique como o turista pode ter contato com essa cultura (Turismo de Base Comunitária, presença urbana, etc)."
    },
    # ========== GASTRONOMIA: PREÇOS ESPECÍFICOS ==========
    {
        "topic": "Preços de Pratos Típicos - Comida de Rua",
        "prompt_base": "Detalhe os preços em 2024/2025 de comidas de rua em Belém: tacacá (cuia individual), açaí na tigela (tamanhos P/M/G), tapioca recheada, churrasquinho de tucunaré, espetinhos, sorvetes de frutas regionais, sucos naturais. Indique onde encontrar (Praça da República, Ver-o-Peso, praias) e se aceitam cartão ou só dinheiro."
    },
    {
        "topic": "Preços de Restaurantes Típicos - Refeições Completas",
        "prompt_base": "Forneça faixas de preço de refeições completas: pato no tucupi (prato individual), maniçoba (porção), caldeirada de peixe (1-2 pessoas), caranguejo toc-toc (kg), tambaqui assado. Diferencie preços entre restaurantes populares (Lá em Casa, Point do Açaí), médios (Estação das Docas) e sofisticados (Remanso do Bosque). Inclua couvert, bebidas e sobremesa típica."
    },
    {
        "topic": "Preços de Café da Manhã Regional",
        "prompt_base": "Detalhe quanto custa um café da manhã típico paraense: açaí com peixe frito e farinha, tapioca com diversos recheios, café preto, sucos. Compare preços no Ver-o-Peso (barraquinhas), Mercado de São Brás, padarias de bairro e hotéis. Indique horários de funcionamento e quantidade servida."
    },
    {
        "topic": "Preços de Bebidas - Cervejas, Sucos e Destilados",
        "prompt_base": "Liste preços de bebidas: cerveja comum (bar/restaurante/mercado), Amazon Beer (cervejaria artesanal), sucos de frutas regionais (copo 300ml, 500ml, jarra), licores amazônicos, cachaças artesanais, água de coco. Indique diferença de preço entre bares turísticos e locais."
    },
    
    # ========== TRANSPORTE: PREÇOS E LOGÍSTICA ==========
    {
        "topic": "Preços e Logística - Aeroporto para Centro",
        "prompt_base": "Forneça informações detalhadas sobre transporte do Aeroporto Internacional de Belém para hotéis no centro: Uber/99 (preço médio, tempo, pico/normal), táxi cooperativa (tarifa fixa se houver), ônibus (linhas, preço, tempo, onde pegar/descer, bagagem). Indique qual é mais seguro/confortável para turistas chegando pela primeira vez."
    },
    {
        "topic": "Preços de Transporte Urbano - Diário Completo",
        "prompt_base": "Calcule quanto um turista gasta em transporte por dia em Belém: corridas de Uber entre principais pontos turísticos (Ver-o-Peso ↔ Mangal das Garças ↔ Estação das Docas ↔ Theatro da Paz), ônibus urbano (passagem, cartão Passa Fácil, onde comprar), táxi (bandeirada, km rodado). Compare custo de usar Uber o dia todo vs transporte público."
    },
    {
        "topic": "Preços de Transporte Fluvial",
        "prompt_base": "Detalhe custos de transporte aquático: barco para Ilha do Combu (coletivo e privativo, por pessoa e para grupos), Mosqueiro (ônibus via rodovia é mais comum, mas explique opções de barco se houver), travessias para Outeiro, 'popopôs' para ilhas próximas. Inclua frequência, duração e dicas de segurança."
    },
    {
        "topic": "Preços de Passeios e Tours Guiados",
        "prompt_base": "Liste preços de tours oferecidos por agências: city tour histórico (meio dia/dia inteiro), tour gastronômico pelo Ver-o-Peso, passeio de barco na baía com almoço, visita guiada à Ilha do Combu com chocolate, tour de birdwatching. Indique o que está incluso (transporte, alimentação, guia, ingressos) e quantas horas dura cada passeio."
    },
    
    # ========== HOSPEDAGEM: FAIXAS DE PREÇO ==========
    {
        "topic": "Preços de Hospedagem - Todas as Categorias",
        "prompt_base": "Organize hotéis e pousadas por faixa de preço (diária para casal em quarto duplo): econômica/hostels (R$ 50-100), média (R$ 100-250), conforto (R$ 250-400), luxo (R$ 400+). Para cada categoria, indique 2-3 exemplos, bairros recomendados (Nazaré, Batista Campos, Umarizal), o que está incluso (café, wifi, ar-condicionado, piscina) e proximidade de pontos turísticos."
    },
    {
        "topic": "Custo-Benefício Hospedagem - Onde Vale a Pena",
        "prompt_base": "Compare custo x benefício de se hospedar em diferentes áreas: centro histórico (mais barato, barulhento, perto de tudo), Nazaré/Batista Campos (médio, seguro, próximo de restaurantes), bairros afastados (mais barato, precisa de transporte). Calcule economia de hospedagem barata vs gasto extra em transporte. Dê recomendação por perfil de viajante."
    },
    {
        "topic": "Hospedagem Alternativa - Airbnb e Pousadas Familiares",
        "prompt_base": "Explique opções além de hotéis: Airbnb (faixa de preço, bairros recomendados, cuidados), pousadas familiares (experiência local, preços), albergues/hostels (preços de cama compartilhada vs quarto privado, ambientes). Compare vantagens/desvantagens: cozinha própria para economizar, interação com locais, flexibilidade vs serviços de hotel."
    },
    
    # ========== INGRESSOS E ATRAÇÕES: PREÇOS ==========
    {
        "topic": "Preços de Ingressos - Atrações Principais",
        "prompt_base": "Liste preços atualizados de ingressos: Mangal das Garças (inteira/meia, dias gratuitos), Bosque Rodrigues Alves, Museu Emílio Goeldi (zoo e parque), Theatro da Paz (visita guiada vs espetáculos), Parque do Utinga (se houver cobrança), Casa das Onze Janelas e museus do Complexo Feliz Lusitânia (geralmente gratuitos, confirme). Indique descontos para estudantes, idosos e crianças."
    },
    {
        "topic": "Atrações Gratuitas em Belém",
        "prompt_base": "Compile lista completa de atrações que não custam nada: Ver-o-Peso (mercado em si), Forte do Castelo, praças (República, Batista Campos), igrejas (Basílica de Nazaré, Sé), Estação das Docas (passear, sem consumir), orla da baía, Mercado de São Brás (novo prédio), parques públicos. Monte roteiro de 1 dia gastando zero em ingressos."
    },
    {
        "topic": "Combo de Ingressos e Passes - Vale a Pena?",
        "prompt_base": "Investigue se existem passes turísticos ou combos: entrada para múltiplos museus, cartão de transporte turístico, pacotes de agências que incluem várias atrações. Compare preço de comprar individualmente vs pacotes. Se não houver passes oficiais, sugira forma de otimizar gastos (dias gratuitos, meias-entradas)."
    },
    
    # ========== COMPRAS: PREÇOS DE SOUVENIRS ==========
    {
        "topic": "Preços de Artesanato e Souvenirs",
        "prompt_base": "Detalhe faixas de preço no Ver-o-Peso e feiras: cerâmica marajoara (pequena/média/grande), cuias pintadas, biojoias (brincos, colares, pulseiras), redes de dormir (tamanhos), camisetas, ímãs, miniaturas. Ensine a negociar respeitosamente e identifique preços justos vs turísticos. Compare preços Ver-o-Peso vs Estação das Docas vs Icoaraci."
    },
    {
        "topic": "Preços de Produtos Regionais para Levar",
        "prompt_base": "Liste preços de produtos comestíveis: tucupi engarrafado (litro), jambu desidratado (pacote), castanhas do Pará (100g, 500g, 1kg), chocolate artesanal da Ilha do Combu (barras), farinha de tapioca, açúcar de pupunha, licores. Indique onde comprar (Ver-o-Peso, Mercado de São Brás, lojas especializadas) e cuidados com transporte (líquidos em bagagem)."
    },
    
    # ========== ORÇAMENTOS DIÁRIOS ==========
    {
        "topic": "Orçamento Diário - Mochileiro Econômico (R$ 50-80/dia)",
        "prompt_base": "Monte orçamento ultra-econômico detalhado: hostel/cama compartilhada (R$ 30-40), café da manhã incluso ou açaí barato (R$ 8), almoço econômico em mercados (R$ 15), tacacá de tarde (R$ 10), transporte ônibus (R$ 8), atrações gratuitas, água/lanches (R$ 5). Dê dicas de economia: cozinhar no hostel, apps de desconto, dias gratuitos de museus."
    },
    {
        "topic": "Orçamento Diário - Viajante Médio (R$ 150-250/dia)",
        "prompt_base": "Crie orçamento balanceado: hotel 2-3 estrelas (R$ 80-120 da diária dividido por dia), café no hotel, almoço em restaurante típico (R$ 40-60), tacacá e lanche tarde (R$ 15), jantar médio (R$ 50), Uber entre pontos (R$ 30-40), ingressos de atrações (R$ 10-20), compras/extras (R$ 20). Total realista para turismo confortável sem luxo."
    },
    {
        "topic": "Orçamento Diário - Viajante Conforto/Luxo (R$ 400-600/dia)",
        "prompt_base": "Detalhe orçamento premium: hotel 4-5 estrelas com café (R$ 200-300 da diária), almoço em restaurante renomado (R$ 100-150), jantar alta gastronomia (R$ 150-250), transporte privado/Uber confortável (R$ 80), tours guiados privativos (R$ 100-200), compras em boutiques (R$ 100), drinks e sobremesas (R$ 50). Inclua experiências exclusivas como jantar na Ilha do Combu com transporte privado."
    },
    {
        "topic": "Orçamento Semanal - 7 Dias em Belém (Médio)",
        "prompt_base": "Calcule orçamento completo para 1 semana (casal): hospedagem 6 noites (R$ 600-900 total), alimentação diária (R$ 150-200/casal = R$ 1050-1400), transporte urbano (R$ 200-300), passeios e ingressos (R$ 200-300), compras e souvenirs (R$ 200-300), reserva emergência (R$ 200). Total: R$ 2.450-3.400. Inclua variação para alta/baixa temporada."
    },
    
    # ========== COMPARAÇÕES E ECONOMIA ==========
    {
        "topic": "Quanto Economizar - Alta vs Baixa Temporada",
        "prompt_base": "Compare custos entre períodos: alta temporada (Círio de Nazaré em outubro, julho férias, janeiro), baixa temporada (março-maio, agosto-setembro). Mostre diferença percentual em hotéis (podem triplicar no Círio), restaurantes (pouca variação), transporte (demanda maior = Uber mais caro), disponibilidade. Dê dica: se flexível, evite outubro e economize 40-60% em hospedagem."
    },
    {
        "topic": "Comer Bem Gastando Pouco - Estratégias",
        "prompt_base": "Ensine a economizar em alimentação sem perder qualidade: café da manhã farto no hotel/hostel, almoço executivo (R$ 20-30 com buffet), tacacá de tarde em vez de lanche caro, jantar em mercados (Ver-o-Peso até 18h, São Brás), comprar frutas/água em supermercado vs barraquinhas turísticas. Calcule economia: turista gastando em restaurantes (R$ 150/dia) vs estratégico (R$ 60/dia)."
    },
    {
        "topic": "Vale a Pena Contratar Guia ou Fazer por Conta?",
        "prompt_base": "Compare custos e benefícios: tour guiado (R$ 150-300/pessoa com transporte, guia, às vezes almoço) vs por conta (transporte R$ 40, ingressos R$ 20, sem contexto histórico). Quando guia vale a pena: Feliz Lusitânia (contexto histórico rico), Ver-o-Peso (identificar produtos, evitar ciladas), Ilha do Combu (guia nativo mostra flora/fauna). Quando não precisa: Mangal das Garças (auto-explicativo), Estação das Docas (só passear)."
    },
    
    # ========== SITUAÇÕES ESPECÍFICAS ==========
    {
        "topic": "Orçamento para Família (2 adultos + 2 crianças)",
        "prompt_base": "Calcule orçamento familiar: apartamento/quarto família (R$ 200-300/noite), alimentação (crianças comem menos, R$ 200-250/dia para 4), transporte Uber (mais prático com crianças, R$ 50-70/dia), atrações kid-friendly (Mangal, Bosque, Mosqueiro - R$ 40-60 total), lanches extras kids (R$ 30). Total diário: R$ 400-550. Dicas: hotéis com café incluso, praias (diversão gratuita), crianças até 5 anos geralmente não pagam ingresso."
    },
    {
        "topic": "Orçamento para Idosos - Conforto e Acessibilidade",
        "prompt_base": "Monte orçamento priorizando conforto: hotel com elevador e ar-condicionado (R$ 150-250), restaurantes com ambiente climatizado (R$ 80-100/pessoa dia), transporte exclusivo Uber (evitar ônibus, R$ 60-80/dia), ingressos com desconto para +60 anos (50% off em alguns lugares), ritmo tranquilo (menos atrações, mais descanso = menos gasto). Total: R$ 300-450/dia. Destaque economia em meias-entradas."
    },
    {
        "topic": "Quanto Levar em Dinheiro vs Cartão",
        "prompt_base": "Oriente sobre forma de pagamento: Uber/hotéis/restaurantes médios (cartão ok), Ver-o-Peso/tacacazeiras/barcos/artesanato (DINHEIRO obrigatório), mercados/shoppings (ambos). Sugira ter sempre R$ 100-200 em espécie para emergências. Informe sobre caixas eletrônicos (bancos, shoppings), taxas de saque, casas de câmbio para estrangeiros. Alerta: evitar sacar em ATMs de rua à noite."
    },
    {
        "topic": "Custos Ocultos e Extras Inesperados",
        "prompt_base": "Alerte sobre gastos que turistas esquecem de considerar: água mineral constante (calor intenso, R$ 5-10/dia), protetor solar/repelente (R$ 30-50 se comprar em Belém), remédios básicos (farmácia), gorjetas (não obrigatório mas apreciado, 10%), táxi do barco na Ilha do Combu (guia local cobra extra), estacionamento se alugar carro. Adicione 15-20% ao orçamento previsto para imprevistos."
    },
    
    # ========== ANÁLISE DE VALOR ==========
    {
        "topic": "Melhor Custo-Benefício - O Que Realmente Vale a Pena",
        "prompt_base": "Analise ROI (retorno sobre investimento) de experiências: Vale MUITO a pena - Ilha do Combu (R$ 50-100, experiência única), tacacá autêntico (R$ 10, essencial), Ver-o-Peso de manhã cedo (grátis, inesquecível). Vale a pena - Mangal das Garças (R$ 5, bonito), Remanso do Bosque se gosta de gastronomia (R$ 200, alta qualidade). Questionável - tours muito caros que você faz sozinho fácil, restaurantes turísticos sem diferencial."
    },
    {
        "topic": "Onde NÃO Vale a Pena Economizar",
        "prompt_base": "Identifique onde investir mais vale a pena: hospedagem em área segura (diferença de R$ 30/dia evita problemas), Uber à noite (segurança), refeição especial em restaurante renomado (1x na viagem, memória), guia na Ilha do Combu (conhecimento local inestimável). Onde economizar não prejudica: almoços simples, transporte diurno de ônibus, atrações gratuitas são tão boas quanto pagas."
    },
    
    # ========== PRATICIDADE EXTREMA ==========
    {
        "topic": "Checklist de Custos - Planejamento Pré-Viagem",
        "prompt_base": "Crie checklist completo para turista calcular orçamento antes de viajar: passagens aéreas/rodoviárias (pesquisar com antecedência), hospedagem X noites, alimentação X dias, transporte local estimado, ingressos de atrações que pretende visitar, compras previstas (souvenirs/produtos), seguro viagem (se aplicável), reserva de emergência 20%. Forneça template: 'Para 5 dias em Belém, orçamento médio: R$ 1.500-2.000/pessoa'."
    },
    {
        "topic": "Apps e Ferramentas para Economizar em Belém",
        "prompt_base": "Liste apps úteis: Uber/99 (transporte), iFood/Rappi (delivery com cupons), Mubadala (possível app de turismo local), Google Maps (transporte público), Booking/Airbnb (hospedagem com cancelamento grátis para comparar preços). Dica: grupos de Facebook sobre Belém têm dicas de promoções, eventos gratuitos e alertas de segurança atualizados."
    },
    {
        "topic": "Perguntas Frequentes sobre Custos",
        "prompt_base": "Responda FAQ de custos: 'Belém é cara?' (comparada a outras capitais, é média-barata), 'Quanto levar para 3 dias?' (R$ 500-800 econômico, R$ 1.200-1.800 conforto por pessoa sem passagens/hotel), 'Aceita dólar/euro?' (não, só real, casas de câmbio no aeroporto/centro), 'Posso negociar preços?' (artesanato sim respeitosamente, restaurantes/hotéis não), 'Tem taxa turística?' (alguns hotéis cobram taxa de turismo, R$ 3-5/dia)."
    }
]


# ==============================================================================
# CLASSES DE ERRO
# ==============================================================================

class QuotaExceededError(Exception):
    """Exceção customizada para limites de API."""
    pass

# ==============================================================================
# FUNÇÃO DE GERAÇÃO COM GEMINI (Sem RAG) - (A mesma que foi ajustada)
# ==============================================================================

def generate_ina_from_prompt(
    prompt_tema_generico: str,
    topic: str,
    client: Any,
    api_key_index: int,
    model_name: str,
    chunk_index: int
) -> List[Dict[str, str]]:
    
    # Esta é a função que faz a chamada real ao Gemini, mantendo
    # a lógica de variação de sotaque, tamanho e formato JSON.
    
    if not client:
        return []

    response_len = 200
    input_len = 0

    # Variação para resposta LONGAS e input preenchido a cada 7 chunks
    if chunk_index >= 128:
        response_len = 400
        input_len = 600

    system_prompt = f"""Você é um especialista em criar dados de treinamento para modelos de linguagem no formato (Instruction, Input, Response).
Sua tarefa é analisar o conteúdo fornecido sobre {topic} e CRIAR entre 5 a {MAX_PAIRS_PER_CHUNK_CALL} pares de instrução-input-resposta para treinar um modelo de guia turístico de Belém do Pará autônomo.

REGRAS IMPORTANTES:

1️ O conteúdo factual das respostas deve ser baseado EXCLUSIVAMENTE nas informações do 'Conteúdo de Referência' que tu vais CRIAR a partir da tua própria base de conhecimento.
2️ A chave "instruction":
    - Deve ser escrita em português brasileiro padrão.
    - Deve ser uma pergunta ou comando claro sobre o que o usuário quer saber.
    - **Nunca use o pronome 'tu' nem sotaque paraense na chave 'instruction'.**
3 A chave "input" deve ter no máximo {input_len} caracteres'.
4 A chave "response":
    - Deve usar o vocabulário típico de Belém/Pará, com expressões como:
     "égua", "pai d’égua", "mano", "di rocha" ,"Maninho", "Pavulagem", "te acoca", "Te arreda", "Eras de ti", "Só te digo vai!", "Nem te bate", etc.
    - Use "tu" ao invés de "você".
    - Linguagem simples, alegre e acolhedora, sem tom acadêmico.
    - Pode dar dicas de segurança, horários, restrições, melhores épocas, etc.
    - Se possível, inclua mini roteiros práticos por Belém e redondezas.
    - Deve ter mais de {response_len} caracteres
    - Deve ter no máximo 1400 caracteres
5 Contexto:
    - Sempre que possível, contextualizar com Belém, Pará ou regiões próximas.
6 Estilo proibido:
    - Não revelar que está gerando dados de treinamento ou que é um guia turístico.
    - Não usar linguagem técnica ou acadêmica.

Formato de saída esperado (3 colunas):
[
    {{
       "instruction": "Comando ou pergunta clara sobre o contexto.",
       "input": "Contexto da pergunta",
       "response": "Resposta factual e detalhada extraída da tua base de conhecimento."
    }}
]"""
    
    user_prompt = f"""
Conteúdo de Referência sobre {topic}:
{prompt_tema_generico}

Utilize o conteúdo acima como base e a tua própria base de conhecimento para expandir, e Gere entre 3 e {MAX_PAIRS_PER_CHUNK_CALL} pares de instrução-resposta sobre {topic} no formato JSON.
"""

    try:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.7,
            top_p=0.9,
            max_output_tokens=30000,
            response_mime_type="application/json"
        )

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=config
        )

        if response.text:
            try:
                text = response.text.strip()
                match = re.search(r'\[.*\]', text, re.DOTALL)

                if not match:
                    raise json.JSONDecodeError("Estrutura JSON de array não encontrada.", text, 0)

                json_string_clean = match.group(0)
                json_response = json.loads(json_string_clean)

                if isinstance(json_response, list):
                    valid_pairs = []
                    for item in json_response:
                        if isinstance(item, dict) and 'instruction' in item and 'response' in item:
                             final_input = item.get('input', '').strip()
                             if input_len == 0 or not final_input:
                                 final_input = "Implícito (Contexto Belém/PA)"

                             valid_pairs.append({
                                 'instruction': item.get('instruction', '').strip(),
                                 'input': final_input,
                                 'response': item.get('response', '').strip()
                             })
                    return valid_pairs
                return []

            except json.JSONDecodeError as e:
                print(f"❌ Erro ao decodificar JSON: {e}")
                return []
        return []

    except APIError as e:
        error_str = str(e).lower()
        if "quota" in error_str or "rate limit" in error_str or "valid" in error_str:
            raise QuotaExceededError(f"Cota limite da chave {api_key_index} atingida.")
        elif "try again" in error_str or "internal" in error_str or "overloaded" in error_str:
            time.sleep(10)
            return []
        else:
            print(f"❌ Erro fatal na API: {e}")
            return []
    except Exception as e:
        print(f"❌ Erro inesperado na chamada da API: {e}")
        return []

# ==============================================================================
# EXECUÇÃO PRINCIPAL (MAIN)
# ==============================================================================

def initialize_gemini_client(api_key: str):
    """Inicializa o cliente Gemini com uma chave de API específica."""
    if not GENAI_AVAILABLE: return None
    try:
        os.environ['GEMINI_API_KEY'] = api_key
        client = genai.Client()
        return client
    except Exception as e:
        print(f"❌ Erro ao inicializar cliente Gemini: {e}")
        return None

def main():
    global CURRENT_GEMINI_API_KEY_INDEX

    print("🚀 Iniciando geração de dataset sobre Belém do Pará (Sem RAG).")
    print("=" * 60)

    # =====================================================
    # 1. Verificação das chaves da API
    # =====================================================
    if 'SUA_CHAVE' in GEMINI_API[0]:
        print("❌ ATENÇÃO: Por favor, preencha a lista 'GEMINI_API' com suas chaves reais.")
        return

    # =====================================================
    # 2. Inicialização do cliente Gemini
    # =====================================================
    print(f"🔑 Tentando chave inicial (Índice: {CURRENT_GEMINI_API_KEY_INDEX})")
    client = initialize_gemini_client(GEMINI_API[CURRENT_GEMINI_API_KEY_INDEX])
    if not client:
        print("\n❌ FALHA CRÍTICA: Não foi possível inicializar o cliente Gemini.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # =====================================================
    # 3. Inicialização das variáveis de controle
    # =====================================================
    all_generated_data = []
    total_pairs_generated = 0
    topic_index = 0
    current_topic_data = TOPICOS_E_PROMPTS_BELEM[topic_index]
    last_topic=""
    pairs_round=0
    # =====================================================
    # 4. Loop principal com tratamento de erros
    # =====================================================
    try:
        while total_pairs_generated < TOTAL_PAIRS_GOAL:

            topic = current_topic_data["topic"]
            prompt_base = current_topic_data["prompt_base"]
            
            attempts = 0
            max_attempts = 3
            ina_pairs = None
            
            if last_topic!=topic:
                last_topic=topic
                pairs_round=0
            
            while attempts < max_attempts:
                attempts += 1
                try:
                    ina_pairs = generate_ina_from_prompt(
                        prompt_tema_generico=prompt_base,
                        topic=topic,
                        client=client,
                        api_key_index=CURRENT_GEMINI_API_KEY_INDEX,
                        model_name=MODEL_NAME,
                        chunk_index=pairs_round
                    )

                    if ina_pairs:
                        num_new_pairs = len(ina_pairs)

                        for pair in ina_pairs:
                            pair['chunk_index'] = f"seq_{total_pairs_generated}"
                            pair['topic'] = topic
                            pair['source_url'] = "Gemini"
                            all_generated_data.append(pair)
                            total_pairs_generated += 1
                            pairs_round += 1
                        print(f"✅ Gerado: {num_new_pairs} pares. Total: {total_pairs_generated}/{TOTAL_PAIRS_GOAL} | Tópico: {topic[:30]}...")
                        time.sleep(6.5)
                        break

                    print("⚠️ Falha ao gerar JSON (vazio ou inválido). Tentando novamente em 3s...")
                    time.sleep(3)

                except QuotaExceededError:
                    print(f"\n🛑 Chave {CURRENT_GEMINI_API_KEY_INDEX} atingiu o limite. Tentando a próxima...")
                    CURRENT_GEMINI_API_KEY_INDEX += 1

                    if CURRENT_GEMINI_API_KEY_INDEX >= len(GEMINI_API):
                        raise StopIteration("Todas as chaves da API esgotadas. Salvando progresso.")

                    client = initialize_gemini_client(GEMINI_API[CURRENT_GEMINI_API_KEY_INDEX])
                    print(f"🔑 Trocando para a chave {CURRENT_GEMINI_API_KEY_INDEX}...")

                    if not client:
                        raise StopIteration(f"Falha ao inicializar com a chave {CURRENT_GEMINI_API_KEY_INDEX}. Salvando progresso.")

                    attempts = 0  # Reseta as tentativas após trocar de chave

                except Exception as e:
                    print(f"❌ Erro durante a geração (não-quota): {e}. Pulando este 'chunk'.")
                    break

            if attempts >= max_attempts and not ina_pairs:
                print(f"❌ Falha persistente na geração para o tópico '{topic}'. Prosseguindo...")

            # Troca de tópico a cada X pares gerados
            if total_pairs_generated > 0 and (total_pairs_generated // CHUNK_SWITCH_TOPIC) > topic_index:
                topic_index = (topic_index + 1) % len(TOPICOS_E_PROMPTS_BELEM)
                current_topic_data = TOPICOS_E_PROMPTS_BELEM[topic_index]
                print("\n" + "=" * 50)
                print(f"🔄 TROCA DE TÓPICO! Próximo Tópico: **{current_topic_data['topic']}**")
                print("=" * 50 + "\n")

    # =====================================================
    # 5. Tratamento de interrupção e erros
    # =====================================================
    except StopIteration as e:
        print(f"\n\n🛑 PROCESSO INTERROMPIDO: {e}")

        if all_generated_data:
            partial_file = os.path.join(OUTPUT_DIR, f"belem_dataset_partial_{total_pairs_generated}.json")
            with open(partial_file, 'w', encoding='utf-8') as f:
                json.dump(all_generated_data, f, ensure_ascii=False, indent=2)
            print(f"⚠️ DADOS INCOMPLETOS SALVOS: {partial_file}")

    except Exception as e:
        print(f"\n\n❌ ERRO INESPERADO no loop principal: {e}")

        if all_generated_data:
            partial_file = os.path.join(OUTPUT_DIR, f"belem_dataset_partial_{total_pairs_generated}.json")
            with open(partial_file, 'w', encoding='utf-8') as f:
                json.dump(all_generated_data, f, ensure_ascii=False, indent=2)
            print(f"⚠️ Salvamento de contingência realizado: {partial_file}")

    # =====================================================
    # 6. Salvamento final
    # =====================================================
    finally:
        if all_generated_data:
            filename = os.path.join(OUTPUT_DIR, f"belem_dataset_{total_pairs_generated}.json")
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(all_generated_data, f, ensure_ascii=False, indent=2)

            print(f"\n{'=' * 60}")
            print("🏁 FIM DO PROCESSO")
            print(f"Total de pares I&A gerados e salvos: {total_pairs_generated}")
            print(f"💾 Arquivo salvo: {filename}")
            print("=" * 60)
        else:
            print("\n❌ Nenhum dado gerado para salvar.")

if __name__ == "__main__":
    main()