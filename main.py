import nltk
import spacy
import re
import gradio as gr
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util
import torch
from collections import Counter


# Teste gata

# ↓↓↓ Inicialização ↓↓↓
nltk.download('punkt')
nltk.download('stopwords')
stopwords_pt = stopwords.words('portuguese')
nlp = spacy.load('pt_core_news_sm')
modelo = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# ↓↓↓ Leitura do texto ↓↓↓
with open("o_guarani.txt", "r", encoding="utf-8") as f:
    texto = f.read()

# ↓↓↓ Pré-processamento ↓↓↓
def preprocessar(texto):
    texto = re.sub(r'\s+', ' ', texto)
    doc = nlp(texto)
    return [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]

sentencas = preprocessar(texto)

# ↓↓↓ Blocos contextuais ↓↓↓
blocos_contextuais = []
for i in range(len(sentencas) - 2):
    bloco = " ".join(sentencas[i:i+3])
    blocos_contextuais.append(bloco)

# ↓↓↓ Personagens e quadrantes ↓↓↓
personagens = ["Peri", "Cecília", "Dom Antônio", "Álvaro", "Loredano", "Isabel"]
quadrantes = {nome: [] for nome in personagens}

for sent in sentencas:
    for personagem in personagens:
        if personagem in sent:
            quadrantes[personagem].append(sent)

# ↓↓↓ Resumo automático por personagem ↓↓↓
def extrair_resumo(textos):
    verbos, adjetivos = [], []
    for t in textos:
        doc = nlp(t)
        verbos += [token.lemma_ for token in doc if token.pos_ == "VERB"]
        adjetivos += [token.lemma_ for token in doc if token.pos_ == "ADJ"]

    resumo = ""
    verbos_freq = Counter(verbos).most_common(5)
    adjetivos_freq = Counter(adjetivos).most_common(5)

    if verbos_freq:
        resumo += "Verbos principais: " + ", ".join(v[0] for v in verbos_freq) + ". "
    if adjetivos_freq:
        resumo += "Adjetivos principais: " + ", ".join(a[0] for a in adjetivos_freq) + "."
    return resumo.strip()

resumos_personagens = {nome: extrair_resumo(quadrantes[nome]) for nome in personagens}

# ↓↓↓ Funções de apoio ↓↓↓
def identificar_personagens(pergunta):
    return [nome for nome in personagens if nome.lower() in pergunta.lower()]

def extrair_sentencas_relacionadas(personagens):
    conjuntas = [s for s in blocos_contextuais if all(p in s for p in personagens)]
    if conjuntas:
        return conjuntas
    blocos = []
    for nome in personagens:
        blocos.extend([b for b in blocos_contextuais if nome in b])
    return list(set(blocos))

# ↓↓↓ Geração de respostas com expansão semântica ↓↓↓
def responder_opcoes(pergunta, top_n=3):
    personagens_encontrados = identificar_personagens(pergunta)
    subconjunto = extrair_sentencas_relacionadas(personagens_encontrados) if personagens_encontrados else blocos_contextuais

    # Expansão silenciosa da pergunta com resumo do personagem
    pergunta_expandida = pergunta
    for nome in personagens_encontrados:
        resumo = resumos_personagens.get(nome)
        if resumo:
            pergunta_expandida += ". " + resumo

    embeddings_sub = modelo.encode(subconjunto, convert_to_tensor=True)
    pergunta_embedding = modelo.encode(pergunta_expandida, convert_to_tensor=True)

    scores = util.pytorch_cos_sim(pergunta_embedding, embeddings_sub)
    indices_top = scores.argsort(descending=True)[0][:top_n]

    respostas = []
    for i in indices_top:
        score = float(scores[0][i])
        respostas.append(f"[Score {score:.3f}] {subconjunto[i]}")
    return respostas

# ↓↓↓ Interface com escolha de resposta ↓↓↓
def mostrar_escolha(resposta_escolhida):
    return f"✅ Resposta selecionada:\n\n{resposta_escolhida}"

with gr.Blocks() as demo:
    gr.Markdown("## 🤖 Chatbot O Guarani - Selecione a Melhor Resposta")
    
    pergunta_input = gr.Textbox(label="Digite sua pergunta sobre a obra")
    botao_perguntar = gr.Button("Buscar Respostas")
    
    opcoes_output = gr.Radio(choices=[], label="Escolha a resposta mais adequada")
    botao_confirmar = gr.Button("Confirmar Resposta")
    resposta_final = gr.Textbox(label="Resposta Final", interactive=False)

    def atualizar_respostas(pergunta):
        respostas = responder_opcoes(pergunta)
        return gr.update(choices=respostas, value=None)

    botao_perguntar.click(atualizar_respostas, inputs=pergunta_input, outputs=opcoes_output)
    botao_confirmar.click(mostrar_escolha, inputs=opcoes_output, outputs=resposta_final)

demo.launch(share=True)
