# VentiRE — Copilote RAG pour la réglementation ventilation en France

> Système de Retrieval-Augmented Generation 100% local permettant d'interroger en langage naturel
> six documents réglementaires du secteur du bâtiment français — RE2020, arrêtés ventilation
> résidentiel et ERP, réglementation qualité de l'air intérieur.

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-green?style=flat-square)
![Mistral](https://img.shields.io/badge/Mistral-local%20via%20Ollama-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-interface-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## Contexte et motivation

Les professionnels du bâtiment — bureaux d'études thermiques, bureaux de contrôle, promoteurs —
passent un temps considérable à chercher la bonne obligation dans des centaines de pages
de réglementation technique. VentiRE répond à ce problème en permettant de poser une question
en langage naturel et d'obtenir une réponse sourcée, précise et vérifiable.

**Ce que VentiRE fait que la plupart des chatbots ne font pas :**
- Il discrimine automatiquement le texte applicable selon le contexte (logement neuf / existant / ERP)
- Il cite ses sources avec le nom du document et le score de pertinence
- Il sait dire qu'il ne sait pas, sans halluciner une référence inventée
- Il fonctionne entièrement en local — aucune donnée envoyée à un service cloud

---

## Pipeline

```
PDF
 │
 ▼
[Étape 1] pymupdf4llm → Markdown structuré (100% local, open source)
 │
 ▼
[Étape 2] Indexation hybride
          ├── MarkdownNodeParser (découpage par titres #, ##, ###)
          ├── SentenceSplitter fallback (si Markdown plat)
          ├── Filtre anti micro-chunks (< 100 caractères)
          ├── Métadonnées de classification (segment, année, doc_type)
          └── FastEmbed MiniLM Multilingue → VectorStoreIndex (local)
 │
 ▼
[Étape 3] Retrieval hybride
          ├── Dense search (vectoriel, top-k=10)
          ├── BM25 sparse search (top-k=10)
          └── QueryFusionRetriever RRF (Reciprocal Rank Fusion)
 │
 ▼
[Étape 4] Reranking Cohere (rerank-multilingual-v3.0, top_n=3)
          └── SimilarityPostprocessor (filtre seuil 0.05)
 │
 ▼
[Étape 5] Mistral local via Ollama (temperature=0.1)
          └── Prompt d'arbitrage multi-segments
 │
 ▼
[Étape 6] Interface Streamlit + Export PDF de session (fpdf2)
```

---

## Stack technique

| Composant | Outil | Rôle |
|---|---|---|
| Parsing PDF | `pymupdf4llm` | PDF → Markdown structuré, 100% local |
| Embedding | `FastEmbed MiniLM-L12-v2 (multilingual)` | Vecteurs multilingues (corrige le bug anglais initial) |
| Index vectoriel | `LlamaIndex VectorStoreIndex` | Stockage et recherche dense |
| Recherche sparse | `BM25Retriever` | Recherche par termes exacts (vocabulaire réglementaire) |
| Reranking | `Cohere rerank-multilingual-v3.0` | Reclassement sémantique cross-encoder |
| LLM local | `Mistral 7B via Ollama` | Génération de réponses sourcées |
| Interface | `Streamlit` | Chat avec exposition des sources |
| Export | `fpdf2` | Rapport PDF de session multi-échanges |

---

## Corpus documentaire

| Document | Segment | Couverture |
|---|---|---|
| Guide RE2020 | Résidentiel neuf | Indicateurs Bbio, Cep, DH confort d'été |
| Protocole Ventilation RE2020 | Résidentiel neuf | Points de contrôle VMC, mesures de débit |
| Arrêté du 24 mars 1982 | Résidentiel neuf | Débits minimaux d'extraction par pièce |
| Décret n°2002-120 du 31 janvier 2002 | Résidentiel existant | Critères de décence, présence de ventilation |
| Arrêté du 1er juin 2016 modifié | ERP | Surveillance QAI : formaldéhyde, benzène, CO₂ |
| Arrêté du 29 juillet 2025 | ERP | Sécurité incendie, réseaux de ventilation |

**Couverture réglementaire :** logement neuf · logement existant · ERP (santé + incendie)

---

## Les 5 bugs réels identifiés et corrigés

Ce projet a été construit de façon itérative. Voici les bugs réels rencontrés,
leur cause précise et la correction appliquée — un argument de maturité technique
directement présentable en entretien.

### Bug 1 — Embedding model anglais sur corpus français
**Symptôme :** retrieval dense dégradé silencieusement, sans erreur visible.
**Cause :** `BAAI/bge-large-en-v1.5` est un modèle monolingue anglais. Sur un corpus
100% français, les vecteurs générés ne capturent pas correctement la sémantique.
**Correction :** migration vers `paraphrase-multilingual-MiniLM-L12-v2`, modèle
multilingue supportant nativement le français.

### Bug 2 — Mauvais document classé "résidentiel existant"
**Symptôme :** réponses polluées sur le segment "bâtiment existant".
**Cause :** le `custom_metadata_hook` utilisait `"2006" in file_name` pour classifier
les documents. Un arrêté sur les animaux domestiques de 2006 a été capturé par erreur.
**Correction :** réécriture des conditions `elif` du plus spécifique (année exacte)
au plus générique (segment), avec logs `[WARN]` automatiques sur les documents
non classifiés.

### Bug 3 — 564 micro-chunks pour un seul document
**Symptôme :** timeout Mistral en démo (> 650 secondes).
**Cause :** `MarkdownNodeParser` transformait chaque ligne de tableau et titre de 2 mots
en chunk distinct, générant 564 nœuds pour le protocole RE2020 seul. Le prompt LLM
dépassait la capacité utile de Mistral local.
**Correction :** filtre `MIN_CHUNK_CHARS=100` supprimant les chunks trop courts
+ stratégie hybride `MarkdownNodeParser` (prioritaire) / `SentenceSplitter` fallback
(si Markdown plat). Résultat : 763 chunks valides au lieu de 940+.

### Bug 4 — Export PDF de 0 byte sans erreur visible
**Symptôme :** fichier PDF téléchargé vide, aucune exception levée.
**Cause :** `fpdf2 >= 2.5` retourne un `bytearray`, pas des `bytes`.
`st.download_button` de Streamlit sérialisait silencieusement un flux vide
sans lever d'exception.
**Correction :** conversion explicite `bytes(raw_output)` avec détection de type
(`isinstance(raw_output, str)`) pour couvrir tous les cas selon la version fpdf2.

### Bug 5 — Hallucination de source réglementaire
**Symptôme :** Mistral citait un arrêté absent du corpus (l'arrêté du 25 juin 1980),
lu en mention dans un autre texte et confondu avec une source directe.
**Correction en deux volets :**
- `SimilarityPostprocessor(similarity_cutoff=0.05)` : si tous les chunks sont sous
  le seuil de pertinence, Mistral n'est pas appelé → réponse "hors périmètre" immédiate
  sans timeout.
- Prompt renforcé : consigne explicite de ne jamais citer un texte absent des extraits
  fournis, et de ne jamais rediriger vers un document externe non présent dans le contexte.

---

## Architecture des fichiers

```
VentiRE/
├── etape_1_parsing.py       # PDF → Markdown (pymupdf4llm, 100% local)
├── etape_2_indexing.py      # Markdown → VectorStoreIndex (chunking hybride + métadonnées)
├── RAG_Engin.py                # Moteur RAG (retrieval hybride + reranking + LLM)
├── pdf_generator.py         # Génération de rapports PDF multi-échanges (fpdf2)
├── web_app.py               # Interface Streamlit avec export PDF de session
├── data_source/             # Fichiers Markdown générés par l'étape 1
├── storage_re2020/          # Index vectoriel persisté (JSON LlamaIndex)
├── pdfs_a_traiter/          # Dossier d'entrée pour les PDFs originaux
└── .env                     # Clés API (COHERE_API_KEY) — non committé
```

---

## Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/Dave-kossi/VentiRE.git
cd VentiRE

# 2. Créer un environnement virtuel Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Installer et démarrer Ollama + Mistral
# https://ollama.ai
ollama pull mistral
ollama serve  # dans un terminal séparé

# 5. Configurer les clés API (optionnel — Cohere pour le reranking)
cp .env.example .env
# Éditer .env : COHERE_API_KEY=votre_clé
```

---

## Utilisation

```bash
# Étape 1 : Déposer vos PDFs dans pdfs_a_traiter/ puis parser
python etape_1_parsing.py

# Étape 2 : Indexer les documents Markdown générés
python etape_2_indexing.py

# Étape 3 : Lancer l'interface
streamlit run web_app.py

# Optionnel : tester en ligne de commande
python RAG_Engin.py "Quel est le débit minimal en cuisine pour un logement neuf ?"
python RAG_Engin.py -s ./storage_re2020 "Quelles obligations ERP pour la qualité de l'air ?"
```

---

## Exemples de questions

**Questions simples — retrieval de base**
```
Quel est le débit minimal d'extraction en cuisine pour un T4 neuf ?
Quels sont les points de contrôle obligatoires lors d'une vérification VMC RE2020 ?
Quelle est la valeur limite du compteur DH pour le confort d'été RE2020 ?
```

**Questions discriminantes — test du système**
```
Quel est le débit en cuisine pour un T3 existant construit en 1975 vs un T3 neuf RE2020 ?
Dans une crèche, quels polluants doit-on surveiller et selon quel texte ?
Peut-on raccorder un appareil à gaz sur une VMC dans un ERP ?
```

**Questions hors-périmètre — test de l'honnêteté**
```
Quelles sont les aides MaPrimeRénov pour une VMC double flux ?
Quels sont les seuils RT2012 de consommation énergétique ?
```
→ Le système répond "hors périmètre documentaire" sans halluciner,
  grâce au `SimilarityPostprocessor` et au prompt d'arbitrage renforcé.

---

## Métriques du système

| Indicateur | Valeur |
|---|---|
| Documents indexés | 6 |
| Chunks valides (après filtrage) | 763 |
| Micro-chunks supprimés | 177 |
| Modèle d'embedding | paraphrase-multilingual-MiniLM-L12-v2 |
| Retriever top-k | 10 (dense + BM25) |
| Chunks envoyés au LLM | 3 (après reranking Cohere) |
| Seuil de pertinence minimum | 0.05 (Cohere score) |
| Temperature LLM | 0.1 |

---

## Décisions techniques clés

**Pourquoi pymupdf4llm plutôt que LlamaParse ?**
LlamaParse est un service cloud payant nécessitant une clé API. pymupdf4llm est
open source (MIT), 100% local, et produit directement du Markdown structuré
avec préservation des tableaux réglementaires — sans limite de quota ni envoi
de données à un tiers.

**Pourquoi le hybrid retrieval (dense + BM25) ?**
Le dense search capture la similarité sémantique mais rate parfois les termes
techniques exacts ("DH", "Bbio", "débit nominal temporisé"). BM25 les retrouve
précisément par correspondance lexicale. La fusion RRF combine les deux avantages.

**Pourquoi MiniLM multilingue plutôt que BGE-M3 ?**
Compromis performance/ressources pour un LLM local sur CPU. MiniLM-L12-v2
multilingue offre une bonne qualité d'embedding sur le français technique
avec un modèle léger, compatible avec une démo fluide sur machine standard.

**Pourquoi temperature=0.1 et pas 0.0 ?**
0.0 = réponses déterministes mais parfois trop rigides sur des formulations
nuancées en français. 0.1 conserve la rigueur factuelle tout en permettant
à Mistral de formuler correctement des réponses structurées multi-sources.

---

## Limitations connues

- **PDFs scannés** : pymupdf4llm ne fait pas d'OCR. Un PDF scanné (image)
  produira un fichier Markdown vide. Solution : ajouter `tesseract-ocr` comme
  fallback OCR.
- **Classification par nom de fichier** : le `custom_metadata_hook` se base
  sur le nom du fichier pour classer les documents. Un fichier mal nommé
  sera classé en `segment: general`. Renommer les fichiers avec l'année
  dans le nom garantit un mapping correct.
- **Pas d'évaluation quantitative automatisée** : un jeu de 22 questions
  de référence est disponible (`VentiRE_Jeu_Evaluation.md`) mais l'intégration
  avec `ragas` pour un scoring automatique reste à implémenter.
- **LLM local sur CPU** : Mistral 7B via Ollama peut être lent sur des
  prompts longs. Le filtre `SimilarityPostprocessor` évite les timeouts
  sur les questions hors-périmètre, mais des questions légitimes complexes
  peuvent prendre 60-120 secondes.

---

## Pistes d'amélioration (roadmap)

- [ ] Intégration `ragas` pour l'évaluation automatique (faithfulness, context precision)
- [ ] Rule engine minimal : 1-2 règles de conformité codées en dur (débit cuisine T4 neuf)
      pour que le LLM explicite plutôt que calcule
- [ ] Metadata filtering explicite dans le retriever (filtrer par `segment` avant la recherche)
- [ ] Support OCR pour PDFs scannés (tesseract-ocr fallback)
- [ ] Transposition directive européenne EPBD 2024/1275 : prévu en droit français en 2026

---

## Auteur

**Kossi Noumagno** — Data Scientist & ML Engineer
Master 2 Ingénierie Mathématique & Data Science — Université de Haute-Alsace

- GitHub : [Dave-kossi](https://github.com/Dave-kossi)
- LinkedIn : [kossi-noumagno](https://www.linkedin.com/in/kossi-noumagno)
- Email : noumagnokossi0@gmail.com

---

*Ce projet a été construit de façon itérative, avec identification et correction
de 5 bugs réels documentés. L'architecture finale reflète les pratiques
d'ingénierie RAG appliquées à un domaine réglementaire exigeant :
rigueur de la source, traçabilité de la réponse, honnêteté sur les limites.*
