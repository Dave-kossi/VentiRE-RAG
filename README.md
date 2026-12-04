# ⚡ VentiRE — Copilote IA pour la réglementation française de la ventilation

> **Un assistant RAG (Retrieval-Augmented Generation) conçu pour aider les ingénieurs, bureaux d'études et professionnels du bâtiment à interroger rapidement la réglementation française de la ventilation.**

---

#  Présentation

VentiRE est un copilote réglementaire basé sur un système **RAG (Retrieval-Augmented Generation)**.

Son objectif est simple :

> **Permettre à un ingénieur de retrouver en quelques secondes la bonne information réglementaire parmi plusieurs centaines de pages de textes officiels.**

Plutôt que de parcourir manuellement plusieurs documents réglementaires, l'utilisateur pose une question en langage naturel et obtient une réponse :

- structurée,
- argumentée,
- sourcée,
- basée exclusivement sur les documents du corpus.

---

#  Pourquoi VentiRE ?

Dans un projet de construction ou de rénovation, plusieurs réglementations peuvent s'appliquer simultanément.

Selon le contexte, un ingénieur peut devoir consulter :

- la RE2020 ;
- l'arrêté du 24 mars 1982 ;
- le protocole Ventilation RE2020 ;
- le décret Logement Décent ;
- les réglementations ERP ;
- les textes relatifs à la qualité de l'air intérieur.

Retrouver la bonne information peut prendre plusieurs dizaines de minutes.

VentiRE réduit cette recherche à quelques secondes.

---

#  Fonctionnalités

✅ Interrogation en langage naturel

✅ Recherche simultanée dans plusieurs réglementations

✅ Retrieval hybride (Dense + BM25)

✅ Reranking sémantique avec Cohere

✅ Réponses structurées

✅ Citations des documents utilisés

✅ Détection des questions hors périmètre

✅ Export PDF de la session

✅ Fonctionnement principalement en local via Ollama

---

#  Corpus documentaire

Le système s'appuie actuellement sur **6 documents réglementaires officiels**.

| Document | Domaine |
|------------|-------------------------------|
| RE2020 | Bâtiments résidentiels neufs |
| Protocole Ventilation RE2020 | Vérifications et essais |
| Arrêté du 24 mars 1982 | Aération des logements |
| Décret n°2002-120 | Logement décent |
| Arrêté du 1er juin 2016 | Qualité de l'air intérieur dans les ERP |
| Arrêté du 29 juillet 2025 | Sécurité incendie des ERP |

Le corpus couvre :

- logements neufs
- logements existants
- établissements recevant du public
- ventilation mécanique
- qualité de l'air intérieur
- réception des installations

---

# 🏗 Architecture du système RAG

```text
Documents réglementaires (PDF)

          │
          ▼

Extraction des contenus
(PyMuPDF4LLM)

          │
          ▼

Nettoyage et conversion Markdown

          │
          ▼

Découpage hiérarchique
(Hierarchical Chunking)

          │
          ▼

Enrichissement des métadonnées

          │
          ▼

Création de l'index vectoriel
(FastEmbed MiniLM Multilingue)

          │
          ▼

Retrieval hybride

Recherche vectorielle

+

Recherche BM25

          │
          ▼

Fusion des résultats
(Reciprocal Rank Fusion)

          │
          ▼

Reranking Cohere

          │
          ▼

Gemma3:4b (Ollama)

          │
          ▼

Réponse réglementaire structurée
+
Sources utilisées
+
Traçabilité
```

---

# ⚙ Stack technique

| Composant | Technologie |
|------------|-----------------------------|
| Langage | Python |
| Framework RAG | LlamaIndex |
| LLM | Gemma3:4b (Ollama) |
| Embeddings | FastEmbed MiniLM Multilingue |
| Retrieval | Dense + BM25 |
| Fusion | Reciprocal Rank Fusion |
| Reranking | Cohere Rerank |
| Parsing PDF | PyMuPDF4LLM |
| Interface | Streamlit |
| Export PDF | FPDF2 |

---

# 💬 Exemples de questions

## Résidentiel neuf

> Quels sont les débits réglementaires d'extraction d'un logement T4 ?

---

## RE2020

> Quels essais de ventilation doivent être réalisés avant la livraison d'un bâtiment neuf ?

---

## Bureau de contrôle

> Établissez une check-list réglementaire complète pour la réception d'une installation de ventilation.

---

## ERP

> Quels polluants doivent être surveillés dans une crèche ?

---

## Sécurité incendie

> Peut-on raccorder un appareil à gaz existant sur une VMC dans un ERP ?

---

## Hors périmètre

> Quelles sont les aides MaPrimeRénov pour une VMC double flux ?

Réponse :

> **Cette information ne figure pas dans mon corpus documentaire.**

Le système préfère reconnaître les limites de son corpus plutôt que générer une réponse erronée.

---

#  Architecture du moteur RAG

Le moteur repose sur plusieurs étapes complémentaires :

- Parsing intelligent des documents PDF
- Découpage hiérarchique des textes
- Création d'embeddings multilingues
- Recherche hybride (vectorielle + BM25)
- Fusion des résultats
- Reranking sémantique
- Génération d'une réponse structurée
- Affichage des sources réglementaires utilisées

---

#  Caractéristiques actuelles

| Élément | Valeur |
|----------|---------|
| Documents réglementaires | 6 |
| Langue | Français |
| Recherche | Hybride |
| LLM | Gemma3:4b |
| Embeddings | MiniLM Multilingue |
| Reranking | Cohere |
| Fonctionnement | Principalement local |
| Export PDF | Oui |

---

# 🖥 Installation

Cloner le dépôt

```bash
git clone https://github.com/Dave-kossi/VentiRE-RAG.git

cd VentiRE-RAG
```

Créer un environnement virtuel

```bash
python -m venv .venv
```

Activer l'environnement

Linux

```bash
source .venv/bin/activate
```

Windows

```bash
.venv\Scripts\activate
```

Installer les dépendances

```bash
pip install -r requirements.txt
```

Télécharger le modèle Gemma

```bash
ollama pull gemma3:4b
```

Lancer Ollama

```bash
ollama serve
```

Ajouter votre clé Cohere (optionnel)

```text
COHERE_API_KEY=xxxxxxxxxxxxxxxx
```

---

# ▶ Utilisation

### 1. Parser les documents

```bash
python etape_1_parsing_pdf.py
```

### 2. Construire l'index

```bash
python etape_2_indexation.py
```

### 3. Lancer l'application

```bash
streamlit run app.py
```

### 4. Utilisation en ligne de commande

```bash
python rag_engine.py
```

ou

```bash
python rag_engine.py "Quels polluants doivent être surveillés dans une crèche ?"
```

---

#  Structure du projet

```text
VentiRE-RAG/
├── pdfs_a_traiter/            ← déposer ici les PDF réglementaires
├── data_source/               ← Markdown produit par l'étape 1
├── storage_re2020/            ← index produit par l'étape 2
├── etape_1_parsing_pdf.py     ← étape 1 : PDF → Markdown (pymupdf4llm, 100 % local)
├── etape_2_indexation.py      ← étape 2 : découpage, embeddings MiniLM, index vectoriel
├── rag_engine.py              ← moteur RAG : recherche hybride BM25 + vecteurs, rerank, Gemma3:4b
├── app.py                     ← interface Streamlit (questions-réponses, sources)
├── export_pdf.py              ← export des réponses en PDF (fpdf2)
├── requirements.txt
└── README.md
```

---

# 🚧 Évolutions prévues

- Analyse automatique du contexte réglementaire
- Filtrage intelligent des documents avant le retrieval
- Évaluation avec RAGAS
- Support OCR pour les documents scannés
- Intégration de nouvelles réglementations françaises
- Architecture multi-agents
- Extension vers d'autres domaines du bâtiment

---

# 👨‍💻 Auteur

**Kossi NOUMAGNO**

Étudiant en Master Ingénierie Mathématique & Data Science

Université de Haute-Alsace

🔗 GitHub

https://github.com/Dave-kossi

🔗 LinkedIn

https://www.linkedin.com/in/kossi-noumagno

---

#  Vision du projet

VentiRE n'a pas vocation à remplacer les ingénieurs.

Son ambition est de devenir un **copilote réglementaire** capable d'accompagner les professionnels du bâtiment dans leurs analyses en fournissant des réponses **fiables, traçables et exclusivement basées sur des documents réglementaires officiels**.

Parce qu'en ingénierie, **la confiance dans une réponse repose avant tout sur la qualité de ses sources.**
