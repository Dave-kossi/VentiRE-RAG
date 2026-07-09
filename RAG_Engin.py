import argparse
import os
import warnings
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import StorageContext, load_index_from_storage, Settings, PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.fastembed import FastEmbedEmbedding

# Suppression du UserWarning FastEmbed (changement interne de pooling MiniLM)
warnings.filterwarnings(
    "ignore",
    message=".*mean pooling instead of CLS embedding.*",
    category=UserWarning
)

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent

print("--- [Copilote] Initialisation des composants locaux (MiniLM Multilingue & Mistral) ---")

# ALIGNEMENT CRITIQUE : modèle identique à etape_2_indexing.py
# Un mismatch ici casse silencieusement tout le retrieval dense
Settings.embed_model = FastEmbedEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# temperature=0.1 : assez bas pour éviter les inventions sur données réglementaires,
# assez haut pour que Mistral formule correctement en français sans rigidité excessive.
try:
    Settings.llm = Ollama(model="gemma3:4b", request_timeout=650.0, temperature=0.1)
    print("✅ gemma3:4b / gemma3:4b configuré avec succès.")
except Exception as e:
    print(f"⚠️ Impossible de configurer Ollama ({e}). Vérifiez qu'Ollama est démarré.")
    Settings.llm = None

# --- Seuils de performance ---
# Seuil de score Cohere en dessous duquel un chunk est considéré non pertinent.
# Si tous les chunks sont sous ce seuil, Mistral n'est pas appelé → pas de timeout
# sur les questions hors-périmètre (ex: MaPrimeRénov, RT2012, DPE).
# Valeur 0.05 : conservatrice — à ajuster si des questions légitimes sont rejetées.
MIN_RELEVANCE_SCORE = 0.05

RETRIEVER_TOP_K = 10  # Cohérence entre retrievers individuels et fusion


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return BASE_DIR / candidate


def build_qa_template() -> PromptTemplate:
    """
    Prompt renforcé pour l'arbitrage multi-documents.
    Consignes strictes : Neuf (RE2020/1982) vs Existant (Décret 2002/RSDT) vs ERP (2016/2025).
    """
    template_rag_francais = (
        "Vous êtes un ingénieur expert chargé d'analyser un corpus de documents "
        "techniques et réglementaires du bâtiment français.\n"
        "Voici les extraits véridiques issus de ces documents (avec leurs métadonnées) :\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "CONSIGNES STRICTES D'ARBITRAGE :\n"
        "1. Identifiez d'abord le contexte de la question : "
        "résidentiel NEUF (RE2020 / Arrêté 1982), "
        "résidentiel EXISTANT (Décret 30/01/2002 / RSDT 1978), "
        "ou ERP (arrêtés 2016 / 2025).\n"
        "2. Basez votre réponse UNIQUEMENT sur les extraits correspondant à ce segment. "
        "N'utilisez pas un texte résidentiel pour répondre à une question ERP, et inversement.\n"
        "3. Si plusieurs textes s'appliquent à des cas différents, "
        "explicitez la distinction : "
        "'Pour le neuf (Arrêté 1982) : X. Pour l'existant (Décret 2002) : Y.'\n"
        "4. Citez explicitement le nom du document source. "
        "Si le numéro de page est présent dans les métadonnées, citez-le.\n"
        "5. Si l'information exacte n'est pas dans les extraits fournis, "
        "dites clairement : 'Cette information ne figure pas dans mon corpus documentaire.'\n"
        "Ne citez jamais un texte qui n'est pas dans les extraits ci-dessus.\n"
        "Ne redirigez jamais vers un document externe non présent dans les extraits.\n\n"
        "Question : {query_str}\n"
        "Réponse technique, structurée et sourcée en français :"
    )
    return PromptTemplate(template_rag_francais)


def load_rag_engine(storage_dir: str | Path = "./storage_re2020") -> RetrieverQueryEngine:
    """
    Charge et assemble le moteur RAG complet depuis le storage persisté.

    Séparé de run_french_rag_system() pour permettre la mise en cache
    dans Streamlit via @st.cache_resource.

    Pipeline de postprocessing :
        1. CohereRerank (si clé présente) : reclasse les chunks par pertinence
        2. SimilarityPostprocessor : filtre les chunks sous MIN_RELEVANCE_SCORE
           → si tous les chunks sont filtrés, Mistral n'est pas appelé
           → évite le timeout sur les questions hors-périmètre
    """
    storage_dir = resolve_path(storage_dir)
    if not storage_dir.exists():
        raise FileNotFoundError(f"Dossier de stockage introuvable : {storage_dir}")

    storage_context = StorageContext.from_defaults(persist_dir=str(storage_dir))
    index = load_index_from_storage(storage_context)

    # Retrieval hybride : dense (vectoriel) + sparse (BM25)
    vector_retriever = index.as_retriever(similarity_top_k=RETRIEVER_TOP_K)
    nodes = list(storage_context.docstore.docs.values())
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=RETRIEVER_TOP_K
    )

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=RETRIEVER_TOP_K,
        num_queries=2,
        mode="reciprocal_rerank",
        use_async=True
    )

    # Pipeline de postprocessing : reranking puis filtre de score
    node_postprocessors = []

    # Étape 1 : Reranking Cohere (optionnel)
    cohere_api_key = os.environ.get("COHERE_API_KEY")
    if cohere_api_key:
        reranker = CohereRerank(
            api_key=cohere_api_key,
            top_n=5,
            model="rerank-multilingual-v3.0"
        )
        node_postprocessors.append(reranker)
        print("✅ Reranker Cohere actif (rerank-multilingual-v3.0, top_n=3).")
    else:
        print("⚠️ Clé COHERE_API_KEY absente — reranking désactivé.")

    # Étape 2 : Filtre de pertinence minimum
    # Doit être APRÈS le reranker pour filtrer sur les scores Cohere (0-1)
    # et non sur les scores cosinus bruts du retrieval dense (aussi 0-1 mais différents)
    # Si Cohere absent : filtre sur scores cosinus — moins précis mais toujours utile
    score_filter = SimilarityPostprocessor(
        similarity_cutoff=MIN_RELEVANCE_SCORE
    )
    node_postprocessors.append(score_filter)
    print(f"✅ Filtre de pertinence actif (seuil minimum : {MIN_RELEVANCE_SCORE}).")

    query_engine = RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        node_postprocessors=node_postprocessors,
        text_qa_template=build_qa_template()
    )

    return query_engine


def run_french_rag_system(query: str, storage_dir: str | Path = "./storage_re2020"):
    """
    Point d'entrée principal pour une question unique.
    Pour Streamlit multi-questions, préférer load_rag_engine() + @st.cache_resource.
    """
    engine = load_rag_engine(storage_dir)
    return engine.query(query)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interroge le corpus réglementaire multi-docs VentiRE."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="Quel est le débit minimal en cuisine pour un logement neuf ?",
        help="Question à poser au corpus."
    )
    parser.add_argument(
        "-s", "--storage-dir",
        default="./storage_re2020",
        help="Dossier de stockage généré par l'indexation."
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    try:
        response = run_french_rag_system(args.query, args.storage_dir)
        print("\n=== RÉPONSE ===")
        print(response)
        print("===============\n")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("   → Relancez d'abord : python etape_2_indexing.py")
    except Exception as e:
        print(f"❌ Erreur inattendue : {e}")import argparse
import os
import warnings
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import StorageContext, load_index_from_storage, Settings, PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.fastembed import FastEmbedEmbedding

# Suppression du UserWarning FastEmbed (changement interne de pooling MiniLM)
warnings.filterwarnings(
    "ignore",
    message=".*mean pooling instead of CLS embedding.*",
    category=UserWarning
)

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent

print("--- [Copilote] Initialisation des composants locaux (MiniLM Multilingue & Mistral) ---")

# ALIGNEMENT CRITIQUE : modèle identique à etape_2_indexing.py
# Un mismatch ici casse silencieusement tout le retrieval dense
Settings.embed_model = FastEmbedEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# temperature=0.1 : assez bas pour éviter les inventions sur données réglementaires,
# assez haut pour que Mistral formule correctement en français sans rigidité excessive.
try:
    Settings.llm = Ollama(model="mistral", request_timeout=650.0, temperature=0.1)
    print("✅ Ollama / Mistral configuré avec succès.")
except Exception as e:
    print(f"⚠️ Impossible de configurer Ollama ({e}). Vérifiez qu'Ollama est démarré.")
    Settings.llm = None

# --- Seuils de performance ---
# Seuil de score Cohere en dessous duquel un chunk est considéré non pertinent.
# Si tous les chunks sont sous ce seuil, Mistral n'est pas appelé → pas de timeout
# sur les questions hors-périmètre (ex: MaPrimeRénov, RT2012, DPE).
# Valeur 0.05 : conservatrice — à ajuster si des questions légitimes sont rejetées.
MIN_RELEVANCE_SCORE = 0.05

RETRIEVER_TOP_K = 10  # Cohérence entre retrievers individuels et fusion


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return BASE_DIR / candidate


def build_qa_template() -> PromptTemplate:
    """
    Prompt renforcé pour l'arbitrage multi-documents.
    Consignes strictes : Neuf (RE2020/1982) vs Existant (Décret 2002/RSDT) vs ERP (2016/2025).
    """
    template_rag_francais = (
        "Vous êtes un ingénieur expert chargé d'analyser un corpus de documents "
        "techniques et réglementaires du bâtiment français.\n"
        "Voici les extraits véridiques issus de ces documents (avec leurs métadonnées) :\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "CONSIGNES STRICTES D'ARBITRAGE :\n"
        "1. Identifiez d'abord le contexte de la question : "
        "résidentiel NEUF (RE2020 / Arrêté 1982), "
        "résidentiel EXISTANT (Décret décence 2002 / RSDT 1978), "
        "ou ERP (arrêtés 2016 / 2025).\n"
        "2. Basez votre réponse UNIQUEMENT sur les extraits correspondant à ce segment. "
        "N'utilisez pas un texte résidentiel pour répondre à une question ERP, et inversement.\n"
        "3. Si plusieurs textes s'appliquent à des cas différents, "
        "explicitez la distinction : "
        "'Pour le neuf (Arrêté 1982) : X. Pour l'existant (Décret 2002) : Y.'\n"
        "4. Citez explicitement le nom du document source. "
        "Si le numéro de page est présent dans les métadonnées, citez-le.\n"
        "5. Si l'information exacte n'est pas dans les extraits fournis, "
        "dites clairement : 'Cette information ne figure pas dans mon corpus documentaire.'\n"
        "Ne citez jamais un texte qui n'est pas dans les extraits ci-dessus.\n"
        "Ne redirigez jamais vers un document externe non présent dans les extraits.\n\n"
        "Question : {query_str}\n"
        "Réponse technique, structurée et sourcée en français :"
    )
    return PromptTemplate(template_rag_francais)


def load_rag_engine(storage_dir: str | Path = "./storage_re2020") -> RetrieverQueryEngine:
    """
    Charge et assemble le moteur RAG complet depuis le storage persisté.

    Séparé de run_french_rag_system() pour permettre la mise en cache
    dans Streamlit via @st.cache_resource.

    Pipeline de postprocessing :
        1. CohereRerank (si clé présente) : reclasse les chunks par pertinence
        2. SimilarityPostprocessor : filtre les chunks sous MIN_RELEVANCE_SCORE
           → si tous les chunks sont filtrés, Mistral n'est pas appelé
           → évite le timeout sur les questions hors-périmètre
    """
    storage_dir = resolve_path(storage_dir)
    if not storage_dir.exists():
        raise FileNotFoundError(f"Dossier de stockage introuvable : {storage_dir}")

    storage_context = StorageContext.from_defaults(persist_dir=str(storage_dir))
    index = load_index_from_storage(storage_context)

    # Retrieval hybride : dense (vectoriel) + sparse (BM25)
    vector_retriever = index.as_retriever(similarity_top_k=RETRIEVER_TOP_K)
    nodes = list(storage_context.docstore.docs.values())
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=RETRIEVER_TOP_K
    )

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=RETRIEVER_TOP_K,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=True
    )

    # Pipeline de postprocessing : reranking puis filtre de score
    node_postprocessors = []

    # Étape 1 : Reranking Cohere (optionnel)
    cohere_api_key = os.environ.get("COHERE_API_KEY")
    if cohere_api_key:
        reranker = CohereRerank(
            api_key=cohere_api_key,
            top_n=3,
            model="rerank-multilingual-v3.0"
        )
        node_postprocessors.append(reranker)
        print("✅ Reranker Cohere actif (rerank-multilingual-v3.0, top_n=3).")
    else:
        print("⚠️ Clé COHERE_API_KEY absente — reranking désactivé.")

    # Étape 2 : Filtre de pertinence minimum
    # Doit être APRÈS le reranker pour filtrer sur les scores Cohere (0-1)
    # et non sur les scores cosinus bruts du retrieval dense (aussi 0-1 mais différents)
    # Si Cohere absent : filtre sur scores cosinus — moins précis mais toujours utile
    score_filter = SimilarityPostprocessor(
        similarity_cutoff=MIN_RELEVANCE_SCORE
    )
    node_postprocessors.append(score_filter)
    print(f"✅ Filtre de pertinence actif (seuil minimum : {MIN_RELEVANCE_SCORE}).")

    query_engine = RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        node_postprocessors=node_postprocessors,
        text_qa_template=build_qa_template()
    )

    return query_engine


def run_french_rag_system(query: str, storage_dir: str | Path = "./storage_re2020"):
    """
    Point d'entrée principal pour une question unique.
    Pour Streamlit multi-questions, préférer load_rag_engine() + @st.cache_resource.
    """
    engine = load_rag_engine(storage_dir)
    return engine.query(query)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interroge le corpus réglementaire multi-docs VentiRE."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="Quel est le débit minimal en cuisine pour un logement neuf ?",
        help="Question à poser au corpus."
    )
    parser.add_argument(
        "-s", "--storage-dir",
        default="./storage_re2020",
        help="Dossier de stockage généré par l'indexation."
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    try:
        response = run_french_rag_system(args.query, args.storage_dir)
        print("\n=== RÉPONSE ===")
        print(response)
        print("===============\n")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("   → Relancez d'abord : python etape_2_indexing.py")
    except Exception as e:
        print(f"❌ Erreur inattendue : {e}")
