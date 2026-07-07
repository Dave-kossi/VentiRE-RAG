"""
VentiRE — Moteur RAG v2
Pipeline :
  1. QueryAnalyzer    — pré-analyse (segment / domaine / ambiguïté) SANS appel LLM
  2. Hybrid Retrieval — Dense + BM25 (sans MetadataFilter — incompatible JSON store local)
  3. Cohere Rerank    — top_n=3 (sélection sémantique précise)
  4. SimilarityPostprocessor — filtre hors-périmètre sans timeout
  5. Prompt BET structuré — 7 sections fixes
  6. Validation post-génération — avertissement si source suspecte
"""

import argparse
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from llama_index.core import (
    StorageContext, load_index_from_storage,
    Settings, PromptTemplate, VectorStoreIndex
)
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.fastembed import FastEmbedEmbedding

warnings.filterwarnings(
    "ignore",
    message=".*mean pooling instead of CLS embedding.*",
    category=UserWarning
)

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent

print("--- [VentiRE v2] Initialisation ---")
Settings.embed_model = FastEmbedEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
try:
    Settings.llm = Ollama(model="mistral", request_timeout=650.0, temperature=0.1)
    print("✅ Mistral / Ollama configuré.")
except Exception as e:
    print(f"⚠️ Ollama indisponible : {e}")
    Settings.llm = None

# ── Constantes ─────────────────────────────────────────────────────────────────
RETRIEVER_TOP_K = 10
COHERE_TOP_N    = 3
MIN_SCORE       = 0.05

# Valeurs exactes de segment dans l'index (vérifiées par diagnostic)
SEGMENTS = {
    "residentiel_neuf":      ["residentiel_neuf"],
    "residentiel_existant":  ["residentiel_existant"],
    "ERP":                   ["ERP"],
}

_SEGMENT_KW = {
    "residentiel_neuf": [
        "neuf", "construction neuve", "re2020", "bâtiment neuf", "logement neuf",
        "arrêté 1982", "débit minimal", "t2", "t3", "t4", "t5",
        "pièces principales", "permis de construire",
    ],
    "residentiel_existant": [
        "existant", "ancien", "rénover", "rénovation", "logement ancien",
        "bailleur", "locataire", "décent", "décence", "logement loué",
        "mise en location", "construit en", "1970", "1975", "1980", "1988",
    ],
    "ERP": [
        "erp", "établissement recevant", "école", "crèche", "collège",
        "lycée", "hôpital", "ehpad", "bureau", "commerce",
        "qualité de l'air", "qai", "incendie", "sécurité incendie",
        "formaldéhyde", "benzène", "co2", "polluants",
    ],
}

_DOMAIN_KW = {
    "ventilation":             ["vmc", "ventilation", "aération", "débit", "bouche", "extraction", "soufflage"],
    "qualite_air":             ["qualité de l'air", "qai", "polluant", "formaldéhyde", "benzène", "co2"],
    "securite_incendie":       ["incendie", "sécurité incendie", "désenfumage", "détecteur", "gaz"],
    "performance_energetique": ["re2020", "bbio", "cep", "dh", "confort d'été", "performance énergétique"],
    "verification":            ["vérification", "contrôle", "protocole", "mesure", "réception"],
}

_AMBIGUOUS_PATTERNS = [
    r"^(une? |la |les )?(vmc|ventilation|aération) (est.elle |est )?obligatoire\s*\??$",
    r"^quels? sont les débits?\s*\??$",
    r"^quelle réglementation s.applique\s*\??$",
    r"^quelles? (sont les )?obligations?\s*\??$",
    r"^comment ventiler\s*\??$",
    r"^quelles? (sont les )?normes?\s*\??$",
]

HORS_PERIMETRE_MSG = (
    "❓ **Question hors périmètre documentaire.**\n\n"
    "Je n'ai pas trouvé d'information pertinente dans mon corpus pour cette question.\n\n"
    "**Mon corpus couvre :**\n"
    "- 🏠 Ventilation résidentielle neuf (RE2020, Arrêté 1982, Protocole VMC)\n"
    "- 🏚️ Ventilation résidentielle existante (Décret décence 2002)\n"
    "- 🏫 Qualité de l'air intérieur ERP (Arrêté 2016 modifié)\n"
    "- 🔥 Sécurité incendie ventilation ERP (Arrêté 2025)\n\n"
    "Pour les aides financières, la RT2012 ou le DPE : ADEME, ANAH ou Légifrance."
)


# ── Dataclass analyse ──────────────────────────────────────────────────────────
@dataclass
class QueryAnalysis:
    segment:              str
    domains:              list
    keywords:             list
    multi_doc_required:   bool
    is_ambiguous:         bool
    clarification_needed: Optional[str]
    confidence:           str

    def summary(self) -> str:
        return (
            f"segment={self.segment} | "
            f"domaines={','.join(self.domains)} | "
            f"multi_doc={self.multi_doc_required} | "
            f"confiance={self.confidence}"
        )


# ── QueryAnalyzer (sans appel LLM) ────────────────────────────────────────────
class QueryAnalyzer:

    def analyze(self, query: str) -> QueryAnalysis:
        q = query.lower().strip()
        is_ambiguous, clarification = self._ambiguity(q)
        segment, seg_conf           = self._segment(q)
        domains                     = self._domains(q)
        keywords                    = self._keywords(q)
        multi_doc                   = (segment == "ERP") or (len(domains) >= 2)
        confidence = (
            "low"    if segment == "inconnu" else
            "high"   if seg_conf == "high" and domains else
            "medium"
        )
        return QueryAnalysis(segment, domains, keywords, multi_doc,
                             is_ambiguous, clarification, confidence)

    def _ambiguity(self, q):
        for p in _AMBIGUOUS_PATTERNS:
            if re.match(p, q):
                return True, (
                    "Votre question nécessite quelques précisions :\n"
                    "• S'agit-il d'un logement **neuf** (RE2020), "
                    "**existant** ou d'un **ERP** (école, crèche...) ?\n"
                    "• Quel est le type de bâtiment ?\n"
                    "• Y a-t-il une année de construction ?"
                )
        if len(q.split()) <= 4 and "?" in q:
            return True, "Pouvez-vous préciser le type de bâtiment et le contexte ?"
        return False, None

    def _segment(self, q):
        scores = {s: sum(1 for kw in kws if kw in q)
                  for s, kws in _SEGMENT_KW.items()}
        best  = max(scores, key=scores.get)
        score = scores[best]
        if score == 0:
            return "inconnu", "low"
        return best, ("high" if score >= 2 else "medium")

    def _domains(self, q):
        found = [d for d, kws in _DOMAIN_KW.items() if any(kw in q for kw in kws)]
        return found or ["ventilation"]

    def _keywords(self, q):
        all_kw = [kw for kws in _SEGMENT_KW.values() for kw in kws]
        all_kw += [kw for kws in _DOMAIN_KW.values() for kw in kws]
        return [kw for kw in all_kw if kw in q]


# ── Prompt BET structuré ──────────────────────────────────────────────────────
def build_bet_prompt() -> PromptTemplate:
    return PromptTemplate(
        "Vous êtes un ingénieur expert en réglementation du bâtiment français, "
        "répondant à des professionnels (BET, bureaux de contrôle, maîtres d'ouvrage).\n\n"
        "Extraits documentaires récupérés (avec métadonnées de segment et d'année) :\n"
        "─────────────────────────────────────────\n"
        "{context_str}\n"
        "─────────────────────────────────────────\n\n"
        "RÈGLES ABSOLUES :\n"
        "• Ne citez JAMAIS un texte absent des extraits ci-dessus.\n"
        "• N'inventez JAMAIS un article, un seuil ou une référence.\n"
        "• Si l'information est absente, dites-le explicitement en section 7.\n"
        "• Distinguez toujours le segment : "
        "NEUF (RE2020/Arrêté 1982/Protocole VMC), "
        "EXISTANT (Décret 2002), "
        "ERP (QAI 2016 / Incendie 2025).\n\n"
        "STRUCTURE OBLIGATOIRE — 7 SECTIONS :\n\n"
        "## 1. Contexte identifié\n"
        "Type de bâtiment, segment réglementaire, nature de la question.\n\n"
        "## 2. Documents utilisés\n"
        "Uniquement les documents des extraits ci-dessus réellement pertinents.\n\n"
        "## 3. Analyse réglementaire\n"
        "Réponse technique fondée strictement sur les extraits. "
        "Si plusieurs textes s'appliquent à des cas différents, distinguez-les.\n\n"
        "## 4. Points de vigilance\n"
        "Conflits entre textes, conditions particulières, dates d'entrée en vigueur.\n\n"
        "## 5. Conclusion\n"
        "Résumé opérationnel en 2-3 phrases pour le praticien.\n\n"
        "## 6. Sources\n"
        "Nom du document + article/section si présent dans les métadonnées.\n\n"
        "## 7. Limites du corpus\n"
        "Informations absentes : aides financières, RT2012, DPE, etc.\n\n"
        "Question : {query_str}\n\n"
        "Réponse structurée en français :"
    )


# ── Validation post-génération ────────────────────────────────────────────────
def validate_response(text: str, source_nodes: list) -> list:
    if not source_nodes:
        return []
    years_cited     = set(re.findall(r"\b(1982|2002|2016|2020|2025)\b", text))
    years_retrieved = {str(n.node.metadata.get("annee", "")) for n in source_nodes}
    suspicious      = years_cited - years_retrieved
    if suspicious:
        return [
            f"⚠️ La réponse mentionne des textes de **{', '.join(suspicious)}** "
            f"absents des sources récupérées. Vérifiez avant utilisation."
        ]
    return []


# ── Helpers ───────────────────────────────────────────────────────────────────
def resolve_path(p):
    c = Path(p).expanduser()
    return c if (c.is_absolute() or c.exists()) else BASE_DIR / c

def is_empty(text: str) -> bool:
    return not text.strip() or text.strip() in ("Empty Response", "None", "")


# ── Chargement index (séparé pour cache Streamlit) ───────────────────────────
def load_index_and_nodes(storage_dir="./storage_re2020") -> tuple:
    """
    Charge index + nœuds depuis le storage persisté.
    À mettre en cache via @st.cache_resource dans web_app.py.
    Pas de MetadataFilter ici — incompatible avec le JSON store local de LlamaIndex.
    Le tri sémantique est confié à Cohere Rerank.
    """
    sd = resolve_path(storage_dir)
    if not sd.exists():
        raise FileNotFoundError(f"Storage introuvable : {sd}")
    sc    = StorageContext.from_defaults(persist_dir=str(sd))
    index = load_index_from_storage(sc)
    nodes = list(sc.docstore.docs.values())
    print(f"✅ Index chargé — {len(nodes)} chunks disponibles.")
    return index, nodes, sc


# ── Construction du moteur ────────────────────────────────────────────────────
def build_query_engine(index: VectorStoreIndex, nodes: list) -> RetrieverQueryEngine:
    """
    Construit le moteur RAG depuis un index déjà en mémoire.
    Rapide car pas de lecture disque.
    Le contexte du segment est injecté dans le prompt BET,
    pas en filtre (incompatible avec le store local).
    """
    vector_retriever = index.as_retriever(similarity_top_k=RETRIEVER_TOP_K)
    bm25_retriever   = BM25Retriever.from_defaults(
        nodes=nodes, similarity_top_k=RETRIEVER_TOP_K
    )
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=RETRIEVER_TOP_K,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=True
    )

    postprocessors = []
    cohere_key = os.environ.get("COHERE_API_KEY")
    if cohere_key:
        postprocessors.append(CohereRerank(
            api_key=cohere_key, top_n=COHERE_TOP_N,
            model="rerank-multilingual-v3.0"
        ))
        print(f"✅ Cohere Rerank actif (top_n={COHERE_TOP_N}).")
    else:
        print("⚠️ Cohere absent — reranking désactivé.")

    postprocessors.append(SimilarityPostprocessor(similarity_cutoff=MIN_SCORE))

    return RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        node_postprocessors=postprocessors,
        text_qa_template=build_bet_prompt()
    )


# ── Point d'entrée principal ──────────────────────────────────────────────────
_analyzer = QueryAnalyzer()


def run_french_rag_system(query: str, index, nodes) -> dict:
    """
    Pipeline complet. Reçoit l'index déjà chargé (depuis le cache Streamlit).
    Retourne un dict standardisé exploitable par web_app.py.
    """
    result = {
        "response_text": "", "source_nodes": [], "analysis": None,
        "warnings": [], "is_ambiguous": False,
        "clarification": None, "hors_perimetre": False,
    }

    # 1. Analyse
    analysis        = _analyzer.analyze(query)
    result["analysis"] = analysis
    print(f"[QueryAnalyzer] {analysis.summary()}")

    # 2. Question ambiguë → réponse immédiate sans LLM
    if analysis.is_ambiguous:
        result["is_ambiguous"]  = True
        result["clarification"] = analysis.clarification_needed
        result["response_text"] = analysis.clarification_needed
        return result

    # 3. Construction du moteur (index déjà en mémoire)
    engine = build_query_engine(index, nodes)

    # 4. Génération
    rag_resp      = engine.query(query)
    response_text = str(rag_resp)
    source_nodes  = getattr(rag_resp, "source_nodes", [])

    # 5. Hors-périmètre
    if is_empty(response_text):
        result["hors_perimetre"] = True
        result["response_text"]  = HORS_PERIMETRE_MSG
        return result

    # 6. Validation
    result["response_text"] = response_text
    result["source_nodes"]  = source_nodes
    result["warnings"]      = validate_response(response_text, source_nodes)
    return result


# ── CLI ───────────────────────────────────────────────────────────────────────
def run_from_cli(query: str, storage_dir: str) -> dict:
    index, nodes, _ = load_index_and_nodes(storage_dir)
    return run_french_rag_system(query, index, nodes)


def build_arg_parser():
    p = argparse.ArgumentParser(description="VentiRE v2 — CLI")
    p.add_argument("query", nargs="?",
                   default="Quel est le débit minimal en cuisine pour un logement neuf ?")
    p.add_argument("-s", "--storage-dir", default="./storage_re2020")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    try:
        r = run_from_cli(args.query, args.storage_dir)
        if r["is_ambiguous"]:
            print("\n[PRÉCISION REQUISE]\n" + r["clarification"])
        elif r["hors_perimetre"]:
            print("\n[HORS PÉRIMÈTRE]\n" + r["response_text"])
        else:
            print("\n=== RÉPONSE ===\n" + r["response_text"])
            for w in r["warnings"]:
                print(w)
    except FileNotFoundError as e:
        print(f"❌ {e}\n   → python etape_2_indexing.py")
    except Exception as e:
        print(f"❌ Erreur : {e}")