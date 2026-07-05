import os
import streamlit as st
from path_4 import load_rag_engine
from pdf_generator import generate_rag_pdf
from datetime import datetime

st.set_page_config(
    page_title="VentiRE - Copilote Réglementaire Multi-Docs",
    page_icon="⚡",
    layout="centered"
)

st.title("⚡ VentiRE")
st.markdown("### Votre Copilote Réglementaire & Technique d'Arbitrage")
st.caption("Base unifiée : RE2020 · Arrêté 1982 · Décret décence 2002 · ERP (2016 & 2025)")
st.divider()

STORAGE_DIR = "./storage_re2020"

# Messages affichés quand le système détecte une question hors-périmètre
# (tous les chunks sous le seuil MIN_RELEVANCE_SCORE → LlamaIndex retourne vide)
HORS_PERIMETRE_RESPONSES = [
    "Empty Response",
    "empty response",
    "",
    "None",
]

HORS_PERIMETRE_MESSAGE = (
    "❓ **Question hors périmètre documentaire.**\n\n"
    "Je n'ai pas trouvé d'information pertinente dans mon corpus pour répondre à cette question.\n\n"
    "Mon corpus couvre :\n"
    "- 🏠 Ventilation résidentielle neuf (RE2020, Arrêté 1982)\n"
    "- 🏚️ Ventilation résidentielle existante (Décret décence 2002, RSDT 1978)\n"
    "- 🏫 Qualité de l'air intérieur ERP (Arrêté 2016 modifié)\n"
    "- 🔥 Sécurité incendie ventilation ERP (Arrêté 2025)\n\n"
    "Pour des questions sur les aides financières, la RT2012, le DPE ou d'autres sujets, "
    "consultez directement les organismes compétents (ADEME, ANAH, Légifrance)."
)


@st.cache_resource
def get_engine():
    """
    Cache du moteur RAG — chargé une seule fois au démarrage.
    Évite de recharger l'index depuis disque à chaque question.
    """
    return load_rag_engine(STORAGE_DIR)


def is_hors_perimetre(response_text: str) -> bool:
    """
    Détecte si la réponse LlamaIndex signale une absence de contexte pertinent.
    Cas 1 : réponse vide ou None
    Cas 2 : LlamaIndex retourne "Empty Response" quand tous les chunks
             sont filtrés par SimilarityPostprocessor (score < MIN_RELEVANCE_SCORE)
    """
    stripped = response_text.strip()
    return stripped in HORS_PERIMETRE_RESPONSES or not stripped


# --- Initialisation de la session ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Je suis **VentiRE**, votre copilote réglementaire.\n\n"
                "Posez-moi une question technique, par exemple :\n"
                "*Quel est le débit en cuisine pour un T3 existant vs un bâtiment neuf ?*"
            )
        }
    ]

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None
if "pdf_cache_len" not in st.session_state:
    st.session_state.pdf_cache_len = 0


# --- Barre latérale ---
with st.sidebar:
    st.header("⚙️ Configuration active")
    st.success("Embedding : MiniLM Multilingual")
    st.success("LLM : Mistral (Ollama Local)")
    if os.environ.get("COHERE_API_KEY"):
        st.success("Reranker : Cohere Rerank v3 Actif")
    else:
        st.warning("Reranker : Désactivé (clé COHERE_API_KEY absente)")
    st.success("Filtre pertinence : Actif (seuil 0.05)")
    st.info("Corpus : 7 Documents Typés")
    st.caption("Segments : Résidentiel Neuf · Existant · ERP")

    nb_echanges = len(st.session_state.qa_history)
    if nb_echanges > 0:
        st.divider()
        st.metric("Échanges en session", nb_echanges)
        if st.button("🗑️ Réinitialiser la session", use_container_width=True):
            st.session_state.qa_history = []
            st.session_state.pdf_bytes = None
            st.session_state.pdf_cache_len = 0
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Session réinitialisée. Posez votre nouvelle question."
                }
            ]
            st.rerun()


# --- Historique du chat ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# --- Saisie utilisateur ---
if query := st.chat_input("Posez votre question réglementaire ici..."):
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("🧠 Recherche hybride et arbitrage sémantique en cours..."):
            try:
                if not os.path.exists(STORAGE_DIR):
                    raise FileNotFoundError(
                        "Le dossier `./storage_re2020` est introuvable. "
                        "Relancez d'abord : python etape_2_indexing.py"
                    )

                rag_response = get_engine().query(query)
                response_text = str(rag_response)

                # Interception des réponses vides (question hors-périmètre)
                # LlamaIndex retourne "Empty Response" quand SimilarityPostprocessor
                # filtre tous les chunks — Mistral n'est pas appelé → pas de timeout
                if is_hors_perimetre(response_text):
                    response_text = HORS_PERIMETRE_MESSAGE
                    rag_response = None

            except Exception as e:
                response_text = f"❌ Erreur technique : {e}"
                rag_response = None

        st.write(response_text)
        st.session_state.messages.append({"role": "assistant", "content": response_text})

        # Accumulation dans l'historique uniquement si réponse substantielle
        if rag_response is not None:
            st.session_state.qa_history.append({
                "query": query,
                "response": response_text,
                "source_nodes": (
                    rag_response.source_nodes
                    if hasattr(rag_response, "source_nodes") else []
                )
            })

        # Exposition des sources
        if rag_response and hasattr(rag_response, "source_nodes") and rag_response.source_nodes:
            with st.expander("🔍 Voir les sources extraites du corpus"):
                for idx, source in enumerate(rag_response.source_nodes):
                    meta = source.node.metadata
                    file_name = meta.get("file_name", "Fichier inconnu")
                    segment = meta.get("segment", "Non spécifié").upper()
                    annee = meta.get("annee", "Inconnue")
                    score = source.score if source.score else 0.0

                    st.markdown(
                        f"**Source #{idx+1} :** `{file_name}` "
                        f"| **Application :** {segment} ({annee})"
                    )
                    st.caption(f"Score de pertinence : **{score:.4f}**")
                    st.info(f"« {source.node.text[:400]}... »")
                    st.divider()


# --- Export PDF de la session complète ---
if st.session_state.qa_history:
    nb = len(st.session_state.qa_history)

    # Régénération du PDF uniquement si un nouvel échange a été ajouté
    if st.session_state.pdf_cache_len != nb:
        try:
            st.session_state.pdf_bytes = generate_rag_pdf(st.session_state.qa_history)
            st.session_state.pdf_cache_len = nb
        except Exception as e:
            st.error(f"❌ Erreur génération PDF : {e}")

    if st.session_state.pdf_bytes:
        st.divider()
        st.download_button(
            label=f"📥 Télécharger le rapport de session ({nb} échange(s))",
            data=st.session_state.pdf_bytes,
            file_name=f"rapport_ventire_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="pdf_download_btn"
        )
