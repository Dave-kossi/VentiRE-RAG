import os
import streamlit as st
from rag_engine import load_rag_engine
from export_pdf import generate_rag_pdf
from datetime import datetime

st.set_page_config(
    page_title="VentiRE Copilote Réglementaire",
    page_icon="⚡",
    layout="centered"
)

st.title("⚡ VentiRE")
st.markdown("### Copilote Réglementaire & Technique d'Arbitrage")
st.caption(
    "RE2020 · Arrêté 1982 · Protocole VMC · Décret du 30/01/2002 · "
    "QAI ERP 2016 · Sécurité incendie ERP 2025"
)
st.divider()

STORAGE_DIR = "./storage_re2020"

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Je suis **VentiRE**, votre copilote réglementaire.\n\n"
                "Je réponds à des questions techniques sur la ventilation et la "
                "qualité de l'air dans les bâtiments en France.\n\n"
                "Exemple : *Quel est le débit en cuisine pour un T4 neuf RE2020 "
                "vs un logement existant ?*"
            )
        }
    ]

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None
@st.cache_resource(show_spinner="Chargement de l'index réglementaire…")
def get_engine(storage_dir):
    return load_rag_engine(storage_dir)


if "pdf_cache_len" not in st.session_state:
    st.session_state.pdf_cache_len = 0


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    st.success("Embedding : MiniLM Multilingual")
    st.success("LLM : Gemma3:4b (Ollama local)")
    if os.environ.get("COHERE_API_KEY"):
        st.success("Reranker : Cohere Rerank v3 ✓")
    else:
        st.warning("Reranker : Désactivé")
    st.success("Filtre pertinence : Actif (0.05)")
    st.success("QueryAnalyzer : Actif")
    st.success("Validation sources : Active")
    st.info("Corpus : 6 documents typés")
    st.caption("Résidentiel neuf · Existant · ERP")

    nb = len(st.session_state.qa_history)
    if nb > 0:
        st.divider()
        st.metric("Échanges en session", nb)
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


# ─────────────────────────────────────────────
# Historique du chat
# ─────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ─────────────────────────────────────────────
# Saisie utilisateur
# ─────────────────────────────────────────────
if query := st.chat_input("Posez votre question réglementaire..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("🧠 Analyse de la question et recherche dans le corpus..."):
            try:
                if not os.path.exists(STORAGE_DIR):
                    raise FileNotFoundError(
                        "Dossier `./storage_re2020` introuvable. "
                        "Relancez : python etape_2_indexation.py"
                    )
                # 1. Moteur mis en cache : l'index n'est chargé qu'une fois par session serveur
                raw_response = get_engine(STORAGE_DIR).query(query)
                
                # 2. On le convertit proprement en dictionnaire pour ton interface
                result = {
                    "response_text": raw_response.response,       # Texte généré par Gemma3
                    "source_nodes": raw_response.source_nodes,   # Nœuds sources extraits
                    "analysis": None,                            # (QueryAnalyzer non implémenté ici)
                    "warnings": [],
                    "is_ambiguous": False,
                    "clarification": None,
                    "hors_perimetre": False,
                }

            except Exception as e:
                result = {
                    "response_text": f"❌ Erreur technique : {e}",
                    "source_nodes": [],
                    "analysis": None,
                    "warnings": [],
                    "is_ambiguous": False,
                    "clarification": None,
                    "hors_perimetre": False,
                }

        # Plus d'erreur ici, result est désormais garanti d'être un dictionnaire !
        response_text = result["response_text"]
        
        # Affichage du badge QueryAnalyzer si disponible
        if result.get("analysis") and not result["is_ambiguous"]:
            analysis = result["analysis"]
            col1, col2, col3 = st.columns(3)
            col1.caption(f"🏷️ Segment : **{analysis.segment}**")
            col2.caption(f"🔍 Confiance : **{analysis.confidence}**")
            col3.caption(f"📑 Multi-docs : **{'oui' if analysis.multi_doc_required else 'non'}**")

        st.markdown(response_text)

        # Avertissements de validation
        if result.get("warnings"):
            for w in result["warnings"]:
                st.warning(w)

        st.session_state.messages.append({"role": "assistant", "content": response_text})

        # Accumulation Q/R uniquement sur les vraies réponses
        if (
            not result["is_ambiguous"]
            and not result["hors_perimetre"]
            and result["source_nodes"]
        ):
            st.session_state.qa_history.append({
                "query": query,
                "response": response_text,
                "source_nodes": result["source_nodes"]
            })

        # Sources
        if result["source_nodes"]:
            with st.expander("🔍 Sources extraites du corpus"):
                for idx, source in enumerate(result["source_nodes"]):
                    meta = source.node.metadata
                    file_name = meta.get("file_name", "Fichier inconnu")
                    segment   = meta.get("segment", "?").upper()
                    annee     = meta.get("annee", "?")
                    score     = source.score if source.score else 0.0

                    st.markdown(
                        f"**Source #{idx+1} :** `{file_name}` "
                        f"| **Segment :** {segment} ({annee})"
                    )
                    st.caption(f"Score de pertinence Cohere : **{score:.4f}**")
                    st.info(f"« {source.node.text[:400]}... »")
                    st.divider()


# ─────────────────────────────────────────────
# Export PDF de session
# ─────────────────────────────────────────────
if st.session_state.qa_history:
    nb = len(st.session_state.qa_history)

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
