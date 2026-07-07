import os
import time
import streamlit as st
from path_4 import load_rag_engine
from pdf_generator import generate_rag_pdf
from datetime import datetime

# =============================================================================
# CONFIGURATION DE LA PAGE (wide pour un rendu pro sur grands écrans)
# =============================================================================
st.set_page_config(
    page_title="VentiRE — Copilote Réglementaire Multi-Docs",
    page_icon="⚡",
    layout="wide",
)

# =============================================================================
# SYSTÈME DE DESIGN — thème CSS injecté (palette Pro & institutionnel)
# =============================================================================
st.markdown(
    """
    <style>
    /* ---------- Variables de design ---------- */
    :root {
        --ventire-navy:  #0F3D5C;
        --ventire-blue:  #2A6F97;
        --ventire-green: #2E8B57;
        --ventire-amber: #E8A33D;
        --ventire-red:   #C04D3D;
        --ventire-bg:    #F5F7FA;
        --ventire-card:  #FFFFFF;
        --ventire-border:#E2E8F0;
        --ventire-text:  #1F2A37;
        --ventire-muted: #6B7280;
    }

    /* ---------- Fond & typographie globaux ---------- */
    .stApp { background-color: var(--ventire-bg); }
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, Helvetica, Arial, sans-serif;
        color: var(--ventire-text);
    }

    /* ---------- Conteneur de contenu centré (max 900px) ---------- */
    .block-container {
        max-width: 900px !important;
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
    }

    /* ---------- En-tête de page ---------- */
    .ventire-header {
        border-left: 5px solid var(--ventire-green);
        padding: 0.4rem 0 0.4rem 1rem;
        margin-bottom: 0.8rem;
    }
    .ventire-header h1 {
        font-size: 2rem; font-weight: 700; margin: 0;
        color: var(--ventire-navy); letter-spacing: -0.5px;
    }
    .ventire-header p { margin: 0.2rem 0 0 0; color: var(--ventire-muted); font-size: 0.95rem; }

    /* ---------- Chips / badges de corpus ---------- */
    .ventire-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; }
    .ventire-chip {
        font-size: 0.72rem; font-weight: 600; padding: 0.2rem 0.6rem;
        border-radius: 999px; line-height: 1.4; white-space: nowrap;
    }
    .chip-neuf   { background: #E6F4EC; color: #1E6B3E; border: 1px solid #BFE3CE; }
    .chip-exist  { background: #FBF0DD; color: #9A6A1E; border: 1px solid #F0D8AE; }
    .chip-erp    { background: #E1EDF6; color: #1C4E73; border: 1px solid #BFDAEE; }

    /* ---------- Cartes génériques ---------- */
    .ventire-card {
        background: var(--ventire-card); border: 1px solid var(--ventire-border);
        border-radius: 12px; padding: 1rem 1.2rem; margin: 0.5rem 0;
        box-shadow: 0 1px 2px rgba(15,61,92,0.04);
    }
    .ventire-card-title {
        font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.5px; color: var(--ventire-navy); margin: 0 0 0.4rem 0;
    }

    /* ---------- Statut sidebar ---------- */
    .ventire-status { list-style: none; padding: 0; margin: 0; }
    .ventire-status li {
        display: flex; align-items: center; gap: 0.5rem;
        font-size: 0.85rem; padding: 0.25rem 0; color: var(--ventire-text);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
    .dot-ok   { background: var(--ventire-green); }
    .dot-warn { background: var(--ventire-amber); }
    .dot-info { background: var(--ventire-blue); }

    /* ---------- Suggestions (état vide) ---------- */
    .ventire-suggest {
        display: flex; flex-direction: column; gap: 0.5rem; margin-top: 0.6rem;
    }
    .ventire-suggest-btn {
        background: var(--ventire-card); border: 1px solid var(--ventire-border);
        border-radius: 10px; padding: 0.7rem 0.9rem; cursor: pointer;
        font-size: 0.88rem; color: var(--ventire-text); text-align: left;
        transition: all 0.15s ease;
    }
    .ventire-suggest-btn:hover {
        border-color: var(--ventire-blue); background: #EEF5FB;
        transform: translateY(-1px);
    }
    .ventire-suggest-btn .k {
        font-size: 0.72rem; color: var(--ventire-blue); font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.4px; display: block; margin-bottom: 0.15rem;
    }

    /* ---------- Cartes de source ---------- */
    .ventire-source-meta {
        display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.4rem;
    }
    .ventire-badge {
        font-size: 0.7rem; font-weight: 600; padding: 0.15rem 0.55rem;
        border-radius: 6px; text-transform: uppercase; letter-spacing: 0.3px;
    }
    .badge-neuf   { background: #E6F4EC; color: #1E6B3E; }
    .badge-exist  { background: #FBF0DD; color: #9A6A1E; }
    .badge-erp    { background: #E1EDF6; color: #1C4E73; }
    .badge-neutral{ background: #EEF1F5; color: #5B6672; }
    .ventire-filecode {
        font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
        font-size: 0.78rem; color: var(--ventire-muted);
    }

    /* ---------- Barre de pertinence ---------- */
    .ventire-score-row { display: flex; align-items: center; gap: 0.5rem; margin: 0.3rem 0 0.5rem; }
    .ventire-score-bar {
        flex: 1; height: 6px; background: #ECEFF3; border-radius: 999px; overflow: hidden;
    }
    .ventire-score-fill { height: 100%; border-radius: 999px; }
    .ventire-score-label {
        font-size: 0.72rem; font-weight: 600; color: var(--ventire-muted); min-width: 42px; text-align: right;
    }

    .ventire-quote {
        border-left: 3px solid var(--ventire-border); padding: 0.4rem 0.8rem;
        margin: 0.3rem 0 0; color: #3A4654; font-size: 0.85rem; background: #FAFBFC;
        border-radius: 0 6px 6px 0;
    }

    /* ---------- Ligne méta RAG ---------- */
    .ventire-meta {
        font-size: 0.74rem; color: var(--ventire-muted); margin-top: 0.4rem;
        display: flex; gap: 0.8rem; flex-wrap: wrap;
    }

    /* ---------- Pied de page ---------- */
    .ventire-footer {
        margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid var(--ventire-border);
        text-align: center; color: var(--ventire-muted); font-size: 0.75rem;
    }

    /* ---------- Feedback ---------- */
    .ventire-feedback { margin-top: 0.6rem; display: flex; gap: 0.5rem; align-items: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# CONSTANTES MÉTIER (conservées à l'identique)
# =============================================================================
STORAGE_DIR = "./storage_re2020"

# Messages affichés quand le système détecte une question hors-périmètre
# (tous les chunks sous le seuil MIN_RELEVANCE_SCORE → LlamaIndex retourne vide)
HORS_PERIMETRE_RESPONSES = [
    "Empty Response",
    "empty response",
    "",
    "None",
]

# Corpus affiché dans les chips et le message hors-périmètre
CORPUS_SEGMENTS = [
    ("🏠 Résidentiel Neuf", "neuf", "RE2020 · Arrêté 1982"),
    ("🏚️ Résidentiel Existant", "exist", "Décret décence 2002 · RSDT 1978"),
    ("🏫 ERP — Qualité de l'air", "erp", "Arrêté 2016 modifié"),
    ("🔥 ERP — Sécurité incendie", "erp", "Arrêté 2025"),
]

# Questions d'exemple pour guider le démarrage (état vide)
SUGGESTED_QUESTIONS = [
    ("RE2020 · Débits", "Quel est le débit de ventilation en cuisine pour un T3 dans un bâtiment neuf ?"),
    ("Neuf vs Existant", "Compare le débit en cuisine entre un T3 existant et un bâtiment neuf."),
    ("ERP · Sécurité", "Quelles sont les exigences de sécurité incendie pour la ventilation en ERP ?"),
    ("Qualité de l'air", "Quels sont les seuils de qualité de l'air intérieur en ERP ?"),
]


# =============================================================================
# HELPERS DE RENDU (affichage uniquement — ne touche pas à la logique métier)
# =============================================================================
def segment_badge_class(segment: str) -> str:
    """Retourne la classe CSS du badge selon le segment de la source."""
    seg = (segment or "").upper()
    if "NEUF" in seg or "RE2020" in seg:
        return "badge-neuf"
    if "EXIST" in seg:
        return "badge-exist"
    if "ERP" in seg:
        return "badge-erp"
    return "badge-neutral"


def score_fill_style(score: float) -> str:
    """Calcule la couleur et largeur de la barre de pertinence selon le score."""
    pct = max(0.0, min(1.0, score)) * 100
    if score >= 0.5:
        color = "#2E8B57"   # vert
    elif score >= 0.2:
        color = "#E8A33D"   # ambre
    else:
        color = "#C04D3D"   # rouge
    return f"width:{pct:.1f}%; background:{color};"


def render_header():
    """En-tête de page + chips du corpus."""
    st.markdown(
        """
        <div class="ventire-header">
            <h1>⚡ VentiRE</h1>
            <p>Votre Copilote Réglementaire &amp; Technique d'Arbitrage</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    chips = "".join(
        f'<span class="ventire-chip chip-{seg}">{label} — {detail}</span>'
        for label, seg, detail in CORPUS_SEGMENTS
    )
    st.markdown(f'<div class="ventire-chips">{chips}</div>', unsafe_allow_html=True)


def render_welcome_card():
    """Carte d'accueil + suggestions de questions (état vide)."""
    st.markdown(
        """
        <div class="ventire-card">
            <div class="ventire-card-title">👋 Bienvenue</div>
            Je suis <strong>VentiRE</strong>, votre copilote réglementaire. Posez-moi une question
            technique sur la ventilation et la réglementation énergétique, ou choisissez un exemple ci-dessous.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**💡 Suggestions de questions :**")
    cols = st.columns(2)
    for idx, (kicker, question) in enumerate(SUGGESTED_QUESTIONS):
        with cols[idx % 2]:
            if st.button(
                question, key=f"suggest_{idx}", help="Cliquez pour poser cette question"
            ):
                # On stocke la question et on déclenche le rerun pour la traiter
                st.session_state.pending_query = question
                st.rerun()


# =============================================================================
# LOGIQUE MÉTIER (inchangée par rapport à la version originale)
# =============================================================================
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


# =============================================================================
# INITIALISATION DE LA SESSION
# =============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None
if "pdf_cache_len" not in st.session_state:
    st.session_state.pdf_cache_len = 0

# Feedback par index de message assistant (stocké en session uniquement)
if "feedback" not in st.session_state:
    st.session_state.feedback = {}

# Question en attente (issue d'une suggestion cliquable)
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# =============================================================================
# EN-TÊTE + ÉTAT VIDE
# =============================================================================
render_header()

# Message d'accueil affiché tant qu'aucun échange n'a eu lieu
if not st.session_state.messages:
    render_welcome_card()


# =============================================================================
# BARRE LATÉRALE — carte de statut unifiée + section session
# =============================================================================
with st.sidebar:
    st.markdown("#### ⚙️ Configuration active")

    # --- Carte de statut (remplace la pile de st.success/warning) ---
    reranker_on = bool(os.environ.get("COHERE_API_KEY"))
    status_rows = [
        ("dot-ok", "Embedding — MiniLM Multilingual"),
        ("dot-ok", "LLM — Mistral (Ollama Local)"),
        ("dot-ok" if reranker_on else "dot-warn",
         "Reranker Cohere v3 — " + ("actif" if reranker_on else "désactivé")),
        ("dot-ok", "Filtre pertinence — seuil 0.05"),
        ("dot-info", "Corpus — 7 documents typés"),
    ]
    status_html = "".join(
        f'<li><span class="dot {cls}"></span>{txt}</li>' for cls, txt in status_rows
    )
    st.markdown(
        f'<div class="ventire-card"><div class="ventire-card-title">Pipeline RAG</div>'
        f'<ul class="ventire-status">{status_html}</ul></div>',
        unsafe_allow_html=True,
    )
    if not reranker_on:
        st.caption("💡 Définissez `COHERE_API_KEY` pour activer le reranking.")

    # --- Section session ---
    nb_echanges = len(st.session_state.qa_history)
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    st.markdown("#### 🗂️ Session")
    st.metric("Échanges en session", nb_echanges)

    if nb_echanges > 0:
        if st.button("🗑️ Réinitialiser la session", use_container_width=True):
            st.session_state.qa_history = []
            st.session_state.pdf_bytes = None
            st.session_state.pdf_cache_len = 0
            st.session_state.messages = []
            st.session_state.feedback = {}
            st.session_state.pending_query = None
            st.rerun()

    # --- Export PDF dans la sidebar pour libérer l'espace principal ---
    if st.session_state.qa_history and st.session_state.pdf_bytes:
        st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
        st.download_button(
            label=f"📥 Télécharger le rapport ({nb_echanges} échange(s))",
            data=st.session_state.pdf_bytes,
            file_name=f"rapport_ventire_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="pdf_download_btn",
        )

    st.markdown(
        '<div class="ventire-footer">VentiRE · Copilote réglementaire — démo</div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# HISTORIQUE DU CHAT (rendu des échanges précédents)
# =============================================================================
assistant_msg_indices = [
    i for i, m in enumerate(st.session_state.messages) if m["role"] == "assistant"
]

for render_idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.write(message["content"])

        # Affichage des sources et feedback uniquement pour les messages assistant
        if message["role"] == "assistant" and message.get("sources"):
            sources = message["sources"]
            with st.expander(f"📚 Sources du corpus ({len(sources)})"):
                for source in sources:
                    file_name = source.get("file_name", "Fichier inconnu")
                    segment = source.get("segment", "")
                    annee = source.get("annee", "—")
                    score = source.get("score", 0.0)
                    excerpt = source.get("excerpt", "")

                    badge_cls = segment_badge_class(segment)
                    segment_label = (segment or "Non spécifié").upper()

                    st.markdown(
                        f"""
                        <div class="ventire-card" style="margin:0.3rem 0;">
                            <div class="ventire-source-meta">
                                <span class="ventire-badge {badge_cls}">{segment_label}</span>
                                <span class="ventire-filecode">{file_name}</span>
                                <span class="ventire-filecode">· {annee}</span>
                            </div>
                            <div class="ventire-score-row">
                                <div class="ventire-score-bar">
                                    <div class="ventire-score-fill" style="{score_fill_style(score)}"></div>
                                </div>
                                <span class="ventire-score-label">{score:.2f}</span>
                            </div>
                            <div class="ventire-quote">« {excerpt} »</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # Feedback sous chaque réponse assistant
        if message["role"] == "assistant":
            msg_pos = assistant_msg_indices[render_idx] if render_idx < len(assistant_msg_indices) else render_idx
            current = st.session_state.feedback.get(msg_pos)
            fcols = st.columns([1, 1, 6])
            with fcols[0]:
                if st.button("👍", key=f"fb_up_{msg_pos}", disabled=(current == "up")):
                    st.session_state.feedback[msg_pos] = "up"
                    st.rerun()
            with fcols[1]:
                if st.button("👎", key=f"fb_down_{msg_pos}", disabled=(current == "down")):
                    st.session_state.feedback[msg_pos] = "down"
                    st.rerun()
            with fcols[2]:
                if current == "up":
                    st.markdown(
                        '<span style="font-size:0.78rem;color:#2E8B57;">✓ Merci pour votre retour</span>',
                        unsafe_allow_html=True,
                    )
                elif current == "down":
                    st.markdown(
                        '<span style="font-size:0.78rem;color:#C04D3D;">✓ Retour enregistré — nous enquêtons sur cette réponse</span>',
                        unsafe_allow_html=True,
                    )


# =============================================================================
# SAISIE UTILISATEUR (chat ou suggestion cliquable)
# =============================================================================
# Une suggestion cliquable est convertie en "query" comme si elle venait du chat_input
query = st.chat_input("Posez votre question réglementaire ici...")
if st.session_state.pending_query and not query:
    query = st.session_state.pending_query
    st.session_state.pending_query = None

if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        # --- Appel au moteur RAG avec mesure du temps de réponse ---
        t0 = time.perf_counter()
        meta = {"nb_sources": 0, "avg_score": None, "elapsed": 0.0}
        with st.spinner(" Recherche hybride et arbitrage sémantique en cours..."):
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
                    response_text = (
                        "❓ **Question hors périmètre documentaire.**\n\n"
                        "Je n'ai pas trouvé d'information pertinente dans mon corpus pour répondre à cette question.\n\n"
                        "Mon corpus couvre : la ventilation résidentielle neuf (RE2020, Arrêté 1982), "
                        "la ventilation résidentielle existante (Décret 30/01/2002, RSDT 1978), "
                        "la qualité de l'air intérieur ERP (Arrêté 2016 modifié) et la sécurité incendie "
                        "ventilation ERP (Arrêté 2025)."
                    )
                    rag_response = None

            except Exception as e:
                response_text = f"❌ Erreur technique : {e}"
                rag_response = None

        elapsed = time.perf_counter() - t0
        meta["elapsed"] = elapsed

        # --- Rendu de la réponse ---
        st.write(response_text)

        # --- Préparation des sources pour rendu persistant ---
        sources_data = []
        if rag_response and hasattr(rag_response, "source_nodes") and rag_response.source_nodes:
            scores = []
            for idx, source in enumerate(rag_response.source_nodes):
                m = source.node.metadata
                score = source.score if source.score else 0.0
                sources_data.append({
                    "file_name": m.get("file_name", "Fichier inconnu"),
                    "segment": m.get("segment", ""),
                    "annee": m.get("annee", "Inconnue"),
                    "score": score,
                    "excerpt": (source.node.text or "")[:400],
                })
                scores.append(score)

            meta["nb_sources"] = len(sources_data)
            meta["avg_score"] = (sum(scores) / len(scores)) if scores else None

            # --- Affichage des sources ---
            with st.expander(f"📚 Sources du corpus ({len(sources_data)})"):
                for source in sources_data:
                    badge_cls = segment_badge_class(source["segment"])
                    segment_label = (source["segment"] or "Non spécifié").upper()

                    st.markdown(
                        f"""
                        <div class="ventire-card" style="margin:0.3rem 0;">
                            <div class="ventire-source-meta">
                                <span class="ventire-badge {badge_cls}">{segment_label}</span>
                                <span class="ventire-filecode">{source["file_name"]}</span>
                                <span class="ventire-filecode">· {source["annee"]}</span>
                            </div>
                            <div class="ventire-score-row">
                                <div class="ventire-score-bar">
                                    <div class="ventire-score-fill" style="{score_fill_style(source["score"])}"></div>
                                </div>
                                <span class="ventire-score-label">{source["score"]:.2f}</span>
                            </div>
                            <div class="ventire-quote">« {source["excerpt"]} »</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # --- Ligne méta RAG (transparence) ---
        avg = f"{meta['avg_score']:.2f}" if meta["avg_score"] is not None else "—"
        st.markdown(
            f'<div class="ventire-meta">'
            f'<span>⚡ {meta["nb_sources"]} source(s) extraite(s)</span>'
            f'<span>📊 score moyen : {avg}</span>'
            f'<span>⏱ {meta["elapsed"]:.2f}s</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        # --- Sauvegarde dans l'historique d'affichage ---
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "sources": sources_data,
        })

        # --- Accumulation dans l'historique d'export PDF ---
        if rag_response is not None:
            st.session_state.qa_history.append({
                "query": query,
                "response": response_text,
                "source_nodes": (
                    rag_response.source_nodes
                    if hasattr(rag_response, "source_nodes") else []
                ),
            })

        # --- Feedback immédiat pour cette nouvelle réponse ---
        msg_pos = len(st.session_state.messages) - 1
        current = st.session_state.feedback.get(msg_pos)
        fcols = st.columns([1, 1, 6])
        with fcols[0]:
            if st.button("👍", key=f"fb_up_{msg_pos}", disabled=(current == "up")):
                st.session_state.feedback[msg_pos] = "up"
                st.rerun()
        with fcols[1]:
            if st.button("👎", key=f"fb_down_{msg_pos}", disabled=(current == "down")):
                st.session_state.feedback[msg_pos] = "down"
                st.rerun()


# =============================================================================
# EXPORT PDF DE LA SESSION COMPLÈTE (régénération uniquement si nécessaire)
# =============================================================================
if st.session_state.qa_history:
    nb = len(st.session_state.qa_history)

    # Régénération du PDF uniquement si un nouvel échange a été ajouté
    if st.session_state.pdf_cache_len != nb:
        try:
            st.session_state.pdf_bytes = generate_rag_pdf(st.session_state.qa_history)
            st.session_state.pdf_cache_len = nb
        except Exception as e:
            st.error(f"❌ Erreur génération PDF : {e}")
