import os
from datetime import datetime

import streamlit as st

from RAG_Engin2 import load_index_and_nodes, run_french_rag_system
from pdf_generator import generate_rag_pdf

# ── Configuration page ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VentiRE — Copilote Réglementaire",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Professionnel - Thème Sombre Premium ──────────────────────────────────
st.markdown("""
<style>
  /* Palette de couleurs Sombres Professionnelles */
  :root {
    --bg-main:         #0E1117;
    --bg-card:         #1A1F2C;
    --bg-card-hover:   #242B3D;
    --border-color:    #2E374A;
    
    --text-main:       #E2E8F0;
    --text-muted:      #94A3B8;
    --accent-blue:     #3B82F6;
    --accent-emerald:  #10B981;
    --accent-amber:    #F59E0B;
    --accent-rose:     #F43F5E;
  }

  /* Fond de l'application et conteneur */
  .stApp { background-color: var(--bg-main); color: var(--text-main); }
  .block-container { padding-top: 2rem !important; max-width: 1000px; }

  /* Header principal */
  .ventire-header {
    display: flex; align-items: center; gap: 16px;
    padding: 20px 24px; margin-bottom: 20px;
    background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
  }
  .ventire-header h1 {
    font-size: 1.6rem; font-weight: 700;
    margin: 0; letter-spacing: -0.01em; color: #FFFFFF !important;
  }
  .ventire-header p {
    font-size: 0.85rem; color: var(--text-muted);
    margin: 4px 0 0; font-family: monospace;
  }
  .ventire-badge {
    font-size: 0.7rem; font-family: monospace;
    background: rgba(59, 130, 246, 0.2); 
    color: #93C5FD;
    border: 1px solid rgba(59, 130, 246, 0.4);
    padding: 4px 10px; border-radius: 4px;
    margin-left: auto; white-space: nowrap;
  }

  /* Badges de segment ajustés pour fond sombre */
  .badge {
    display: inline-block; font-size: 0.72rem; font-family: monospace;
    padding: 4px 10px; border-radius: 4px; font-weight: 600;
    margin-right: 6px; margin-bottom: 6px;
  }
  .badge-neuf     { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); }
  .badge-existant { background: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.3); }
  .badge-erp      { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.3); }
  .badge-inconnu  { background: rgba(148, 163, 184, 0.15); color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.3); }
  
  .badge-high     { background: rgba(16, 185, 129, 0.2); color: #34D399; }
  .badge-medium   { background: rgba(245, 158, 11, 0.2); color: #FBBF24; }
  .badge-low      { background: rgba(244, 63, 94, 0.2); color: #FB7185; }

  /* Hors périmètre & Clarification */
  .hors-perimetre {
    border: 1px solid rgba(244, 63, 94, 0.4);
    border-radius: 6px; padding: 16px 20px;
    background: rgba(244, 63, 94, 0.08); margin: 12px 0;
    color: #FDA4AF;
  }
  .clarification-card {
    border: 1px solid rgba(245, 158, 11, 0.4); border-radius: 6px;
    padding: 16px 20px; background: rgba(245, 158, 11, 0.08); margin: 12px 0;
    color: #FDE68A;
  }

  /* Cartes de sources */
  .source-card {
    border-left: 4px solid var(--accent-blue);
    padding: 14px; margin-bottom: 12px;
    background: var(--bg-card); border-radius: 0 6px 6px 0;
    border-top: 1px solid var(--border-color);
    border-right: 1px solid var(--border-color);
    border-bottom: 1px solid var(--border-color);
  }
  .source-card.erp { border-left-color: var(--accent-amber); }
  
  .source-filename {
    font-family: monospace; font-size: 0.8rem;
    color: #FFFFFF; font-weight: 600; margin-bottom: 4px;
  }
  .source-score {
    font-family: monospace; font-size: 0.75rem;
    color: var(--accent-emerald); font-weight: 600; margin-top: 4px;
  }
  .source-excerpt {
    font-size: 0.86rem; color: var(--text-muted);
    margin-top: 8px; font-style: italic;
    border-top: 1px solid var(--border-color); padding-top: 8px;
  }

  /* Sidebar Métiers */
  [data-testid="stSidebar"] {
    background-color: #111827 !important;
    border-right: 1px solid var(--border-color);
  }
  [data-testid="stSidebar"] * { color: #E2E8F0 !important; }
  [data-testid="stSidebar"] h3 {
    color: #FFFFFF !important; font-size: 0.85rem !important;
    text-transform: uppercase; letter-spacing: 0.06em;
    border-bottom: 1px solid var(--border-color);
    padding-bottom: 8px; margin-bottom: 14px;
  }
  
  .status-row {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 0; font-size: 0.82rem;
    border-bottom: 1px solid rgba(255,255,255,0.04);
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .dot-green  { background: var(--accent-emerald); box-shadow: 0 0 8px var(--accent-emerald); }
  .dot-orange { background: var(--accent-amber); box-shadow: 0 0 8px var(--accent-amber); }
  .dot-grey   { background: #64748B; }

  /* Ajustements natifs Streamlit Sombre */
  [data-testid="stChatMessage"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 8px !important;
  }
  
  /* Bouton d'export PDF */
  .stDownloadButton button {
    background: var(--accent-blue) !important;
    color: white !important; border: none !important;
    font-family: monospace !important; font-size: 0.85rem !important;
    font-weight: 600 !important;
    padding: 10px 20px !important; border-radius: 6px !important;
    width: 100% !important; transition: all 0.2s ease;
  }
  .stDownloadButton button:hover {
    background: #2563EB !important; transform: translateY(-1px);
  }

  /* Inputs et titres génériques */
  hr { border-color: var(--border-color) !important; }
  h2, h3, h4 { color: #FFFFFF !important; }
  .stMarkdown p { color: var(--text-main); }
</style>
""", unsafe_allow_html=True)

STORAGE_DIR = "./storage_re2020"

# ── Cache index ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Chargement du corpus réglementaire...")
def get_index():
    return load_index_and_nodes(STORAGE_DIR)

# ── Session state ─────────────────────────────────────────────────────────────
defaults = {
    "messages": [{
        "role": "assistant",
        "content": (
            "Bonjour ! Je suis **VentiRE**, votre copilote réglementaire.\n\n"
            "Je vous aide à interroger la réglementation française sur la ventilation "
            "et la qualité de l'air dans les bâtiments.\n\n"
            "**Exemples de questions :**\n"
            "- *Quel est le débit minimal en cuisine pour un T4 neuf RE2020 ?*\n"
            "- *Dans une crèche, quels polluants doit-on surveiller ?*\n"
            "- *Peut-on raccorder un appareil à gaz sur une VMC en ERP ?*"
        ),
        "meta": None,
    }],
    "qa_history":    [],
    "pdf_bytes":     None,
    "pdf_cache_len": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ VentiRE v2")

    cohere_active = bool(os.environ.get("COHERE_API_KEY"))

    def row(dot, label):
        return f'<div class="status-row"><div class="status-dot {dot}"></div>{label}</div>'

    st.markdown(
        row("dot-green",  "Mistral 7B · Ollama local") +
        row("dot-green",  "MiniLM Multilingue · FastEmbed") +
        row("dot-green" if cohere_active else "dot-orange",
            "Cohere Rerank v3" if cohere_active else "Reranker désactivé") +
        row("dot-green",  "QueryAnalyzer · Actif") +
        row("dot-green",  "Filtre hors-périmètre · 0.05") +
        row("dot-green",  "Validation sources · Active"),
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("### 📚 Corpus — 6 documents")
    corpus = [
        ("🏠", "Arrêté 1982 · Aération logements neufs"),
        ("🏠", "RE2020 · Performance énergétique"),
        ("🏠", "Protocole VMC · Vérification RE2020"),
        ("🏚️", "Décret 2002 · Logement décent"),
        ("🏫", "Arrêté QAI 2016 · ERP"),
        ("🔥", "Arrêté Incendie 2025 · ERP"),
    ]
    for icon, label in corpus:
        st.markdown(
            f'<div class="status-row">'
            f'<span style="font-size:0.9rem; margin-right:4px;">{icon}</span>'
            f'<span style="font-size:0.78rem; color:var(--text-muted);">{label}</span></div>',
            unsafe_allow_html=True
        )

    nb = len(st.session_state.qa_history)
    if nb > 0:
        st.markdown("---")
        st.metric("Échanges en session", nb)
        if st.button("🗑️ Nouvelle session", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v if not isinstance(v, list) else (
                    [v[0]] if k == "messages" else []
                )
            st.rerun()

# ── Header principal ──────────────────────────────────────────────────────────
st.markdown("""
<div class="ventire-header">
  <div>
    <h1>⚡ VentiRE</h1>
    <p>Copilote réglementaire · Ventilation & Qualité de l'air · France</p>
  </div>
  <div class="ventire-badge">v2 · 6 documents · Local & Confidentiel</div>
</div>
""", unsafe_allow_html=True)

# ── Historique ────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("meta"):
            m = msg["meta"]
            seg_class = {
                "residentiel_neuf":     "badge-neuf",
                "residentiel_existant": "badge-existant",
                "ERP":                  "badge-erp",
            }.get(m["segment"], "badge-inconnu")
            conf_class = f"badge-{m['confidence']}"
            st.markdown(
                f'<span class="badge {seg_class}">{m["segment"].replace("_"," ").upper()}</span>'
                f'<span class="badge {conf_class}">confiance : {m["confidence"]}</span>'
                + ("" if not m["multi_doc"] else
                   '<span class="badge badge-inconnu">multi-documents</span>'),
                unsafe_allow_html=True
            )
        st.markdown(msg["content"])

# ── Saisie ────────────────────────────────────────────────────────────────────
if query := st.chat_input("Posez votre question réglementaire ici..."):
    st.session_state.messages.append({"role": "user", "content": query, "meta": None})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Analyse · Retrieval · Génération..."):
            try:
                if not os.path.exists(STORAGE_DIR):
                    raise FileNotFoundError(
                        "Dossier `./storage_re2020` introuvable.\n"
                        "→ Relancez : `python etape_2_indexing.py`"
                    )
                index, nodes, _ = get_index()
                result = run_french_rag_system(query, index, nodes)
            except Exception as e:
                result = {
                    "response_text": f"❌ Erreur technique : {e}",
                    "source_nodes": [], "analysis": None, "warnings": [],
                    "is_ambiguous": False, "clarification": None, "hors_perimetre": False,
                }

        a = result.get("analysis")

        # Badges segment / confiance
        if a and not result["is_ambiguous"] and not result["hors_perimetre"]:
            seg_class = {
                "residentiel_neuf":     "badge-neuf",
                "residentiel_existant": "badge-existant",
                "ERP":                  "badge-erp",
            }.get(a.segment, "badge-inconnu")
            conf_class = f"badge-{a.confidence}"
            st.markdown(
                f'<span class="badge {seg_class}">'
                f'{a.segment.replace("_"," ").upper()}</span>'
                f'<span class="badge {conf_class}">confiance : {a.confidence}</span>'
                + ("" if not a.multi_doc_required else
                   '<span class="badge badge-inconnu">multi-documents</span>'),
                unsafe_allow_html=True
            )

        # Affichage de la réponse selon le type
        if result["is_ambiguous"]:
            st.markdown(
                f'<div class="clarification-card">'
                f'<strong>🔎 Précisions nécessaires</strong><br><br>'
                f'{result["clarification"].replace(chr(10), "<br>")}'
                f'</div>',
                unsafe_allow_html=True
            )
        elif result["hors_perimetre"]:
            st.markdown(
                f'<div class="hors-perimetre">'
                f'{result["response_text"]}'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(result["response_text"])

        # Avertissements validation
        for w in result.get("warnings", []):
            st.warning(w)

        # Sources
        if result.get("source_nodes"):
            with st.expander(f"📎 {len(result['source_nodes'])} source(s) extraite(s) du corpus"):
                for idx, src in enumerate(result["source_nodes"]):
                    meta      = src.node.metadata
                    fname     = meta.get("file_name", "?")
                    segment   = meta.get("segment", "?")
                    annee     = meta.get("annee", "?")
                    score     = src.score if src.score else 0.0
                    css_class = "source-card erp" if segment == "ERP" else "source-card"
                    st.markdown(
                        f'<div class="{css_class}">'
                        f'<div class="source-filename">📄 {fname}</div>'
                        f'<div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:4px">'
                        f'Segment : {segment} · Année : {annee}</div>'
                        f'<div class="source-score">Score Cohere : {score:.4f}</div>'
                        f'<div class="source-excerpt">'
                        f'« {src.node.text[:350].strip()}… »</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

        # Sauvegarde dans l'historique
        meta_for_msg = None
        if a and not result["is_ambiguous"] and not result["hors_perimetre"]:
            meta_for_msg = {
                "segment":   a.segment,
                "confidence": a.confidence,
                "multi_doc": a.multi_doc_required,
            }
        st.session_state.messages.append({
            "role":    "assistant",
            "content": result["response_text"],
            "meta":    meta_for_msg,
        })

        if (not result["is_ambiguous"] and not result["hors_perimetre"]
                and result.get("source_nodes")):
            st.session_state.qa_history.append({
                "query":        query,
                "response":     result["response_text"],
                "source_nodes": result["source_nodes"],
            })

# ── Export PDF ────────────────────────────────────────────────────────────────
if st.session_state.qa_history:
    nb = len(st.session_state.qa_history)
    if st.session_state.pdf_cache_len != nb:
        try:
            st.session_state.pdf_bytes     = generate_rag_pdf(st.session_state.qa_history)
            st.session_state.pdf_cache_len = nb
        except Exception as e:
            st.error(f"❌ Erreur PDF : {e}")

    if st.session_state.pdf_bytes:
        st.markdown("---")
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(
                f'<div style="font-size:0.82rem;color:var(--text-muted);padding-top:10px;">'
                f'📋 Rapport de session · {nb} échange(s) · '
                f'{datetime.now().strftime("%d/%m/%Y %H:%M")}</div>',
                unsafe_allow_html=True
            )
        with col2:
            st.download_button(
                label="📥 Exporter PDF",
                data=st.session_state.pdf_bytes,
                file_name=f"ventire_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="pdf_dl",
            )