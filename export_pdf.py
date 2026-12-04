import os
import sys
from fpdf import FPDF, XPos, YPos
from datetime import datetime

# Détection automatique du chemin des polices DejaVu selon le système
# DejaVu supporte nativement l'Unicode — résout définitivement le problème
# des accents français (é, è, à, ç...) sans dégradation
_FONT_DIRS = {
    "linux": "/usr/share/fonts/truetype/dejavu/",
    "win32": "C:/Windows/Fonts/",
    "darwin": "/Library/Fonts/",
}
_FONT_DIR = _FONT_DIRS.get(sys.platform, _FONT_DIRS["linux"])

# Fallback Helvetica si DejaVu absent
_USE_UNICODE = all(
    os.path.exists(os.path.join(_FONT_DIR, f))
    for f in ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"]
)


class VentiREReport(FPDF):
    def __init__(self):
        super().__init__()
        if _USE_UNICODE:
            self.add_font("DejaVu", "",  os.path.join(_FONT_DIR, "DejaVuSans.ttf"))
            self.add_font("DejaVu", "B", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf"))
            self.add_font("DejaVu", "I", os.path.join(_FONT_DIR, "DejaVuSans-Oblique.ttf"))
            self._font = "DejaVu"
        else:
            self._font = "Helvetica"

    def header(self):
        self.set_font(self._font, "B", 12)
        self.set_text_color(44, 62, 80)
        self.cell(
            0, 10,
            _safe("VentiRE - Rapport d'Arbitrage Réglementaire"),
            border="B",
            new_x=XPos.LMARGIN, new_y=YPos.NEXT
        )
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font(self._font, "I", 8)
        self.set_text_color(127, 140, 141)
        date_str = datetime.now().strftime("%d/%m/%Y %H:%M")
        self.cell(
            0, 10,
            _safe(f"Généré le {date_str} par VentiRE Copilote"),
            border="T", align="L"
        )
        self.set_x(-25)
        self.cell(0, 10, f"Page {self.page_no()}", align="R")


def _safe(text: str) -> str:
    """
    Nettoyage du texte selon le mode de police actif.
    Mode DejaVu (Unicode) : supprime uniquement les émojis non affichables.
    Mode Helvetica (fallback latin-1) : normalise aussi les accents français.
    """
    if not text:
        return ""
    emoji_map = {
        "⚡": "", "✔": "[OK]", "❌": "[ERR]", "⚠️": "[!]",
        "✅": "[OK]", "🧠": "", "🔍": "", "📥": "", "📄": "",
        "🚀": "", "💾": "", "📁": "",
    }
    for char, repl in emoji_map.items():
        text = text.replace(char, repl)

    if not _USE_UNICODE:
        accent_map = {
            "é": "e", "è": "e", "ê": "e", "ë": "e",
            "à": "a", "â": "a", "ä": "a",
            "ô": "o", "ö": "o", "ù": "u", "û": "u", "ü": "u",
            "î": "i", "ï": "i", "ç": "c",
            "É": "E", "È": "E", "À": "A", "Ç": "C",
            "\u2019": "'", "\u2018": "'", "\u2013": "-", "\u2014": "--",
        }
        for char, repl in accent_map.items():
            text = text.replace(char, repl)
        # Cohérence : encodage latin-1 dans les deux branches du fallback
        text = text.encode("latin-1", "ignore").decode("latin-1")

    return text


def generate_rag_pdf(qa_history: list) -> bytes:
    """
    Génère un rapport PDF multi-échanges pour la session complète.

    Args:
        qa_history : liste de dicts {query, response, source_nodes}
                     accumulés pendant la session Streamlit.

    Returns:
        bytes : flux PDF prêt pour st.download_button.

    Raises:
        ValueError   : si qa_history est vide.
        RuntimeError : si la génération échoue, avec message explicite.
    """
    if not qa_history:
        raise ValueError("qa_history est vide — aucun échange à exporter.")

    try:
        pdf = VentiREReport()
        font = pdf._font

        for i, exchange in enumerate(qa_history):
            pdf.add_page()

            # Numéro d'échange
            pdf.set_font(font, "B", 10)
            pdf.set_text_color(127, 140, 141)
            pdf.cell(
                0, 6,
                _safe(f"Échange #{i + 1} / {len(qa_history)}"),
                new_x=XPos.LMARGIN, new_y=YPos.NEXT
            )
            pdf.set_draw_color(220, 220, 220)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(4)

            # SECTION 1 : Question
            pdf.set_font(font, "B", 11)
            pdf.set_text_color(211, 84, 0)
            pdf.cell(0, 8, _safe("Question posée :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font(font, "", 10)
            pdf.set_text_color(0, 0, 0)
            pdf.multi_cell(0, 5, _safe(exchange.get("query", "")))
            pdf.ln(5)

            # SECTION 2 : Réponse du LLM
            pdf.set_font(font, "B", 11)
            pdf.set_text_color(44, 62, 80)
            pdf.cell(0, 8, _safe("Synthèse et Analyse du Copilote :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font(font, "", 10)
            pdf.set_text_color(0, 0, 0)
            pdf.multi_cell(0, 5, _safe(exchange.get("response", "")))
            pdf.ln(8)

            # SECTION 3 : Sources
            source_nodes = exchange.get("source_nodes", [])
            if source_nodes:
                pdf.set_font(font, "B", 11)
                pdf.set_text_color(39, 174, 96)
                pdf.cell(
                    0, 8, _safe("Pièces justificatives et Sources extraites :"),
                    new_x=XPos.LMARGIN, new_y=YPos.NEXT
                )
                pdf.ln(2)

                for idx, source in enumerate(source_nodes):
                    meta = source.node.metadata
                    file_name = meta.get("file_name", "Document inconnu")
                    segment = meta.get("segment", "Non spécifié").upper()
                    annee = meta.get("annee", "Inconnue")
                    score = source.score if source.score else 0.0

                    pdf.set_font(font, "B", 9)
                    pdf.set_text_color(52, 73, 94)
                    header = (
                        f"Source #{idx + 1} : {file_name} | "
                        f"Application : {segment} ({annee}) "
                        f"[Score: {score:.4f}]"
                    )
                    pdf.cell(0, 5, _safe(header), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

                    pdf.set_font(font, "I", 9)
                    pdf.set_text_color(127, 140, 141)
                    pdf.multi_cell(0, 4, _safe(f" {source.node.text[:400]}... "))
                    pdf.ln(4)

        raw = pdf.output()
        # Cohérence : latin-1 dans les deux branches du fallback
        return bytes(raw) if not isinstance(raw, str) else raw.encode("latin-1", errors="ignore")

    except Exception as e:
        raise RuntimeError(f"Erreur lors de la génération du PDF : {e}") from e
