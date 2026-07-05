import os
from pathlib import Path

import pymupdf4llm

# Aucune clé API requise — pipeline 100% local et open source
# LlamaParse (cloud payant) remplacé par pymupdf4llm (MIT License)
# pymupdf4llm utilise PyMuPDF en interne : meilleur parseur PDF Python
# pour les documents techniques avec tableaux et mise en page complexe.

PDF_DIR = Path("./pdfs_a_traiter")
OUTPUT_DIR = Path("./data_source")


def parse_pdf_to_markdown(pdf_path: Path) -> str:
    """
    Convertit un PDF en Markdown structuré via pymupdf4llm.

    Avantages vs LlamaParse :
    - 100% local, aucune dépendance cloud
    - Gratuit et open source (licence MIT)
    - Préserve les tableaux en grilles Markdown
    - Conserve les numéros de page via les séparateurs de page
    - Pas de limite de débit API ni de quota

    Limite connue vs LlamaParse :
    - Moins performant sur les PDFs scannés (images non OCRisées)
    - Pour les PDFs scannés, ajouter tesseract-ocr comme fallback
    """
    md_text = pymupdf4llm.to_markdown(
        str(pdf_path),
        # Conserve les sauts de page explicites pour la traçabilité des sources
        page_chunks=False,
        # Préserve les tableaux en format Markdown natif
        table_strategy="lines_strict",
    )
    return md_text


def parse_pdf_to_chunks(pdf_path: Path) -> list[dict]:
    """
    Version alternative : retourne les chunks par page avec métadonnées.
    Utile si tu veux conserver les numéros de page dans l'index.
    Retourne une liste de dicts {text, metadata{page, file_name}}.
    """
    chunks = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True,  # Un dict par page avec metadata
    )
    return chunks


def parse_all_pdfs():
    # Création des dossiers si nécessaires
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"📁 Aucun fichier PDF trouvé dans {PDF_DIR}. Déposez-y vos documents.")
        return

    print(f"📚 {len(pdf_files)} document(s) détecté(s) — parsing 100% local (pymupdf4llm).")
    print("ℹ️  Aucune clé API requise, aucune donnée envoyée à un service cloud.\n")

    success_count = 0
    error_count = 0

    for pdf_path in pdf_files:
        output_md_path = OUTPUT_DIR / f"{pdf_path.stem}.md"
        print(f"🚀 [Parsing] Traitement de : {pdf_path.name} ...")

        try:
            # Parsing principal : PDF → Markdown structuré
            md_text = parse_pdf_to_markdown(pdf_path)

            if not md_text or len(md_text.strip()) < 100:
                print(f"⚠️  Attention : contenu extrait très court pour {pdf_path.name}.")
                print(f"   → Ce PDF est peut-être scanné (images). Vérifiez manuellement le .md généré.")

            # Sauvegarde avec encodage UTF-8 (pymupdf4llm gère nativement l'UTF-8)
            with open(output_md_path, "w", encoding="utf-8") as f:
                f.write(f"# Source : {pdf_path.name}\n\n")
                f.write(md_text)

            # Log de contrôle : taille du fichier généré
            size_kb = output_md_path.stat().st_size / 1024
            print(f"✅ Converti avec succès → {output_md_path.name} ({size_kb:.1f} Ko)")
            success_count += 1

        except Exception as e:
            print(f"❌ Erreur lors du traitement de {pdf_path.name} : {e}")
            error_count += 1

    # Résumé final
    print(f"\n{'='*50}")
    print(f"✅ {success_count} document(s) converti(s) avec succès.")
    if error_count:
        print(f"❌ {error_count} document(s) en erreur — vérifiez les logs ci-dessus.")
    print(f"📂 Fichiers Markdown disponibles dans : {OUTPUT_DIR}/")
    print("➡️  Vous pouvez maintenant lancer : python etape_2_indexing.py")


if __name__ == "__main__":
    parse_all_pdfs()