import os
import shutil
import warnings
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Settings
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.fastembed import FastEmbedEmbedding

# Suppression du UserWarning FastEmbed sur le changement de pooling MiniLM
# Ce warning est informatif (changement interne de fastembed >= 0.5.2)
# mais n'impacte pas la qualité des embeddings pour notre usage
warnings.filterwarnings(
    "ignore",
    message=".*mean pooling instead of CLS embedding.*",
    category=UserWarning
)

print("--- [Indexation] Initialisation de l'embedding MiniLM Multilingue ---")
# ALIGNEMENT CRITIQUE : modèle identique à path_4 (query engine)
# Un mismatch ici casse silencieusement tout le retrieval dense
Settings.embed_model = FastEmbedEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
Settings.llm = None

DATA_DIR = Path("./data_source")
STORAGE_DIR = Path("./storage_re2020")

# --- Paramètres de chunking ---
# 512 tokens : taille idéale pour des articles réglementaires courts
# 50 tokens overlap : évite de couper une règle en deux chunks sans contexte
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Seuil de bascule vers le fallback SentenceSplitter :
# si MarkdownNodeParser produit moins de 3 chunks, le Markdown est trop plat
MIN_CHUNKS_THRESHOLD = 3

# Filtre anti micro-chunks :
# les chunks < 100 caractères (en-têtes isolés, numéros d'article seuls,
# lignes de tableau vides) polluent le retrieval sans apporter de contexte.
# Réduire ce seuil si des articles réglementaires très courts sont perdus.
MIN_CHUNK_CHARS = 160


def custom_metadata_hook(file_path: str) -> dict:
    """
    Attribue dynamiquement des métadonnées de classification selon le nom du fichier.

    ORDRE CRITIQUE : du plus spécifique (année exacte) au plus générique.
    Une condition large comme 'erp' peut court-circuiter '2025' si placée avant.

    LIMITE CONNUE : classification basée sur le nom de fichier uniquement.
    Renommer les fichiers avec l'année dans le nom garantit un mapping correct.
    Ex : 'arrete_aeration_existant_2006.md' sera bien classé residentiel_existant.
    """
    file_name = Path(file_path).name.lower()
    metadata = {"file_name": Path(file_path).name}

    if "1982" in file_name:
        metadata.update({
            "doc_type": "arrete_historique",
            "annee": "1982",
            "segment": "residentiel_neuf"
        })
    elif "2006" in file_name:
        metadata.update({
            "doc_type": "reglementation",
            "annee": "2006",
            "segment": "residentiel_existant"
        })
    elif "2025" in file_name:
        # Vérifié AVANT "erp" pour éviter le court-circuit par le filet générique
        metadata.update({
            "doc_type": "securite_incendie",
            "annee": "2025",
            "segment": "ERP"
        })
    elif "2016" in file_name:
        metadata.update({
            "doc_type": "reglementation",
            "annee": "2016",
            "segment": "ERP"
        })
    elif "re2020" in file_name or "protocole" in file_name:
        metadata.update({
            "doc_type": "reglementation",
            "annee": "2020",
            "segment": "residentiel_neuf"
        })
    elif "erp" in file_name:
        # Filet de sécurité générique : seulement si aucune année n'a matché
        metadata.update({
            "doc_type": "reglementation",
            "annee": "inconnue",
            "segment": "ERP"
        })
    else:
        # Segment inconnu : ces documents apparaîtront en [WARN] dans les logs
        # → vérifier leur pertinence pour le corpus ou les renommer
        metadata.update({
            "doc_type": "autres",
            "annee": "inconnue",
            "segment": "general"
        })

    return metadata


def parse_nodes_hybrid(documents: list) -> tuple:
    """
    Stratégie de chunking hybride en deux niveaux :

    Niveau 1 — MarkdownNodeParser (structurel, prioritaire)
        Découpe par en-têtes Markdown (#, ##, ###).
        Idéal si pymupdf4llm a reconnu la structure du document.
        Produit des chunks sémantiquement cohérents (un chunk = un article).

    Niveau 2 — SentenceSplitter (fallback taille fixe)
        Activé si le niveau 1 produit moins de MIN_CHUNKS_THRESHOLD chunks.
        Garantit qu'aucun document ne reste en un seul énorme chunk.

    Post-traitement — Filtre anti micro-chunks
        Supprime les chunks < MIN_CHUNK_CHARS caractères (en-têtes isolés,
        numéros d'article seuls, lignes de tableau vides).
        Réduit le bruit dans le retrieval et limite la taille des prompts LLM.
    """
    markdown_parser = MarkdownNodeParser()
    sentence_splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    all_nodes = []
    stats = []

    for doc in documents:
        doc_name = doc.metadata.get("file_name", "inconnu")
        segment = doc.metadata.get("segment", "?")

        # Alerte préventive sur les documents non classifiés
        if segment == "general":
            print(f"   [WARN] '{doc_name}' → segment 'general' : vérifiez sa pertinence.")

        # Tentative niveau 1 : découpage structurel Markdown
        md_nodes = markdown_parser.get_nodes_from_documents([doc])

        if len(md_nodes) >= MIN_CHUNKS_THRESHOLD:
            raw_nodes = md_nodes
            strategy = "MarkdownNodeParser"
        else:
            # Fallback : Markdown trop plat, découpage par taille fixe
            raw_nodes = sentence_splitter.get_nodes_from_documents([doc])
            strategy = f"SentenceSplitter fallback (Markdown plat : {len(md_nodes)} titres)"

        # Filtre anti micro-chunks : supprime les chunks trop courts
        filtered_nodes = [
            n for n in raw_nodes
            if len(n.text.strip()) >= MIN_CHUNK_CHARS
        ]
        removed = len(raw_nodes) - len(filtered_nodes)

        all_nodes.extend(filtered_nodes)
        stats.append({
            "name": doc_name,
            "chunks_raw": len(raw_nodes),
            "chunks_kept": len(filtered_nodes),
            "removed": removed,
            "strategy": strategy
        })

    return all_nodes, stats


def build_global_knowledge_base():
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        print(f"Erreur : Le dossier '{DATA_DIR}' est vide ou inexistant.")
        print("   Lancez d'abord : python path_1_llamaparse.py")
        return

    # Nettoyage de l'ancien index avant réindexation complète
    # Sans ce nettoyage : doublons et chunks orphelins entre réindexations
    if STORAGE_DIR.exists():
        print(f"Suppression de l'ancien index '{STORAGE_DIR}'...")
        shutil.rmtree(STORAGE_DIR)

    print(f"\nChargement et classification des fichiers depuis '{DATA_DIR}'...")
    reader = SimpleDirectoryReader(
        input_dir=str(DATA_DIR),
        file_metadata=custom_metadata_hook
    )
    documents = reader.load_data()
    print(f"{len(documents)} fichier(s) source charge(s).\n")

    # Log de classification avec alerte sur les segments inconnus
    print("Classification des documents :")
    for doc in documents:
        meta = doc.metadata
        segment = meta.get("segment", "?")
        flag = "[WARN]" if segment == "general" else "[ OK ]"
        print(
            f"   {flag} {meta.get('file_name', 'inconnu'):55s}"
            f"segment: {segment:25s}"
            f"annee: {meta.get('annee', '?')}"
        )

    # Chunking hybride avec filtre micro-chunks
    print("\nDecoupage hybride (Markdown structurel + fallback + filtre micro-chunks)...")
    all_nodes, stats = parse_nodes_hybrid(documents)

    # Log détaillé par document
    print(f"\nResultat du chunking par document :")
    total_removed = 0
    for s in stats:
        flag = "FALLBACK" if "fallback" in s["strategy"] else "OK"
        removed_info = f" ({s['removed']} micro-chunks supprimes)" if s["removed"] > 0 else ""
        print(
            f"   [{flag}] {s['name']:55s}"
            f"{s['chunks_kept']:4d} chunks"
            f"{removed_info}"
        )
        total_removed += s["removed"]

    print(f"\n{len(all_nodes)} chunks valides prets pour l'indexation.")
    if total_removed > 0:
        print(f"   ({total_removed} micro-chunks supprimes au total — bruit reduit)")

    # Génération des embeddings et construction de l'index
    print("\nGeneration des embeddings (MiniLM Multilingue, 100% local)...")
    storage_context = StorageContext.from_defaults()
    index = VectorStoreIndex(all_nodes, storage_context=storage_context)

    # Persistance sur disque
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Persistance de l'index dans '{STORAGE_DIR}'...")
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))

    print(f"\nBase de connaissances prete.")
    print(f"   {len(all_nodes)} chunks indexes depuis {len(documents)} document(s).")
    print("   Lancez maintenant : streamlit run web_app.py")


if __name__ == "__main__":
    build_global_knowledge_base()