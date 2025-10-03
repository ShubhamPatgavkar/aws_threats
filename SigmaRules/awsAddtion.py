import os
import yaml
import math
import chromadb
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

# ---------------- CONFIG ----------------
SIGMA_RULES_FOLDER = r"S:\Web_Develop\cama\SigmaRules\sigma-cloudtrail\rules\cloud\aws\cloudtrail"
PERSIST_DIR = r"S:\Web_Develop\cama\chroma_aws_db"
CHROMA_COLLECTION_NAME = "aws_sigma_rules"
BATCH_SIZE = 50
# ----------------------------------------

# ---------------- LOAD RULES ----------------
def load_sigma_yaml_files(folder_path):
    rules = []
    for root, _, files in os.walk(folder_path):
        for fname in files:
            if fname.endswith(".yml") or fname.endswith(".yaml"):
                path = os.path.join(root, fname)
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        docs = list(yaml.safe_load_all(f))
                        for doc in docs:
                            if not doc:
                                continue
                            if "title" in doc and "detection" in doc:
                                doc["_source_file"] = path
                                rules.append(doc)
                except Exception as e:
                    print(f"Failed to parse {path}: {e}")
    return rules

def rule_to_text(rule):
    parts = []
    parts.append(f"Title: {rule.get('title')}")
    parts.append(f"ID: {rule.get('id', 'N/A')}")
    if 'description' in rule:
        parts.append(f"Description: {rule.get('description')}")
    logsource = rule.get("logsource", {})
    if logsource:
        parts.append("Logsource: " + ", ".join(f"{k}={v}" for k, v in logsource.items()))
    if 'level' in rule:
        parts.append(f"Level: {rule.get('level')}")
    if 'tags' in rule:
        parts.append("Tags: " + ", ".join(rule.get('tags', [])))
    detection = rule.get("detection")
    parts.append("Detection:\n" + yaml.safe_dump(detection, default_flow_style=False))
    return "\n\n".join(parts)

# ---------------- INDEX RULES TO CHROMA ----------------
def index_rules_to_chroma(rules_folder, persist_dir, collection_name, batch_size=50):
    rules = load_sigma_yaml_files(rules_folder)
    print(f"Found {len(rules)} rules to index.")
    if not rules:
        return

    # Initialize Hugging Face embeddings
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Initialize Chroma client
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    collection = chroma_client.get_or_create_collection(collection_name)

    # Prepare texts and metadata
    rule_texts = [rule_to_text(rule) for rule in rules]
    metadatas = [{
        "rule_id": rule.get("id", f"no-id-{i}"),
        "title": rule.get("title"),
        "logsource": str(rule.get("logsource", {})),
        "level": rule.get("level", "unknown"),
        "tags": ", ".join(rule.get("tags", [])),
        "source_file": rule.get("_source_file")
    } for i, rule in enumerate(rules)]
    ids = [meta["rule_id"] for meta in metadatas]

    # Batch insertion
    total_batches = math.ceil(len(rule_texts) / batch_size)
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = start + batch_size
        batch_texts = rule_texts[start:end]
        batch_ids = ids[start:end]
        batch_metadatas = metadatas[start:end]

        try:
            embeddings = embedding.embed_documents(batch_texts)
            collection.add(
                documents=batch_texts,
                embeddings=embeddings,
                ids=batch_ids,
                metadatas=batch_metadatas
            )
            print(f"✅ Batch {batch_idx + 1}/{total_batches} indexed.")
        except Exception as e:
            print(f"Failed to index batch {batch_idx + 1}: {e}")

    print("🎉 All rules indexed into Chroma DB at:", persist_dir)

# ---------------- RUN ----------------
if __name__ == "__main__":
    index_rules_to_chroma(SIGMA_RULES_FOLDER, PERSIST_DIR, CHROMA_COLLECTION_NAME, BATCH_SIZE)
