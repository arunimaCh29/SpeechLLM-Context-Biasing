#!/usr/bin/env python3
"""
Script to load multilingual NER datasets and extract named entities to one
JSONL file per language.

- Mantra GSC (raw BRAT corpus, downloaded directly from GitHub) -> DISEASE / DRUG
  bigbio/mantra_gsc is a script-based HF dataset, which current `datasets`
  versions refuse to load at all (not just a trust_remote_code flag issue),
  so we fetch the upstream zip and parse the BRAT .txt/.ann files ourselves,
  replicating the entity/AnnotatorNotes logic from bigbio's mantra_gsc.py.
- MSNER-nlp (qmeeus/MSNER-nlp, "<lang>" config) -> PERSON / ORG / LOC

Supported languages: de, es, fr (the ones both source datasets cover, besides
English).
"""

import ast
import json
import os
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
from datasets import load_dataset
from tqdm import tqdm

LANGUAGES = [ "de", "it", "es", "fr"]

# --- MELD (kgnlp/meld-open) datasets -----------------------------------------
# MELD exposes every subset with a uniform span format: each example has a
# `text` string and a span field (`ner`, or `coarse`/`fine`) whose entries are
# {"label": str, "spans": [{"start", "stop"}]} indexing into `text`. Universal
# NER, MultiCoNER, CANTEMIST and German-LER are all loaded through this path.
MELD_OPEN_DATASET = "kgnlp/meld-open"

# Source datasets that only cover a subset of the target languages.
MANTRA_LANGUAGES = {"de", "es", "fr"}
MSNER_LANGUAGES = {"de", "es", "fr"}

# Universal NER treebanks available per language -> PERSON / ORG / LOC.
UNER_CONFIGS = {"de": ["de_pud"]}
UNER_LABEL_MAP = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOC"}

# MultiCoNER v2 subset name per language.
MULTICONER_CONFIGS = {
    "de": "MultiCoNER--German (DE)",
    "it": "MultiCoNER--Italian (IT)",
    "es": "MultiCoNER--Spanish (ES)",
    "fr": "MultiCoNER--French (FR)",
}

# MultiCoNER v2 fine-grained -> coarse target tags. Creative-Work and Product
# groups are dropped (not target types); the three medical fine types collapse
# into a single MEDICAL_CONCEPT tag. (None of these datasets provide genes, so
# no GENE entities are collected here.)
MULTICONER_LABEL_MAP = {
    # Person
    "Scientist": "PERSON", "Artist": "PERSON", "Athlete": "PERSON",
    "Politician": "PERSON", "Cleric": "PERSON", "SportsManager": "PERSON",
    "OtherPER": "PERSON",
    # Group -> ORG
    "MusicalGRP": "ORG", "PublicCorp": "ORG", "PrivateCorp": "ORG",
    "AerospaceManufacturer": "ORG", "SportsGRP": "ORG", "CarManufacturer": "ORG",
    "ORG": "ORG",
    # Location
    "Facility": "LOC", "OtherLOC": "LOC", "HumanSettlement": "LOC", "Station": "LOC",
    # Medical
    "Disease": "DISEASE", "Medication/Vaccine": "DRUG",
    "MedicalProcedure": "MEDICAL_CONCEPT", "AnatomicalStructure": "MEDICAL_CONCEPT",
    "Symptom": "MEDICAL_CONCEPT",
}

# CANTEMIST: tumor morphology mentions (Spanish oncology) -> DISEASE.
CANTEMIST_LABEL_MAP = {"MORFOLOGIA_NEOPLASIA": "DISEASE"}

# German-LER coarse legal tagset: keep only PERSON/ORG/LOC (NRM/REG/RS/LIT dropped).
GERMAN_LER_LABEL_MAP = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOC"}

MANTRA_GSC_ZIP_URL = (
    "https://github.com/mi-erasmusmc/Mantra-Gold-Standard-Corpus"
    "/raw/main/Mantra-GSC-brat.zip"
)
MANTRA_GSC_CACHE_DIR = Path("data/.cache/mantra_gsc")

MANTRA_LANGUAGE_NAMES = {"de": "German", "es": "Spanish", "fr": "French"}
MANTRA_DATASET_TYPE_NAMES = {"emea": "EMEA", "medline": "Medline", "patents": "Patents"}
# Mirrors the upstream bigbio config: patents subset wasn't annotated for nl/es.
MANTRA_PATENTS_EXCLUDED_LANGUAGES = {"es"}

# Mantra's DISO semantic group covers diseases as well as broader disorders
# (signs/symptoms, pathologic function, mental dysfunction, etc.). Only the
# disease-like semantic_types are kept (-> DISEASE); the broader disorders are
# not a target tag and are dropped.
DISEASE_SEMANTIC_TYPE_KEYWORDS = ("disease", "syndrome", "neoplastic")

MSNER_LABEL_MAP = {
    "person": "PERSON",
    "organization": "ORG",
    "org": "ORG",
    "location": "LOC",
    "geopolitical area": "LOC",
    "gpe": "LOC",
}


def bucket_mantra_entity(semantic_group, semantic_type):
    """Map a (semantic_group, semantic_type) pair to a target tag (DRUG or
    DISEASE), or None if it should be skipped. Non-disease disorders are dropped
    because DISORDER is not a target tag."""
    semantic_group = (semantic_group or "").upper()
    semantic_type = (semantic_type or "").lower()

    if semantic_group == "CHEM":
        return "DRUG"
    if semantic_group == "DISO":
        if any(keyword in semantic_type for keyword in DISEASE_SEMANTIC_TYPE_KEYWORDS):
            return "DISEASE"
        return None
    return None


def resolve_label_names(dataset, split, column):
    """Return a function mapping a raw tag value (int id or string) to its
    label name, introspecting the dataset's ClassLabel feature if present."""
    feature = dataset[split].features[column]
    # Sequence(ClassLabel) -> feature.feature.names; ClassLabel -> feature.names
    names = getattr(getattr(feature, "feature", feature), "names", None)
    if names:
        return lambda value: names[value]
    return lambda value: value


def extract_entities_from_bio_tags(tokens, tag_names):
    """Generic BIO-tag merger. `tag_names` are already-resolved label strings
    such as "O", "B-person", "I-person". Consecutive B-/I- tokens with the
    same base type are merged into one entity; unmapped base types are
    treated as O so they don't bridge unrelated spans."""
    entities = []
    current_tokens = []
    current_type = None

    for token, tag_name in zip(tokens, tag_names):
        tag_name = tag_name or "O"
        if "-" in tag_name and tag_name.upper() != "O":
            prefix, base_type = tag_name.split("-", 1)
            prefix = prefix.upper()
            base_type = base_type.strip().lower()
        else:
            prefix, base_type = "O", None

        mapped_type = MSNER_LABEL_MAP.get(base_type) if base_type else None

        if prefix == "B" and mapped_type:
            if current_tokens:
                entities.append((" ".join(current_tokens), current_type))
            current_tokens = [token]
            current_type = mapped_type
        elif prefix == "I" and mapped_type and mapped_type == current_type and current_tokens:
            current_tokens.append(token)
        else:
            if current_tokens:
                entities.append((" ".join(current_tokens), current_type))
            current_tokens = []
            current_type = None

    if current_tokens:
        entities.append((" ".join(current_tokens), current_type))

    return entities


# Global dedup ledger for the current language: normalized (entity, entity_type)
# keys already written, so the same entity from a different corpus is not
# duplicated. Reset per language in process_language().
_SEEN_ENTITIES = set()


def normalize_entity(entity_text):
    """Casefolded, NFKC-normalized, whitespace-collapsed key used for global,
    case-insensitive dedup (so 'Berlin' and 'berlin' count as one entity)."""
    normalized = unicodedata.normalize("NFKC", entity_text).casefold()
    return " ".join(normalized.split())


def save_entities_to_file(entities, filename, language, mode="w"):
    """Append (entity_text, entity_type, corpus) triples to a JSONL file with
    global dedup across corpora for this language: an (entity, entity_type) pair
    already written (matched case- and Unicode-insensitively) is skipped. Returns
    the triples actually written."""
    written = []
    with open(filename, mode, encoding="utf-8") as f:
        for entity_text, entity_type, corpus in sorted(entities):
            key = (normalize_entity(entity_text), entity_type)
            if key in _SEEN_ENTITIES:
                continue
            _SEEN_ENTITIES.add(key)
            record = {
                "entity": entity_text,
                "entity_type": entity_type,
                "corpus": corpus,
                "language": language,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written.append((entity_text, entity_type, corpus))
    return written


def ensure_mantra_gsc_corpus(cache_dir=MANTRA_GSC_CACHE_DIR):
    """Download + extract the Mantra GSC BRAT corpus once; return the `Mantra-GSC` root dir."""
    corpus_root = cache_dir / "Mantra-GSC"
    if corpus_root.exists():
        return corpus_root

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Mantra GSC corpus from {MANTRA_GSC_ZIP_URL}...")
    response = requests.get(MANTRA_GSC_ZIP_URL, timeout=120)
    response.raise_for_status()

    zip_path = cache_dir / "Mantra-GSC-brat.zip"
    zip_path.write_bytes(response.content)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache_dir)

    return corpus_root


def mantra_brat_dir(corpus_root, language, dataset_type):
    """Mirror bigbio's mantra_gsc.py directory layout for (language, dataset_type)."""
    if dataset_type == "patents" and language in MANTRA_PATENTS_EXCLUDED_LANGUAGES:
        return None

    language_dir = corpus_root / MANTRA_LANGUAGE_NAMES[language]
    type_name = MANTRA_DATASET_TYPE_NAMES[dataset_type]

    if dataset_type in ("patents", "emea"):
        subdir = f"{type_name}_ec22-cui-best_man"
    else:  # medline
        subdir = f"{type_name}_EN_{language.upper()}_ec22-cui-best_man"

    return language_dir / subdir


def parse_brat_entities(txt_file):
    """Parse one Mantra GSC BRAT .txt/.ann pair into (text, semantic_group,
    semantic_type) triples, mirroring bigbiohub.parse_brat_file's handling of
    T-lines (text-bound annotations) and "#" AnnotatorNotes lines, plus
    mantra_gsc.py's note-tuple unpacking
    (cui, preferred_term, semantic_type, semantic_group)."""
    ann_file = txt_file.with_suffix(".ann")
    if not ann_file.exists():
        return []

    text_bound = {}  # id -> mention text
    notes = {}  # ref_id -> raw note text

    for line in ann_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue

        if line.startswith("T"):
            fields = line.split("\t", 2)
            if len(fields) == 3:
                text_bound[fields[0]] = fields[2]
        elif line.startswith("#"):
            fields = line.split("\t", 2)
            if len(fields) == 3:
                info = fields[1].split()
                if len(info) >= 2 and info[0] == "AnnotatorNotes":
                    notes[info[1]] = fields[2]

    entities = []
    for ann_id, ann_text in text_bound.items():
        note_text = notes.get(ann_id)
        if note_text is None:
            continue
        try:
            notes_values = ast.literal_eval(note_text)
        except (ValueError, SyntaxError):
            continue

        if len(notes_values) == 4:
            _, _, semantic_type, semantic_group = notes_values
        elif len(notes_values) == 3:
            _, semantic_type, semantic_group = notes_values
        else:
            continue

        entities.append((ann_text, semantic_group, semantic_type))

    return entities


def process_mantra_gsc(language, output_file, mode="w"):
    """Parse the raw Mantra GSC BRAT corpus for one language."""
    corpus_root = ensure_mantra_gsc_corpus()
    all_entities = set()

    for dataset_type in MANTRA_DATASET_TYPE_NAMES:
        brat_dir = mantra_brat_dir(corpus_root, language, dataset_type)
        if brat_dir is None or not brat_dir.exists():
            print(f"Skipping Mantra GSC {language}/{dataset_type}: no corpus directory")
            continue

        corpus_tag = f"MANTRA_GSC_{language}_{dataset_type}".upper()
        txt_files = sorted(brat_dir.glob("*.txt"))
        print(f"Processing Mantra GSC {language}/{dataset_type} ({len(txt_files)} documents)...")

        for txt_file in tqdm(txt_files, desc=f"  {dataset_type}"):
            for entity_text, semantic_group, semantic_type in parse_brat_entities(txt_file):
                tag = bucket_mantra_entity(semantic_group, semantic_type)
                if not tag:
                    continue

                entity_text = entity_text.strip()
                if entity_text:
                    all_entities.add((entity_text, tag, corpus_tag))

    print(f"  Found {len(all_entities)} unique entities")

    written = save_entities_to_file(
        list(all_entities), output_file, language, mode=mode
    )
    print(f"  Saved {len(written)} entities to {output_file}")

    return written


def process_msner(language, output_file, mode="a"):
    """Load and process the MSNER-nlp config for one language."""
    print(f"Loading qmeeus/MSNER-nlp ({language})...")

    try:
        dataset = load_dataset("qmeeus/MSNER-nlp", language)
    except Exception as e:
        print(f"Error loading qmeeus/MSNER-nlp ({language}): {e}")
        return []

    all_entities = set()
    corpus_tag = f"MSNER_NLP_{language.upper()}"

    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        tag_column = "tags" if "tags" in split_data.features else "ner_tags"
        resolve_tag_name = resolve_label_names(dataset, split_name, tag_column)

        for example in tqdm(split_data, desc=f"  {split_name}"):
            tokens = example.get("tokens", [])
            raw_tags = example.get(tag_column, [])

            if not tokens or not raw_tags:
                continue

            tag_names = [resolve_tag_name(tag) for tag in raw_tags]
            entities = extract_entities_from_bio_tags(tokens, tag_names)

            for entity_text, entity_type in entities:
                entity_text = entity_text.strip()
                if entity_text:
                    all_entities.add((entity_text, entity_type, corpus_tag))

    print(f"  Found {len(all_entities)} unique entities")

    written = save_entities_to_file(
        list(all_entities), output_file, language, mode=mode
    )
    print(f"  Saved {len(written)} entities to {output_file}")

    return written


def extract_meld_entities(text, ner, label_map):
    """Yield (entity_text, tag) pairs from MELD's span annotations, keeping only
    labels present in `label_map` (non-target types are dropped).

    Each span entry is {"label": str, "spans": [{"start", "stop"}, ...]} whose
    offsets index into `text`. `ner` may be a list, so emptiness is checked with
    `is None` rather than truthiness."""
    if ner is None:
        return
    for entry in ner:
        tag = label_map.get(entry.get("label"))
        if not tag:
            continue

        entity_text = " ".join(
            text[span["start"]:span["stop"]] for span in entry.get("spans", [])
        ).strip()
        if entity_text:
            yield entity_text, tag


def process_meld_subset(subset, label_map, corpus_tag, output_file, language,
                        span_field="ner", mode="a"):
    """Load one MELD subset (kgnlp/meld-open) and save its entities for `language`."""
    print(f"Loading MELD subset '{subset}' from {MELD_OPEN_DATASET}...")
    try:
        dataset = load_dataset(MELD_OPEN_DATASET, subset)
    except Exception as e:
        print(f"Error loading MELD subset '{subset}': {e}")
        return []

    all_entities = set()
    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        for example in tqdm(split_data, desc=f"  {split_name}"):
            text = example.get("text", "")
            ner = example.get(span_field)
            for entity_text, entity_type in extract_meld_entities(text, ner, label_map):
                all_entities.add((entity_text, entity_type, corpus_tag))

    print(f"  Found {len(all_entities)} unique entities")

    written = save_entities_to_file(
        list(all_entities), output_file, language, mode=mode
    )
    print(f"  Saved {len(written)} entities to {output_file}")

    return written


def process_universal_ner(language, output_file):
    """Universal NER (via MELD) -> PERSON/ORG/LOC for the languages it covers."""
    entities = []
    for config in UNER_CONFIGS.get(language, []):
        entities.extend(process_meld_subset(
            f"UniversalNER--{config}", UNER_LABEL_MAP,
            f"UNIVERSAL_NER_{config.upper()}", output_file, language))
    return entities


def process_multiconer(language, output_file):
    """MultiCoNER v2 (via MELD), fine-grained -> coarse target tags."""
    subset = MULTICONER_CONFIGS.get(language)
    if subset is None:
        return []
    return process_meld_subset(
        subset, MULTICONER_LABEL_MAP, f"MULTICONER_V2_{language.upper()}",
        output_file, language)


def process_meld_cantemist(language, output_file):
    """CANTEMIST (Spanish oncology, via MELD) -> DISEASE."""
    if language != "es":
        return []
    return process_meld_subset(
        "CANTEMIST", CANTEMIST_LABEL_MAP, "CANTEMIST", output_file, language)


def process_meld_german_ler(language, output_file):
    """German-LER (via MELD) coarse tagset -> PERSON/ORG/LOC (legal types dropped)."""
    if language != "de":
        return []
    return process_meld_subset(
        "German-LER", GERMAN_LER_LABEL_MAP, "GERMAN_LER", output_file, language,
        span_field="coarse")


def process_language(language):
    """Run both source datasets for one language and report a summary."""
    output_file = f"/home/vscode/speech-data-gen/data/entities_new/entities_{language}.jsonl"

    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"Removed existing {output_file}")
    else:
        os.makedirs(os.path.dirname(output_file),exist_ok=True)

    print(f"\n=== Processing language '{language}' -> {output_file} ===")

    # Reset the dedup ledger so it is scoped per language (one file per language).
    _SEEN_ENTITIES.clear()

    # The output file is removed above, so every source appends (mode="a").
    entities = []
    if language in MANTRA_LANGUAGES:
        entities.extend(process_mantra_gsc(language, output_file, mode="a"))
    if language in MSNER_LANGUAGES:
        entities.extend(process_msner(language, output_file, mode="a"))
    entities.extend(process_universal_ner(language, output_file))
    entities.extend(process_multiconer(language, output_file))
    entities.extend(process_meld_cantemist(language, output_file))
    entities.extend(process_meld_german_ler(language, output_file))

    print(f"\n--- Summary for '{language}' ---")
    print(f"Total entities collected: {len(entities)}")

    corpus_counts = defaultdict(int)
    type_counts = defaultdict(int)

    for entity_text, entity_type, corpus in entities:
        corpus_counts[corpus] += 1
        type_counts[entity_type] += 1

    print("Entities per corpus:")
    for corpus, count in sorted(corpus_counts.items()):
        print(f"  {corpus}: {count}")

    print("Entities per type:")
    for entity_type, count in sorted(type_counts.items()):
        print(f"  {entity_type}: {count}")

    print(f"Done! All entities saved to {output_file}")

    return entities


def main():
    """Process all source datasets (Mantra GSC, MSNER-nlp, Universal NER,
    MultiCoNER v2, CANTEMIST, German-LER) for each supported language."""
    for language in LANGUAGES:
        process_language(language)


if __name__ == "__main__":
    main()
