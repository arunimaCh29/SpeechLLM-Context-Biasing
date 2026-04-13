"""
Audio Dataset Generation for HuggingFace

This module provides functionality to generate audio from JSONL files
using the AudioGenerator from speechllm with voice cloning support.
"""

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from datasets import Dataset, Features, Value

from speechllm.milestone1.audio_generator import AudioGenerator
from speechllm.milestone1.language_pair import LanguagePair
from speechllm.milestone1.text_sample import TextSample
from speechllm.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "audio_dataset_m.log")


@dataclass
class AudioSample:
    """Represents a single audio sample with metadata"""

    text: str
    named_entity: str
    entity_category: str
    language_1: str
    language_2: str
    full_text_audio_path: Optional[str] = None
    named_entity_audio_path: Optional[str] = None
    sample_id: Optional[str] = None


class AudioDataset:
    """
    Dataset class for audio generation that processes JSONL files line by line.

    This class iterates over JSONL files in the text folder, generates audio for
    each line using the AudioGenerator, and saves metadata results per language code.

    Args:
        config_path: Path to the configuration YAML file
        generate_audio: Whether to generate audio during initialization

    """

    def __init__(
        self,
        config_path: str = "config.yaml",
        generate_audio: bool = False,
        language_code: Optional[str] = None,
        generated_data_path: Optional[str] = None,
    ):
        self.config = self._load_config(config_path)
        self.generate_audio_flag = generate_audio
        self.language_code = language_code

        # Use paths from config
        data_folder_path = self.config.get("dataset", {}).get("output_dir", "data")
        self.text_data_path = os.path.join(data_folder_path, "text")
        self.audio_data_path = os.path.join(data_folder_path, "audio")
        self.metadata_data_path = os.path.join(data_folder_path, "metadata")

        # Support custom generated data path (e.g., data_persona/generated)
        self.generated_data_path = generated_data_path

        # Initialize audio generator with audio output directory
        self.audio_generator = AudioGenerator(
            config_path=config_path, output_dir=self.audio_data_path
        )

        # Track samples in a flat list for proper indexing
        self.samples: List[AudioSample] = []

        # Generate audio if requested
        if generate_audio:
            self._process_all_files()
        elif self.generated_data_path:
            # Load from generated JSONL files
            self.load_from_generated()
        else:
            # Load metadata from files
            self.load_metadata_from_files()

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    def _process_all_files(self) -> None:
        """Process all JSONL files in the text folder and generate audio."""
        text_dir = Path(self.text_data_path)

        if not text_dir.exists():
            logger.warning(f"Text data path not found: {self.text_data_path}")
            return

        # Get list of JSONL files
        jsonl_files = list(text_dir.glob("*.jsonl"))

        if not jsonl_files:
            logger.warning(f"No JSONL files found in {self.text_data_path}")
            return

        logger.info(
            f"Found {len(jsonl_files)} JSONL file(s) to process in {self.text_data_path}"
        )

        # Process each file
        for jsonl_file in jsonl_files:
            try:
                self._process_file(jsonl_file)
            except Exception as e:
                logger.error(f"Error processing file {jsonl_file.name}: {e}")
                continue

        # Metadata is saved for each file in _process_file

    def _process_file(self, jsonl_file: Path, use_voice_cloning: bool = True) -> None:
        """Process a single JSONL file and generate audio for each line.

        Args:
            jsonl_file: Path to the JSONL file
            use_voice_cloning: Whether to use voice cloning
        """
        logger.info(f"Processing file: {jsonl_file.name}")

        # Extract language pair code from filename
        language_pair_code = self._extract_language_pair_code(jsonl_file)

        # Skip if language_code is specified and doesn't match
        if self.language_code and language_pair_code != self.language_code:
            logger.info(
                f"Skipping file {jsonl_file.name} - language pair {language_pair_code} does not match {self.language_code}"
            )
            return

        # Get task type from config
        task_type = self.config.get("dataset", {}).get("task_type", "Base")
        max_new_tokens = self.config.get("dataset", {}).get("max_new_tokens", None)

        # Read and process each line
        with open(jsonl_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        success_count = 0
        total_count = len(lines)

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue

            try:
                # Parse JSON line
                sample_data = json.loads(line)

                # Create TextSample
                text_sample = TextSample(**sample_data)

                # Find matching language pair
                language_pair = self._find_language_pair(
                    text_sample.language_1, text_sample.language_2
                )

                if not language_pair:
                    logger.warning(
                        f"No language pair found for {text_sample.language_1}-{text_sample.language_2}, skipping"
                    )
                    continue

                # Generate audio
                if use_voice_cloning:
                    # Load reference texts from YAML
                    voice_clone_samples_dir = self.config.get("dataset", {}).get(
                        "voice_clone_samples", "../voice_clone_samples"
                    )
                    ref_text_yaml_path = self.config.get("dataset", {}).get(
                        "ref_text_samples", "../ref_text.yaml"
                    )

                    voice_clone_dir = (
                        Path(voice_clone_samples_dir) / text_sample.language_1
                    )
                    ref_text_path = Path(ref_text_yaml_path)

                    try:
                        with open(ref_text_path, "r", encoding="utf-8") as f_ref:
                            ref_config = yaml.safe_load(f_ref)
                    except Exception as e:
                        logger.error(f"Error loading reference text YAML: {e}")
                        logger.info(
                            "Falling back to normal audio generation without voice cloning"
                        )
                        self._process_file(jsonl_file, use_voice_cloning=False)
                        return

                    voice_clones = ref_config.get("voice_clone", [])
                    if not voice_clones:
                        logger.warning(f"No voice clones found in {ref_text_yaml_path}")
                        logger.info(
                            "Falling back to normal audio generation without voice cloning"
                        )
                        self._process_file(jsonl_file, use_voice_cloning=False)
                        return

                    # Get list of reference audio files
                    reference_audio_files = list(voice_clone_dir.glob("*.wav")) + list(
                        voice_clone_dir.glob("*.mp3")
                    )
                    if not reference_audio_files:
                        logger.warning(
                            f"No reference audio files found in {voice_clone_samples_dir}"
                        )
                        logger.info(
                            "Falling back to normal audio generation without voice cloning"
                        )
                        self._process_file(jsonl_file, use_voice_cloning=False)
                        return

                    # Randomly select a reference audio file
                    ref_audio_file = random.choice(reference_audio_files)
                    ref_audio_path = str(ref_audio_file)

                    # Find matching reference text for this audio file
                    ref_text = None
                    for vc in voice_clones:
                        if vc.get("id") == ref_audio_file.name:
                            ref_text = vc.get("text")
                            break

                    # Generate audio with voice cloning
                    if ref_text:
                        logger.info(
                            f"Generating audio with voice cloning using {ref_audio_file.name}"
                        )
                        audio_results = (
                            self.audio_generator.generate_audio_for_text_sample(
                                sample=TextSample(
                                    text=text_sample.text,
                                    named_entity=text_sample.named_entity,
                                    entity_category=text_sample.entity_category,
                                    language_1=text_sample.language_1,
                                    language_2=text_sample.language_2,
                                ),
                                language_pair=language_pair,
                                category=text_sample.entity_category,
                                reference_audio=ref_audio_path,
                                ref_text=ref_text,
                                task_type=task_type,
                                max_new_tokens=max_new_tokens,
                            )
                        )
                    else:
                        logger.warning(
                            f"No reference text found for {ref_audio_file.name}, generating without voice cloning"
                        )
                        audio_results = (
                            self.audio_generator.generate_audio_for_text_sample(
                                sample=TextSample(
                                    text=text_sample.text,
                                    named_entity=text_sample.named_entity,
                                    entity_category=text_sample.entity_category,
                                    language_1=text_sample.language_1,
                                    language_2=text_sample.language_2,
                                ),
                                language_pair=language_pair,
                                category=text_sample.entity_category,
                                task_type=task_type,
                                max_new_tokens=max_new_tokens,
                            )
                        )
                else:
                    # Generate audio without voice cloning
                    audio_results = self.audio_generator.generate_audio_for_text_sample(
                        sample=TextSample(
                            text=text_sample.text,
                            named_entity=text_sample.named_entity,
                            entity_category=text_sample.entity_category,
                            language_1=text_sample.language_1,
                            language_2=text_sample.language_2,
                        ),
                        language_pair=language_pair,
                        category=text_sample.entity_category,
                        task_type=task_type,
                        max_new_tokens=max_new_tokens,
                    )

                # Create AudioSample
                sample_id = (
                    f"{language_pair_code}_{text_sample.entity_category}_{line_num:04d}"
                )
                audio_sample = AudioSample(
                    text=text_sample.text,
                    named_entity=text_sample.named_entity,
                    entity_category=text_sample.entity_category,
                    language_1=text_sample.language_1,
                    language_2=text_sample.language_2,
                    full_text_audio_path=audio_results.get("full_text_audio"),
                    named_entity_audio_path=audio_results.get("named_entity_audio"),
                    sample_id=sample_id,
                )

                self.samples.append(audio_sample)

                if (
                    audio_results["full_text_audio"]
                    or audio_results["named_entity_audio"]
                ):
                    success_count += 1

            except json.JSONDecodeError as e:
                logger.warning(
                    f"Line {line_num} in {jsonl_file.name} is not valid JSON: {e}"
                )
                continue
            except Exception as e:
                logger.error(
                    f"Error processing line {line_num} in {jsonl_file.name}: {e}"
                )
                continue

        logger.info(
            f"Processed {jsonl_file.name}: {success_count}/{total_count} samples successfully"
        )

        # Save metadata for this file
        self._save_metadata_for_file(jsonl_file)

    def _save_metadata_for_file(self, jsonl_file: Path) -> None:
        """Save metadata for a single JSONL file.

        Args:
            jsonl_file: Path to the JSONL file
        """
        # Extract language pair code from filename
        language_pair_code = self._extract_language_pair_code(jsonl_file)

        # Get samples for this file's language pair from the flat samples list
        samples = [
            sample
            for sample in self.samples
            if f"{sample.language_1}_{sample.language_2}" == language_pair_code
        ]

        # Create metadata file path
        metadata_file = (
            Path(self.metadata_data_path) / f"metadata_{language_pair_code}.jsonl"
        )

        # Append metadata to file
        with open(metadata_file, "a", encoding="utf-8") as f:
            for sample in samples:
                metadata = {
                    "sample_id": sample.sample_id,
                    "text": sample.text,
                    "named_entity": sample.named_entity,
                    "entity_category": sample.entity_category,
                    "language_1": sample.language_1,
                    "language_2": sample.language_2,
                    "full_text_audio_path": sample.full_text_audio_path,
                    "named_entity_audio_path": sample.named_entity_audio_path,
                    "source_file": jsonl_file.name,
                }
                f.write(json.dumps(metadata, ensure_ascii=False) + "\n")

        logger.info(f"Saved metadata for {len(samples)} samples to {metadata_file}")

    def load_metadata_from_files(self) -> None:
        """Load metadata from all metadata files in the metadata folder."""
        metadata_dir = Path(self.metadata_data_path)

        if not metadata_dir.exists():
            logger.warning(f"Metadata path not found: {self.metadata_data_path}")
            return

        # Get all metadata files
        metadata_files = list(metadata_dir.glob("metadata_*.jsonl"))

        if not metadata_files:
            logger.warning(f"No metadata files found in {self.metadata_data_path}")
            return

        logger.info(f"Found {len(metadata_files)} metadata file(s) to load")

        for metadata_file in metadata_files:
            try:
                # Extract language pair code from filename (format: metadata_{language_pair_code}.jsonl)
                filename = metadata_file.stem  # e.g., "metadata_de_en"
                language_pair_code = filename.replace("metadata_", "")  # e.g., "de_en"

                # Skip if language_code is specified and doesn't match
                if self.language_code and language_pair_code != self.language_code:
                    logger.info(
                        f"Skipping metadata file {metadata_file.name} - language pair {language_pair_code} does not match {self.language_code}"
                    )
                    continue

                logger.info(
                    f"Loading metadata from {metadata_file.name} for language pair {language_pair_code}"
                )

                with open(metadata_file, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            metadata = json.loads(line)

                            # Create AudioSample from metadata
                            audio_sample = AudioSample(
                                text=metadata.get("text", ""),
                                named_entity=metadata.get("named_entity", ""),
                                entity_category=metadata.get("entity_category", ""),
                                language_1=metadata.get("language_1", ""),
                                language_2=metadata.get("language_2", ""),
                                full_text_audio_path=metadata.get(
                                    "full_text_audio_path"
                                ),
                                named_entity_audio_path=metadata.get(
                                    "named_entity_audio_path"
                                ),
                                sample_id=metadata.get("sample_id"),
                            )

                            # Add to flat samples list
                            self.samples.append(audio_sample)

                        except json.JSONDecodeError as e:
                            logger.warning(
                                f"Line {line_num} in {metadata_file.name} is not valid JSON: {e}"
                            )
                            continue
                        except Exception as e:
                            logger.error(
                                f"Error loading line {line_num} in {metadata_file.name}: {e}"
                            )
                            continue

                logger.info(f"Loaded samples from {metadata_file.name}")

            except Exception as e:
                logger.error(f"Error loading metadata file {metadata_file.name}: {e}")
                continue

        logger.info(f"Loaded metadata for {len(self.samples)} total samples")

    def load_from_generated(self) -> None:
        """Load samples from generated JSONL files (e.g., data_persona/generated).
        
        This method reads from the generated_data_path directory which contains
        JSONL files with the SampleMetadata structure.
        """
        if not self.generated_data_path:
            logger.warning("No generated_data_path specified")
            return

        generated_dir = Path(self.generated_data_path)

        if not generated_dir.exists():
            logger.warning(f"Generated data path not found: {self.generated_data_path}")
            return

        # Get all JSONL files in the generated folder
        jsonl_files = list(generated_dir.glob("*.jsonl"))

        if not jsonl_files:
            logger.warning(f"No JSONL files found in {self.generated_data_path}")
            return

        logger.info(f"Found {len(jsonl_files)} JSONL file(s) to load from {self.generated_data_path}")

        for jsonl_file in jsonl_files:
            try:
                # Extract language pair code from filename
                # Format: de_en_dataset_run_20260410_195523.jsonl
                language_pair_code = self._extract_language_pair_code(jsonl_file)

                # Skip if language_code is specified and doesn't match
                if self.language_code and language_pair_code != self.language_code:
                    logger.info(
                        f"Skipping file {jsonl_file.name} - language pair {language_pair_code} does not match {self.language_code}"
                    )
                    continue

                logger.info(f"Loading samples from {jsonl_file.name}")

                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            data = json.loads(line)

                            # Create AudioSample from generated data
                            # The generated JSONL has SampleMetadata structure
                            audio_sample = AudioSample(
                                text=data.get("text", ""),
                                named_entity=data.get("named_entity", ""),
                                entity_category=data.get("entity_category", ""),
                                language_1=data.get("language_1", ""),
                                language_2=data.get("language_2", "en"),
                                full_text_audio_path=data.get("full_text_audio_path", ""),
                                named_entity_audio_path=data.get("named_entity_audio_path", ""),
                                sample_id=data.get("sample_id"),
                            )

                            # Add to flat samples list
                            self.samples.append(audio_sample)

                        except json.JSONDecodeError as e:
                            logger.warning(
                                f"Line {line_num} in {jsonl_file.name} is not valid JSON: {e}"
                            )
                            continue
                        except Exception as e:
                            logger.error(
                                f"Error loading line {line_num} in {jsonl_file.name}: {e}"
                            )
                            continue

                logger.info(f"Loaded samples from {jsonl_file.name}")

            except Exception as e:
                logger.error(f"Error loading generated file {jsonl_file.name}: {e}")
                continue

        logger.info(f"Loaded {len(self.samples)} total samples from generated data")

    def _extract_language_pair_code(self, jsonl_file: Path) -> str:
        """Extract language pair code from filename.

        Args:
            jsonl_file: Path to the JSONL file

        Returns:
            Language pair code (e.g., "de_en")
        """
        filename = jsonl_file.stem
        parts = filename.split("_")
        # Expect format like "de_en_EVENT" or "de_en"
        if len(parts) >= 2:
            return "_".join(parts[:2])
        return filename

    def _find_language_pair(self, lang1: str, lang2: str) -> Optional[LanguagePair]:
        """Find matching language pair from config.

        Args:
            lang1: First language code
            lang2: Second language code

        Returns:
            LanguagePair object or None if not found
        """
        for lp in self.audio_generator.language_pairs:
            if lp.main_lang == lang1 and lp.entity_lang == lang2:
                return lp
        return None

    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> AudioSample:
        """Get a sample by index.

        Args:
            idx: Index of the sample to retrieve

        Returns:
            AudioSample object at the given index
        """
        sample = self.samples[idx]
        sample_dict = {
            "text": sample.text,
            "named_entity": sample.named_entity,
            "entity_category": sample.entity_category,
            "language_1": sample.language_1,
            "language_2": sample.language_2,
            "full_text_audio_path": sample.full_text_audio_path,
            "named_entity_audio_path": sample.named_entity_audio_path,
            "sample_id": sample.sample_id,
        }
        return sample_dict

    def to_huggingface_dataset(
        self, language_pair_code: Optional[str] = None
    ) -> Dataset:
        """
        Convert samples to a HuggingFace Dataset.

        Args:
            language_pair_code: Optional language pair code to filter samples

        Returns:
            A HuggingFace Dataset object
        """
        samples = self.get_samples(language_pair_code)

        if not samples:
            raise ValueError("No samples available to convert to dataset")

        data = {
            "sample_id": [s.sample_id for s in samples],
            "text": [s.text for s in samples],
            "named_entity": [s.named_entity for s in samples],
            "entity_category": [s.entity_category for s in samples],
            "language_1": [s.language_1 for s in samples],
            "language_2": [s.language_2 for s in samples],
            "full_text_audio_path": [s.full_text_audio_path for s in samples],
            "named_entity_audio_path": [s.named_entity_audio_path for s in samples],
        }

        features = Features(
            {
                "sample_id": Value("string"),
                "text": Value("string"),
                "named_entity": Value("string"),
                "entity_category": Value("string"),
                "language_1": Value("string"),
                "language_2": Value("string"),
                "full_text_audio_path": Value("string"),
                "named_entity_audio_path": Value("string"),
            }
        )

        return Dataset.from_dict(data, features=features)


if __name__ == "__main__":
    dataset = AudioDataset(config_path="config.yaml", generate_audio=True)
