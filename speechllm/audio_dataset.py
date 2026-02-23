"""
Audio Dataset Generation for HuggingFace

This module provides functionality to generate audio from JSON/JSONL files
using the AudioGenerator from speechllm with voice cloning support.
"""

import os
import json
import logging
import yaml
import random
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from datasets import Dataset, DatasetDict, Features, Value, ClassLabel, Sequence
import soundfile as sf
import numpy as np

from audio_generator import AudioGenerator
from text_sample import TextSample
from language_pair import LanguagePair

logger = logging.getLogger(__name__)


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
    Dataset class for audio generation that is compatible with HuggingFace datasets.
    
    This class loads JSON data containing text samples with named entities,
    generates audio for them using the AudioGenerator, and provides a HuggingFace
    compatible interface.
    
    Args:
        json_file_path: Path to the JSON file containing sample data
        config_path: Path to the configuration YAML file
        generate_audio: Whether to generate audio during initialization

    """
    
    def __init__(
        self,
        config_path: str = "config.yaml",
        generate_audio: bool = False,
    ):
        self.config = self._load_config(config_path)
        self.generate_audio_flag = generate_audio
        
        # Use provided paths or default from config
        data_folder_path = self.config.get('dataset', {}).get('output_dir', 'data')
        self.text_data_path = os.path.join(data_folder_path, 'text')
        self.audio_data_path = os.path.join(data_folder_path, 'audio')
        
        # Initialize audio generator with audio output directory
        self.audio_generator = AudioGenerator(config_path=config_path, output_dir=self.audio_data_path)
        
        # Load and parse JSON data
        self.samples: List[AudioSample] = []
        
        
        # Generate audio if requested
        if generate_audio:
            self._load_data()
            self._generate_all_audio()

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}
        
    def _load_data(self) -> None:
        """Load and parse JSON data from files in text_data_path folder.
        
        This method iterates through all JSON/JSONL files in the text_data_path folder,
        loads samples from each file one by one without loading all files into memory.
        """
        text_dir = Path(self.text_data_path)
        
        if not text_dir.exists():
            logger.warning(f"Text data path not found: {self.text_data_path}")
            return
        
        # Get list of JSON and JSONL files
        json_files = list(text_dir.glob('*.json')) + list(text_dir.glob('*.jsonl'))
        
        if not json_files:
            logger.warning(f"No JSON/JSONL files found in {self.text_data_path}")
            return
        
        logger.info(f"Found {len(json_files)} file(s) to process in {self.text_data_path}")
        
        # Track unique language pair codes
        self.language_pair_codes = set()
        
        # Process each file one by one
        total_samples_loaded = 0
        for json_file in json_files:
            logger.info(f"Processing file: {json_file.name}")
            
            try:
                # Load and process one file at a time
                file_samples, language_pair_code = self._load_samples_from_file(json_file)
                self.language_pair_codes.add(language_pair_code)
                total_samples_loaded += len(file_samples)
                
                # Add samples to the list
                self.samples.extend(file_samples)
                
                logger.info(f"Loaded {len(file_samples)} samples from {json_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing file {json_file.name}: {e}")
                continue
        
        logger.info(f"Total samples loaded from {len(json_files)} file(s): {total_samples_loaded}")
        if self.language_pair_codes:
            logger.info(f"Language pair codes found: {', '.join(sorted(self.language_pair_codes))}")
    
    def _load_samples_from_file(self, json_file: Path) -> tuple[List[AudioSample], str]:
        """Load samples from a single JSONL file.
        
        Args:
            json_file: Path to the JSONL file
            
        Returns:
            Tuple of (List of AudioSample objects, language pair code)
        """
        samples = []
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Parse each line as a JSON object (TextSample)
            sample_list = []
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample_data = json.loads(line)
                    sample_list.append(sample_data)
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num} in {json_file.name} is not valid JSON: {e}")
                    continue
            
            if not sample_list:
                logger.warning(f"No samples found in {json_file}")
                return [], "unknown"
            
            # Extract language pair code from filename
            filename = json_file.stem
            parts = filename.split('_')
            language_pair_code = '_'.join(parts[:2]) if len(parts) >= 2 else "unknown"
            
            for i, sample_data in enumerate(sample_list):
                try:
                    # Parse the sample data directly into TextSample
                    text_sample = TextSample(**sample_data)
                    
                    # Create AudioSample with generated ID
                    sample_id = f"{language_pair_code}_{text_sample.entity_category}_{i:04d}"
                    audio_sample = AudioSample(
                        text=text_sample.text,
                        named_entity=text_sample.named_entity,
                        entity_category=text_sample.entity_category,
                        language_1=text_sample.language_1,
                        language_2=text_sample.language_2,
                        sample_id=sample_id
                    )
                    samples.append(audio_sample)
                    
                except Exception as e:
                    logger.error(f"Error processing sample {i} in {json_file.name}: {e}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error reading file {json_file.name}: {e}")
        
        return samples, language_pair_code
    
    def save_samples_metadata(self, output_path: Path) -> None:
        """Save samples metadata to a JSON file for future use.
        
        Args:
            output_path: Path to save the JSON metadata file
        """
        import json
        
        # Convert AudioSample objects to dictionaries
        samples_data = []
        for sample in self.samples:
            sample_dict = {
                "text": sample.text,
                "named_entity": sample.named_entity,
                "entity_category": sample.entity_category,
                "language_1": sample.language_1,
                "language_2": sample.language_2,
                "full_text_audio_path": sample.full_text_audio_path,
                "named_entity_audio_path": sample.named_entity_audio_path,
                "sample_id": sample.sample_id
            }
            samples_data.append(sample_dict)
        
        # Write to JSON file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(samples_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(self.samples)} samples metadata to {output_path}")
    
    def _generate_all_audio(self) -> None:
        """Generate audio for all samples using voice cloning."""
        if not self.samples:
            logger.warning("No samples to generate audio for")
            return
        
        # Get voice cloning config from config.yaml
        voice_clone_samples_dir = self.config.get('dataset', {}).get('voice_clone_samples', '../voice_clone_samples')
        ref_text_yaml_path = self.config.get('dataset', {}).get('ref_text_samples', '../ref_text.yaml')
        
        # Check if voice cloning is enabled
        use_voice_cloning = self.config.get('dataset', {}).get('use_voice_cloning', True)
        
        if use_voice_cloning:
            # Voice cloning mode
            self._generate_audio_with_voice_cloning(voice_clone_samples_dir, ref_text_yaml_path)
        else:
            # Normal mode without voice cloning
            self._generate_audio_without_voice_cloning()
    
    def _generate_audio_with_voice_cloning(
        self,
        voice_clone_samples_dir: str,
        ref_text_yaml_path: str
    ) -> None:
        """Generate audio for all samples using voice cloning."""
        
        voice_clone_dir = Path(voice_clone_samples_dir)
        ref_text_path = Path(ref_text_yaml_path)

        # Load reference texts from YAML
        try:
            with open(ref_text_path, 'r', encoding='utf-8') as f:
                ref_config = yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading reference text YAML: {e}")
            logger.info("Falling back to normal audio generation without voice cloning")
            self._generate_audio_without_voice_cloning()
            return
        
        voice_clones = ref_config.get('voice_clone', [])
        if not voice_clones:
            logger.warning(f"No voice clones found in {ref_text_yaml_path}")
            logger.info("Falling back to normal audio generation without voice cloning")
            self._generate_audio_without_voice_cloning()
            return
        
        # Get list of reference audio files
        reference_audio_files = list(voice_clone_dir.glob('*.wav')) + list(voice_clone_dir.glob('*.mp3'))
        if not reference_audio_files:
            logger.warning(f"No reference audio files found in {voice_clone_samples_dir}")
            logger.info("Falling back to normal audio generation without voice cloning")
            self._generate_audio_without_voice_cloning()
            return
        
        logger.info(f"Found {len(reference_audio_files)} reference audio files")
        logger.info(f"Found {len(voice_clones)} voice clone entries")
        
        # Get task type from config
        task_type = self.config.get('dataset', {}).get('task_type', 'Base')
        max_new_tokens = self.config.get('dataset', {}).get('max_new_tokens', None)
        
        # Group samples by language pair
        samples_by_language_pair = {}
        for sample in self.samples:
            lp_key = f"{sample.language_1}_{sample.language_2}"
            if lp_key not in samples_by_language_pair:
                samples_by_language_pair[lp_key] = []
            samples_by_language_pair[lp_key].append(sample)
        
        success_count = 0
        total_count = len(self.samples)
        
        for lp_key, samples in samples_by_language_pair.items():
            # Find matching language pair
            language_pair = None
            for lp in self.audio_generator.language_pairs:
                if f"{lp.main_lang}_{lp.entity_lang}" == lp_key:
                    language_pair = lp
                    break
            
            if not language_pair:
                logger.warning(f"No language pair found for {lp_key}, skipping")
                continue
            
            logger.info(f"Processing {len(samples)} samples for language pair {lp_key}")
            
            # Extract entity category from first sample (assuming all samples in a language pair have same category)
            entity_category = samples[0].entity_category if samples else "default"
            
            for i, sample in enumerate(samples):
                try:
                    # Randomly select a reference audio file
                    ref_audio_file = random.choice(reference_audio_files)
                    ref_audio_path = str(ref_audio_file)
                    
                    # Find matching reference text for this audio file
                    ref_text = None
                    for vc in voice_clones:
                        if vc.get('id') == ref_audio_file.name:
                            ref_text = vc.get('text')
                            break
                    
                    if not ref_text:
                        logger.warning(f"No reference text found for {ref_audio_file.name}, generating without voice cloning")
                        # Generate without voice cloning
                        audio_results = self.audio_generator.generate_audio_for_text_sample(
                            sample=TextSample(
                                text=sample.text,
                                named_entity=sample.named_entity,
                                entity_category=sample.entity_category,
                                language_1=sample.language_1,
                                language_2=sample.language_2
                            ),
                            language_pair=language_pair,
                            category=entity_category,
                            task_type=task_type,
                            max_new_tokens=max_new_tokens
                        )
                    else:
                        # Generate audio with voice cloning
                        audio_results = self.audio_generator.generate_audio_for_text_sample(
                            sample=TextSample(
                                text=sample.text,
                                named_entity=sample.named_entity,
                                entity_category=sample.entity_category,
                                language_1=sample.language_1,
                                language_2=sample.language_2
                            ),
                            language_pair=language_pair,
                            category=entity_category,
                            reference_audio=ref_audio_path,
                            ref_text=ref_text,
                            task_type=task_type,
                            max_new_tokens=max_new_tokens
                        )
                    
                    sample.full_text_audio_path = audio_results.get('full_text_audio')
                    sample.named_entity_audio_path = audio_results.get('named_entity_audio')
                    
                    if audio_results['full_text_audio'] or audio_results['named_entity_audio']:
                        success_count += 1
                        
                except Exception as e:
                    logger.error(f"Error generating audio for sample {i}: {e}")
        
        logger.info(f"Successfully generated audio for {success_count}/{total_count} samples")
    
    def _generate_audio_without_voice_cloning(self) -> None:
        """Generate audio for all samples without voice cloning."""
        success_count = 0
        total_count = len(self.samples)
        
        for i, sample in enumerate(self.samples):
            try:
                # Find matching language pair for this sample
                language_pair = None
                for lp in self.audio_generator.language_pairs:
                    if f"{lp.main_lang}_{lp.entity_lang}" == sample.sample_id.split('_')[0]:
                        language_pair = lp
                        break
                
                if not language_pair:
                    # Try to find by language_1 and language_2
                    for lp in self.audio_generator.language_pairs:
                        if lp.main_lang == sample.language_1 and lp.entity_lang == sample.language_2:
                            language_pair = lp
                            break
                
                if not language_pair:
                    logger.warning(f"No language pair found for sample {sample.sample_id}, skipping")
                    continue
                
                # Get task type from config
                task_type = self.config.get('audio', {}).get('task_type', None)
                max_new_tokens = self.config.get('audio', {}).get('max_new_tokens', None)
                
                results = self.audio_generator.generate_audio_for_text_sample(
                    sample=TextSample(
                        text=sample.text,
                        named_entity=sample.named_entity,
                        entity_category=sample.entity_category,
                        language_1=sample.language_1,
                        language_2=sample.language_2
                    ),
                    language_pair=language_pair,
                    category=sample.entity_category,
                    task_type=task_type,
                    max_new_tokens=max_new_tokens
                )
                
                sample.full_text_audio_path = results.get('full_text_audio')
                sample.named_entity_audio_path = results.get('named_entity_audio')
                
                if results['full_text_audio'] or results['named_entity_audio']:
                    success_count += 1
                    
            except Exception as e:
                logger.error(f"Error generating audio for sample {i}: {e}")
        
        logger.info(f"Successfully generated audio for {success_count}/{total_count} samples")
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample by index."""
        sample = self.samples[idx]
        return {
            'sample_id': sample.sample_id,
            'text': sample.text,
            'named_entity': sample.named_entity,
            'entity_category': sample.entity_category,
            'language_1': sample.language_1,
            'language_2': sample.language_2,
            'full_text_audio_path': sample.full_text_audio_path,
            'named_entity_audio_path': sample.named_entity_audio_path,
        }
    
    def to_huggingface_dataset(self) -> Dataset:
        """
        Convert the AudioDataset to a HuggingFace Dataset.
        
        Returns:
            A HuggingFace Dataset object with all sample metadata and audio paths.
        """
        if not self.samples:
            raise ValueError("No samples available to convert to dataset")
        

        # Prepare data for dataset
        data = {
            'sample_id': [s.sample_id for s in self.samples],
            'text': [s.text for s in self.samples],
            'named_entity': [s.named_entity for s in self.samples],
            'entity_category': [s.entity_category for s in self.samples],
            'language_1': [s.language_1 for s in self.samples],
            'language_2': [s.language_2 for s in self.samples],
            'full_text_audio_path': [s.full_text_audio_path for s in self.samples],
            'named_entity_audio_path': [s.named_entity_audio_path for s in self.samples],
        }
        
        # Create features
        features = Features({
            'sample_id': Value('string'),
            'text': Value('string'),
            'named_entity': Value('string'),
            'entity_category': Value('string'),
            'language_1': Value('string'),
            'language_2': Value('string'),
            'full_text_audio_path': Value('string'),
            'named_entity_audio_path': Value('string'),
        })
        
        return Dataset.from_dict(data, features=features)
    
    def to_huggingface_dataset_with_audio(self, audio_column: str = 'full_text_audio_path') -> Dataset:
        """
        Convert the AudioDataset to a HuggingFace Dataset with actual audio data.
        
        Args:
            audio_column: Which audio path to load ('full_text_audio' or 'named_entity_audio')
        
        Returns:
            A HuggingFace Dataset object with audio data loaded as arrays.
        """
        if not self.samples:
            raise ValueError("No samples available to convert to dataset")
        
        # Prepare data for dataset
        data = {
            'sample_id': [s.sample_id for s in self.samples],
            'text': [s.text for s in self.samples],
            'named_entity': [s.named_entity for s in self.samples],
            'entity_category': [s.entity_category for s in self.samples],
            'language_1': [s.language_1 for s in self.samples],
            'language_2': [s.language_2 for s in self.samples],
        }
        
        # Load audio data
        audio_data = []
        sampling_rates = []
        
        for sample in self.samples:
            audio_path = sample.full_text_audio_path if audio_column == 'full_text_audio_path' else sample.named_entity_audio_path
            
            if audio_path and os.path.exists(audio_path):
                try:
                    # Load audio using soundfile
                    audio_array, sr = sf.read(audio_path)
                    # Convert to mono if stereo
                    if len(audio_array.shape) > 1:
                        audio_array = np.mean(audio_array, axis=1)
                    audio_data.append(audio_array.tolist())
                    sampling_rates.append(sr)
                except Exception as e:
                    logger.error(f"Error loading audio from {audio_path}: {e}")
                    audio_data.append(None)
                    sampling_rates.append(None)
            else:
                audio_data.append(None)
                sampling_rates.append(None)
        
        data['audio'] = audio_data
        data['sampling_rate'] = sampling_rates
        
        # Create features with audio
        features = Features({
            'sample_id': Value('string'),
            'text': Value('string'),
            'named_entity': Value('string'),
            'entity_category': Value('string'),
            'language_1': Value('string'),
            'language_2': Value('string'),
            'audio': Sequence(Value('float32')),
            'sampling_rate': Value('int32'),
        })
        
        return Dataset.from_dict(data, features=features)
    
    
    @classmethod
    def from_metadata_file(
        cls,
        metadata_file: str,
        config_path: str = "config.yaml",
        generate_audio: bool = False,
    ) -> 'AudioDataset':
        """
        Factory method to create an AudioDataset from a metadata JSON file.
        
        This method loads pre-generated sample data from a metadata file that contains
        sample_id, text, named_entity, entity_category, language_1, language_2,
        and audio paths. It's useful for loading datasets that were previously
        generated and saved using save_samples_metadata().
        
        Args:
            metadata_file: Path to the metadata JSON file
            config_path: Path to the configuration YAML file
            generate_audio: Whether to generate audio during initialization (default: True)
                          Note: If audio files already exist in metadata, they will be used.
        
        Returns:
            An AudioDataset instance
        """
        audio_dataset = cls(
            config_path=config_path,
            generate_audio=generate_audio,  # Don't generate audio during init
        )
        
        # Load samples from metadata file
        audio_dataset._load_from_metadata(metadata_file)
        

        
        return audio_dataset
    
    def _load_from_metadata(self, metadata_file: str) -> None:
        """
        Load samples from a metadata JSON file.
        
        Args:
            metadata_file: Path to the metadata JSON file
        """
        try:
            with open(metadata_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    audio_sample = AudioSample(
                        text=item.get('text', ''),
                        named_entity=item.get('named_entity', ''),
                        entity_category=item.get('entity_category', ''),
                        language_1=item.get('language_1', ''),
                        language_2=item.get('language_2', ''),
                        full_text_audio_path=item.get("full_text_audio_path"),
                        named_entity_audio_path=item.get('named_entity_audio_path'),
                        sample_id=item.get('sample_id')
                    )
                    self.samples.append(audio_sample)
                except Exception as e:
                    logger.error(f"Error processing metadata item : {e}")
                    continue
        except Exception as e:
            logger.error(f"Error loading metadata file {metadata_file}: {e}")
    



def load_audio_dataset_from_metadata(
    metadata_file: str,
    config_path: str = "config.yaml",
    generate_audio: bool = False,
) -> Dataset:
    """
    Load an audio dataset from a metadata JSON file and return a HuggingFace Dataset.
    
    This is a convenience function that creates an AudioDataset from pre-generated
    sample data and converts it to a HuggingFace Dataset.
    
    Args:
        metadata_file: Path to the metadata JSON file
        config_path: Path to the configuration YAML file
        generate_audio: Whether to generate audio during initialization (default: True)
    
    Returns:
        A HuggingFace Dataset object
    """
    audio_dataset = AudioDataset.from_metadata_file(
        metadata_file=metadata_file,
        config_path=config_path,
        generate_audio=False,
    )

    return audio_dataset.to_huggingface_dataset()


