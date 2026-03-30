"""
Text Generator for Multilingual Content with Named Entities using Camel AI
"""

import argparse
import json
import os
import random
import unicodedata
from typing import Dict, List, Optional

import yaml
from camel.agents import ChatAgent
from lingua import Language, LanguageDetectorBuilder
from pydantic import BaseModel

try:
    from camel.configs import NebiusConfig, VLLMConfig, ZhipuAIConfig
    from camel.models import ModelFactory
    from camel.types import ModelPlatformType, ModelType

    from speechllm.language_pair import LanguagePair
    from speechllm.text_sample import TextSample

    CAMEL_AVAILABLE = True
except ImportError:
    CAMEL_AVAILABLE = False

from speechllm.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "text_generator.log")


class TextSamples(BaseModel):
    sampleList: list[TextSample]


class TextGenerator:
    """Generator for multilingual text with named entities using Camel AI"""

    def __init__(self, config_path: str = "config.yaml"):
        # Initialize logger for this instance

        self.config = self._load_config(config_path)
        self.language_pairs = self._get_language_pairs()
        self.entity_categories = self._get_entity_categories()

        # Initialize Camel AI if available
        self.camel_model = None
        self.camel_agent = None
        if CAMEL_AVAILABLE:
            self._init_camel_model()

        # Language names for prompts
        self.language_names = {
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
        }

    def _init_camel_model(self):
        """Initialize Camel AI model"""
        try:
            # os.environ["ZHIPUAI_API_KEY"] = self.config.get('text_server', {}).get('api_key', 'EMPTY')
            os.environ["OPENAI_API_KEY"] = self.config.get(
                "text_server", {}
            ).get("api_key", "EMPTY")
            self.camel_model = ModelFactory.create(
                model_platform=ModelPlatformType.VLLM,
                model_type="openai/gpt-oss-20b",  #'mistralai/Ministral-3-14B-Instruct-2512',
                url=self.config.get("text_server", {}).get(
                    "base_url", "http://localhost:8000/v1"
                ),
                model_config_dict=VLLMConfig().as_dict(),
                timeout=600,
            )
            self.camel_agent = ChatAgent(
                model=self.camel_model,
                message_window_size=None,
                token_limit=131072,
                step_timeout=600,
            )
            logger.info("Camel AI model initialized for text generation")
        except Exception as e:
            logger.error(f"Failed to initialize Camel AI model: {e}")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    def _get_language_pairs(self) -> List[LanguagePair]:
        """Get language pairs from configuration"""
        pairs = []
        for pair in self.config.get("languages", {}).get("language_pairs", []):
            if len(pair) == 2:
                lang_names = {
                    "en": "English",
                    "es": "Spanish",
                    "fr": "French",
                    "de": "German",
                    "it": "Italian",
                }
                pairs.append(
                    LanguagePair(
                        main_lang=pair[0],
                        entity_lang=pair[1],
                        main_lang_name=lang_names.get(pair[0], pair[0]),
                        entity_lang_name=lang_names.get(pair[1], pair[1]),
                    )
                )
        return pairs

    def _get_entity_categories(self) -> List[str]:
        """Get entity categories from configuration"""
        return self.config.get("entity_categories", ["PERSON"])

    def _find_in_collected_entities(
        self, named_entity: str, named_entity_list: str
    ) -> bool:

        entities_set = {
            unicodedata.normalize("NFKC", e).casefold()
            for e in named_entity_list
        }
        return (
            unicodedata.normalize("NFKC", named_entity).casefold()
            in entities_set
        )

    def _language_detection(self, text: str, lang_code: str) -> bool:
        """Returns whether text is in the language identified by language code"""

        languages = [
            Language.ENGLISH,
            Language.FRENCH,
            Language.SPANISH,
            Language.GERMAN,
            Language.ITALIAN,
            Language.PORTUGUESE,
            Language.DUTCH,
            Language.RUSSIAN,
            Language.CHINESE,
            Language.JAPANESE,
            Language.KOREAN,
            Language.ARABIC,
        ]
        detector = LanguageDetectorBuilder.from_languages(*languages).build()

        lang = detector.detect_language_of(text)
        if lang is None:
            logger.error(
                "Unable to detect language (text too short or ambiguous)"
            )
            return False
        if lang.iso_code_639_1.name.lower() == lang_code:
            return True
        logger.error(
            f"Language code {lang_code} did not match detected language code {lang.iso_code_639_1.name}"
        )
        return False

    def generate_text_sample(
        self, language_pair: LanguagePair, category: str
    ) -> Optional[Dict[str, str]]:
        """Generate a single text sample with named entity using Camel AI"""
        try:
            # Try Camel AI structured generation first
            if self.camel_model:
                sample = self._generate_with_camel_ai(language_pair, category)
                if sample:
                    return sample.parsed

            return None

        except Exception as e:
            logger.error(f"Error generating text sample: {e}")
            return None

    def _generate_with_camel_ai(
        self,
        language_pair: LanguagePair,
        category: str,
        num_sample: int = 1,
        typ: str = TextSample,
    ) -> Optional[TextSample]:
        """Generate text sample using Camel AI structured output"""
        try:
            # Get prompt template from config
            prompt_template = self.config.get("text_generation", {}).get(
                "generate_with_named_entity", ""
            )

            if not prompt_template:
                # Fallback to hardcoded prompt if template not found
                prompt_template = """Generate number of {num_sample} different text in {main_lang_name} that contains a named entity from {entity_lang_name}.
                
                Requirements:
                - The sentence should be in {main_lang_name} ({main_lang})
                - It must contain a realistic named entity from {entity_lang_name} ({entity_lang})
                - The entity category is {category}
                - The sentence should be contextually appropriate and natural
                - Present it in JSON format
                
                Example for English-Spanish PERSON:
                "My friend María works as a doctor in Barcelona. She is a nurse and would like to continue studying further."
                named entity: Maria
                language_2: Spanish
                language_1: English
                
                Generate the sentence and identify the named entity:"""

            # Format the prompt with parameters
            prompt = prompt_template.format(
                num_sample=num_sample,
                main_lang_name=language_pair.main_lang_name,
                entity_lang_name=language_pair.entity_lang_name,
                main_lang=language_pair.main_lang,
                entity_lang=language_pair.entity_lang,
                category=category,
            )

            # Use Camel AI for structured generation with Pydantic response format
            response = self.camel_agent.step(
                prompt, response_format=TextSamples
            )
            return response.msgs[0]

        except Exception as e:
            logger.error(f"Error with Camel AI generation: {e}")
            return None

    def generate_text_with_collected_entity(
        self,
        json_path: str = "org_en.json",
        sample_file_dir: str = None,
        samples_per_combination: int = 10,
    ) -> None:
        """
        Generate text using randomly picked English entities from JSON file via Camel AI and save to file.

        Args:
            json_path: Path to JSON file containing entities with 'label' field
            sample_file_dir: Directory to save generated samples
            samples_per_combination: Number of samples to generate
        """
        try:
            # Load entities from JSON file
            with open(json_path, "r", encoding="utf-8") as f:
                entities_data = json.load(f)
                # for hotword using STOP1 and STOP2
                labels = entities_data["label"]
                # Next line for wikidata
                # labels = [item['label'] for item in entities_data if 'label' in item]

            if not labels:
                logger.error(f"No labels found in {json_path}")
                return

            # Set default sample file directory
            if sample_file_dir is None:
                sample_file_dir = self.config.get("text_server", {}).get(
                    "data_dir", "../data_samples"
                )

            if not os.path.isdir(sample_file_dir):
                os.mkdir(sample_file_dir)

            # Generate samples for each language pair
            for language_pair in self.language_pairs:
                logger.info(
                    f"Generating samples for {language_pair.main_lang}-en"
                )

                # Create prompt with random English entities
                random_entities = random.sample(labels, samples_per_combination)
                entities_text = ", ".join(
                    [f'"{entity}"' for entity in random_entities]
                )
                file_name = os.path.join(
                    sample_file_dir,
                    f"{language_pair.main_lang}_en_english_entities_{samples_per_combination}.json",
                )

                # Get prompt template from config
                prompt_template = self.config.get("text_generation", {}).get(
                    "collected_entity_prompt", ""
                )

                if not prompt_template:
                    # Fallback to hardcoded prompt if template not found
                    prompt_template = """Generate number of {samples_per_combination} different text in {main_lang_name} that contains a named entity from English.
                    
                    Requirements:
                    - The sentence should be in {main_lang_name} ({main_lang})
                    - Use these English entities: {entities_text}
                    - The sentence should be contextually appropriate and natural
                    - Present it in JSON format
                    
                    Example for English-Spanish PERSON:
                    "My friend María works as a doctor in Barcelona. She is a nurse and would like to continue studying further."
                    named entity: Maria
                    language_2: Spanish
                    language_1: English
                    
                    Generate the sentence and identify the named entity:"""

                # Format the prompt with parameters
                prompt = prompt_template.format(
                    samples_per_combination=samples_per_combination,
                    main_lang_name=language_pair.main_lang_name,
                    main_lang=language_pair.main_lang,
                    entities_text=entities_text.lower(),
                )
                #   print(prompt)
                # Generate using Camel AI
                response = self.camel_agent.step(
                    prompt, response_format=TextSamples
                )
                if response and response.msgs:
                    # Open file in append mode and write new samples
                    with open(file_name, "a", encoding="utf-8") as f:
                        json.dump(
                            response.msgs[0].parsed.model_dump(),
                            f,
                            ensure_ascii=False,
                        )

            logger.info(
                "Successfully generated text samples with English entities"
            )

        except Exception as e:
            logger.error(f"Error generating text with English entities: {e}")

    def generate_text_with_collected_entity_chunked(
        self,
        chunk_size: int = 5,
        json_path: str = "org_en.json",
        sample_file_dir: str = None,
        samples_per_combination: int = 10,
    ) -> None:
        """
        Generate text using randomly picked English entities from JSON file via Camel AI in chunks and save to file.

        Args:
            chunk_size: Number of samples to generate per request
            json_path: Path to JSON file containing entities with 'label' field
            sample_file_dir: Directory to save generated samples
            samples_per_combination: Total number of samples to generate
        """
        try:
            # Load entities from JSON file
            with open(json_path, "r", encoding="utf-8") as f:
                entities_data = json.load(f)
                # for hotword using STOP1 and STOP2
                labels = entities_data["label"]
                # Next line for wikidata
                # labels = [item['label'] for item in entities_data if 'label' in item]

            if not labels:
                logger.error(f"No labels found in {json_path}")
                return

            # Set default sample file directory
            if sample_file_dir is None:
                sample_file_dir = self.config.get("text_server", {}).get(
                    "data_dir", "../data_samples"
                )

            if not os.path.isdir(sample_file_dir):
                os.mkdir(sample_file_dir)

            # Generate samples for each language pair
            for language_pair in self.language_pairs:
                logger.info(
                    f"Generating samples for {language_pair.main_lang}-en"
                )

                # Create prompt with random English entities - changed it to remove bug for duplicate entities.
                random_entities = random.sample(labels, samples_per_combination)
                num_chunks = (
                    samples_per_combination + chunk_size - 1
                ) // chunk_size
                file_name = os.path.join(
                    sample_file_dir,
                    f"{language_pair.main_lang}_en_english_entities_{samples_per_combination}.jsonl",
                )

                for chunk_idx in range(num_chunks):
                    start = chunk_idx * chunk_size
                    end = min(start + chunk_size, samples_per_combination)
                    entities_text = ", ".join(
                        [f'"{entity}"' for entity in random_entities[start:end]]
                    )

                    # Get prompt template from config
                    prompt_template = self.config.get(
                        "text_generation", {}
                    ).get("collected_entity_prompt", "")

                    if not prompt_template:
                        # Fallback to hardcoded prompt if template not found
                        prompt_template = """Generate number of {samples_per_combination} different text in {main_lang_name} that contains a named entity from English.
                        
                        Requirements:
                        - The sentence should be in {main_lang_name} ({main_lang})
                        - Use these English entities: {entities_text}
                        - The sentence should be contextually appropriate and natural
                        - Present it in JSON format
                        
                        Example for English-Spanish PERSON:
                        "My friend María works as a doctor in Barcelona. She is a nurse and would like to continue studying further."
                        named entity: Maria
                        language_2: Spanish
                        language_1: English
                        
                        Generate the sentence and identify the named entity:"""

                    # Format the prompt with parameters
                    prompt = prompt_template.format(
                        samples_per_combination=chunk_size,
                        main_lang_name=language_pair.main_lang_name,
                        main_lang=language_pair.main_lang,
                        entities_text=entities_text.capitalize(),
                    )
                    #   print(prompt)
                    # Generate using Camel AI
                    self.camel_agent.reset()
                    response = self.camel_agent.step(
                        prompt, response_format=TextSamples
                    )
                    if response and response.msgs:
                        # Get samples from response
                        samples_dict = response.msgs[0].parsed.model_dump()
                        new_samples = samples_dict.get("sampleList", [])

                        with open(file_name, "a", encoding="utf-8") as f:
                            for sample in new_samples:
                                logger.debug(f"sample:{sample}")
                                if (
                                    self._find_in_collected_entities(
                                        sample["named_entity"],
                                        random_entities[start:end],
                                    )
                                    and self._language_detection(
                                        sample["text"], language_pair.main_lang
                                    )
                                ):  # only add the entities that were requested, ignore the hallucinations for named entities
                                    f.write(
                                        json.dumps(sample, ensure_ascii=False)
                                        + "\n"
                                    )
                        logger.debug(
                            f"Chunk {chunk_idx + 1}/{num_chunks}: Appended {len(new_samples)} samples to {file_name}"
                        )

            logger.info(
                "Successfully generated text samples with English entities"
            )

        except Exception as e:
            logger.error(f"Error generating text with English entities: {e}")

    def generate_samples_for_all_combinations(
        self, sample_file_dir: str = None, samples_per_combination: int = 10
    ) -> List[Dict[str, str]]:
        """
        Generate samples for all language pair and entity type combinations from config.

        Args:
            samples_per_combination: Number of samples to generate for each combination

        Returns:
            List of generated text samples
        """

        if sample_file_dir is None:
            sample_file_dir = self.config.get("text_server", {}).get(
                "data_dir", "../data_samples"
            )

        if not os.path.isdir(sample_file_dir):
            os.mkdir(sample_file_dir)

        logger.info(
            f"Generating {samples_per_combination} samples for each combination"
        )
        logger.info(f"Language pairs: {len(self.language_pairs)}")
        logger.info(f"Entity categories: {len(self.entity_categories)}")
        logger.info(
            f"Total combinations: {len(self.language_pairs) * len(self.entity_categories)}"
        )
        logger.info(
            f"Total samples to generate: {len(self.language_pairs) * len(self.entity_categories) * samples_per_combination}"
        )

        for language_pair in self.language_pairs:
            for category in self.entity_categories:
                logger.info(
                    f"Generating samples for {language_pair.main_lang}-{language_pair.entity_lang} with {category}"
                )
                samples = self._generate_with_camel_ai(
                    LanguagePair(
                        main_lang=language_pair.main_lang,
                        entity_lang=language_pair.entity_lang,
                        main_lang_name=language_pair.main_lang_name,
                        entity_lang_name=language_pair.entity_lang_name,
                    ),
                    category,
                    num_sample=samples_per_combination,
                    typ=TextSamples,
                )
                file_name = os.path.join(
                    sample_file_dir,
                    f"{language_pair.main_lang}_{language_pair.entity_lang}_{category}_{samples_per_combination}",
                )

                with open(file_name, "w") as f:
                    json.dump(samples.content.model_dump(), f, indent=2)

        logger.info(
            f"Successfully generated samples out of {len(self.language_pairs) * len(self.entity_categories) * samples_per_combination} requested"
        )
        return None

    def generate_from_command_line(self):
        """Command line interface for generate_text_with_collected_entity function"""
        parser = argparse.ArgumentParser(
            description="Generate text using collected entities"
        )
        parser.add_argument(
            "--json_path",
            type=str,
            default="org_en.json",
            help="Path to JSON file containing entities with label field",
        )
        parser.add_argument(
            "--sample_file_dir",
            type=str,
            default=None,
            help="Directory to save generated samples",
        )
        parser.add_argument(
            "--samples_per_combination",
            type=int,
            default=10,
            help="Number of samples to generate per combination",
        )
        parser.add_argument(
            "--config_path",
            type=str,
            default="../config.yaml",
            help="Path to configuration file",
        )

        args = parser.parse_args()

        self.generate_text_with_collected_entity(
            json_path=args.json_path,
            sample_file_dir=args.sample_file_dir,
            samples_per_combination=args.samples_per_combination,
        )


if __name__ == "__main__":
    # Initialize the text generator

    generator = TextGenerator(config_path="config.yaml")
    generator.generate_text_with_collected_entity_chunked(
        chunk_size=50,
        json_path="collected_entities/hotword_en.json",
        sample_file_dir="data/text",
        samples_per_combination=700,
    )
