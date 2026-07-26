"""
Audio Generator for Multilingual Content with Named Entities using Qwen3-TTS
"""

import argparse
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "audio_generator.log")


class AudioGenerationRequest(BaseModel):
    """Audio generation request configuration"""

    text: str = Field(..., description="Text to synthesize")
    language: str = Field(..., description="Language code")
    instructions: Optional[str] = Field(
        None, description="Voice style/emotion instructions"
    )
    reference_audio: Optional[str] = Field(
        None, description="Reference audio file path for voice cloning"
    )
    ref_text: Optional[str] = Field(
        None, description="Reference audio transcript for voice cloning"
    )
    voice: Optional[str] = Field(None, description="Speaker/voice name")
    task_type: Optional[str] = Field(
        None, description="TTS task type (CustomVoice, VoiceDesign, Base)"
    )
    x_vector_only: bool = Field(
        False, description="Use x-vector only mode for voice cloning"
    )
    max_new_tokens: Optional[int] = Field(
        None, description="Maximum new tokens to generate"
    )
    output_filename: Optional[str] = Field(None, description="Output filename")


class AudioGenerator:
    """Generator for audio from text using Qwen3-TTS"""

    def __init__(self, config: dict, output_dir: Optional[str] = None):
        self.config = config
        self.language_pairs = self._get_language_pairs()
        # self.entity_categories = self._get_entity_categories()
        # Use provided output_dir or default from config
        if output_dir:
            self.speech_samples_dir = Path(output_dir)
        else:
            self.speech_samples_dir = Path(
                self.config.get("tts_server", {}).get(
                    "speech_samples_dir", "speech_samples"
                )
            )
        self.speech_samples_dir.mkdir(parents=True, exist_ok=True)

        # Qwen3-TTS settings
        self.api_base = self.config.get("tts_server", {}).get(
            "base_url", "http://10.116.25.40:30610"
        )
        self.api_key = self.config.get("tts_server", {}).get("api_key", "EMPTY")
        self.model = self.config.get("tts_server", {}).get(
            "model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        )

        # Audio settings
        self.audio_format = self.config.get("audio", {}).get("format", "wav")

        # Language to voice mapping
        self.language_voice_mapping = {
            "German": "Vivian",
            "Spanish": "Vivian",
            "French": "Vivian",
            "Italian": "Vivian",
            "English": "Ryan",
        }

        # Language names mapping
        self.language_names = {
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
        }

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

    def _generate_output_filename(self, request: AudioGenerationRequest) -> str:
        """
        Generate a simple output filename with timestamp, starting text, and language.

        Args:
            request: AudioGenerationRequest containing text and language

        Returns:
            Generated filename in format:
            {timestamp}_{language}_{starting_text}.{audio_format}
        """
        try:
            # Timestamp (to microseconds) plus a short uuid so concurrent
            # workers can never collide on the same output filename.
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            unique = uuid.uuid4().hex[:8]

            # Extract first few words/characters from text
            text_start = request.text[:30] if request.text else "untitled"
            # Remove problematic characters and replace spaces with underscores
            safe_text = re.sub(r"[^\w\s]", "", text_start).strip()
            safe_text = re.sub(r"\s+", "_", safe_text)

            # Create filename: timestamp_language_startingtext_uuid
            filename = f"{timestamp}_{request.language.lower()}_{safe_text}_{unique}"
            return f"{filename}.{self.audio_format}"

        except Exception as e:
            logger.warning(f"Error generating filename, using fallback: {e}")
            # Simple fallback
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"{ts}_{request.language.lower()}_audio.{self.audio_format}"

    def _ensure_output_path(self, filename: str) -> Path:
        """
        Ensure output directory exists and return full path.

        Args:
            filename: Output filename

        Returns:
            Full Path object for the output file
        """
        try:
            # Ensure the speech samples directory exists
            self.speech_samples_dir.mkdir(parents=True, exist_ok=True)

            # Create and validate the full path
            output_path = self.speech_samples_dir / filename

            # Validate the path is within the intended directory (security check)
            if not str(output_path).startswith(str(self.speech_samples_dir)):
                raise ValueError(
                    f"Output path {output_path} is outside the allowed directory"
                )

            return output_path

        except (OSError, ValueError) as e:
            logger.error(f"Error creating output path for {filename}: {e}")
            raise

    def generate_audio(self, request: AudioGenerationRequest) -> Optional[str]:
        """
        Generate audio from text using Qwen3-TTS

        Args:
            request: AudioGenerationRequest with all parameters

        Returns:
            Path to generated audio file or None if failed
        """
        try:
            # Generate output filename if not provided
            if not request.output_filename:
                request.output_filename = self._generate_output_filename(request)

            # Ensure output directory exists and create full path
            output_path = self._ensure_output_path(request.output_filename)
            # logger.debug(request)
            # Call TTS generation with proper function parameters
            self._call_tts_generation(
                text=request.text,
                # inbuilt voice unused but throws a bad request if not set
                voice="Vivian",
                language=self.language_names[request.language],
                response_format=self.audio_format,
                output_path=str(output_path),
                task_type=request.task_type,
                instructions=request.instructions,
                reference_audio=request.reference_audio,
                max_new_tokens=request.max_new_tokens,
                ref_text=request.ref_text,
                x_vector_only=request.x_vector_only,
            )

            logger.info(f"Generated audio: {output_path}")
            return str(output_path)

        except Exception as e:
            logger.error(
                f"Error generating audio for text '{request.text[:50]}...': {e}"
            )
            return None

    def _call_tts_generation(
        self,
        text: str,
        voice: str,
        language: str,
        response_format: str,
        output_path: str,
        task_type: Optional[str] = None,
        instructions: Optional[str] = None,
        reference_audio: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        ref_text: Optional[str] = None,
        x_vector_only: bool = False,
    ) -> None:
        """
        Call TTS generation with proper function parameters instead of
        argparse.Namespace

        Args:
            text: Text to synthesize
            voice: Voice/speaker name
            language: Language name
            response_format: Audio output format
            output_path: Output file path
            task_type: TTS task type (CustomVoice, VoiceDesign, Base)
            instructions: Voice style/emotion instructions
            reference_audio: Reference audio file path for voice cloning
            max_new_tokens: Maximum new tokens to generate
            ref_text: Reference audio transcript for voice cloning
            x_vector_only: Use x-vector only mode for voice cloning
        """
        import base64

        import httpx

        # Build request payload
        payload = {
            "model": self.model,
            "input": text,
            # "voice": voice,
            "response_format": response_format,
        }
        logger.debug(f"Task type:{task_type}")
        # Add optional parameters
        if instructions:
            payload["instructions"] = instructions
        if task_type:
            payload["task_type"] = task_type
        if language:
            payload["language"] = language
        if max_new_tokens:
            payload["max_new_tokens"] = max_new_tokens

        # Voice clone parameters (Base task)
        if reference_audio:
            if reference_audio.startswith(("http://", "https://")):
                payload["ref_audio"] = reference_audio
            else:
                # Encode local audio file to base64
                if not os.path.exists(reference_audio):
                    logger.warning(f"Reference audio file not found: {reference_audio}")
                else:
                    # Detect MIME type from extension
                    ref_audio_lower = reference_audio.lower()
                    if ref_audio_lower.endswith(".wav"):
                        mime_type = "audio/wav"
                    elif ref_audio_lower.endswith((".mp3", ".mpeg")):
                        mime_type = "audio/mpeg"
                    elif ref_audio_lower.endswith(".flac"):
                        mime_type = "audio/flac"
                    elif ref_audio_lower.endswith(".ogg"):
                        mime_type = "audio/ogg"
                    else:
                        mime_type = "audio/wav"  # Default

                    with open(reference_audio, "rb") as f:
                        audio_bytes = f.read()
                    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                    payload["ref_audio"] = f"data:{mime_type};base64,{audio_b64}"

        if ref_text:
            payload["ref_text"] = ref_text
        if x_vector_only:
            payload["x_vector_only_mode"] = True

        logger.debug(f"Model: {self.model}")
        logger.debug(f"Task type: {task_type or 'CustomVoice'}")
        logger.debug(f"Text: {text}")
        logger.debug(f"Voice: {voice}")
        logger.info("Generating audio...")

        # Make the API call
        api_url = f"{self.api_base}/v1/audio/speech"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        try:
            with httpx.Client(timeout=300.0) as client:
                response = client.post(api_url, json=payload, headers=headers)

            if response.status_code != 200:
                logger.error(f"TTS API Error: {response.status_code}")
                logger.error(f"Response: {response.text}")
                raise Exception(
                    f"TTS generation failed with status {response.status_code}"
                )

            # Save audio response
            with open(output_path, "wb") as f:
                f.write(response.content)
            logger.info(f"Audio saved to: {output_path}")

        except Exception as e:
            logger.error(f"Error calling TTS API: {e}")
            raise

    def generate_audio_for_text_sample(
        self,
        sample: TextSample,
        language_pair: LanguagePair,
        category: str,
        instructions: Optional[str] = None,
        reference_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        x_vector_only: bool = False,
        task_type: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        generate_full_text: bool = True,
        generate_named_entity: bool = True,
    ) -> Dict[str, Optional[str]]:
        """
        Generate audio for a TextSample (full text and/or named entity)

        Args:
            sample: TextSample object
            language_pair: LanguagePair configuration
            category: Entity category
            instructions: Optional voice instructions
            reference_audio: Optional reference audio for voice cloning
            ref_text: Optional reference audio transcript for voice cloning
            x_vector_only: Use x-vector only mode for voice cloning
            task_type: TTS task type (CustomVoice, VoiceDesign, Base)
            max_new_tokens: Maximum new tokens to generate
            generate_full_text: Whether to synthesize the full-text audio
            generate_named_entity: Whether to synthesize the named-entity audio

        Returns:
            Dictionary with paths to generated audio files
        """
        results = {"full_text_audio": None, "named_entity_audio": None}

        try:
            # Generate audio for full text
            if generate_full_text:
                full_text_request = AudioGenerationRequest(
                    text=sample.text,
                    language=sample.language_1,
                    instructions=instructions,
                    reference_audio=reference_audio,
                    ref_text=ref_text,
                    x_vector_only=x_vector_only,
                    task_type=task_type,
                    max_new_tokens=max_new_tokens,
                    # output_filename=f"{language_pair.main_lang}_"
                    # f"{language_pair.entity_lang}_{category}_full_text."
                    # f"{self.audio_format}"
                )

                results["full_text_audio"] = self.generate_audio(full_text_request)

            # Generate audio for named entity (synthesized in language_1 of the
            # sample; the filename inherits this language tag)
            if generate_named_entity:
                entity_request = AudioGenerationRequest(
                    text=sample.named_entity,
                    language=sample.language_1,
                    instructions=instructions,
                    reference_audio=reference_audio,
                    ref_text=ref_text,
                    x_vector_only=x_vector_only,
                    task_type=task_type,
                    max_new_tokens=max_new_tokens,
                    # output_filename=f"{language_pair.main_lang}_"
                    # f"{language_pair.entity_lang}_{category}_"
                    # f"{sample.named_entity}.{self.audio_format}"
                )

                results["named_entity_audio"] = self.generate_audio(entity_request)

            logger.info(
                f"Generated audio for sample in {language_pair.main_lang}-"
                f"{language_pair.entity_lang} with {category}"
            )

        except Exception as e:
            logger.error(f"Error generating audio for text sample: {e}")

        return results


def main():
    """Main function to run audio generation"""
    parser = argparse.ArgumentParser(
        description="Generate audio for text samples using Qwen3-TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate audio for all samples with default settings
    python audio_generator.py

    # Generate audio with custom instructions
    python audio_generator.py --instructions "Speak with excitement"

    # Generate audio with voice cloning
    python audio_generator.py --ref-audio /path/to/reference.wav

    # Generate audio with advanced voice cloning options
    python audio_generator.py --ref-audio /path/to/reference.wav \
        --ref-text "Reference transcript" --task-type Base --x-vector-only

    # Generate audio for specific JSON file with voice cloning
    python audio_generator.py --json-file /path/to/samples.json \
        --ref-audio /path/to/reference.wav --task-type CustomVoice

    # Generate audio for single text with voice cloning
    python audio_generator.py --text "Hello world" --language en \
        --output hello.wav --ref-audio /path/to/reference.wav \
        --ref-text "Hello world"
        """,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--json-file",
        type=str,
        default=None,
        help="Path to specific JSON file to process",
    )

    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single text to generate audio for",
    )

    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code for single text generation",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename for single text generation",
    )

    parser.add_argument(
        "--instructions",
        type=str,
        default=None,
        help="Voice style/emotion instructions",
    )

    parser.add_argument(
        "--ref-audio",
        type=str,
        default=None,
        help="Reference audio file path for voice cloning",
    )

    parser.add_argument(
        "--ref-text",
        type=str,
        default=None,
        help="Reference audio transcript for voice cloning",
    )

    parser.add_argument(
        "--task-type",
        type=str,
        default=None,
        choices=["CustomVoice", "VoiceDesign", "Base"],
        help="TTS task type (CustomVoice, VoiceDesign, Base)",
    )

    parser.add_argument(
        "--x-vector-only",
        action="store_true",
        help="Use x-vector only mode for voice cloning",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum new tokens to generate",
    )

    parser.add_argument(
        "--sample-dir",
        type=str,
        default=None,
        help="Path to the samples directory (overrides config)",
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("audio_generator.log"),
        ],
    )

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.INFO)

    # Create audio generator
    generator = AudioGenerator(config_path=args.config)

    # Handle different modes of operation
    if args.text and args.language:
        # Single text generation
        request = AudioGenerationRequest(
            text=args.text,
            language=args.language,
            instructions=args.instructions,
            reference_audio=args.ref_audio,
            ref_text=args.ref_text,
            task_type=args.task_type,
            x_vector_only=args.x_vector_only,
            max_new_tokens=args.max_new_tokens,
            output_filename=args.output,
        )

        result = generator.generate_audio(request)
        if result:
            logger.debug(f"Audio generated: {result}")
        else:
            logger.debug("Failed to generate audio")


if __name__ == "__main__":
    main()
