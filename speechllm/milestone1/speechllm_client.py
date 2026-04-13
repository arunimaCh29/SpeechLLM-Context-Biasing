"""
SpeechLLM Client using Transformers Library

This module provides a client for interacting with the AudioFlamingo-3 model
from NVIDIA via the Hugging Face transformers library.
"""

import os
from dataclasses import asdict
from typing import Dict, Optional

import librosa
import torch
import yaml
# from models.salmonn.model import SALMONN  # [COMMENTED OUT] SALMONN model import
from pydantic import BaseModel, Field
from transformers import (
    AudioFlamingo3ForConditionalGeneration,
    AutoProcessor,
    VibeVoiceAsrForConditionalGeneration,
    VoxtralForConditionalGeneration,
)

from speechllm.huggingface_login import huggingface_login
from speechllm.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "speech_client_m.log")


import json
import re


class AudioTranscription(BaseModel):
    text: str = Field(description="The transcribed text")
    language: str = Field(description="Detected language code (e.g., 'en', 'de')")

    def to_dict(self) -> Dict:
        return asdict(self)


class SpeechLLMClient:
    """Client for interacting with AudioFlamingo-3 model via Hugging Face transformers"""

    def __init__(
        self,
        model_name: str = "nvidia/audio-flamingo-3-hf",
        secret: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        config_path: Optional[str] = None,
    ):
        """
        Initialize the SpeechLLM client with various speech models.

        Args:
            model_name: Model name to use for inference (default: nvidia/audio-flamingo-3-hf)
            secret: Secret for model access
            device: Device to run the model on ('cuda' or 'cpu'). Defaults to CUDA if available.
            dtype: Data type for inference. Defaults to torch.bfloat16 for CUDA, torch.float32 for CPU.
            config_path: Path to config.yaml file for SALMONN configuration
        """
        self.model_name = model_name
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = (
            dtype
            if dtype
            else (torch.bfloat16 if self.device == "cuda" else torch.float32)
        )

        logger.info(f"Loading model: {model_name}")
        logger.info(f"Using device: {self.device}, dtype: {self.dtype}")

        if secret:
            huggingface_login(secret)

        # [COMMENTED OUT] SALMONN model loading
        # if "salmonn" in model_name.lower():
        #     self._load_salmonn_model(config_path)
        # else:
        #     self._load_transformers_model(model_name)
        self._load_transformers_model(model_name)

        self.model.eval()
        logger.info(f"{model_name} model loaded successfully")

    def _load_transformers_model(self, model_name: str):
        """Load a transformers-based model."""
        # Load processor
        self.processor = AutoProcessor.from_pretrained(model_name)
        try: 
            if "voxtral" in model_name.lower():
                self.model = VoxtralForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=self.dtype,
                    device_map="auto" if self.device == "cuda" else None,
                    trust_remote_code=True,
                )
            elif "nvidia" in model_name.lower():  # audio_flamingo or vibe
                self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
                    model_name, device_map="auto" if self.device == "cuda" else None
                )
            elif "vibe" in model_name.lower():
                self.model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
                    "microsoft/VibeVoice-ASR",
                    dtype="auto",
                    device_map="auto" if self.device == "cuda" else None,
                )

        except Exception as e:
            logger.debug('Model Loading failed ',e)

    # [COMMENTED OUT] SALMONN model loading
    # def _load_salmonn_model(self, config_path: Optional[str] = None):
    #     """Load SALMONN model with configuration from config.yaml."""
    #     # Load SALMONN configuration
    #     config_path = config_path or os.path.join(
    #         os.path.dirname(__file__), "..", "config.yaml"
    #     )
    #     with open(config_path, "r") as f:
    #         self.config = yaml.safe_load(f)

    #     salmonn_config = self.config.get("salmonn", {})
    #     logger.info(f"Loading SALMONN model with config from {config_path}")

    #     # Initialize SALMONN model
    #     self.model = SALMONN(
    #         ckpt=salmonn_config["ckpt"],
    #         whisper_path=salmonn_config["whisper_path"],
    #         beats_path=salmonn_config["beats_path"],
    #         vicuna_path=salmonn_config["vicuna_path"],
    #         low_resource=salmonn_config.get("low_resource", False),
    #     )
    #     self.model.to(self.device)
    #     self.model.eval()
    #     self.generation_config = salmonn_config.get("generation", {})

    def transcribe_audio(
        self,
        audio_path: str,
        prompt: str = "Transcribe the audio content.",
        language: Optional[str] = None,
    ) -> str:
        """
        Transcribe audio using the loaded model.

        Args:
            audio_path: Path to the audio file
            prompt: Prompt for transcription
            language: Optional language code for the audio

        Returns:
            Transcribed text
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # [COMMENTED OUT] SALMONN transcription
        # if "salmonn" in self.model_name.lower():
        #     return self._transcribe_with_salmonn(audio_path, prompt)
        # else:
        inputs = self.processor.apply_transcription_request(audio=audio_path).to(
            self.model.device
        )

        # Generate output
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=1000)

        # Decode output
        transcribed_text = self.processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            strip_prefix=True,
        )

        return transcribed_text[0].strip()

    def transcribe_with_chat_template(
        self,
        audio_path: str,
        prompt: str = "Transcribe the input speech.",
        max_new_tokens: int = 1000,
    ) -> str:
        """
        Transcribe audio using chat template approach.

        This method uses the processor's apply_chat_template to format the
        input with both text and audio content, then generates the transcription.

        Args:
            audio_path: Path to the audio file
            prompt: Prompt for transcription (default: "Transcribe the input speech.")
            max_new_tokens: Maximum number of new tokens to generate (default: 500)

        Returns:
            Transcribed text
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # [COMMENTED OUT] SALMONN transcription
        # if "salmonn" in self.model_name.lower():
        #     return self._transcribe_with_salmonn(audio_path, prompt)

        # Create conversation with chat template format
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio", "path": audio_path},
                ],
            }
        ]

        # Apply chat template
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        ).to(self.model.device, self.model.dtype)

        # Generate output
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0,
            )

        # Decode output - only decode the generated tokens, not the input tokens #return_format="transcription_only"
        decoded_outputs = self.processor.decode(
            generated_ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        )[0].strip()

        if "vibevoice" in self.model_name.lower():
            return self._parse_structured_output(f'{{"text":"{decoded_outputs}"}}')
        logger.debug(f"Output decoded{decoded_outputs}")
        return self._parse_structured_output(decoded_outputs)

    def _parse_structured_output(self, text: str) -> AudioTranscription:
        """Parse and validate the structured output."""
        # Clean up the response
        original_text = text
        text = text.strip()

        # Remove markdown code blocks if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        # Step 2: Fix escaped characters
        text = text.replace('\\"', '"')
        text = text.replace("\\'", "'")
        text = text.replace("\\n", " ")
        text = text.replace("\\t", " ")
        text = text.replace("\\\\", "\\")

        # Step 3: Fix trailing commas
        text = re.sub(r",[\s,]+,", ",", text)  # , ... , -> ,
        text = re.sub(r",(\s*,)+", ",", text)  # ,, or , , -> ,
        text = re.sub(r",,+", ",", text)

        text = re.sub(r",\s*}", "}", text)
        text = re.sub(r",\s*\]", "]", text)
        text = re.sub(r"{\s*,", "{", text)
        text = re.sub(r"\[\s*,", "[", text)
        text = re.sub(r'"\s*"(?=\s*[a-zA-Z_])', '","', text)

        # Empty value followed by comma: :, -> : "",
        text = re.sub(r":\s*,", ': "",', text)

        # Empty value at end: :} -> : ""}
        text = re.sub(r":\s*}", ': ""}', text)

        # Step 4: Extract JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

        # Step 5: Try to parse JSON
        logger.debug(text)
        try:
            data = json.loads(text)
            return AudioTranscription(
                text=data.get("text", "").strip(),
                language=data.get("language", "unknown").strip(),
            )
        except (json.JSONDecodeError, ValueError):
            pass

        # Step 6: Fallback - regex extraction
        # Apply fixes to original text too for regex
        fallback_text = original_text.replace('\\"', '"').replace("\\'", "'")
        fallback_text = re.sub(r",\s*}", "}", fallback_text)

        text_match = re.search(
            r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', fallback_text, re.DOTALL
        )
        lang_match = re.search(r'"language"\s*:\s*"([^"]*)"', fallback_text)

        if text_match:
            extracted_text = text_match.group(1)
            extracted_text = (
                extracted_text.replace('\\"', '"').replace("\\n", " ").strip()
            )
            extracted_lang = lang_match.group(1).strip() if lang_match else "unknown"
            return AudioTranscription(text=extracted_text, language=extracted_lang)

        # Final fallback: return original as text
        return AudioTranscription(text=original_text, language="unknown")

    def get_audio_duration(self, audio_path: str) -> float:
        """
        Get audio duration in milliseconds.

        Args:
            audio_path: Path to the audio file

        Returns:
            Duration in milliseconds, or 0.0 if error
        """
        if not os.path.exists(audio_path):
            return 0.0
        try:
            audio_array, sampling_rate = librosa.load(audio_path, sr=None)
            duration_ms = (len(audio_array) / sampling_rate) * 1000
            return duration_ms
        except Exception as e:
            logger.error(f"Error getting audio duration: {e}")
            return 0.0

    # [COMMENTED OUT] SALMONN transcription method
    # def _transcribe_with_salmonn(
    #     self,
    #     audio_path: str,
    #     prompt: str = "Transcribe the audio content.",
    # ) -> str:
    #     """
    #     Transcribe audio using SALMONN model.

    #     Args:
    #         audio_path: Path to the audio file
    #         prompt: Prompt for transcription

    #     Returns:
    #         Transcribed text
    #     """
    #     if not os.path.exists(audio_path):
    #         raise FileNotFoundError(f"Audio file not found: {audio_path}")

    #     # Get generation parameters from config
    #     gen_config = self.generation_config

    #     # Generate transcription using SALMONN
    #     with torch.no_grad():
    #         output_text = self.model.generate(
    #             wav_path=audio_path,
    #             prompt=prompt,
    #             device=self.device,
    #             max_length=gen_config.get("max_new_tokens", 150),
    #             num_beams=gen_config.get("num_beams", 4),
    #             do_sample=True,
    #             min_length=1,
    #             top_p=gen_config.get("top_p", 0.9),
    #             repetition_penalty=1.0,
    #             length_penalty=1.0,
    #             temperature=gen_config.get("temperature", 1.0),
    #         )

    #     # SALMONN returns a list, take the first element
    #     if isinstance(output_text, list) and len(output_text) > 0:
    #         return self._parse_structured_output(output_text[0].strip())
    #     return self._parse_structured_output(str(output_text).strip())
