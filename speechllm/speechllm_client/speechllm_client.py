"""
SpeechLLM Client using OpenAI SDK

This module provides a client for interacting with speech models
via OpenAI SDK with VLLM for distributed processing.
"""

import base64
import json
import os
import re
from typing import Dict, List, Optional

import librosa
from openai import OpenAI

from speechllm.config.config_loader import load_config
from speechllm.logger import get_logger
from speechllm.schema.schemas import AudioTranscription

# Initialize logger
logger = get_logger(__name__, "speech_client.log")


class SpeechLLMClient:
    """Client for interacting with speech models via OpenAI SDK with VLLM.

    This client uses OpenAI SDK with an OpenAI-compatible model via VLLM
    for distributed processing of audio transcription requests.
    """

    def __init__(
        self,
        model_name: str = "nvidia/audio-flamingo-3-hf",
        secret: Optional[str] = None,
        config_path: Optional[str] = None,
    ):
        """
        Initialize the SpeechLLM client with OpenAI SDK.

        Args:
            model_name: Model name to use for inference (default: nvidia/audio-flamingo-3-hf)
            secret: Secret for model access (not used with VLLM)
            config_path: Path to config.yaml file
        """
        self.model_name = model_name
        self.config = load_config(config_path)

        self._init_openai_client()


    def _init_openai_client(self):
        """Initialize OpenAI client with VLLM."""

        # Get VLLM config from config.yaml
        speechllm_config = self.config.get("speechllm", {})

        api_key = speechllm_config.get("api_key", "EMPTY")
        base_url = speechllm_config.get("base_url", "http://localhost:8000/v1")
        self.model = speechllm_config.get("model", self.model_name)
        
        # Get generation parameters
        self.temperature = speechllm_config.get("temperature", 0.0)
        self.max_tokens = speechllm_config.get("max_tokens", 1000)
        self.top_p = speechllm_config.get("top_p", 1.0)

        try:
            # Create OpenAI client
            self.client = OpenAI(
                base_url=base_url,
                api_key=api_key,
            )
            logger.info(f"Initialized OpenAI client with VLLM: {base_url}")
            logger.info(f"SpeechLLM Client initialized with model: {self.model}")

        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            self.client = None

    def _get_api_model_name(self) -> str:
        """
        Get the appropriate API model name for the current model.
        
        Some models (like granite-speech) require a different name when
        calling the API. This method handles the mapping.
        
        Returns:
            The API model name to use
        """
        # Define model name constants at method level for easy maintenance
        GRANITE_SPEECH_MODEL = "ibm-granite/granite-speech-3.3-8b"
        GRANITE_API_NAME = "speech"
        
        if self.model == GRANITE_SPEECH_MODEL:
            return GRANITE_API_NAME
        return self.model

    def transcribe_with_chat_template(
        self,
        audio_path: str,
        prompt: str = "Transcribe the input speech.",
        enable_tool_calling: bool = False,
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[str] = None,
    ) -> AudioTranscription:
        """
        Transcribe audio using OpenAI SDK.

        This method uses the OpenAI SDK to transcribe audio files.

        Args:
            audio_path: Path to the audio file
            prompt: Prompt for transcription (default: "Transcribe the input speech.")
            enable_tool_calling: Whether to enable tool calling (default: False)
            tools: List of tool definitions for function calling
            tool_choice: Name of the tool to call

        Returns:
            AudioTranscription object with transcribed text and language
        """
        if not self.client:
            raise RuntimeError("OpenAI client not initialized.")

        if not os.path.exists(audio_path):
            logger.debug(f'Audio file not found: {audio_path}')
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            # Build the audio URL path (same as before)
            path = os.path.join('file:///data/speech-model-evaluation', audio_path)
            # Build messages with audio using the correct format for the model
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "audio_url",
                            "audio_url": {
                                "url":path
                            }
                        },
                    ],
                }
            ]
            
            logger.debug('message built with audio URL')

            if "qwen3-asr" in self.model_name.lower():
                  messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "context", "context": prompt},
                        {
                            "type": "audio_url",
                            "audio_url": {
                                "url":path
                            }
                        },
                    ],
                }
            ]
            
            # Determine if we should use tool calling
            use_tool_calling = enable_tool_calling and tools and tool_choice
            
            # Build API call parameters
            api_params = {
                "model": self._get_api_model_name(),
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
            }
            
            # Add tool calling parameters if enabled
            if use_tool_calling:
                api_params["tools"] = tools
                api_params["tool_choice"] = {
                    "type": "function",
                    "function": {"name": tool_choice}
                }
                # Remove response_format when using tool calling
                logger.info(f"Using tool calling with tool: {tool_choice}")
            else:
                # Use guided JSON response format
                api_params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "AudioTranscription description",
                        "schema": AudioTranscription.model_json_schema()
                    },
                }
            
            # Use OpenAI SDK for transcription
            response = self.client.chat.completions.create(**api_params)
            
            
            
            if response and response.choices:
                msg = response.choices[0].message
                
                # Check if tool calling was used and handle tool call response
                if use_tool_calling and msg.tool_calls:
                    logger.info("Tool calling enabled - processing tool call response")
                    for call in msg.tool_calls:
                        logger.debug(f"Tool call: {call.function.name}")
                        args = json.loads(call.function.arguments)
                        transcription_text = args.get("transcription", "")
                        language = args.get("language", "unknown")
                        logger.debug(f"Transcription from tool: {transcription_text}, language: {language}")
                        return AudioTranscription(text=transcription_text, language=language)
                
                raw_content = msg.content
                logger.debug(f"Raw response content: {raw_content}")
                
                # Ultravox model returns content with special tags that need to be cleaned
                '''if raw_content and "ultravox" in self.model.lower():
                    # Remove text between <think> and </think> tags
                    
                    cleaned_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL)
                    # Remove \n from the remaining text
                    cleaned_content = cleaned_content.replace('\\n', '').replace('\n', '')
                    logger.debug(f"Cleaned ultravox content: {cleaned_content}")
                    return AudioTranscription(text=cleaned_content, language="NA")'''
                
                if raw_content and "qwen3-asr" in  self.model.lower():
                    cleaned_content = re.sub(r'language.*?<asr_text>', '', raw_content, flags=re.DOTALL)
                    # Remove \n from the remaining text
                    cleaned_content = cleaned_content.replace('\\n', '').replace('\n', '')
                    logger.debug(f"Cleaned qwen3-asr content: {cleaned_content}")
                    return AudioTranscription(text=cleaned_content, language="NA")
                
                try:
                        return AudioTranscription.model_validate_json(raw_content)
                except json.JSONDecodeError:
                        # If not JSON, return as text
                        return AudioTranscription(text=msg.content, language="unknown")

            return AudioTranscription(text="", language="unknown")
                # Parse the JSON response into AudioTranscription
            """ if raw_content:
   
                    return AudioTranscription(text=response.choices[0].message.content, language="NA")
                else:
                    return AudioTranscription(text="", language="NA")
                    except json.JSONDecodeError:
                        # If not JSON, return as text
                        return AudioTranscription(text=response.choices[0].message.content, language="unknown")

            return AudioTranscription(text="", language="NA") """

        except Exception as e:
            logger.error(f"Error in transcription: {e}")
            return AudioTranscription(text="", language="unknown")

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
