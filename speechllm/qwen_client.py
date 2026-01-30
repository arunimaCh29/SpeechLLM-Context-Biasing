"""
Qwen3-Omni Client for OpenAI-compliant server
Based on vLLM documentation examples
"""

import base64
import concurrent.futures
import os
from typing import NamedTuple, Dict, List, Optional, Any, Union
import requests
from openai import OpenAI
import yaml
import backoff
import logging
import json
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class QwenConfig(BaseModel):
    """Configuration for Qwen3-Omni client"""
    base_url: str = "http://10.116.25.40:32497"
    api_key: Optional[str] = None
    timeout: int = 30
    max_retries: int = 3


class QueryResult(NamedTuple):
    inputs: dict
    limit_mm_per_prompt: dict[str, int]


class QwenClient:
    """Client for interacting with Qwen3-Omni OpenAI-compliant server"""
    
    def __init__(self, config: QwenConfig):
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key or "EMPTY",
            base_url=f"{config.base_url}/v1"
        )
        self.seed = 42
        
    def encode_base64_content_from_file(self, file_path: str) -> str:
        """Encode a local file to base64 format."""
        with open(file_path, "rb") as f:
            content = f.read()
            result = base64.b64encode(content).decode("utf-8")
        return result
    
    def get_audio_url_from_path(self, audio_path: str | None) -> str:
        """Convert an audio path to an audio URL format for the API."""
        if not audio_path:
            # Default audio URL - we'll use a simple placeholder
            return "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBAAAAAAQAEAAEAfAAAQAQABAAgAZGF0YQAAAAA="
        
        # Check if it's a URL
        if audio_path.startswith(("http://", "https://")):
            return audio_path
        
        # Otherwise, treat it as a local file path
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Detect audio MIME type from file extension
        audio_path_lower = audio_path.lower()
        if audio_path_lower.endswith((".mp3", ".mpeg")):
            mime_type = "audio/mpeg"
        elif audio_path_lower.endswith(".wav"):
            mime_type = "audio/wav"
        elif audio_path_lower.endswith(".ogg"):
            mime_type = "audio/ogg"
        elif audio_path_lower.endswith(".flac"):
            mime_type = "audio/flac"
        elif audio_path_lower.endswith(".m4a"):
            mime_type = "audio/mp4"
        else:
            mime_type = "audio/wav"
        
        audio_base64 = self.encode_base64_content_from_file(audio_path)
        return f"data:{mime_type};base64,{audio_base64}"
    
    def get_system_prompt(self):
        return {
            "role": "system",
            "content": "You are a synthetic dataset generation agent capable of generating text and audio "
,
        }
    
    def get_text_query(self, custom_prompt: str):
        """Create a text-only query"""
        prompt = {
            "role": "user",
            "content": custom_prompt
        }
        return prompt
    
    def get_audio_generation_query(self, text: str):
        """Create a query for audio generation from text"""
        prompt = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Please generate audio for the following text: {text}",
                }
            ],
        }
        return prompt
    
    @backoff.on_exception(backoff.expo, Exception, max_tries=3)
    def generate_text(self, prompt: str, max_tokens: int = 200, 
                     temperature: float = 0.7, top_p: float = 0.9) -> str:
        """Generate text using Qwen3-Omni"""
        try:
            thinker_sampling_params = {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": 1,
                "max_tokens": max_tokens,
                "repetition_penalty": 1.05,
                "stop_token_ids": [151645],
                "seed": self.seed,
            }
            
            # Sampling parameters for Talker stage (codec generation)
            talker_sampling_params = {
                "temperature": 0.9,
                "top_k": 50,
                "max_tokens": 4096,
                "seed": self.seed,
                "detokenize": False,
                "repetition_penalty": 1.05,
                "stop_token_ids": [2150]
            }
            
            # Sampling parameters for Code2Wav stage (audio generation)
            code2wav_sampling_params = {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 4096 * 16,
                "seed": self.seed,
                "detokenize": True,
                "repetition_penalty": 1.1,
            }
            
            sampling_params_list = [
                thinker_sampling_params,
                talker_sampling_params,
                code2wav_sampling_params,
            ]
            
            extra_body = {
                "sampling_params_list": sampling_params_list
            }
            
            
            response = self.client.chat.completions.create(
                messages=[
                    self.get_system_prompt(),
                    self.get_text_query(prompt),
                ],
                model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
                modalities=["text"],
                extra_body=extra_body,
            )
            
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            raise
    
    @backoff.on_exception(backoff.expo, Exception, max_tries=3)
    def generate_audio_from_text(self, text: str, output_format: str = "wav") -> bytes:
        """Generate audio from text using Qwen3-Omni"""
        try:
            # Sampling parameters for Thinker stage (text generation)
            thinker_sampling_params = {
                "temperature": 0.4,
                "top_p": 0.9,
                "top_k": 1,
                "max_tokens": 16384,
                "repetition_penalty": 1.05,
                "seed": self.seed,
            }
            
            # Sampling parameters for Talker stage (codec generation)
            talker_sampling_params = {
                "temperature": 0.9,
                "top_k": 50,
                "max_tokens": 4096,
                "seed": self.seed,
                "detokenize": False,
                "repetition_penalty": 1.05,
            }
            
            # Sampling parameters for Code2Wav stage (audio generation)
            code2wav_sampling_params = {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 4096 * 16,
                "seed": self.seed,
                "detokenize": True,
                "repetition_penalty": 1.1,
            }
            
            sampling_params_list = [
                thinker_sampling_params,
                talker_sampling_params,
                code2wav_sampling_params,
            ]
            
            extra_body = {
                "sampling_params_list": sampling_params_list
            }
            
            response = self.client.chat.completions.create(
                messages=[
                    self.get_system_prompt(),
                    self.get_audio_generation_query(text),
                ],
                model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
                modalities=["audio"],
                extra_body=extra_body,
            )
            
            # Extract audio data from response
            if response.choices[0].message.audio:
                audio_data = base64.b64decode(response.choices[0].message.audio.data)
                return audio_data
            else:
                raise ValueError("No audio data in response")
                
        except Exception as e:
            logger.error(f"Error generating audio from text: {e}")
            raise
    
    @backoff.on_exception(backoff.expo, Exception, max_tries=3)
    def generate_text_and_audio(self, prompt: str, max_tokens: int = 200,
                               temperature: float = 0.7, top_p: float = 0.9) -> Dict[str, Any]:
        """Generate both text and audio using Qwen3-Omni"""
        try:
            # Sampling parameters for Thinker stage (text generation)
            thinker_sampling_params = {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": 1,
                "max_tokens": max_tokens,
                "repetition_penalty": 1.05,
                "stop_token_ids": [151645],
                "seed": self.seed,
            }
            
            # Sampling parameters for Talker stage (codec generation)
            talker_sampling_params = {
                "temperature": 0.9,
                "top_k": 50,
                "max_tokens": 2048,
                "seed": self.seed,
                "detokenize": False,
                "repetition_penalty": 1.05,
                "stop_token_ids": [2150]
            }
            
            # Sampling parameters for Code2Wav stage (audio generation)
            code2wav_sampling_params = {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 2048 * 16,
                "seed": self.seed,
                "detokenize": True,
                "repetition_penalty": 1.1,
            }
            
            sampling_params_list = [
                thinker_sampling_params,
                talker_sampling_params,
                code2wav_sampling_params,
            ]
            
            extra_body = {
                "sampling_params_list": sampling_params_list
            }
            
            response = self.client.chat.completions.create(
                messages=[
                    self.get_system_prompt(),
                    self.get_text_query(prompt),
                ],
                model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
                modalities=['text',"audio"],
                extra_body=extra_body,
            )

            result = {
                "text": response.choices[0].message.content.strip(),
                "audio": None
            }
            
            # Extract audio data if available
            # Check if there's a second choice for audio (common in multi-modal responses)
            if len(response.choices) > 1 and response.choices[1].message.audio:
                audio_data = base64.b64decode(response.choices[1].message.audio.data)
                result["audio"] = audio_data
            # Also check the first choice for audio data
            elif response.choices[0].message.audio:
                audio_data = base64.b64decode(response.choices[0].message.audio.data)
                result["audio"] = audio_data
            
            # Save audio to file if audio data was generated
            if result["audio"]:
                audio_file_path = f"audio.wav"
                with open(audio_file_path, "wb") as f:
                    f.write(result["audio"])
                logger.info(f"Audio file saved to {audio_file_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating text and audio: {e}")
            raise
    
    async def generate_text_async(self, prompt: str, max_tokens: int = 200,
                                 temperature: float = 0.7, top_p: float = 0.9) -> str:
        """Async version of text generation"""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.generate_text, prompt, max_tokens, temperature, top_p
        )
    
    async def generate_audio_from_text_async(self, text: str, output_format: str = "wav") -> bytes:
        """Async version of audio generation from text"""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.generate_audio_from_text, text, output_format
        )
    
    async def generate_text_and_audio_async(self, prompt: str, max_tokens: int = 200,
                                           temperature: float = 0.7, top_p: float = 0.9) -> Dict[str, Any]:
        """Async version of text and audio generation"""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.generate_text_and_audio, prompt, max_tokens, temperature, top_p
        )
    


def load_config(config_path: str = "config.yaml") -> QwenConfig:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        return QwenConfig(**config_data.get('server', {}))
    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found, using defaults")
        return QwenConfig()
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return QwenConfig()


if __name__ == "__main__":
    # Test the client
    config = load_config()
    client = QwenClient(config)
    
    if client:
        print('Connection successful!')
        
        # Test text generation
        test_prompt = "Generate a simple greeting in English."
        #text = client.generate_text(test_prompt)
        #print(f"Generated text: {text}")
        
        # Test audio generation
        try:
            result = client.generate_text_and_audio("Generate an English language named entity - and a english native speaker audio for the named entity")
            
            print(f"Generated text: {result['text']}")
            if result['audio']:
                print(f"Audio data generated: {len(result['audio'])} bytes")
                print('Audio file saved at audio.wav')
            else:
                print("No audio data generated")
        except Exception as e:
           print(f"Audio generation test failed: {e}")
    else:
        print(" Connection failed!")