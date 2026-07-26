import base64
import json
from openai import OpenAI
from speechllm.schema.schemas import AudioTranscription

API_BASE = "http://10.116.25.40:32110/v1"  # change if remote
MODEL = "mistralai/Voxtral-Mini-3B-2507"              # adjust to your model
AUDIO_FILE = "/home/vscode/speech-model-evaluation/data_persona/audio/20260411_093637_fr_Dans_notre_dernier_dépôt_dann.wav"              # your test file

client = OpenAI(
    base_url=API_BASE,
    api_key="EMPTY"
)


def encode_audio(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

audio_b64 = encode_audio(AUDIO_FILE)

BIAS_LIST = [
    "Angela Merkel",
    "European Central Bank",
    "Bundesbank",
    "Frankfurt",
    "Deutsche Bahn",
    "SAP",
    "Siemens",
    "icp27 c - terminal amino acid residues",
    "cd45 +",
    "Git-Repository-Pipeline",
    "RNA‑Seq‑Profil",
    "Berlin",
    "mouse brain beta - spectrin",
    "arto lindsay"
]


tools = [
    {
        "type": "function",
        "function": {
            "name": "transcribe_with_bias",
            "description": "Select relevant bias entities and generate transcription",
            "parameters": {
                "type": "object",
                "properties": {
                    "relevant_entities": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "transcription": {
                        "type": "string"
                    }
                },
                "required": ["relevant_entities", "transcription"]
            }
        }
    }
]

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
    "You are an automatic speech recognition system with contextual biasing.\n\n"
    "# Instructions:\n"
    "- You are given an audio input and a bias list (array of phrases).\n"
    "- Select ONLY the relevant entries from the bias list.\n"
    "- Use them to improve the transcription.\n"
    "- Return results ONLY via the tool `transcribe_with_bias`.\n\n"
    f"# Bias list (JSON array):\n{json.dumps(BIAS_LIST, ensure_ascii=False)}\n\n"
    "# Output:\n"
    "- relevant_entities must be a subset of the bias list.\n"
    "- transcription must reflect the audio.\n"
    "- transcription must be in the language french \n"
)
            },
            {
                "type": "input_audio",
                "input_audio": {
                    "data": audio_b64,
                    "format": "wav"
                }
            }
        ]
    }
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    temperature=0.0,
    top_p=0.95,
    reasoning_effort="high",
    tools=tools,
    tool_choice={
    "type": "function",
    "function": {"name": "transcribe_with_bias"},
},
)

msg = response.choices[0].message

print("=== RAW RESPONSE ===")
print(msg)


if msg.tool_calls:
    print("\n Tool calling WORKS with audio input")

    for call in msg.tool_calls:
        print("\nTool name:", call.function.name)
        args = json.loads(call.function.arguments)

        print("\nExtracted entities:")
        for ent in enumerate(args["relevant_entities"]):
            print(f"- {ent}")

        print(args['transcription'])

else:
    print("\n No tool call detected")
    print("Model likely returned plain text instead.")