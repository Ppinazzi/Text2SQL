MAX_TOKENS = 1024
MAX_RETRIES = 3  # max self-healing attempts before giving up

APP_TITLE = "Text2SQL"
APP_DESCRIPTION = "Upload a CSV or Excel file and ask questions in plain language."

PROVIDERS = {
    "Anthropic": {
        "model": "claude-sonnet-4-6",
        "secret_key": "ANTHROPIC_API_KEY",
        "help_url": "https://console.anthropic.com/",
    },
    "Groq": {
        "model": "llama-3.3-70b-versatile",
        "secret_key": "GROQ_API_KEY",
        "help_url": "https://console.groq.com/",
    },
    "Gemini": {
        "model": "gemini-1.5-flash",
        "secret_key": "GEMINI_API_KEY",
        "help_url": "https://aistudio.google.com/",
    },
    "HuggingFace": {
        "model": "mistralai/Mistral-7B-Instruct-v0.3",
        "secret_key": "HF_API_KEY",
        "help_url": "https://huggingface.co/settings/tokens",
    },
}
