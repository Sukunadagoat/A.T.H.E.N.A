import subprocess
from pathlib import Path


class LanguageEngine:
    def __init__(self, model_path=None, executable=None):
        self.root = Path(__file__).resolve().parent
        self.model = Path(model_path) if model_path else self.root / "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        self.executable = Path(executable) if executable else self.root / "runtime/llama.cpp/build/bin/llama-completion"

        if not self.model.is_file():
            raise FileNotFoundError(f"Model not found: {self.model}")
        if not self.executable.is_file():
            raise FileNotFoundError(f"llama.cpp executable not found: {self.executable}")

    def generate(self, messages, system_prompt=None, max_tokens=128, context_size=2048, timeout=180):
        if not isinstance(messages, list) or not messages:
            raise ValueError("Messages must be a non-empty list.")

        prompt = ""

        if system_prompt:
            prompt += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if role not in ("user", "assistant") or not isinstance(content, str):
                raise ValueError("Messages need a valid role and string content.")

            prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"

        prompt += "<|im_start|>assistant\n"

        command = [
            str(self.executable),
            "-m", str(self.model),
            "-p", prompt,
            "-n", str(max_tokens),
            "-c", str(context_size),
            "-ngl", "0",
            "-no-cnv",
            "--no-display-prompt"
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError("Language generation timed out.")

        if result.returncode != 0:
            raise RuntimeError(result.stderr[-2000:])

        marker = "<|im_start|>assistant\n"
        output = result.stdout.rsplit(marker, 1)[-1]
        output = output.replace("[end of text]", "").strip()

        return output
