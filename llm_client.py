import os
import random
import time
from openai import OpenAI, OpenAIError

# ==============================================================================
# DeepSeek API 配置
# 请在这里填入你的 DeepSeek API Key，或者在终端设置环境变量 DEEPSEEK_API_KEY
# ==============================================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "YOUR_DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")


def get_deepseek_client(api_key=None, base_url=None):
    key = api_key or DEEPSEEK_API_KEY
    if not key or key == "YOUR_DEEPSEEK_API_KEY":
        raise ValueError(
            "未检测到有效的 DeepSeek API Key！\n"
            "请先在 Re2LLM/llm_client.py 中填入 DEEPSEEK_API_KEY，"
            "或通过环境变量 DEEPSEEK_API_KEY / 命令行参数 --api_key 传入。"
        )
    return OpenAI(
        api_key=key,
        base_url=base_url or DEEPSEEK_BASE_URL,
    )


def get_completion(
    prompt,
    model=None,
    temperature=0,
    api_key=None,
    base_url=None,
    max_retries=10,
):
    """Send a single-turn prompt to DeepSeek Chat Completions API with retry."""
    messages = [{"role": "user", "content": prompt}]
    return get_chat_completion(
        messages=messages,
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        max_retries=max_retries,
    )


def get_chat_completion(
    messages,
    model=None,
    temperature=0,
    api_key=None,
    base_url=None,
    max_retries=10,
):
    """Send multi-turn messages to DeepSeek Chat Completions API with exponential backoff."""
    client = get_deepseek_client(api_key=api_key, base_url=base_url)
    target_model = model or DEEPSEEK_MODEL

    last_error = None
    for x in range(max_retries):
        delay_secs = 2 ** x
        try:
            response = client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except OpenAIError as e:
            last_error = e
            randomness_collision_avoidance = random.randint(0, 1000) / 1000.0
            sleep_dur = delay_secs + randomness_collision_avoidance
            print(f"DeepSeek API Error: {e}. Retrying in {round(sleep_dur, 2)} seconds.")
            time.sleep(sleep_dur)

    raise RuntimeError(f"DeepSeek API failed after {max_retries} retries: {last_error}")

