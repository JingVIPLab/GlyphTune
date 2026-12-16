# -*- coding: utf-8 -*-
# Description: 场景驱动的Prompt生成器（通义千问 DashScope REST API）
# API key 从环境变量 DASHSCOPE_API_KEY 读取，不硬编码

import os
import re
import json
import requests

_DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


def _is_chinese(text: str) -> bool:
    """判断字符串是否主要为中文"""
    if not text:
        return False
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    return chinese_chars > len(text) * 0.3


def _sanitize_expanded_prompt(text: str, use_chinese: bool) -> str:
    """清洗模型输出，保证是短、直接、可用于笔画匹配的描述。"""
    if not text:
        return ""

    cleaned = text.strip()

    # 去掉常见前缀
    for prefix in ("描述：", "描述:", "输出：", "输出:", "答案：", "答案:", "Prompt:", "prompt:", "->", "→"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()

    # 去掉包裹引号
    cleaned = cleaned.strip('"\'“”‘’`')

    # 截断多行，仅保留首行
    cleaned = cleaned.splitlines()[0].strip()

    # 去掉末尾句号类符号
    cleaned = cleaned.rstrip("。.!！?？;；,，")

    # 限制长度，避免过长导致后续语义过散
    max_len = 20 if use_chinese else 80
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].strip()

    # 过滤不应出现在最终 prompt 的元信息词
    if use_chinese:
        cleaned = re.sub(r"(笔画|形态|结构|汉字|字符)", "", cleaned)
    else:
        cleaned = re.sub(r"\b(stroke|strokes|shape|structure|character)\b", "", cleaned, flags=re.IGNORECASE)
        # 英文模式下强制去除中文字符，避免 SD2.x tokenizer 出现乱码 token
        cleaned = re.sub(r"[\u4e00-\u9fff]+", " ", cleaned)
        # 保留常见英文 prompt 字符
        cleaned = re.sub(r"[^A-Za-z0-9 ,.'\-]", " ", cleaned)

    # 英文做基础压缩，避免连续空格
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _scene_to_english(scene: str) -> str:
    """中文场景到英文短语的轻量规则转换（用于英文兜底和稳态输出）。"""
    s = (scene or "").strip()
    if not s:
        return ""

    # 若本来就是英文，直接返回
    if not _is_chinese(s):
        return s

    phrase_map = [
        ("踢球射门", "kicking a soccer ball and shooting"),
        ("踢球", "playing soccer"),
        ("射门", "shooting a soccer ball"),
        ("冲浪", "surfing"),
        ("滑板", "riding a skateboard"),
        ("跑步", "running"),
        ("跳舞", "dancing"),
        ("游泳", "swimming"),
        ("骑车", "riding a bicycle"),
        ("打篮球", "playing basketball"),
        ("打羽毛球", "playing badminton"),
        ("挥剑", "swinging a sword"),
    ]
    for k, v in phrase_map:
        if k in s:
            return v

    token_map = {
        "踢": "kicking",
        "球": "a ball",
        "射": "shooting",
        "门": "goal",
        "冲": "rushing",
        "浪": "waves",
        "跑": "running",
        "跳": "jumping",
    }
    tokens = [token_map[ch] for ch in s if ch in token_map]
    if tokens:
        return " ".join(tokens)
    return "in action"


def _build_fallback_prompt(character: str, scene: str, use_chinese: bool) -> str:
    """构建自然、简短的兜底 prompt，不暴露笔画相关描述。"""
    scene = (scene or "").strip()
    character = (character or "").strip()

    if use_chinese:
        if not scene:
            return f"与{character}相关的人物动作" if character else "一个人物动作"
        # 常见场景直接补成主体动作短语
        if "人" in scene or "人物" in scene:
            return scene
        return f"{scene}的人"

    if not scene:
        return f"an action related to {character}" if character else "a person in action"
    scene_en = _scene_to_english(scene)
    return f"a person {scene_en}" if scene_en else "a person in action"


def expand_prompt(
    character: str,
    scene: str,
    output_lang: str = "auto",
) -> str:
    """
    使用通义千问将 (character, scene) 扩展为一个适合替换该汉字部分笔画的图像生成 prompt。
    支持输出语言控制：
    - auto: 自动检测输入语言（默认）
    - zh:   强制输出中文 prompt
    - en:   强制输出英文 prompt

    API key 从环境变量 DASHSCOPE_API_KEY 读取。
    若 API 调用失败则打印警告，兜底返回可用的简短描述。

    Args:
        character: 当前要处理的汉字
        scene:     总体场景或主题（例如 "冲浪"）

    Returns:
        生成的 prompt 字符串，例如 "一个拿着滑板的人"
    """
    lang = (output_lang or "auto").strip().lower()
    if lang in ("zh", "cn", "chinese"):
        use_chinese = True
    elif lang in ("en", "english"):
        use_chinese = False
    else:
        use_chinese = _is_chinese(character) or _is_chinese(scene)

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("[SceneExpander] WARNING: 未设置环境变量 DASHSCOPE_API_KEY，使用兜底prompt")
        return _build_fallback_prompt(character, scene, use_chinese)

    if use_chinese:
        system_msg = (
            "你是一个专业的汉字艺术化设计助手。现在需要做“场景生成”任务，用户会提供一个【总场景/词语】和一个需要被艺术化的【当前汉字】。\n"
            "你的任务是：根据给定场景，想象一个具体的【视觉元素或人物动作】，这个元素必须符合当前汉字的某种【笔画形状或空间结构】，"
            "且视觉元素尽量简单明了，不要太复杂（以免后续在匹配最合适笔画时找不到符合的区域）。\n"
            "要求：\n"
            "1. 充分考虑给定汉字的整体结构和部分笔画的走向，输出的描述必须与该汉字的某几个笔画在视觉上有相似性，以便将来直接用这个图像替换汉字部分笔画。\n"
            "2. 比如：总场景是“冲浪”，当前字是“冲”，它的偏旁像是拿着长方形的人体，因此描述可以是“一个拿着滑板的人”；当前字是“浪”，描述可以是“一个冲浪的人”。\n"
            "3. 只输出这一个简炼的意象描述（不超过10-20个字）。\n"
            "4. 绝不输出任何解释，也不要输出“如”、“描述”、“因为”等前缀句，不要带有任何多余符号。\n"
            "5. 不要出现背景、镜头、风格、画质等修饰词；只保留主体+动作（必要时加一个关键道具）。\n"
            "6. 最终输出里禁止出现“笔画”“结构”“汉字”等元描述词。"
        )
        user_msg = f"总场景：{scene}\n当前汉字：{character}"
    else:
        system_msg = (
            "You are a professional typographic art assistant. For a 'scene generation' task, the user provides a 'overall scene' and a 'target character'.\n"
            "Your task: Given the scene, imagine a specific 'visual element or character action' that fits the stroke shapes or spatial structure of the target character. "
            "Keep the visual element simple and clear so it can easily replace parts of the character later.\n"
            "Requirements:\n"
            "1. Consider the character's structure and stroke directions. The output must visually resemble certain strokes of the target character.\n"
            "2. Output only a concise descriptive prompt of the object/action (e.g. 'a person holding a surfboard').\n"
            "3. Length must be concise, fewer than 10-20 words.\n"
            "4. Do NOT output any explanations, reasoning, or prefixes. Just the visual prompt itself.\n"
            "5. Avoid background/camera/style/quality words; keep only subject + action (+ one key prop if needed).\n"
            "6. Do not include meta words like stroke/shape/character/structure in the final output.\n"
            "7. Output MUST be English only. If the input scene is Chinese, translate it to natural English first."
        )
        user_msg = f"Overall scene: {scene}\nTarget character: {character}"

    try:
        resp = requests.post(
            _DASHSCOPE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "qwen-turbo",
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": 100,
                "temperature": 0.85,
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        expanded = data["choices"][0]["message"]["content"].strip()
        expanded = _sanitize_expanded_prompt(expanded, use_chinese)
        if expanded:
            return expanded
        return _build_fallback_prompt(character, scene, use_chinese)

    except requests.exceptions.RequestException as e:
        print(f"[SceneExpander] WARNING: API请求失败 ({e})，使用兜底prompt")
        return _build_fallback_prompt(character, scene, use_chinese)
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        print(f"[SceneExpander] WARNING: API响应解析失败 ({e})，使用兜底prompt")
        return _build_fallback_prompt(character, scene, use_chinese)

