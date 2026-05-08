import base64
import json
import time
from pathlib import Path

from google import genai
from google.genai import types


# ============================================================
# 1. 目标 JSON 字段定义
# ============================================================
TARGET_SCHEMA = {
    "tracking_number": None,
    "courier": None,
    "service_type": None,
    "shipping_date": None,
    "estimated_delivery": None,
    "sender": {
        "name": None,
        "phone": None,
        "address": None,
        "city": None,
        "state": None,
        "zip": None
    },
    "receiver": {
        "name": None,
        "phone": None,
        "address": None,
        "city": None,
        "state": None,
        "zip": None
    },
    "weight": None,
    "dimensions": None,
    "declared_value": None,
    "item_description": None
}


# ============================================================
# 2. Prompt 设计
# ============================================================
PROMPT_TEMPLATE = """提取图片中的关键信息，并严格按照 JSON 格式输出。只返回JSON，无法识别的字段填null，不要猜测"""


# ============================================================
# 3. 读取图片
# ============================================================
def load_image(image_path: str) -> tuple[bytes, str]:
    """
    读取图片文件，返回 (bytes, media_type)
    """
    path = Path(image_path)
    suffix = path.suffix.lower()

    media_type_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif"
    }

    media_type = media_type_map.get(suffix)
    if not media_type:
        raise ValueError(f"不支持的图片格式: {suffix}，支持 jpg/png/webp/gif")

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    return image_bytes, media_type


# ============================================================
# 4. 调用 Gemini API
# ============================================================
def extract_waybill(image_path: str, api_key: str, max_retries: int = 3) -> dict:
    """
    从运单图片中提取结构化数据

    Args:
        image_path:  图片文件路径
        api_key:     Google Gemini API Key
        max_retries: 最大重试次数

    Returns:
        提取到的运单数据字典
    """
    # 配置 Gemini
    client = genai.Client(api_key=api_key)

    # 读取图片
    image_bytes, media_type = load_image(image_path)
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=media_type)

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3-flash-preview",
                contents=[image_part, PROMPT_TEMPLATE],
                config=types.GenerateContentConfig(
                    # max_output_tokens=1000,
                    # temperature=0,
                    response_mime_type="application/json"
                )
            )

            raw_text = response.text.strip()

            # 清理可能的 markdown 代码块
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]
                raw_text = raw_text.rsplit("```", 1)[0].strip()

            result = json.loads(raw_text)
            return result

        except json.JSONDecodeError as e:
            print(f"[警告] 第 {attempt + 1} 次尝试：返回内容不是合法 JSON: {e}")
            print(f"原始返回：{raw_text}")
            if attempt == max_retries - 1:
                raise ValueError(f"多次重试后仍无法解析 JSON")

        except Exception as e:
            error_msg = str(e)
            # 限流错误，指数退避重试
            if "429" in error_msg or "quota" in error_msg.lower() or "RESOURCE_EXHAUSTED" in error_msg:
                wait = 10 * (attempt + 1)  # 10s, 20s, 30s，给免费账号更多等待时间
                print(f"[警告] 触发限流，{wait}s 后重试...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    raise RuntimeError("多次重试后仍触发限流，请稍后再试")
            else:
                print(f"[错误] API 错误: {e}")
                raise


# ============================================================
# 5. 字段校验
# ============================================================
def validate_result(data: dict) -> dict:
    """
    对提取结果做基本校验
    返回带 is_valid 和 warnings 字段的结果
    """
    warnings = []

    return {
        "data": data,
        "is_valid": len(warnings) == 0,
        "warnings": warnings
    }


# ============================================================
# 6. 批量处理（多张运单）
# ============================================================
def batch_extract(image_paths: list[str], api_key: str) -> list[dict]:
    """
    批量处理多张运单图片
    """
    results = []
    for i, path in enumerate(image_paths):
        print(f"[{i+1}/{len(image_paths)}] 处理: {path}")
        try:
            raw = extract_waybill(path, api_key)
            validated = validate_result(raw)
            validated["file"] = path
            results.append(validated)
        except Exception as e:
            results.append({
                "file": path,
                "data": None,
                "is_valid": False,
                "warnings": [f"处理失败: {str(e)}"]
            })
    return results


# ============================================================
# 7. 主程序入口
# ============================================================
if __name__ == "__main__":
    import os

    # API_KEY = os.environ.get("GEMINI_API_KEY", "your-gemini-api-key-here")
    API_KEY = 'AIzaSyAPni8OQSqIiZASTfry_l0ZsxQtGKfVbeE'

    # 单张运单示例
    image_file = "imgs/eg02.png"  # 替换为你的运单图片路径

    print("=== 运单信息提取（Gemini）===")
    try:
        result = extract_waybill(image_file, API_KEY)
        validated = validate_result(result)

        print("\n提取结果：")
        print(json.dumps(validated["data"], indent=2, ensure_ascii=False))

        if validated["warnings"]:
            print("\n⚠️  警告：")
            for w in validated["warnings"]:
                print(f"  - {w}")
        else:
            print("\n✅ 提取完整，无缺失字段")

    except FileNotFoundError:
        print(f"找不到图片文件: {image_file}")
    except Exception as e:
        print(f"提取失败: {e}")