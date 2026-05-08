import anthropic
import base64
import json
import time
from pathlib import Path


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
SYSTEM_PROMPT = """你是一个专业的运单信息提取助手。
从用户提供的运单图片中提取关键字段，严格按照指定的 JSON 格式返回。
规则：
- 只返回 JSON，不要任何多余的文字或 markdown 代码块
- 无法识别的字段填 null，不要猜测
- 地址尽量拆分为 address/city/state/zip
- 日期格式统一为 YYYY-MM-DD
- 重量带单位（如 "2.5 lbs"）"""

USER_PROMPT_TEMPLATE = """请从这张运单图片中提取信息，返回以下 JSON 格式：

{schema}

只返回 JSON，不要其他内容。"""
# 只返回 JSON，不要其他内容。""".format(schema=json.dumps(TARGET_SCHEMA, indent=2, ensure_ascii=False))


# ============================================================
# 3. 图片转 base64
# ============================================================
def image_to_base64(image_path: str) -> tuple[str, str]:
    """
    将图片文件转为 base64 编码
    返回 (base64_data, media_type)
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
        image_data = base64.standard_b64encode(f.read()).decode("utf-8")

    return image_data, media_type


# ============================================================
# 4. 调用 Claude API
# ============================================================
def extract_waybill(image_path: str, api_key: str, max_retries: int = 3) -> dict:
    """
    从运单图片中提取结构化数据

    Args:
        image_path: 图片文件路径
        api_key:    Anthropic API Key
        max_retries: 最大重试次数

    Returns:
        提取到的运单数据字典
    """
    client = anthropic.Anthropic(api_key=api_key)

    # 图片转 base64
    image_data, media_type = image_to_base64(image_path)

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_data
                                }
                            },
                            {
                                "type": "text",
                                "text": USER_PROMPT_TEMPLATE
                            }
                        ]
                    }
                ]
            )

            raw_text = response.content[0].text.strip()

            # 清理可能的 markdown 代码块
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]
                raw_text = raw_text.rsplit("```", 1)[0].strip()

            result = json.loads(raw_text)
            return result

        except json.JSONDecodeError as e:
            print(f"[警告] 第 {attempt + 1} 次尝试：返回内容不是合法 JSON: {e}")
            if attempt == max_retries - 1:
                raise ValueError(f"多次重试后仍无法解析 JSON，原始返回：{raw_text}")

        except anthropic.RateLimitError:
            wait = 2 ** attempt  # 指数退避：1s, 2s, 4s
            print(f"[警告] 触发限流，{wait}s 后重试...")
            time.sleep(wait)

        except anthropic.APIError as e:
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

    if not data.get("tracking_number"):
        warnings.append("未识别到运单号，请人工核查")

    if not data.get("receiver", {}).get("address"):
        warnings.append("未识别到收件地址")

    if not data.get("sender", {}).get("name"):
        warnings.append("未识别到发件人姓名")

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

    # API_KEY = os.environ.get("ANTHROPIC_API_KEY", "your-api-key-here")
    API_KEY= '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'


    # 单张运单示例
    image_file = "imgs/eg01.png"  # 替换为你的运单图片路径

    print("=== 运单信息提取 ===")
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