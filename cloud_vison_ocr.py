import base64
import json
import time
from pathlib import Path

import requests
from google import genai
from google.genai import types

from google.cloud import vision
import re


import os
from dotenv import load_dotenv

load_dotenv()


# ============================================================
# 1. 配置
# ============================================================
VISION_API_KEY = os.getenv('CLOUD_VISION_KEY')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')


# ============================================================
# 2. 目标 JSON 字段定义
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
# 3. Step 1 — Google Cloud Vision OCR（REST API + API Key）
# ============================================================
def vision_ocr(image_path: str, api_key: str) -> str:
    """
    使用 Google Cloud Vision REST API 提取图片文字
    通过 API Key 认证，无需服务账号

    Args:
        image_path: 本地图片路径
        api_key:    Google Cloud Vision API Key

    Returns:
        识别到的原始文本
    """
    path = Path(image_path)
    suffix = path.suffix.lower()

    if suffix not in [".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff"]:
        raise ValueError(f"不支持的图片格式: {suffix}")

    # 读取图片并转为 base64
    with open(image_path, "rb") as f:
        image_base64 = base64.standard_b64encode(f.read()).decode("utf-8")

    # 构建请求体
    payload = {
        "requests": [
            {
                "image": {
                    "content": image_base64
                },
                "features": [
                    {
                        "type": "DOCUMENT_TEXT_DETECTION",
                        # "maxResults": 1
                    }
                ]
            }
        ]
    }

    # 调用 Vision REST API
    url = f"https://vision.googleapis.com/v1/images:annotate?key={api_key}"
    response = requests.post(url, json=payload, timeout=15)

    if response.status_code != 200:
        raise RuntimeError(f"Vision API 请求失败: {response.status_code} {response.text}")

    data = response.json()

    # 检查是否有错误
    result = data["responses"][0]
    if "error" in result:
        raise RuntimeError(f"Vision API 错误: {result['error']['message']}")
    
    

    full_text = data["responses"][0].get("fullTextAnnotation", {}).get("text", "")
    if not full_text:
        return {}

    # 解析键值对
    form_data = {}
    pending_key = None

    for line in full_text.splitlines():
        line = line.strip()
        if not line:
            continue

        # 匹配 "Key: Value" 或 "Key - Value"
        match = re.match(r"^(.+?)\s*[:\-]\s*(.+)$", line)
        if match:
            key, value = match.group(1).strip(), match.group(2).strip()
            form_data[key] = value
            pending_key = None

        # 只有 key 没有值（如 "Name:" 后面空着）
        elif re.match(r"^(.+?)\s*[:\-]\s*$", line):
            pending_key = re.match(r"^(.+?)\s*[:\-]\s*$", line).group(1).strip()
            form_data[pending_key] = None

        # 上一行是没有值的 key，当前行作为它的值
        elif pending_key:
            form_data[pending_key] = line
            pending_key = None

    return form_data




    full_text = result["fullTextAnnotation"]["text"]
    lines = [line for line in full_text.splitlines() if line.strip()]
 
    return {
        "full_text": full_text,
        "lines": lines
    }

    # 提取完整文本（fullTextAnnotation 包含格式更好的文本）
    if "fullTextAnnotation" in result:
        return result["fullTextAnnotation"]["text"]
    elif "textAnnotations" in result:
        # fallback：取第一个 annotation（包含全部文字）
        return result["textAnnotations"][0]["description"]
    else:
        return ""
    
def ocr_form_to_json(image_path: str) -> dict:
    """
    识别英文表单图片，返回 JSON 键值对
    
    :param image_path: 图片路径
    :return: 表单字段的键值对字典
    """
    client = vision.ImageAnnotatorClient()

    with open(image_path, "rb") as f:
        image = vision.Image(content=f.read())

    # document_text_detection 比 text_detection 更适合表单/文档
    response = client.document_text_detection(image=image)

    if response.error.message:
        raise RuntimeError(f"Vision API 错误: {response.error.message}")

    full_text = response.full_text_annotation.text

    # 按行解析键值对
    form_data = {}
    pending_key = None  # 暂存没有值的 key，等下一行作为值

    for line in full_text.splitlines():
        line = line.strip()
        if not line:
            continue

        # 匹配 "Key: Value" 或 "Key - Value"
        match = re.match(r"^(.+?)\s*[:\-]\s*(.+)$", line)
        if match:
            key, value = match.group(1).strip(), match.group(2).strip()
            form_data[key] = value
            pending_key = None

        # 只有 key 没有值（如 "Name:" 后面是空的）
        elif re.match(r"^(.+?)\s*[:\-]\s*$", line):
            pending_key = re.match(r"^(.+?)\s*[:\-]\s*$", line).group(1).strip()
            form_data[pending_key] = None

        # 上一行是没有值的 key，当前行作为它的值
        elif pending_key:
            form_data[pending_key] = line
            pending_key = None

    return form_data

# ============================================================
# 4. Step 2 — Gemini 归一化为结构化 JSON

# {json.dumps(TARGET_SCHEMA, indent=2, ensure_ascii=False)}
# ============================================================
def gemini_normalize(ocr_text: str, api_key: str, max_retries: int = 3) -> dict:
    """
    将 OCR 原始文本交给 Gemini 归一化为统一 JSON

    Args:
        ocr_text:    Vision OCR 提取的原始文本
        api_key:     Gemini API Key
        max_retries: 最大重试次数

    Returns:
        结构化运单数据字典
    """
    client = genai.Client(api_key=api_key)

    prompt = f"""以下是从图片OCR识别出的原始文本：

{ocr_text}

请从中提取信息，返回 JSON 格式：

规则：
- 只返回 JSON，不要任何多余的文字或 markdown 代码块
- 无法识别的字段填 null，不要猜测
- 日期格式统一为 YYYY-MM-DD"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3-flash-preview",
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=1000,
                    temperature=0,
                    response_mime_type="application/json"
                )
            )

            raw_text = response.text.strip()

            # 清理可能的 markdown 代码块
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]
                raw_text = raw_text.rsplit("```", 1)[0].strip()

            return json.loads(raw_text)

        except json.JSONDecodeError as e:
            print(f"原始返回：{raw_text}")
            print(f"[警告] 第 {attempt + 1} 次尝试：返回内容不是合法 JSON: {e}")
            if attempt == max_retries - 1:
                raise ValueError(f"多次重试后仍无法解析 JSON，原始返回：{raw_text}")

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg or "quota" in error_msg.lower():
                wait = 10 * (attempt + 1)
                print(f"[警告] Gemini 限流，{wait}s 后重试...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    raise RuntimeError("Gemini 多次限流，请稍后再试")
            else:
                print(f"[错误] Gemini API 错误: {e}")
                raise


# ============================================================
# 5. 主流程：Vision OCR + Gemini 归一化
# ============================================================
def extract_waybill(
    image_path: str,
    vision_api_key: str = VISION_API_KEY,
    gemini_api_key: str = GEMINI_API_KEY
) -> dict:
    """
    完整流程：Vision OCR → Gemini 归一化 → 结构化 JSON

    Args:
        image_path:      图片路径
        vision_api_key:  Google Cloud Vision API Key
        gemini_api_key:  Gemini API Key

    Returns:
        结构化运单数据
    """
    print(f"  [1/2] Vision OCR 识别中...")
    ocr_text = vision_ocr(image_path, vision_api_key)
    # ocr_text = ocr_form_to_json(image_path)
    print(f"ocr_text: {ocr_text}")
    return ocr_text

    if not ocr_text.strip():
        raise ValueError("Vision OCR 未识别到任何文字，请检查图片质量")

    print(f"  [2/2] Gemini 归一化中...")
    result = gemini_normalize(ocr_text, gemini_api_key)

    return result


# ============================================================
# 6. 字段校验
# ============================================================
def validate_result(data: dict) -> dict:
    warnings = []

    # if not data.get("tracking_number"):
    #     warnings.append("未识别到运单号，请人工核查")
    # if not data.get("receiver", {}).get("address"):
    #     warnings.append("未识别到收件地址")
    # if not data.get("sender", {}).get("name"):
    #     warnings.append("未识别到发件人姓名")

    return {
        "data": data,
        "is_valid": len(warnings) == 0,
        "warnings": warnings
    }


# ============================================================
# 7. 批量处理
# ============================================================
def batch_extract(image_paths: list[str]) -> list[dict]:
    results = []
    for i, path in enumerate(image_paths):
        print(f"[{i+1}/{len(image_paths)}] 处理: {path}")
        try:
            raw = extract_waybill(path)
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
# 8. 主程序入口
# ============================================================
if __name__ == "__main__":
    image_file = "imgs/eg01.png"  # 替换为你的运单图片路径

    print("=== 运单信息提取（Vision OCR + Gemini）===")
    try:
        result = extract_waybill(image_file)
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