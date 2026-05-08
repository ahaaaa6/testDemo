# from google import genai



from google.genai import Client
from google.genai import types
from PIL import Image
import json
from pathlib import Path

# 1. 初始化客户端
client = Client(api_key='AIzaSyAPni8OQSqIiZASTfry_l0ZsxQtGKfVbeE')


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



def extract_structured_data(image_path):
    # 2. 加载图片
    # img = Image.open(image_path)


    # 读取图片
    image_bytes, media_type = load_image(image_path)
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=media_type)

    # 3. 定义 Prompt
    prompt = """
    提取图片中的关键信息，并严格按照 JSON 格式输出。
    """

    # 4. 发起请求 (新版 SDK 的典型写法)
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[prompt, image_part],
        config=types.GenerateContentConfig(
            # 强制模型输出 JSON 格式
            response_mime_type="application/json"
        )
    )

    # 5. 直接获取文本结果
    try:
        data = json.loads(response.text)
        return data
    except Exception as e:
        return f"解析失败: {e}, 原始响应: {response.text}"

# 运行测试
if __name__ == "__main__":
    # test_image = "chengjidan.jpeg"  # 确保路径正确
    test_image = "imgs/eg01.png"  # 确保路径正确
    print("正在使用新版 SDK 提取数据...")
    result = extract_structured_data(test_image)

    print("\n提取结果 (JSON):")
    print(json.dumps(result, indent=4, ensure_ascii=False))

