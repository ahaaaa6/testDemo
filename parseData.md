1. 准备工作

获取 API Key：前往 Google AI Studio，点击左侧的 "Get API key" 生成一个免费的 Key。

安装官方 SDK：

Bash
pip install -U google-generativeai


- 创建python虚拟环境
  > python -m venv parseenv
  > source parseenv/bin/activate

2. 核心代码实现

这个 Demo 展示了如何将一张异构图片（如发票或表单）发送给 Gemini，并强制其返回 JSON 格式 的统一数据。

Python
import google.generativeai as genai
import PIL.Image
import json

# 1. 配置你的 API KEY
API_KEY = "你的_GEMINI_API_KEY"
genai.configure(api_key=API_KEY)

def extract_structured_data(image_path):
    # 2. 选择模型 (Gemini 1.5 Flash 响应极快且免费)
    model = genai.GenerativeModel(model_name="gemini-1.5-flash")

    # 3. 加载图片
    img = PIL.Image.open(image_path)

    # 4. 编写 Prompt
    # 核心技巧：定义 JSON Schema 并要求模型严格遵守
    prompt = """
    你是一个文档信息提取专家。请从图片中提取以下信息，并以 JSON 格式输出。
    
    统一模板字段如下：
    - merchant_name (商户或机构名称)
    - date (日期，统一格式为 YYYY-MM-DD)
    - total_amount (总金额，数字类型)
    - currency (货币单位，如 CNY, USD)
    - items (明细列表，包含 name 和 price 字段)

    要求：
    1. 如果某个字段无法找到，请设为 null。
    2. 只返回纯 JSON 字符串，不要包含 Markdown 格式块或任何额外解释。
    """

    # 5. 发起请求
    # 使用 generation_config 强制输出 JSON
    response = model.generate_content(
        [prompt, img],
        generation_config={"response_mime_type": "application/json"}
    )

    try:
        # 6. 解析并打印结果
        data = json.loads(response.text)
        return data
    except Exception as e:
        print(f"解析失败: {e}")
        return response.text

# 运行测试
if __name__ == "__main__":
    # 替换为你本地的图片路径
    test_image = "invoice_sample.jpg" 
    
    print("正在提取数据...")
    result = extract_structured_data(test_image)
    
    print("\n提取结果 (JSON):")
    print(json.dumps(result, indent=4, ensure_ascii=False))
3. 该方案的优势

真正的“零代码”OCR：你不需要先调用 OCR 识别文字，再写正则表达式去匹配。Gemini 会直接观察图片并理解字段之间的空间关系。

处理异构数据的灵活性：即使一张图片是横排的收据，另一张是竖排的表单，只要语义上存在“日期”或“金额”，模型就能准确抓取。

自动翻译与归一化：如果图片是英文的，你要求返回中文结果，或者要求日期格式统一，模型会在提取过程中自动完成。

4. 进阶建议（如果以后量大了）

添加 Wildcard 逻辑：如果你的业务场景非常多样化，可以在 Prompt 中加入一些非结构化的备注字段（如 remarks），让模型把无法归类但重要的信息存进去。

异常处理：在生产环境中，建议增加 try-except 来捕获网络波动或 API 限制异常。