# 配置常量管理
- .env文件
1. 安装依赖
`pip install python-dotenv`
2. 创建.env文件
```
GEMINI_API_KEY=your_actual_api_key_here
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=abcd...
REGION_NAME=us-east-1
```
3. python中读取
```
import os
from dotenv import load_dotenv

# 加载 .env 文件中的变量到环境变量中
load_dotenv()

# 通过 os.environ 获取
api_key = os.getenv("GEMINI_API_KEY")
aws_key = os.getenv("AWS_ACCESS_KEY_ID")

print(f"API Key loaded: {api_key[:5]}***")
```
