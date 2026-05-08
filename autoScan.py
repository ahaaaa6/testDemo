import cv2
import numpy as np
from google.genai import Client
from google.genai import types
from PIL import Image
import io
import json
import re

# --- 配置区 ---
client = Client(api_key='AIzaSyAPni8OQSqIiZASTfry_l0ZsxQtGKfVbeE')

def order_points(pts):
    """
    对四个角点进行标准排序：[左上, 右上, 右下, 左下]
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]       # x+y 最小的是左上
    rect[2] = pts[np.argmax(s)]       # x+y 最大的是右下
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # x-y 最小（即 y 相对大 x 相对小）的是右上
    rect[3] = pts[np.argmax(diff)]    # x-y 最大的是左下
    return rect

def perspective_transform(image, pts):
    """根据给定的四个点执行透视变换"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    # 5. 计算目标图像的最佳尺寸（根据文档长宽比动态计算）
    width_top = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    width_bottom = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    max_width = max(int(width_top), int(width_bottom))

    height_left = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    height_right = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    max_height = max(int(height_left), int(height_right))

    dst = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))

    # 7. 扫描件质感增强（模拟扫描仪效果）
    # 增加一点对比度和亮度，让背景更白，文字更黑
    alpha = 1.2 # 对比度 (1.0-3.0)
    beta = 10   # 亮度 (0-100)
    return cv2.convertScaleAbs(warped, alpha=alpha, beta=beta)

def get_points_via_vlm(image_path):
    """方案 B：通过大模型视觉定位获取角点"""
    # img = Image.open(image_path)
    # # 限制图片尺寸以节省 Token 
    # img.thumbnail((1024, 1024))

    image_cv = cv2.imread(image_path)
    if image_cv is None:
        print("无法读取图片路径，请检查。")
        return
    h_orig, w_orig = image_cv.shape[:2]

    # 2. 准备发送给 AI 的缩略图（减少流量，提升响应速度）
    img_pil = Image.open(image_path)
    img_pil.thumbnail((1024, 1024)) 

    print(f">>> 正在分析文档边界: {image_path}...")

    
    # prompt = """
    # 你是一个图像分析专家。请识别图中【整张文档/纸张】的四个顶点。
    # 忽略文档内部表格的边框，只寻找最外层的边缘。
    # 图片可能存在未拍摄到文档某个边缘点的情况，请你根据图片进行合理推理。
    # 请以 JSON 格式输出坐标（基于原图宽高的百分比 0-1000）：
    # {"points": [[x,y], [x,y], [x,y], [x,y]]}
    # 注意：顺序为左上、右上、右下、左下。
    # """

    # 通用文档矫正 Prompt (扫描全能王级别)
    prompt = """
    你是一个高精度的文档扫描助手。
    任务：从背景中精准定位【最上层主要文档】的四个角点的极值坐标，要求透视变换后文档边框绝对垂直和平行。
    要求：
    1. 识别主体：忽略背景桌面、手指、下层重叠纸张，只寻找最完整的文档载体。
    2. 几何推理：如果文档边角模糊、在阴影中或被遮挡，请根据文字排版、表格边框的延伸线，推理出其几何意义上的直角顶点，并保证边缘对齐。
    3. 包含全部：确保提取范围涵盖所有文字、印章和页码。
    4. 坐标校准：请务必确保 [左上, 右上] 形成的连线与 [左下, 右下] 形成的连线在逻辑上是平行的。
    输出规范：
    - 严格输出 JSON 格式：{"points": [[左上x, 左上y], [右上x, 右上y], [右下x, 右下y], [左下x, 左下y]]}
    - 使用 0-1000 的归一化坐标。
    """
    # ==========================================
    try:
      response = client.models.generate_content(
          model="gemini-3-flash-preview",
          contents=[prompt, img_pil],
          config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1 # 降低随机性，提高定位精度
          )
      )

      # 解析 JSON 坐标
      clean_text = re.sub(r'```json|```', '', response.text).strip()
      data = json.loads(clean_text)
      points_norm = np.array(data['points'], dtype="float32")
    except Exception as e:
        print(f"AI 定位失败: {e}")
        return
        

    # 4. 坐标还原：将 0-1000 的归一化坐标映射回原始像素坐标
    points_pixels = np.zeros((4, 2), dtype="float32")
    points_pixels[:, 0] = points_norm[:, 0] * w_orig / 1000
    points_pixels[:, 1] = points_norm[:, 1] * h_orig / 1000
    return points_pixels
    
    # data = json.loads(response.text)
    # # 将千分比坐标转换回像素坐标
    # raw_img = cv2.imread(image_path)
    # h, w = raw_img.shape[:2]
    # pts = np.array(data['points'], dtype="float32")
    # pts[:, 0] = pts[:, 0] * w / 1000
    # pts[:, 1] = pts[:, 1] * h / 1000
    # return pts

def final_document_scan(image_path):
    """综合方案：先尝试 OpenCV，失败则调用大模型"""
    image = cv2.imread(image_path)
    orig = image.copy()
    h, w = image.shape[:2]
    
    # --- 阶段 1: 尝试 OpenCV 快速定位 ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    # 闭运算连接断裂边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    morph = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)
    edged = cv2.Canny(morph, 50, 150)
    
    cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        # 如果找到一个足够大的四边形，认为 OpenCV 成功
        if len(approx) == 4 and cv2.contourArea(c) > (h * w * 0.15):
            print(">>> 使用 OpenCV 定位成功")
            return perspective_transform(orig, approx.reshape(4, 2))

    # --- 阶段 2: OpenCV 失败，调用大模型辅助 ---
    print(">>> OpenCV 定位失败，正在启动大模型辅助...")
    try:
        vlm_pts = get_points_via_vlm(image_path)
        return perspective_transform(orig, vlm_pts)
    except Exception as e:
        print(f"大模型调用失败: {e}")
        return orig

# --- 执行 ---
if __name__ == "__main__":
    result = final_document_scan("chengjidan.jpeg")
    cv2.imwrite("final_output.jpg", result)
    
    # 拿到矫正后的图后，可以再次调用 Gemini 进行数据提取
    # ... 之前的 Gemini JSON 提取代码 ...