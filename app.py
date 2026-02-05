"""
手與物體相對位置偵測 API
使用 YOLO-World 進行開放詞彙物體偵測
使用 MediaPipe 進行手部偵測
"""

import io
import base64
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

# MediaPipe 新版 API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============== 初始化 ==============

app = FastAPI(
    title="手與物體相對位置偵測 API",
    description="上傳圖片和目標物品名稱，回傳手與目標物的相對位置指引",
    version="1.0.0"
)

# 載入 YOLO-World 模型（支援開放詞彙偵測）
print("正在載入 YOLO-World 模型...")
yolo_model = YOLO("yolov8x-worldv2.pt")  # 使用較大的模型以獲得更好的準確度

# 下載並初始化 MediaPipe Hands 模型
print("正在初始化 MediaPipe Hands...")
import urllib.request
import os

# 下載 hand_landmarker 模型（如果不存在）
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("正在下載 hand_landmarker 模型...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("下載完成！")

# 建立 HandLandmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.5
)
hands_detector = vision.HandLandmarker.create_from_options(options)

# ============== 資料模型 ==============

class Position(BaseModel):
    """位置資訊"""
    x: int
    y: int
    region: str  # 區域描述（左上、中間、右下等）

class BoundingBox(BaseModel):
    """邊界框資訊"""
    x1: int
    y1: int
    x2: int
    y2: int
    center_x: int
    center_y: int

class HandInfo(BaseModel):
    """手部資訊"""
    hand_type: str  # Left 或 Right
    position: Position
    bounding_box: BoundingBox
    confidence: float

class TargetInfo(BaseModel):
    """目標物體資訊"""
    name: str
    position: Position
    bounding_box: BoundingBox
    confidence: float

class DirectionGuidance(BaseModel):
    """方向指引"""
    horizontal: str  # 左、右、水平對齊
    vertical: str    # 上、下、垂直對齊
    distance_x: int  # 水平距離（像素）
    distance_y: int  # 垂直距離（像素）
    instruction: str # 完整指令文字

class DetectionResult(BaseModel):
    """偵測結果"""
    success: bool
    message: str
    hands: list[HandInfo]
    target: Optional[TargetInfo]
    guidance: Optional[DirectionGuidance]
    image_size: dict

# ============== 工具函式 ==============

def get_region_name(x: int, y: int, width: int, height: int) -> str:
    """根據座標計算區域名稱"""
    # 將圖片分成 3x3 的九宮格
    col = "左" if x < width / 3 else ("右" if x > 2 * width / 3 else "中")
    row = "上" if y < height / 3 else ("下" if y > 2 * height / 3 else "中")
    
    if col == "中" and row == "中":
        return "正中間"
    elif col == "中":
        return f"中{row}方"
    elif row == "中":
        return f"{col}側中間"
    else:
        return f"{col}{row}角"


def calculate_direction(hand_x: int, hand_y: int, 
                        target_x: int, target_y: int,
                        threshold: int = 50) -> tuple[str, str, str]:
    """
    計算手需要移動的方向
    回傳: (水平方向, 垂直方向, 完整指令)
    """
    dx = target_x - hand_x
    dy = target_y - hand_y
    
    # 水平方向
    if abs(dx) < threshold:
        h_direction = "水平已對齊"
        h_instruction = ""
    elif dx > 0:
        h_direction = "右"
        h_instruction = "往右"
    else:
        h_direction = "左"
        h_instruction = "往左"
    
    # 垂直方向
    if abs(dy) < threshold:
        v_direction = "垂直已對齊"
        v_instruction = ""
    elif dy > 0:
        v_direction = "下"
        v_instruction = "往下"
    else:
        v_direction = "上"
        v_instruction = "往上"
    
    # 組合完整指令
    if h_instruction and v_instruction:
        instruction = f"請將手{h_instruction}{v_instruction}移動"
    elif h_instruction:
        instruction = f"請將手{h_instruction}移動"
    elif v_instruction:
        instruction = f"請將手{v_instruction}移動"
    else:
        instruction = "手已經對準目標物"
    
    return h_direction, v_direction, instruction


def detect_hands(image: np.ndarray) -> list[HandInfo]:
    """使用 MediaPipe 偵測手部"""
    height, width = image.shape[:2]
    
    # MediaPipe 需要 RGB 格式
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 轉換為 MediaPipe Image 格式
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    
    # 執行偵測
    results = hands_detector.detect(mp_image)
    
    hands = []
    
    if results.hand_landmarks:
        for idx, hand_landmarks in enumerate(results.hand_landmarks):
            # 取得手的類型（左手/右手）
            hand_type = results.handedness[idx][0].category_name
            confidence = results.handedness[idx][0].score
            
            # 計算手的邊界框
            x_coords = [lm.x * width for lm in hand_landmarks]
            y_coords = [lm.y * height for lm in hand_landmarks]
            
            x1 = int(min(x_coords))
            y1 = int(min(y_coords))
            x2 = int(max(x_coords))
            y2 = int(max(y_coords))
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            hands.append(HandInfo(
                hand_type=hand_type,
                position=Position(
                    x=center_x,
                    y=center_y,
                    region=get_region_name(center_x, center_y, width, height)
                ),
                bounding_box=BoundingBox(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    center_x=center_x, center_y=center_y
                ),
                confidence=round(confidence, 3)
            ))
    
    return hands


def detect_target(image: np.ndarray, target_name: str) -> Optional[TargetInfo]:
    """使用 YOLO-World 偵測目標物體"""
    height, width = image.shape[:2]
    
    # 設定要偵測的類別（使用者輸入的目標物品）
    yolo_model.set_classes([target_name])
    
    # 執行偵測
    results = yolo_model.predict(image, conf=0.3, verbose=False)
    
    # 找出信心度最高的目標
    best_target = None
    best_confidence = 0
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence > best_confidence:
                best_confidence = confidence
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                best_target = TargetInfo(
                    name=target_name,
                    position=Position(
                        x=center_x,
                        y=center_y,
                        region=get_region_name(center_x, center_y, width, height)
                    ),
                    bounding_box=BoundingBox(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        center_x=center_x, center_y=center_y
                    ),
                    confidence=round(best_confidence, 3)
                )
    
    return best_target


# ============== API 端點 ==============

@app.get("/")
async def root():
    """API 首頁"""
    return {
        "message": "手與物體相對位置偵測 API",
        "usage": "POST /detect 上傳圖片和目標物品名稱",
        "docs": "/docs"
    }


@app.post("/detect", response_model=DetectionResult)
async def detect(
    image: UploadFile = File(..., description="要分析的圖片"),
    target: str = Form(..., description="要尋找的目標物品名稱（例如：水壺、手機、杯子）")
):
    """
    偵測圖片中手與目標物的相對位置
    
    - **image**: 上傳的圖片檔案
    - **target**: 要尋找的目標物品名稱
    
    回傳手與目標物的相對位置和移動指引
    """
    try:
        # 讀取圖片
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="無法讀取圖片")
        
        height, width = img.shape[:2]
        
        # 偵測手部
        hands = detect_hands(img)
        
        # 偵測目標物體
        target_info = detect_target(img, target)
        
        # 計算方向指引
        guidance = None
        message = ""
        
        if not hands:
            message = "未偵測到手部"
        elif not target_info:
            message = f"未找到目標物品：{target}"
        else:
            # 使用第一隻偵測到的手來計算方向
            main_hand = hands[0]
            h_dir, v_dir, instruction = calculate_direction(
                main_hand.position.x, main_hand.position.y,
                target_info.position.x, target_info.position.y
            )
            
            guidance = DirectionGuidance(
                horizontal=h_dir,
                vertical=v_dir,
                distance_x=target_info.position.x - main_hand.position.x,
                distance_y=target_info.position.y - main_hand.position.y,
                instruction=instruction
            )
            
            message = f"成功偵測！{target}在{target_info.position.region}，手在{main_hand.position.region}。{instruction}"
        
        return DetectionResult(
            success=bool(hands and target_info),
            message=message,
            hands=hands,
            target=target_info,
            guidance=guidance,
            image_size={"width": width, "height": height}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"處理錯誤：{str(e)}")


@app.post("/detect/base64", response_model=DetectionResult)
async def detect_base64(
    image_base64: str = Form(..., description="Base64 編碼的圖片"),
    target: str = Form(..., description="要尋找的目標物品名稱")
):
    """
    使用 Base64 編碼的圖片進行偵測
    
    - **image_base64**: Base64 編碼的圖片字串
    - **target**: 要尋找的目標物品名稱
    """
    try:
        # 解碼 Base64 圖片
        image_data = base64.b64decode(image_base64)
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="無法解碼圖片")
        
        height, width = img.shape[:2]
        
        # 偵測手部
        hands = detect_hands(img)
        
        # 偵測目標物體
        target_info = detect_target(img, target)
        
        # 計算方向指引
        guidance = None
        message = ""
        
        if not hands:
            message = "未偵測到手部"
        elif not target_info:
            message = f"未找到目標物品：{target}"
        else:
            main_hand = hands[0]
            h_dir, v_dir, instruction = calculate_direction(
                main_hand.position.x, main_hand.position.y,
                target_info.position.x, target_info.position.y
            )
            
            guidance = DirectionGuidance(
                horizontal=h_dir,
                vertical=v_dir,
                distance_x=target_info.position.x - main_hand.position.x,
                distance_y=target_info.position.y - main_hand.position.y,
                instruction=instruction
            )
            
            message = f"成功偵測！{target}在{target_info.position.region}，手在{main_hand.position.region}。{instruction}"
        
        return DetectionResult(
            success=bool(hands and target_info),
            message=message,
            hands=hands,
            target=target_info,
            guidance=guidance,
            image_size={"width": width, "height": height}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"處理錯誤：{str(e)}")


@app.get("/health")
async def health_check():
    """健康檢查端點"""
    return {"status": "healthy", "models_loaded": True}


# ============== 啟動伺服器 ==============

if __name__ == "__main__":
    import uvicorn
    print("啟動伺服器...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
