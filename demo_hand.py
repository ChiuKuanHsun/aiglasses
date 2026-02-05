"""
手與物體相對位置偵測 Demo
- 即時攝影機畫面
- 輸入框輸入要尋找的物品
- 語音實時播報手與目標物的相對位置
"""

import cv2
import numpy as np
import pyttsx3
import threading
import queue
import time
import os
import urllib.request
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# MediaPipe 新版 API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============== 全域變數 ==============

# 目標物品名稱（由使用者輸入）
current_target = ""

# 語音佇列
tts_queue = queue.Queue()

# 語音冷卻設定
last_speak_time = 0
SPEAK_COOLDOWN = 2.5  # 每 2.5 秒播報一次

# ============== 模型初始化 ==============

print("正在載入 YOLO-World 模型...")
yolo_model = YOLO("yolov8x-worldv2.pt")

print("正在初始化 MediaPipe Hands...")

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

print("模型載入完成！")

# ============== 中文字型設定 ==============

# 嘗試載入中文字型
def get_chinese_font(size=24):
    """取得支援中文的字型"""
    # Windows 常見中文字型路徑
    font_paths = [
        "C:/Windows/Fonts/msjh.ttc",      # 微軟正黑體
        "C:/Windows/Fonts/mingliu.ttc",   # 細明體
        "C:/Windows/Fonts/simsun.ttc",    # 宋體
        "C:/Windows/Fonts/msyh.ttc",      # 微軟雅黑
        "C:/Windows/Fonts/arial.ttf",     # Arial (備用)
    ]
    
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except:
                continue
    
    # 如果都找不到，使用預設字型
    return ImageFont.load_default()

# 預先載入字型
FONT_LARGE = get_chinese_font(28)
FONT_MEDIUM = get_chinese_font(22)
FONT_SMALL = get_chinese_font(16)


def put_chinese_text(img, text, position, font=None, color=(255, 255, 255)):
    """在 OpenCV 圖片上繪製中文文字"""
    if font is None:
        font = FONT_MEDIUM
    
    # 將 OpenCV 圖片轉換為 PIL 圖片
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # 繪製文字 (PIL 使用 RGB 顏色)
    draw.text(position, text, font=font, fill=color)
    
    # 轉換回 OpenCV 格式
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ============== 語音執行緒 ==============

def tts_worker():
    """背景語音播放執行緒"""
    while True:
        text = tts_queue.get()
        
        if text is None:  # 收到停止訊號
            break
        
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 180)  # 語速
            engine.setProperty('volume', 0.9)
            
            print(f"🔊 播放語音: {text}")
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            del engine
        except Exception as e:
            print(f"語音錯誤: {e}")
        finally:
            tts_queue.task_done()

# 啟動語音執行緒
worker_thread = threading.Thread(target=tts_worker, daemon=True)
worker_thread.start()

# ============== 工具函式 ==============

def get_region_name(x: int, y: int, width: int, height: int) -> str:
    """根據座標計算區域名稱"""
    col = "左" if x < width / 3 else ("右" if x > 2 * width / 3 else "中")
    row = "上" if y < height / 3 else ("下" if y > 2 * height / 3 else "中")
    
    if col == "中" and row == "中":
        return "正中間"
    elif col == "中":
        return f"正{row}方"
    elif row == "中":
        return f"{col}邊"
    else:
        return f"{col}{row}"


def calculate_direction(hand_x: int, hand_y: int, 
                        target_x: int, target_y: int,
                        threshold: int = 50) -> str:
    """計算移動方向指令"""
    dx = target_x - hand_x
    dy = target_y - hand_y
    
    # 水平方向
    if abs(dx) < threshold:
        h_instruction = ""
    elif dx > 0:
        h_instruction = "右"
    else:
        h_instruction = "左"
    
    # 垂直方向
    if abs(dy) < threshold:
        v_instruction = ""
    elif dy > 0:
        v_instruction = "下"
    else:
        v_instruction = "上"
    
    # 組合完整指令
    if h_instruction and v_instruction:
        return f"請將手往{h_instruction}{v_instruction}移動"
    elif h_instruction:
        return f"請將手往{h_instruction}移動"
    elif v_instruction:
        return f"請將手往{v_instruction}移動"
    else:
        return "手已對準目標"


def detect_hands(image: np.ndarray):
    """使用 MediaPipe 偵測手部"""
    height, width = image.shape[:2]
    
    # 轉換為 RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    
    results = hands_detector.detect(mp_image)
    
    hands = []
    
    if results.hand_landmarks:
        for idx, hand_landmarks in enumerate(results.hand_landmarks):
            hand_type = results.handedness[idx][0].category_name
            
            x_coords = [lm.x * width for lm in hand_landmarks]
            y_coords = [lm.y * height for lm in hand_landmarks]
            
            x1 = int(min(x_coords))
            y1 = int(min(y_coords))
            x2 = int(max(x_coords))
            y2 = int(max(y_coords))
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            hands.append({
                "type": hand_type,
                "center": (center_x, center_y),
                "bbox": (x1, y1, x2, y2),
                "region": get_region_name(center_x, center_y, width, height)
            })
    
    return hands


def detect_target(image: np.ndarray, target_name: str):
    """使用 YOLO-World 偵測目標物體"""
    if not target_name:
        return None
    
    height, width = image.shape[:2]
    
    # 設定要偵測的類別
    yolo_model.set_classes([target_name])
    
    results = yolo_model.predict(image, conf=0.3, verbose=False)
    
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
                
                best_target = {
                    "name": target_name,
                    "center": (center_x, center_y),
                    "bbox": (x1, y1, x2, y2),
                    "confidence": best_confidence,
                    "region": get_region_name(center_x, center_y, width, height)
                }
    
    return best_target


def speak(text: str):
    """將文字加入語音佇列"""
    global last_speak_time
    current_time = time.time()
    
    if current_time - last_speak_time >= SPEAK_COOLDOWN:
        if tts_queue.qsize() < 2:
            tts_queue.put(text)
            last_speak_time = current_time


def draw_info(frame, hands, target, instruction):
    """在畫面上繪製資訊"""
    height, width = frame.shape[:2]
    
    # 繪製九宮格參考線
    cv2.line(frame, (width // 3, 0), (width // 3, height), (100, 100, 100), 1)
    cv2.line(frame, (2 * width // 3, 0), (2 * width // 3, height), (100, 100, 100), 1)
    cv2.line(frame, (0, height // 3), (width, height // 3), (100, 100, 100), 1)
    cv2.line(frame, (0, 2 * height // 3), (width, 2 * height // 3), (100, 100, 100), 1)
    
    # 繪製手部
    for hand in hands:
        x1, y1, x2, y2 = hand["bbox"]
        cx, cy = hand["center"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
        # 手部標籤用英文
        hand_label = "Left Hand" if hand['type'] == "Left" else "Right Hand"
        cv2.putText(frame, hand_label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # 繪製目標物
    if target:
        x1, y1, x2, y2 = target["bbox"]
        cx, cy = target["center"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
        label = f"{target['name']} ({target['confidence']:.2f})"
        cv2.putText(frame, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # 繪製手到目標的連線
        if hands:
            hand_center = hands[0]["center"]
            cv2.line(frame, hand_center, (cx, cy), (255, 255, 0), 2)
    
    # 使用 PIL 繪製中文文字
    # 顯示目標物品名稱
    target_text = f"目標: {current_target if current_target else '未設定'}"
    frame = put_chinese_text(frame, target_text, (10, 5), FONT_MEDIUM, (255, 255, 255))
    
    # 顯示指令（中文）
    if instruction:
        frame = put_chinese_text(frame, instruction, (10, height - 45), FONT_LARGE, (0, 255, 255))
    
    # 顯示操作提示
    frame = put_chinese_text(frame, "按 'i' 輸入目標, 'q' 離開", (10, height - 80), FONT_SMALL, (200, 200, 200))
    
    return frame


# ============== 輸入視窗 (使用 Tkinter) ==============

def get_target_input():
    """彈出輸入框讓使用者輸入目標物品"""
    global current_target
    
    try:
        import tkinter as tk
        from tkinter import simpledialog
        
        # 建立隱藏的根視窗
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        
        # 彈出輸入對話框
        result = simpledialog.askstring(
            "輸入目標物品",
            "請輸入要尋找的物品名稱（英文）:\n例如: bottle, cup, phone, keys, book",
            parent=root
        )
        
        root.destroy()
        
        if result:
            current_target = result.strip()
            print(f"✅ 目標物品設定為: {current_target}")
            speak(f"開始尋找{current_target}")
        
    except Exception as e:
        print(f"輸入框錯誤: {e}")
        # 備用方案：使用命令列輸入
        print("請在終端機輸入目標物品名稱（英文）: ", end="")
        result = input().strip()
        if result:
            current_target = result
            print(f"✅ 目標物品設定為: {current_target}")


# ============== 主程式 ==============

def main():
    global current_target
    
    print("\n" + "=" * 50)
    print("手與物體相對位置偵測 Demo")
    print("=" * 50)
    print("操作說明:")
    print("  - 按 'i' 鍵輸入要尋找的物品")
    print("  - 按 'q' 鍵離開程式")
    print("=" * 50 + "\n")
    
    # 開啟攝影機
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ 無法開啟攝影機！")
        return
    
    print("✅ 攝影機已開啟")
    
    # 初次啟動時請使用者輸入目標
    print("\n請先設定要尋找的目標物品...")
    get_target_input()
    
    frame_count = 0
    DETECT_EVERY_N_FRAMES = 3  # 每 N 幀偵測一次（提升效能）
    
    last_hands = []
    last_target = None
    last_instruction = ""
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 水平翻轉（鏡像，更直觀）
            frame = cv2.flip(frame, 1)
            
            frame_count += 1
            
            # 每 N 幀進行一次偵測
            if frame_count % DETECT_EVERY_N_FRAMES == 0:
                # 偵測手部
                last_hands = detect_hands(frame)
                
                # 偵測目標物體
                if current_target:
                    last_target = detect_target(frame, current_target)
                else:
                    last_target = None
                
                # 計算指令並播報
                if last_hands and last_target:
                    hand_center = last_hands[0]["center"]
                    target_center = last_target["center"]
                    
                    last_instruction = calculate_direction(
                        hand_center[0], hand_center[1],
                        target_center[0], target_center[1]
                    )
                    
                    # 語音播報
                    speak(last_instruction)
                    
                elif last_hands and not last_target and current_target:
                    last_instruction = f"未找到 {current_target}"
                elif not last_hands and current_target:
                    last_instruction = "請將手伸入畫面"
                else:
                    last_instruction = ""
            
            # 繪製資訊
            frame = draw_info(frame, last_hands, last_target, last_instruction)
            
            # 顯示畫面
            cv2.imshow("Hand-Object Position Demo", frame)
            
            # 按鍵處理
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("👋 程式結束")
                break
            elif key == ord('i'):
                get_target_input()
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tts_queue.put(None)  # 停止語音執行緒
        print("✅ 清理完成")


if __name__ == "__main__":
    main()
