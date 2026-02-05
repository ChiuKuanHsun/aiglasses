import cv2
import pyttsx3
import time
import threading
import queue
from ultralytics import YOLO

# --- 1. 初始化設定 ---

print("正在載入模型，請稍候...")
model = YOLO('yolov8n.pt')

# 建立一個佇列 (Queue) 來存放要講的話
tts_queue = queue.Queue()

# 定義目標物體
TARGET_CLASSES = {
    0: "人", 1: "腳踏車", 2: "汽車", 3: "機車", 5: "公車",
    7: "卡車", 13: "長椅", 15: "貓", 16: "狗", 56: "椅子", 67: "餐桌"
}

# 語音冷卻設定
last_speak_time = 0
SPEAK_COOLDOWN = 3.0

# --- 2. 語音專用執行緒 (核心修正處) ---

def tts_worker():
    """
    這是一個在背景一直跑的函式，專門負責講話。
    每次播放後重新初始化引擎以避免 Windows 上的問題。
    """
    while True:
        # 從佇列中拿出一句話，如果沒東西它會在這裡等待 (Block)
        text = tts_queue.get()
        
        if text is None: # 收到停止訊號
            break
            
        try:
            # 每次播放前重新初始化引擎，解決 Windows 上只播放一次的問題
            engine = pyttsx3.init()
            engine.setProperty('rate', 160)
            engine.setProperty('volume', 0.9)
            
            print(f"🔊 播放語音: {text}")
            engine.say(text)
            engine.runAndWait()
            
            # 播放完畢後停止引擎
            engine.stop()
            del engine
        except Exception as e:
            print(f"語音錯誤: {e}")
        finally:
            tts_queue.task_done()

# 啟動語音執行緒
# daemon=True 代表主程式結束時，這個執行緒也會跟著被強制結束
worker_thread = threading.Thread(target=tts_worker, daemon=True)
worker_thread.start()

# --- 3. 功能函式 ---

def trigger_warning(obj_name, distance_level):
    global last_speak_time
    current_time = time.time()
    
    # 冷卻時間檢查
    if current_time - last_speak_time < SPEAK_COOLDOWN:
        return

    # 組合警示語句
    warning_text = ""
    if distance_level == "危險":
        warning_text = f"小心！前方很近有{obj_name}"
    elif distance_level == "注意":
        warning_text = f"前方有{obj_name}"
    
    if warning_text:
        # 【重要】不要直接講，而是把字串丟進佇列
        # 如果佇列還有堆積沒講完的話（例如 > 2句），就先不丟了，避免延遲太高
        if tts_queue.qsize() < 2: 
            tts_queue.put(warning_text)
            last_speak_time = current_time

# --- 4. 主程式迴圈 ---

def main():
    cap = cv2.VideoCapture(0)
    # 降低解析度以提升速度
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("無法開啟攝影機！")
        return

    print("系統啟動完成！請按 'q' 鍵離開")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            height, width, _ = frame.shape
            center_x_min = width // 3
            center_x_max = 2 * (width // 3)

            # YOLO 偵測
            results = model.predict(frame, verbose=False, conf=0.5)

            closest_obj = None
            max_box_height = 0

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    
                    if cls_id in TARGET_CLASSES:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        obj_center_x = (x1 + x2) // 2
                        box_h = y2 - y1
                        
                        # 只看中央區域
                        if center_x_min < obj_center_x < center_x_max:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(frame, f"{TARGET_CLASSES[cls_id]}", (x1, y1 - 10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                            
                            if box_h > max_box_height:
                                max_box_height = box_h
                                closest_obj = TARGET_CLASSES[cls_id]
                        else:
                            # 旁邊區域畫綠色 (安全)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 判定邏輯
            if closest_obj:
                coverage = max_box_height / height
                if coverage > 0.5:
                    trigger_warning(closest_obj, "危險")
                elif coverage > 0.3:
                    trigger_warning(closest_obj, "注意")

            cv2.imshow('Blind Assist Demo', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # 清理工作
        cap.release()
        cv2.destroyAllWindows()
        # 停止語音執行緒
        tts_queue.put(None)
        worker_thread.join()

if __name__ == "__main__":
    main()