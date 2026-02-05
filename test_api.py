"""
API 測試腳本
使用方式：
1. 先啟動伺服器: python app.py
2. 執行此腳本: python test_api.py
"""

import requests
import base64
import os

# API 網址
BASE_URL = "http://localhost:8000"

def test_health():
    """測試健康檢查"""
    print("=" * 50)
    print("測試健康檢查 /health")
    print("=" * 50)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"狀態碼: {response.status_code}")
    print(f"回應: {response.json()}")
    print()

def test_detect_with_file(image_path: str, target: str):
    """使用檔案上傳測試"""
    print("=" * 50)
    print(f"測試檔案上傳 /detect")
    print(f"圖片: {image_path}")
    print(f"目標: {target}")
    print("=" * 50)
    
    if not os.path.exists(image_path):
        print(f"錯誤：找不到圖片 {image_path}")
        return
    
    with open(image_path, "rb") as f:
        files = {"image": (os.path.basename(image_path), f, "image/jpeg")}
        data = {"target": target}
        response = requests.post(f"{BASE_URL}/detect", files=files, data=data)
    
    print(f"狀態碼: {response.status_code}")
    result = response.json()
    
    # 格式化輸出
    print(f"\n成功: {result.get('success')}")
    print(f"訊息: {result.get('message')}")
    
    if result.get('hands'):
        print(f"\n偵測到的手:")
        for hand in result['hands']:
            print(f"  - {hand['hand_type']} 手: 位於 {hand['position']['region']}")
    
    if result.get('target'):
        print(f"\n目標物體:")
        print(f"  - {result['target']['name']}: 位於 {result['target']['position']['region']}")
    
    if result.get('guidance'):
        print(f"\n移動指引:")
        print(f"  - 水平方向: {result['guidance']['horizontal']}")
        print(f"  - 垂直方向: {result['guidance']['vertical']}")
        print(f"  - 指令: {result['guidance']['instruction']}")
    
    print()
    return result

def test_detect_with_base64(image_path: str, target: str):
    """使用 Base64 編碼測試"""
    print("=" * 50)
    print(f"測試 Base64 /detect/base64")
    print(f"圖片: {image_path}")
    print(f"目標: {target}")
    print("=" * 50)
    
    if not os.path.exists(image_path):
        print(f"錯誤：找不到圖片 {image_path}")
        return
    
    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")
    
    data = {
        "image_base64": image_base64,
        "target": target
    }
    response = requests.post(f"{BASE_URL}/detect/base64", data=data)
    
    print(f"狀態碼: {response.status_code}")
    result = response.json()
    print(f"成功: {result.get('success')}")
    print(f"訊息: {result.get('message')}")
    print()
    return result

def create_test_image():
    """建立一張測試用的圖片（如果沒有現成的圖片）"""
    try:
        import cv2
        import numpy as np
        
        # 建立一張簡單的測試圖片
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (255, 255, 255)  # 白色背景
        
        # 畫一個模擬的物體（藍色方塊）
        cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)
        cv2.putText(img, "Object", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        test_path = "test_image.jpg"
        cv2.imwrite(test_path, img)
        print(f"已建立測試圖片: {test_path}")
        return test_path
    except Exception as e:
        print(f"建立測試圖片失敗: {e}")
        return None

if __name__ == "__main__":
    print("\n🧪 開始測試 API\n")
    
    # 1. 健康檢查
    try:
        test_health()
    except requests.exceptions.ConnectionError:
        print("❌ 無法連接到伺服器！")
        print("請先執行: python app.py")
        exit(1)
    
    # 2. 測試偵測（需要一張真實的圖片）
    # 您可以替換成您自己的圖片路徑
    test_image = "test_image.jpg"
    
    if not os.path.exists(test_image):
        print("找不到測試圖片，嘗試建立一張...")
        test_image = create_test_image()
    
    if test_image:
        # 測試尋找不同的物體
        test_detect_with_file(test_image, "bottle")  # 水壺/瓶子
        test_detect_with_file(test_image, "cup")     # 杯子
    
    print("✅ 測試完成！")
    print("\n提示：若要測試手部偵測，請使用包含手的真實照片")
