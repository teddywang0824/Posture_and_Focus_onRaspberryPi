# Combine System

整合了「專注度追蹤與頭部姿態偵測 (Focus System)」與「身體不良姿勢偵測 (AIoT Trem Project)」的邊緣運算視覺系統。

## 功能

- **整合偵測**：在單一攝像頭影像中，同時進行 MediaPipe Face Mesh 與 Pose 檢測。
- **快速校準**：按下 `C` 鍵進行 10 秒的快速綜合校準，同時收集身體姿勢基準與頭部專注區資料。
- **臉部專注度分析**：估算 Pitch、Yaw、Roll，以及眼球 Gaze 視線，判斷是否專注。
- **身體姿勢分析**：分析頸部前傾、駝背、距離過近、側傾等不良姿勢。
- **無警報音干擾**：目前純粹提供畫面 UI 警示。

## 安裝

使用 `uv` 建立虛擬環境與同步依賴：

```powershell
cd Combine_System
uv sync
```

## 執行

```powershell
uv run combine-system
```

或者使用模組執行：

```powershell
uv run python -m combine_system.app
```

進入畫面後，請維持端正坐姿並注視螢幕，按下鍵盤上的 `c` 鍵進行 10 秒鐘的校準。
按下 `q` 鍵離開。
