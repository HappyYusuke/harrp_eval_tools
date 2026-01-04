import os
import glob
import numpy as np
from shapely.geometry import Polygon
import math

# ================= 設定 =================
GT_DIR = "./path/to/gt_labels/"         # GT(txt)が入っているディレクトリ
PRED_DIR = "./path/to/predictions/"     # 推論結果(txt)が入っているディレクトリ
IOU_THRESHOLD = 0.5                     # Pedestrianの一般的な閾値 (Carは0.7, Pedestrianは0.5が多い)
CLASS_NAME = "Pedestrian"               # 評価対象のクラス名
# ========================================

class Box3D:
    def __init__(self, x, y, z, l, w, h, yaw, score=None):
        self.x = x
        self.y = y
        self.z = z
        self.l = l
        self.w = w
        self.h = h
        self.yaw = yaw
        self.score = score

def parse_gt_line(line):
    """
    KITTI形式の行をパースする
    Format: Type Truncated Occluded Alpha x1 y1 x2 y2 h w l x y z ry
    """
    parts = line.strip().split(' ')
    if parts[0] != CLASS_NAME:
        return None
    
    # KITTI format indices:
    # h:8, w:9, l:10, x:11, y:12, z:13, ry:14
    h = float(parts[8])
    w = float(parts[9])
    l = float(parts[10])
    x = float(parts[11])
    y = float(parts[12])
    z = float(parts[13])
    yaw = float(parts[14])
    
    return Box3D(x, y, z, l, w, h, yaw)

def parse_pred_line(line):
    """
    保存した推論結果形式をパースする
    Format: score, cx, cy, cz, dx, dy, dz
    ※ dx, dy, dz がそれぞれ l, w, h のどれに対応するかはモデル定義によりますが
       ここでは一般的なサイズとして割り当てます。
    """
    parts = line.strip().split(',')
    score = float(parts[0])
    x = float(parts[1])
    y = float(parts[2])
    z = float(parts[3])
    dx = float(parts[4])
    dy = float(parts[5])
    dz = float(parts[6])
    
    # 【重要】座標系の整合性
    # ROSのvision_msgsなどでは、dx=x軸方向の長さ, dy=y軸方向, dz=高さ
    # KITTIの l, w, h にどうマッピングするかはデータセットによります。
    # ここでは仮に dx=Length, dy=Width, dz=Height とします。
    # ※ Yaw(回転)情報は先ほどの保存スクリプトでは簡易保存(0)だった場合、IoU計算で不利になります。
    #   もし回転が必要なら保存スクリプト側でQuaternion->Yaw変換が必要です。
    #   ここでは一旦 0 とします（または保存データに含まれていればパースしてください）
    yaw = 0.0 
    
    return Box3D(x, y, z, dx, dy, dz, yaw, score)

def get_corners_bev(box):
    """BEV(x-y平面)での4隅の座標を計算"""
    # 回転行列
    c = math.cos(box.yaw)
    s = math.sin(box.yaw)
    
    # 矩形の中心からの相対座標 (lがx軸方向, wがy軸方向と仮定)
    l_2 = box.l / 2
    w_2 = box.w / 2
    
    # 4隅 (x, y)
    corners = np.array([
        [ l_2,  w_2],
        [ l_2, -w_2],
        [-l_2, -w_2],
        [-l_2,  w_2]
    ])
    
    # 回転
    rot_matrix = np.array([[c, -s], [s, c]])
    rotated_corners = np.dot(corners, rot_matrix.T)
    
    # 平行移動
    rotated_corners[:, 0] += box.x
    rotated_corners[:, 1] += box.y
    
    return rotated_corners

def calculate_iou_bev(box1, box2):
    """Bird's Eye View IoU"""
    poly1 = Polygon(get_corners_bev(box1))
    poly2 = Polygon(get_corners_bev(box2))
    
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0

    inter_area = poly1.intersection(poly2).area
    union_area = poly1.area + poly2.area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area

def calculate_iou_3d(box1, box2):
    """3D IoU (BEV IoU * Height Overlap)"""
    # 1. BEV Overlap
    poly1 = Polygon(get_corners_bev(box1))
    poly2 = Polygon(get_corners_bev(box2))
    inter_area = poly1.intersection(poly2).area
    
    if inter_area == 0:
        return 0.0
        
    # 2. Height Overlap
    # KITTI座標系(yが下向き、zが前)か、LiDAR(zが上向き)かで計算が変わります。
    # GTのz値と推論のz値の定義(底面中心か、幾何中心か)を確認する必要があります。
    # ここでは「zはボックスの中心」と仮定します。
    
    z_min1 = box1.z - box1.h / 2
    z_max1 = box1.z + box1.h / 2
    z_min2 = box2.z - box2.h / 2
    z_max2 = box2.z + box2.h / 2
    
    inter_h = max(0, min(z_max1, z_max2) - max(z_min1, z_min2))
    inter_vol = inter_area * inter_h
    
    vol1 = box1.l * box1.w * box1.h
    vol2 = box2.l * box2.w * box2.h
    
    union_vol = vol1 + vol2 - inter_vol
    
    if union_vol == 0:
        return 0.0
        
    return inter_vol / union_vol

def compute_ap(recalls, precisions):
    """Calculate AP using Area Under Curve (All-points)"""
    # 末尾に番兵を追加
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    # Precisionのエンベロープ（右側の最大値を取る）を計算
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # Recallが変化する点を探して面積を計算
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap

def evaluate(gt_dir, pred_dir):
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.txt")))
    
    all_gt_boxes = {} # file_id -> list of boxes
    all_pred_boxes = {} # file_id -> list of boxes
    
    # データの読み込み
    for fpath in gt_files:
        fid = os.path.splitext(os.path.basename(fpath))[0]
        boxes = []
        with open(fpath, 'r') as f:
            for line in f:
                box = parse_gt_line(line)
                if box: boxes.append(box)
        all_gt_boxes[fid] = boxes

    # 推論結果の読み込み (GTにあるファイルIDのみ対象)
    for fid in all_gt_boxes.keys():
        pred_path = os.path.join(pred_dir, f"result_{fid}.txt")
        # pred_path = os.path.join(pred_dir, f"result_{int(fid):06d}.txt") # もしIDの桁埋めが違う場合はこちら
        
        boxes = []
        if os.path.exists(pred_path):
            with open(pred_path, 'r') as f:
                for line in f:
                    try:
                        box = parse_pred_line(line)
                        if box: boxes.append(box)
                    except:
                        pass
        all_pred_boxes[fid] = boxes

    # マッチング処理
    tp_bev, fp_bev = [], []
    tp_3d, fp_3d = [], []
    scores = []
    
    num_gt_total = sum([len(b) for b in all_gt_boxes.values()])
    
    print(f"Total GT Objects: {num_gt_total}")
    
    # 全ファイルの全検出結果をリスト化して処理
    # (実際はファイルごとにマッチングを行うが、PR曲線のために全スコアを集約する必要がある)
    
    # 1. 全PredをファイルIDと共にフラットなリストにする
    flat_preds = []
    for fid, boxes in all_pred_boxes.items():
        for box in boxes:
            flat_preds.append({'fid': fid, 'box': box})
            
    # スコア順にソート（降順）
    flat_preds.sort(key=lambda x: x['box'].score, reverse=True)
    
    # 各ファイルごとのGTの「マッチ済みフラグ」管理
    gt_matched_bev = {fid: [False]*len(boxes) for fid, boxes in all_gt_boxes.items()}
    gt_matched_3d = {fid: [False]*len(boxes) for fid, boxes in all_gt_boxes.items()}

    # 評価ループ
    for pred_item in flat_preds:
        fid = pred_item['fid']
        pred_box = pred_item['box']
        scores.append(pred_box.score)
        
        gt_boxes = all_gt_boxes[fid]
        
        # ... (evaluate_ap.py のループ内)
        
        # ==========================================================
        # === ここに挿入 (デバッグ用コード) ===
        # ==========================================================
        # 修正: len(pred_box) を削除しました
        if len(gt_boxes) > 0 and len(scores) < 10: 
            p = pred_box  
            g = gt_boxes[0] # 比較用にそのファイルの最初のGTを使ってみる
            
            print(f"\n--- Debug Check (File: {fid}) ---")
            print(f"Pred (Center): x={p.x:.2f}, y={p.y:.2f}, z={p.z:.2f}, h={p.h:.2f}")
            print(f"GT   (Bottom): x={g.x:.2f}, y={g.y:.2f}, z={g.z:.2f}, h={g.h:.2f}")
            print(f"Diff Z: {abs(p.z - g.z):.2f} (Pred Half Height: {p.h/2:.2f})")
            print("-------------------")
        # ==========================================================
        
        # --- BEV Evaluation ---
        best_iou = -1
        best_idx = -1
        
        for i, gt_box in enumerate(gt_boxes):
            iou = calculate_iou_bev(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        
        if best_iou >= IOU_THRESHOLD:
            if not gt_matched_bev[fid][best_idx]:
                tp_bev.append(1)
                fp_bev.append(0)
                gt_matched_bev[fid][best_idx] = True
            else:
                tp_bev.append(0)
                fp_bev.append(1) # Double detection
        else:
            tp_bev.append(0)
            fp_bev.append(1)

        # --- 3D Evaluation ---
        best_iou_3d = -1
        best_idx_3d = -1
        
        for i, gt_box in enumerate(gt_boxes):
            iou = calculate_iou_3d(pred_box, gt_box)
            if iou > best_iou_3d:
                best_iou_3d = iou
                best_idx_3d = i
                
        if best_iou_3d >= IOU_THRESHOLD:
            if not gt_matched_3d[fid][best_idx_3d]:
                tp_3d.append(1)
                fp_3d.append(0)
                gt_matched_3d[fid][best_idx_3d] = True
            else:
                tp_3d.append(0)
                fp_3d.append(1)
        else:
            tp_3d.append(0)
            fp_3d.append(1)

    # Metrics Calculation
    def calc_metrics(tp_list, fp_list):
        if len(tp_list) == 0: return 0.0
        
        tp = np.cumsum(tp_list)
        fp = np.cumsum(fp_list)
        
        recalls = tp / float(num_gt_total)
        precisions = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        
        return compute_ap(recalls, precisions)

    ap_bev = calc_metrics(tp_bev, fp_bev)
    ap_3d = calc_metrics(tp_3d, fp_3d)
    
    print("-" * 30)
    print(f"Class: {CLASS_NAME}")
    print(f"IoU Threshold: {IOU_THRESHOLD}")
    print(f"BEV AP: {ap_bev:.4f}")
    print(f"3D  AP: {ap_3d:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    # ここに実際のパスを入れてください
    import sys
    if len(sys.argv) < 3:
        print("Usage: python3 evaluate_ap.py <gt_dir> <pred_dir>")
    else:
        evaluate(sys.argv[1], sys.argv[2])
