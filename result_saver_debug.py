import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection3DArray
import os
import sys
import math

# 調整用パラメータ
# Rviz用コードが「底面に+h/2して中心にしている」ということは、
# 生データは既に「底面」です。なので補正はほぼ0でいいはずですが、
# 以前の評価でズレがあった場合はここで微調整してください。
Z_OFFSET = 0.0 

def quaternion_to_yaw(q):
    siny_cosp = 2 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return yaw

class ResultSaverFinal(Node):
    def __init__(self, output_dir):
        super().__init__('result_saver_final')
        
        # 【修正】Rviz用ノードと同じトピックを見る
        self.sub_topic_name = '/bbox' 
        
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        qos_profile = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)

        self.subscription = self.create_subscription(
            Detection3DArray, self.sub_topic_name, self.listener_callback, qos_profile)
            
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        self.get_logger().info(f"Subscribing to {self.sub_topic_name}...")

    def listener_callback(self, msg):
        try:
            file_index = msg.header.stamp.sec
            filename = f"result_{file_index:06d}.txt"
            filepath = os.path.join(self.output_dir, filename)
            
            saved_count = 0
            skip_cnt = 1
            with open(filepath, 'w') as f:
                for detection in msg.detections:
                    # 結果が空ならスキップ
                    if not detection.results:
                        print(detection.results)
                        skip_cnt += 1
                        continue
                    
                    top_result = detection.results[0]
                    
                    # bbox情報の取得
                    bbox = detection.bbox
                    cx = bbox.center.position.x
                    cy = bbox.center.position.y
                    cz = bbox.center.position.z
                    dx = bbox.size.x
                    dy = bbox.size.y
                    dz = bbox.size.z
                    
                    q = bbox.center.orientation
                    yaw = quaternion_to_yaw(q)

                    # --- Z座標の決定 ---
                    # 添付コードより、生データ(cz)は「底面」である可能性が高いです。
                    # KITTI形式も「底面」を要求するため、そのまま使います。
                    z_final = cz + Z_OFFSET
                    
                    score = top_result.hypothesis.score
                    
                    line = f"{score:.4f}, {cx:.4f}, {cy:.4f}, {z_final:.4f}, {dx:.4f}, {dy:.4f}, {dz:.4f}, {yaw:.4f}\n"
                    f.write(line)
                    saved_count += 1
            
            if saved_count > 0:
                print(f"Skip count >>> {skip_cnt}")
                self.get_logger().info(f"File {file_index}: Saved {saved_count} boxes.")
            else:
                self.get_logger().info(f"File {file_index}: Received message but 0 boxes to save.")

        except Exception as e:
            self.get_logger().error(f"Error: {e}")

def main(args=None):
    rclpy.init(args=args)
    if len(sys.argv) < 2:
        print("Usage: python3 result_saver_final.py <output_dir>")
        return
    node = ResultSaverFinal(sys.argv[1])
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
