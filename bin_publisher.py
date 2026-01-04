import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
import sys
import os
import glob
import re # 正規表現モジュールを追加

class BinPublisherFixedID(Node):
    def __init__(self, directory_path):
        super().__init__('bin_publisher')
        
        self.topic_name = '/livox/lidar' 
        self.frame_id = 'livox_frame'
        self.publish_rate = 10.0 # 少し速めに
        self.dim = 4

        self.publisher_ = self.create_publisher(PointCloud2, self.topic_name, 10)
        self.timer = self.create_timer(1.0 / self.publish_rate, self.timer_callback)
        
        self.bin_files = sorted(glob.glob(os.path.join(directory_path, "*.bin")))
        if not self.bin_files:
            self.get_logger().error("No bin files found.")
            sys.exit(1)
            
        self.current_pos = 0 # リスト上の位置
        self.get_logger().info(f"Loaded {len(self.bin_files)} files. Starting playback...")

    def extract_id_from_filename(self, filepath):
        """ファイル名から数値IDを抽出 (例: '004115.bin' -> 4115)"""
        basename = os.path.basename(filepath)
        # 数字の連続を探す
        match = re.search(r'\d+', basename)
        if match:
            return int(match.group())
        else:
            # 数字がない場合は現在のリスト順を使う（救済措置）
            return self.current_pos

    def timer_callback(self):
        if self.current_pos >= len(self.bin_files):
            self.get_logger().info("All files published. Exiting...")
            self.timer.cancel()
            raise SystemExit

        current_file = self.bin_files[self.current_pos]
        
        # --- ファイル名からIDを取得 ---
        file_id = self.extract_id_from_filename(current_file)
        
        try:
            scan = np.fromfile(current_file, dtype=np.float32)
            points = scan.reshape((-1, self.dim))
        except Exception as e:
            self.get_logger().error(f"Error loading {current_file}: {e}")
            self.current_pos += 1
            return

        header = Header()
        # 【重要】ファイル名のIDを秒数にセット
        header.stamp.sec = file_id 
        header.stamp.nanosec = 0
        header.frame_id = self.frame_id
        
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        
        pc2_msg = pc2.create_cloud(header, fields, points)
        self.publisher_.publish(pc2_msg)
        
        # ログにはファイル名とIDの両方を表示
        self.get_logger().info(f"Published File: {os.path.basename(current_file)} -> ID: {file_id}")

        self.current_pos += 1

def main(args=None):
    rclpy.init(args=args)
    if len(sys.argv) < 2:
        print("Usage: python3 bin_publisher_fixed_id.py <dir>")
        return
    node = BinPublisherFixedID(sys.argv[1])
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
