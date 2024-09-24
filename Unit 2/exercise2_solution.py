import os
import sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import numpy as np
import torch
import torch.nn.functional as F

current_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(current_dir)
from model import BehaviorCloningModel


class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('exercise2_solution')
        self.subscription = self.create_subscription(
            Image,
            '/leo/camera/image_raw',
            self.listener_callback,
            10
        )
        self.subscription  # prevent unused variable warning
        
        # Load model
        BASE_DIR = os.path.dirname(os.path.realpath(__file__))
        WORKSPACE_FOLDER = os.path.abspath(os.path.join(BASE_DIR, '../../../../../..'))
        MODEL_FILE_PATH = os.path.join(WORKSPACE_FOLDER, 'src', 'imitation_learning', 'models', 'behavior_cloning_model_1.pth')
        self.model = BehaviorCloningModel()
        self.model.load_state_dict(torch.load(MODEL_FILE_PATH))
        self.model.eval()
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Publisher for /cmd_vel topic
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # Define max safe velocity limits
        self.max_linear_velocity = 0.3  # Max safe linear velocity (m/s)
        self.max_angular_velocity = 0.02  # Max safe angular velocity (rad/s)

    def listener_callback(self, msg):
        # Convert ROS image raw data to numpy array
        image_data = np.frombuffer(msg.data, dtype=np.uint8)
        
        # Reshape the array into the image shape
        height = msg.height
        width = msg.width
        channels = 3  # Assuming RGB
        image = image_data.reshape((height, width, channels))
        
        # Convert RGB image to PyTorch tensor and preprocess
        image = np.transpose(image, (2, 0, 1))  # Change to (C, H, W)
        image = torch.tensor(image, dtype=torch.float32)
        
        # Normalize the image manually
        mean = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)  # mean for normalization
        std = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)  # std for normalization
        image = (image / 255.0 - mean) / std  # Normalize based on [0, 1] scale

        image = image.unsqueeze(0).to(self.device)  # Add batch dimension and move to device
        
        # Run inference
        with torch.no_grad():
            output = self.model(image)
            predicted_velocities = output.cpu().numpy()
        
        # Create Twist message and set velocities
        twist_msg = Twist()
        twist_msg.linear.x = float(predicted_velocities[0, 0])
        twist_msg.angular.z = float(predicted_velocities[0, 1])

        # Clamp linear velocity to the safe limit
        twist_msg.linear.x = max(min(twist_msg.linear.x, self.max_linear_velocity), -self.max_linear_velocity)

        # SOLUTION: Clamp angular velocity
        # ================================
        # Clamp angular velocity to the safe limit
        twist_msg.angular.z = max(min(twist_msg.angular.z, self.max_angular_velocity), -self.max_angular_velocity)

        # Implement safety checks (for linear velocity)
        if abs(twist_msg.linear.x) > self.max_linear_velocity:
            twist_msg.linear.x = 0.0
            self.get_logger().warn("Unsafe linear velocity detected! Stopping the rover.")

        # SOLUTION: Safety check for angular velocity
        # ================================
        # Implement safety check for angular velocity
        if abs(twist_msg.angular.z) > self.max_angular_velocity:
            twist_msg.angular.z = 0.0
            self.get_logger().warn("Unsafe angular velocity detected! Stopping the rover's rotation.")

        # Publish the velocity commands
        self.publisher.publish(twist_msg)
        
        # Log the predicted velocities (pre-clamping for linear and angular)
        self.get_logger().info(f'Safe velocities: linear x={twist_msg.linear.x}, angular z={twist_msg.angular.z}')


def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

