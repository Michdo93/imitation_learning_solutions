import rclpy
import os
import sys
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist
import numpy as np
import torch
import cv2

# Add the directory containing vit_navigation_model.py to the system path
current_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(current_dir)

from vit_navigation_model import ViTNavigationModel  # Import the ViT-based model


class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('exercise_2')

        # Camera image subscription
        self.subscription = self.create_subscription(
            Image,
            '/leo/camera/image_raw',
            self.listener_callback,
            10
        )

        # Lidar subscription for obstacle detection
        self.lidar_subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            10
        )

        # Load Vision Transformer-based navigation model
        self.model = ViTNavigationModel()
        self._load_model()

        # Publish velocities to /cmd_vel topic
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)

        # Heuristic data
        self.closest_obstacle_distance = float('inf')  # Initialize with a large value
        self.obstacle_threshold = 1.0  # Threshold distance (in meters) to avoid obstacles

    def _load_model(self):
        """Load the trained model weights."""
        base_dir = os.path.dirname(os.path.realpath(__file__))
        workspace_folder = os.path.abspath(os.path.join(base_dir, '../../../../../..'))
        model_file_path = os.path.join(
            workspace_folder,
            'src',
            'visual_nav',
            'visual_nav',
            'models',
            'vit_navigation_model.pth'
        )
        # Set the device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load the model state dict with map_location for CPU compatibility
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.model.eval()
        self.model.to(self.device)

    def listener_callback(self, msg):
        """Process incoming images, make predictions, and publish velocities."""
        # Convert ROS Image to NumPy array
        image_data = np.frombuffer(msg.data, dtype=np.uint8)
        image = image_data.reshape((msg.height, msg.width, 3))  # Assuming RGB

        # Preprocess image
        image_tensor = self._preprocess_image(image)

        # Predict velocities
        predicted_velocities = self._predict(image_tensor)

        # Apply obstacle avoidance heuristic
        predicted_velocities = self._apply_obstacle_avoidance(predicted_velocities)

        # Publish Twist message
        self._publish_velocity(predicted_velocities)

    def lidar_callback(self, msg):
        """Process Lidar data and find the closest obstacle."""
        self.closest_obstacle_distance = min(msg.ranges)  # Update closest obstacle distance
        self.get_logger().info(f'Closest obstacle distance: {self.closest_obstacle_distance:.2f} meters')

    def _preprocess_image(self, image):
        """Convert image to PyTorch tensor and preprocess."""
        # Resizing image to 224x224 for Vision Transformer
        image = cv2.resize(image, (224, 224))  # Assuming OpenCV is available
        image = np.transpose(image, (2, 0, 1))  # Change shape to (C, H, W)
        image = torch.tensor(image, dtype=torch.float32)

        # Normalize manually
        mean = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)
        image = (image / 255.0 - mean) / std

        return image.unsqueeze(0).to(self.device)  # Add batch dimension and move to device

    def _predict(self, image_tensor):
        """Run the image through the model to predict velocities."""
        with torch.no_grad():
            output = self.model(image_tensor)
        return output.cpu().numpy()

    def _apply_obstacle_avoidance(self, predicted_velocities):
        """Modify predicted velocities to avoid obstacles."""
        linear_velocity = predicted_velocities[0, 0]
        angular_velocity = predicted_velocities[0, 1]

        return np.array([[linear_velocity, angular_velocity]])

    def _publish_velocity(self, predicted_velocities):
        """Publish the predicted velocities as a Twist message."""
        twist_msg = Twist()
        twist_msg.linear.x = float(predicted_velocities[0, 0])
        twist_msg.angular.z = float(predicted_velocities[0, 1])
        self.publisher.publish(twist_msg)

        # Log predictions
        self.get_logger().info(
            f'Published velocities: linear x={twist_msg.linear.x}, angular z={twist_msg.angular.z}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
