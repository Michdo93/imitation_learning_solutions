import rclpy
import os
import sys
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import numpy as np
import torch
from torchvision import transforms
from PIL import Image as PILImage
from torch.nn.functional import cosine_similarity

current_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(current_dir)

from model import DiffusionModelWithGoal

class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('exercise2_solution_node')

        # Set the fixed goal position (x, y) in the global frame
        self.goal_position = (-0.4896507856959651, -4.297820368929337)  # Example goal coordinates
        self.cosine_threshold = 0.9  # Cosine similarity threshold to stop

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Image transformation for current and goal images
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        # Load the fixed goal image from file
        BASE_DIR = os.path.dirname(os.path.realpath(__file__))
        WORKSPACE_FOLDER = os.path.abspath(os.path.join(BASE_DIR, '../../../../../..'))
        goal_image_path = os.path.join(WORKSPACE_FOLDER, 'src', 'diffusion', 'goal', 'goal_image.png')
        self.goal_image = self.load_and_preprocess_goal_image(goal_image_path)

        # Subscribe to current image topic
        self.current_image_subscription = self.create_subscription(
            Image,
            '/leo/camera/image_raw',
            self.current_image_callback,
            10
        )

        # Subscribe to odometry to get the robot's current position and orientation
        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        # Publisher for /cmd_vel topic
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)

        # Load the diffusion model
        self.model = DiffusionModelWithGoal()
        MODEL_FILE_PATH = os.path.join(WORKSPACE_FOLDER, 'src', 'diffusion', 'model', 'diffusion_model_weights1.pth')
        self.model.load_state_dict(torch.load(MODEL_FILE_PATH))
        self.model.eval()

        self.model.to(self.device)

        # Initialize robot's current position and yaw (angle)
        self.current_position = None
        self.current_yaw = None

    def load_and_preprocess_goal_image(self, image_path):
        goal_image = PILImage.open(image_path).convert('RGB')
        goal_image = self.transform(goal_image)
        return goal_image.unsqueeze(0).to(self.device)

    def current_image_callback(self, msg):
        current_image = self.convert_ros_image_to_tensor(msg)
        self.infer_and_publish(current_image)

    def odom_callback(self, msg):
        self.current_position = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        orientation_q = msg.pose.pose.orientation
        self.current_yaw = self.quaternion_to_euler_yaw(orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w)

    def convert_ros_image_to_tensor(self, msg):
        image_data = np.frombuffer(msg.data, dtype=np.uint8)
        height = msg.height
        width = msg.width
        channels = 3
        image = image_data.reshape((height, width, channels))
        image_pil = PILImage.fromarray(image)
        image_tensor = self.transform(image_pil)
        return image_tensor.unsqueeze(0).to(self.device)

    def infer_and_publish(self, current_image):
        if self.current_position is None or self.current_yaw is None:
            return

        # Calculate cosine similarity between current and goal image encodings
        with torch.no_grad():
            current_encoding = self.model.encoder(current_image)
            goal_encoding = self.model.encoder(self.goal_image)
            feature_cosine_similarity = cosine_similarity(current_encoding, goal_encoding).mean().item()

        self.get_logger().info(f"Cosine Similarity: {feature_cosine_similarity:.4f}")

        # Check if cosine similarity exceeds the threshold
        if feature_cosine_similarity >= self.cosine_threshold:
            # Publish a stop command
            twist_msg = Twist()
            twist_msg.linear.x = 0.0
            twist_msg.angular.z = 0.0
            self.publisher.publish(twist_msg)

            self.get_logger().info(f'Goal reached with cosine similarity {feature_cosine_similarity:.4f}: stopping robot.')

            # Shut down the node and stop the robot
            self.get_logger().info('Shutting down the node...')
            rclpy.shutdown()
            return

        # Use robot's position and yaw to navigate
        goal_x, goal_y = self.goal_position
        current_x, current_y = self.current_position
        direction_to_goal = np.arctan2(goal_y - current_x, goal_x - current_y)
        yaw_error = direction_to_goal - self.current_yaw
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        angular_threshold = 0.1

        if abs(yaw_error) > angular_threshold:
            twist_msg = Twist()
            twist_msg.linear.x = 0.0
            twist_msg.angular.z = 0.5 * yaw_error
            self.publisher.publish(twist_msg)
            self.get_logger().info(f'Yaw error: {yaw_error}, turning...')
            return

        with torch.no_grad():
            predicted_action = self.model(current_image, self.goal_image)
            predicted_velocities = predicted_action.cpu().numpy()

        twist_msg = Twist()
        twist_msg.linear.x = float(predicted_velocities[0, 0])
        twist_msg.angular.z = float(predicted_velocities[0, 1])
        self.publisher.publish(twist_msg)

        self.get_logger().info(f'Predicted velocities: linear x={twist_msg.linear.x}, angular z={twist_msg.angular.z}')

    def quaternion_to_euler_yaw(self, x, y, z, w):
        t3 = 2.0 * (w * z + x * y)
        t4 = 1.0 - 2.0 * (y * y + z * z)
        yaw = np.arctan2(t3, t4)
        return yaw

def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()