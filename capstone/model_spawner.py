import rclpy
from rclpy.node import Node
from gazebo_msgs.srv import SpawnEntity
import os
import time

class ModelSpawner(Node):
    def __init__(self):
        super().__init__('model_spawner')
        
        # Wait for the spawn_entity service to be available
        self.cli = self.create_client(SpawnEntity, '/spawn_entity')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for spawn_entity service...')
        
        # Define the model names and their spawn positions
        self.models = ['astronaut', 'alien1', 'astronaut_pro']
        self.spawn_positions = [(4.0, 0.0, 0.1), (4.0, 3.0, 0.1), (5.0, -3.0, 0.1)]
        
        # Call the spawning function for each model
        for model, position in zip(self.models, self.spawn_positions):
            self.spawn_model(model, position)
            time.sleep(1)  # Give time for each model to spawn sequentially

    def spawn_model(self, model_name, position):
        # Construct the full path to the model's SDF file
        model_path = os.path.join(
            '/home/simulations/ros2_sims_ws/src/leo_rover_simulation/leo_description/models',
            model_name,
            'model.sdf'
        )

        if not os.path.exists(model_path):
            self.get_logger().error(f'Model file {model_path} does not exist.')
            return

        # Prepare the request
        req = SpawnEntity.Request()
        req.name = model_name
        req.xml = open(model_path, 'r').read()
        req.robot_namespace = model_name
        req.initial_pose.position.x = position[0]
        req.initial_pose.position.y = position[1]
        req.initial_pose.position.z = position[2]

        # Send the request and wait for result
        future = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        if future.result() is not None:
            self.get_logger().info(f'Successfully spawned {model_name} at {position}.')
        else:
            self.get_logger().error(f'Failed to spawn {model_name}.')

def main(args=None):
    rclpy.init(args=args)
    model_spawner = ModelSpawner()
    rclpy.spin(model_spawner)
    model_spawner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()