import rosbag2_py
import csv
import os
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from tqdm import tqdm  # Progress bar library

# Path to your ROS 2 bag file
BASE_DIR = os.path.dirname(__file__)
BAG_FILE_PATH = os.path.join(BASE_DIR, '../data/odom_velocity_rosbag')
OUTPUT_DIR = os.path.join(BASE_DIR, '../data')
CSV_FILE_PATH = os.path.join(OUTPUT_DIR, 'odom_cmdvel_data.csv')

def write_to_csv(csv_writer, odom_position_x, odom_position_y, odom_orientation_z, odom_orientation_w, linear_velocity, angular_velocity):
    csv_writer.writerow([odom_position_x, odom_position_y, odom_orientation_z, odom_orientation_w, linear_velocity, angular_velocity])

def get_total_message_count():
    """Quickly count the total number of messages in the bag file."""
    storage_options = rosbag2_py.StorageOptions(uri=BAG_FILE_PATH, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions('', '')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    
    message_count = 0
    while reader.has_next():
        reader.read_next()  # Just advance the reader to count the messages
        message_count += 1
    
    return message_count

def process_rosbag():
    # Create CSV file
    with open(CSV_FILE_PATH, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write headers for odometry and command velocity data
        csv_writer.writerow(['Odom_Position_X', 'Odom_Position_Y', 'Odom_Orientation_Z', 'Odom_Orientation_W', 'Linear_Velocity', 'Angular_Velocity'])

        storage_options = rosbag2_py.StorageOptions(uri=BAG_FILE_PATH, storage_id='sqlite3')
        converter_options = rosbag2_py.ConverterOptions('', '')

        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)

        topics_and_types = reader.get_all_topics_and_types()
        topic_type_map = {topic.name: get_message(topic.type) for topic in topics_and_types}

        # Initialize variables for odometry and velocity data
        odom_position_x = 0.0
        odom_position_y = 0.0
        odom_orientation_z = 0.0
        odom_orientation_w = 0.0
        linear_velocity = 0.0
        angular_velocity = 0.0

        # Get the total number of messages for the progress bar
        total_messages = get_total_message_count()

        # Use tqdm to display progress dynamically
        with tqdm(desc="Processing ROS bag data", unit="msg", total=total_messages) as pbar:
            while reader.has_next():
                (topic, data, t) = reader.read_next()
                msg_type = topic_type_map[topic]
                msg = deserialize_message(data, msg_type)

                if topic == '/odom':
                    # Extract odometry data from the Odometry message
                    odom_position_x = msg.pose.pose.position.x
                    odom_position_y = msg.pose.pose.position.y
                    odom_orientation_z = msg.pose.pose.orientation.z
                    odom_orientation_w = msg.pose.pose.orientation.w

                elif topic == '/cmd_vel':
                    # Extract velocity data from the Twist message
                    linear_velocity = msg.linear.x
                    angular_velocity = msg.angular.z

                # Write odometry and velocity data to CSV
                write_to_csv(csv_writer, odom_position_x, odom_position_y, odom_orientation_z, odom_orientation_w, linear_velocity, angular_velocity)

                # Update the progress bar for every message
                pbar.update(1)

if __name__ == '__main__':
    print("***************We need to unpack a lot of data from the rosbag, this process takes some time.********************")
    process_rosbag()
    print(f'Data from {BAG_FILE_PATH} has been written to {CSV_FILE_PATH}')