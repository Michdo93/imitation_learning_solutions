from setuptools import find_packages, setup

package_name = 'capstone_project'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': ["lidar_perception_server = capstone_project.lidar_perception:main",
                            "lidar_perception_subscriber = capstone_project.lidar_llm_navigator:main",
                            "leader_commander = capstone_project.leader_node:main",
                            "follower = capstone_project.follower:main",
                            "goal_llm_navigator = capstone_project.llm_go_to_goal:main"
        ],
    },
)
