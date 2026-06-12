from setuptools import find_packages, setup
import os
from glob import glob


package_name = 'puzzlebot_line_ai'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ares',
    maintainer_email='A01751729@tec.mx',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            "line_detect=puzzlebot_line_ai.line_detection:main",
            "zebra_detect=puzzlebot_line_ai.zebra_detection:main",
            "yolo_iden=puzzlebot_line_ai.ai_inference:main",
            "follower_logic=puzzlebot_line_ai.follower_logic:main",
        ],
    },
)
