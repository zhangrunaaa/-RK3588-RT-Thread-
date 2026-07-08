from setuptools import setup
from glob import glob
import os

package_name = 'garbage_collection'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='Garbage recognition and autonomous collection subsystem',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'garbage_collection_node = garbage_collection.garbage_collection_node:main',
            'yolo_detector = garbage_collection.yolo_detector:main',
            'arm_controller = garbage_collection.arm_controller:main',
        ],
    },
)
