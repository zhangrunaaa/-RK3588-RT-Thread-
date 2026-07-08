from setuptools import setup
import os

package_name = 'autonomous_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         [os.path.join('launch', 'autonomous_navigation.launch.py')]),
        (os.path.join('share', package_name, 'config'),
         [os.path.join('config', 'autonomous_navigation.yaml')]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='Outdoor autonomous navigation (RTK-GPS + EKF + AMap + PD + DWA)',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'autonomous_navigation_node = autonomous_navigation.autonomous_navigation_node:main',
        ],
    },
)
