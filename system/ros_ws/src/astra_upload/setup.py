from setuptools import setup

package_name = 'astra_upload'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (f'share/{package_name}/launch', ['launch/upload.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rock',
    maintainer_email='rock@example.com',
    description='Orbbec Astra Pro 相机帧上传 ROS 2 节点',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'upload_node = astra_upload.upload_node:main',
        ],
    },
)
