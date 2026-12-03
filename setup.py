from setuptools import find_packages, setup

package_name = 'projeto'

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
    maintainer='borg',
    maintainer_email='bernardossa@al.insper.edu.br',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'amcl = projeto.amcl:main',
            'explorar = projeto.explorar:main',
            'pegar = projeto.pegar:main',
            'projeto = projeto.projeto:main',
            'garra = projeto.garra:main',
        ],
    },
)
