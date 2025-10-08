#!/usr/bin/env python3
"""
Python环境检查和依赖安装脚本
用于验证和设置3D高斯散射Web应用的Python环境
"""

import sys
import subprocess
import importlib
import platform
import os
from pathlib import Path

# 颜色定义
class Colors:
    RED = '\033[0;31m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    BLUE = '\033[0;34m'
    PURPLE = '\033[0;35m'
    CYAN = '\033[0;36m'
    NC = '\033[0m'  # No Color

def log_info(message):
    print(f"{Colors.BLUE}[INFO]{Colors.NC} {message}")

def log_success(message):
    print(f"{Colors.GREEN}[SUCCESS]{Colors.NC} {message}")

def log_warning(message):
    print(f"{Colors.YELLOW}[WARNING]{Colors.NC} {message}")

def log_error(message):
    print(f"{Colors.RED}[ERROR]{Colors.NC} {message}")

def log_step(message):
    print(f"{Colors.PURPLE}[STEP]{Colors.NC} {message}")

def check_python_version():
    """检查Python版本"""
    log_step("检查Python版本...")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    log_info(f"当前Python版本: {version_str}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        log_error("Python版本过低，需要Python 3.8或更高版本")
        return False
    
    log_success("Python版本满足要求")
    return True

def check_pip():
    """检查pip是否可用"""
    log_step("检查pip...")
    
    try:
        import pip
        log_success("pip可用")
        return True
    except ImportError:
        log_error("pip未安装")
        return False

def install_package(package_name, import_name=None):
    """安装Python包"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        log_info(f"✅ {package_name} 已安装")
        return True
    except ImportError:
        log_info(f"📦 安装 {package_name}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
            log_success(f"{package_name} 安装成功")
            return True
        except subprocess.CalledProcessError:
            log_error(f"{package_name} 安装失败")
            return False

def check_system_info():
    """检查系统信息"""
    log_step("检查系统信息...")
    
    log_info(f"操作系统: {platform.system()} {platform.release()}")
    log_info(f"架构: {platform.machine()}")
    log_info(f"处理器: {platform.processor()}")
    
    # 检查CUDA
    try:
        import torch
        if torch.cuda.is_available():
            log_success(f"CUDA可用: {torch.cuda.get_device_name(0)}")
            log_info(f"CUDA版本: {torch.version.cuda}")
            log_info(f"GPU数量: {torch.cuda.device_count()}")
        else:
            log_warning("CUDA不可用，将使用CPU")
    except ImportError:
        log_warning("PyTorch未安装，无法检查CUDA")

def check_core_dependencies():
    """检查核心依赖"""
    log_step("检查核心依赖...")
    
    core_packages = [
        ("numpy", "numpy"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("opencv-python", "cv2"),
        ("pillow", "PIL"),
        ("open3d", "open3d"),
        ("starlette", "starlette"),
        ("uvicorn", "uvicorn"),
        ("jinja2", "jinja2"),
        ("matplotlib", "matplotlib"),
        ("scipy", "scipy"),
        ("scikit-image", "skimage"),
        ("trimesh", "trimesh"),
        ("tqdm", "tqdm"),
        ("aiofiles", "aiofiles"),
    ]
    
    failed_packages = []
    
    for package_name, import_name in core_packages:
        if not install_package(package_name, import_name):
            failed_packages.append(package_name)
    
    if failed_packages:
        log_error(f"以下包安装失败: {', '.join(failed_packages)}")
        return False
    
    log_success("所有核心依赖检查完成")
    return True

def check_ai_dependencies():
    """检查AI和深度学习依赖"""
    log_step("检查AI和深度学习依赖...")
    
    ai_packages = [
        ("transformers", "transformers"),
        ("timm", "timm"),
        ("diffusers", "diffusers"),
        ("basicsr", "basicsr"),
        ("realesrgan", "realesrgan"),
        ("albumentations", "albumentations"),
        ("kornia", "kornia"),
        ("einops", "einops"),
    ]
    
    optional_packages = []
    
    for package_name, import_name in ai_packages:
        try:
            if not install_package(package_name, import_name):
                optional_packages.append(package_name)
        except Exception as e:
            log_warning(f"可选包 {package_name} 安装失败: {e}")
            optional_packages.append(package_name)
    
    if optional_packages:
        log_warning(f"以下可选包未安装: {', '.join(optional_packages)}")
        log_info("这些包是可选的，不影响基本功能")
    
    log_success("AI依赖检查完成")
    return True

def test_imports():
    """测试关键模块导入"""
    log_step("测试关键模块导入...")
    
    test_modules = [
        "torch",
        "torchvision", 
        "numpy",
        "cv2",
        "PIL",
        "open3d",
        "starlette",
        "uvicorn",
        "matplotlib",
        "scipy",
    ]
    
    failed_imports = []
    
    for module in test_modules:
        try:
            importlib.import_module(module)
            log_info(f"✅ {module}")
        except ImportError as e:
            log_error(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        log_error(f"以下模块导入失败: {', '.join(failed_imports)}")
        return False
    
    log_success("所有关键模块导入成功")
    return True

def create_test_script():
    """创建测试脚本"""
    log_step("创建测试脚本...")
    
    test_script = """#!/usr/bin/env python3
# 3D高斯散射Web应用 - 功能测试脚本

import torch
import numpy as np
import cv2
from PIL import Image
import open3d as o3d

def test_torch():
    print("🔥 测试PyTorch...")
    x = torch.randn(3, 3)
    print(f"   张量创建: {x.shape}")
    print(f"   CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        x_gpu = x.cuda()
        print(f"   GPU张量: {x_gpu.device}")
    print("   ✅ PyTorch测试通过")

def test_opencv():
    print("📷 测试OpenCV...")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"   图像处理: {gray.shape}")
    print("   ✅ OpenCV测试通过")

def test_open3d():
    print("🎯 测试Open3D...")
    pcd = o3d.geometry.PointCloud()
    points = np.random.randn(100, 3)
    pcd.points = o3d.utility.Vector3dVector(points)
    print(f"   点云创建: {len(pcd.points)} 个点")
    print("   ✅ Open3D测试通过")

def main():
    print("🧪 开始功能测试...")
    test_torch()
    test_opencv()
    test_open3d()
    print("🎉 所有测试通过！")

if __name__ == "__main__":
    main()
"""
    
    with open("test_functionality.py", "w", encoding="utf-8") as f:
        f.write(test_script)
    
    os.chmod("test_functionality.py", 0o755)
    log_success("测试脚本创建完成: test_functionality.py")

def main():
    """主函数"""
    print(f"{Colors.CYAN}")
    print("=" * 60)
    print("  3D高斯散射Web应用 - Python环境检查")
    print("  版本: 1.0.0")
    print("=" * 60)
    print(f"{Colors.NC}")
    
    # 检查步骤
    checks = [
        check_python_version,
        check_pip,
        check_system_info,
        check_core_dependencies,
        check_ai_dependencies,
        test_imports,
        create_test_script,
    ]
    
    failed_checks = []
    
    for check in checks:
        try:
            if not check():
                failed_checks.append(check.__name__)
        except Exception as e:
            log_error(f"检查 {check.__name__} 时出错: {e}")
            failed_checks.append(check.__name__)
    
    print(f"{Colors.CYAN}")
    print("=" * 60)
    if failed_checks:
        print(f"{Colors.RED}  ❌ 环境检查完成，有 {len(failed_checks)} 项失败")
        print(f"  失败项目: {', '.join(failed_checks)}")
    else:
        print(f"{Colors.GREEN}  ✅ 环境检查完成，所有项目通过！")
    print("=" * 60)
    print(f"{Colors.NC}")
    
    if not failed_checks:
        print("🚀 环境准备就绪，可以运行应用！")
        print("运行测试: python3 test_functionality.py")
        print("启动应用: python3 app.py")
    
    return len(failed_checks) == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)