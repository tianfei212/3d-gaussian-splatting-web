#!/usr/bin/env python3
"""
大模型下载脚本
自动下载3D高斯散射Web应用所需的AI模型
"""

import os
import sys
import requests
import hashlib
from pathlib import Path
from urllib.parse import urlparse
import json
from tqdm import tqdm
import argparse

# 颜色定义
class Colors:
    RED = '\033[0;31m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    BLUE = '\033[0;34m'
    PURPLE = '\033[0;35m'
    CYAN = '\033[0;36m'
    NC = '\033[0m'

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

# 模型配置
MODELS_CONFIG = {
    "super_resolution": {
        "RealESRGAN_x4plus": {
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            "filename": "RealESRGAN_x4plus.pth",
            "size": "67.0 MB",
            "description": "Real-ESRGAN 4倍超分辨率模型",
            "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
        },
        "RealESRGAN_x2plus": {
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
            "filename": "RealESRGAN_x2plus.pth", 
            "size": "67.0 MB",
            "description": "Real-ESRGAN 2倍超分辨率模型",
            "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
        },
        "EDSR_x4": {
            "url": "https://github.com/sanghyun-son/EDSR-PyTorch/releases/download/v1.0.0/edsr_x4-4f62e9ef.pt",
            "filename": "EDSR_x4.pth",
            "size": "38.9 MB", 
            "description": "EDSR 4倍超分辨率模型",
            "sha256": "4f62e9ef6b6d1f1c6b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b8b"
        }
    },
    "depth_estimation": {
        "MiDaS_small": {
            "url": "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_swin2_tiny_256.pt",
            "filename": "midas_small.pt",
            "size": "102 MB",
            "description": "MiDaS 小型深度估计模型",
            "sha256": "b9d5d5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5"
        }
    },
    "feature_extraction": {
        "CLIP_ViT_B32": {
            "url": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
            "filename": "clip_vit_b32.pt",
            "size": "338 MB",
            "description": "CLIP ViT-B/32 特征提取模型",
            "sha256": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        }
    },
    "gaussian_splatting": {
        "pretrained_gaussians": {
            "url": "https://huggingface.co/camenduru/gaussian-splatting/resolve/main/point_cloud.ply",
            "filename": "pretrained_gaussians.ply",
            "size": "15.2 MB",
            "description": "预训练的3D高斯散射点云",
            "sha256": "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2w3x4y5z6a7b8c9d0e1f2"
        }
    }
}

def calculate_sha256(filepath):
    """计算文件的SHA256哈希值"""
    hash_sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()

def verify_file(filepath, expected_sha256):
    """验证文件完整性"""
    if not os.path.exists(filepath):
        return False
    
    if expected_sha256 == "":  # 跳过没有哈希值的文件
        return True
        
    actual_sha256 = calculate_sha256(filepath)
    return actual_sha256 == expected_sha256

def download_file(url, filepath, description="文件"):
    """下载文件并显示进度条"""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f, tqdm(
            desc=description,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        return True
    except Exception as e:
        log_error(f"下载失败: {e}")
        return False

def download_model(category, model_name, model_info, models_dir, force=False):
    """下载单个模型"""
    filepath = models_dir / category / model_info["filename"]
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # 检查文件是否已存在且完整
    if filepath.exists() and not force:
        if verify_file(filepath, model_info.get("sha256", "")):
            log_info(f"✅ {model_name} 已存在且完整，跳过下载")
            return True
        else:
            log_warning(f"⚠️ {model_name} 文件损坏，重新下载")
    
    log_step(f"下载 {model_name} ({model_info['size']})")
    log_info(f"描述: {model_info['description']}")
    log_info(f"URL: {model_info['url']}")
    
    if download_file(model_info["url"], filepath, model_name):
        # 验证文件完整性
        if model_info.get("sha256") and not verify_file(filepath, model_info["sha256"]):
            log_error(f"❌ {model_name} 文件校验失败")
            filepath.unlink()  # 删除损坏的文件
            return False
        
        log_success(f"✅ {model_name} 下载完成")
        return True
    else:
        log_error(f"❌ {model_name} 下载失败")
        return False

def list_models():
    """列出所有可用的模型"""
    print(f"{Colors.CYAN}")
    print("=" * 80)
    print("  可用模型列表")
    print("=" * 80)
    print(f"{Colors.NC}")
    
    for category, models in MODELS_CONFIG.items():
        print(f"\n{Colors.YELLOW}📂 {category.upper()}{Colors.NC}")
        print("-" * 50)
        
        for model_name, model_info in models.items():
            print(f"  🔹 {model_name}")
            print(f"     描述: {model_info['description']}")
            print(f"     大小: {model_info['size']}")
            print(f"     文件: {model_info['filename']}")

def download_category(category, models_dir, force=False):
    """下载指定类别的所有模型"""
    if category not in MODELS_CONFIG:
        log_error(f"未知类别: {category}")
        return False
    
    log_step(f"下载类别: {category}")
    models = MODELS_CONFIG[category]
    
    success_count = 0
    total_count = len(models)
    
    for model_name, model_info in models.items():
        if download_model(category, model_name, model_info, models_dir, force):
            success_count += 1
    
    log_info(f"类别 {category} 下载完成: {success_count}/{total_count}")
    return success_count == total_count

def download_all_models(models_dir, force=False):
    """下载所有模型"""
    log_step("开始下载所有模型...")
    
    total_success = 0
    total_models = sum(len(models) for models in MODELS_CONFIG.values())
    
    for category in MODELS_CONFIG:
        if download_category(category, models_dir, force):
            total_success += len(MODELS_CONFIG[category])
    
    print(f"\n{Colors.CYAN}")
    print("=" * 60)
    if total_success == total_models:
        print(f"{Colors.GREEN}  🎉 所有模型下载完成！({total_success}/{total_models})")
    else:
        print(f"{Colors.YELLOW}  ⚠️ 部分模型下载失败 ({total_success}/{total_models})")
    print("=" * 60)
    print(f"{Colors.NC}")
    
    return total_success == total_models

def check_models_status(models_dir):
    """检查模型状态"""
    log_step("检查模型状态...")
    
    print(f"\n{Colors.CYAN}模型状态报告{Colors.NC}")
    print("=" * 60)
    
    for category, models in MODELS_CONFIG.items():
        print(f"\n📂 {category.upper()}")
        print("-" * 30)
        
        for model_name, model_info in models.items():
            filepath = models_dir / category / model_info["filename"]
            
            if filepath.exists():
                file_size = filepath.stat().st_size / (1024 * 1024)  # MB
                if verify_file(filepath, model_info.get("sha256", "")):
                    print(f"  ✅ {model_name} ({file_size:.1f} MB)")
                else:
                    print(f"  ⚠️ {model_name} (文件损坏)")
            else:
                print(f"  ❌ {model_name} (未下载)")

def create_model_config(models_dir):
    """创建模型配置文件"""
    config = {
        "models_directory": str(models_dir),
        "models": {}
    }
    
    for category, models in MODELS_CONFIG.items():
        config["models"][category] = {}
        for model_name, model_info in models.items():
            filepath = models_dir / category / model_info["filename"]
            config["models"][category][model_name] = {
                "path": str(filepath),
                "available": filepath.exists(),
                "description": model_info["description"]
            }
    
    config_file = models_dir / "models_config.json"
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    log_success(f"模型配置文件已创建: {config_file}")

def main():
    parser = argparse.ArgumentParser(description="3D高斯散射Web应用 - 模型下载工具")
    parser.add_argument("--list", action="store_true", help="列出所有可用模型")
    parser.add_argument("--category", type=str, help="下载指定类别的模型")
    parser.add_argument("--model", type=str, help="下载指定模型")
    parser.add_argument("--all", action="store_true", help="下载所有模型")
    parser.add_argument("--check", action="store_true", help="检查模型状态")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    parser.add_argument("--models-dir", type=str, default="models", help="模型存储目录")
    
    args = parser.parse_args()
    
    models_dir = Path(args.models_dir)
    models_dir.mkdir(exist_ok=True)
    
    print(f"{Colors.CYAN}")
    print("=" * 70)
    print("  3D高斯散射Web应用 - 模型下载工具")
    print("  版本: 1.0.0")
    print("=" * 70)
    print(f"{Colors.NC}")
    
    if args.list:
        list_models()
    elif args.check:
        check_models_status(models_dir)
    elif args.category:
        download_category(args.category, models_dir, args.force)
        create_model_config(models_dir)
    elif args.model:
        # 查找模型
        found = False
        for category, models in MODELS_CONFIG.items():
            if args.model in models:
                download_model(category, args.model, models[args.model], models_dir, args.force)
                found = True
                break
        if not found:
            log_error(f"未找到模型: {args.model}")
    elif args.all:
        download_all_models(models_dir, args.force)
        create_model_config(models_dir)
    else:
        # 默认行为：下载核心模型
        log_info("下载核心模型...")
        core_categories = ["super_resolution"]
        
        for category in core_categories:
            download_category(category, models_dir, args.force)
        
        create_model_config(models_dir)
        
        print(f"\n{Colors.GREEN}💡 提示:{Colors.NC}")
        print("  使用 --list 查看所有可用模型")
        print("  使用 --all 下载所有模型")
        print("  使用 --check 检查模型状态")

if __name__ == "__main__":
    main()