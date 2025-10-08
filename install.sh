#!/bin/bash

# 3D高斯散射Web应用 - 自动安装脚本
# 支持Ubuntu/Debian、CentOS/RHEL、macOS系统
# 自动安装所有依赖包和大模型

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "${PURPLE}[STEP]${NC} $1"
}

# 检测操作系统
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if [ -f /etc/debian_version ]; then
            OS="debian"
            log_info "检测到 Debian/Ubuntu 系统"
        elif [ -f /etc/redhat-release ]; then
            OS="redhat"
            log_info "检测到 CentOS/RHEL 系统"
        else
            OS="linux"
            log_info "检测到 Linux 系统"
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
        log_info "检测到 macOS 系统"
    else
        OS="unknown"
        log_warning "未知操作系统: $OSTYPE"
    fi
}

# 检查命令是否存在
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# 安装系统依赖
install_system_dependencies() {
    log_step "安装系统依赖..."
    
    case $OS in
        "debian")
            sudo apt-get update
            sudo apt-get install -y \
                python3 python3-pip python3-venv python3-dev \
                build-essential cmake git wget curl \
                libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 \
                libxrender-dev libgomp1 libgcc-s1 \
                libjpeg-dev libpng-dev libtiff-dev \
                libavcodec-dev libavformat-dev libswscale-dev \
                libgtk-3-dev libcanberra-gtk-module \
                ffmpeg libffi-dev libssl-dev
            ;;
        "redhat")
            sudo yum update -y
            sudo yum groupinstall -y "Development Tools"
            sudo yum install -y \
                python3 python3-pip python3-devel \
                cmake git wget curl \
                mesa-libGL mesa-libGL-devel \
                libjpeg-turbo-devel libpng-devel libtiff-devel \
                ffmpeg ffmpeg-devel \
                openssl-devel libffi-devel
            ;;
        "macos")
            if ! command_exists brew; then
                log_info "安装 Homebrew..."
                /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
            fi
            brew update
            brew install python3 cmake git wget curl ffmpeg
            ;;
        *)
            log_warning "未知系统，跳过系统依赖安装"
            ;;
    esac
    
    log_success "系统依赖安装完成"
}

# 检查Python版本
check_python() {
    log_step "检查Python环境..."
    
    if command_exists python3; then
        PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        log_info "Python版本: $PYTHON_VERSION"
        
        # 检查Python版本是否 >= 3.8
        if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
            log_success "Python版本满足要求 (>= 3.8)"
        else
            log_error "Python版本过低，需要 >= 3.8"
            exit 1
        fi
    else
        log_error "未找到Python3，请先安装Python"
        exit 1
    fi
}

# 创建虚拟环境
create_virtual_env() {
    log_step "创建Python虚拟环境..."
    
    if [ ! -d "venv" ]; then
        python3 -m venv venv
        log_success "虚拟环境创建成功"
    else
        log_info "虚拟环境已存在"
    fi
    
    # 激活虚拟环境
    source venv/bin/activate
    log_info "虚拟环境已激活"
    
    # 升级pip
    pip install --upgrade pip setuptools wheel
    log_success "pip已升级到最新版本"
}

# 安装PyTorch (根据系统自动选择CUDA版本)
install_pytorch() {
    log_step "安装PyTorch..."
    
    # 检测CUDA
    if command_exists nvidia-smi; then
        CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1,2)
        log_info "检测到CUDA版本: $CUDA_VERSION"
        
        if [[ "$CUDA_VERSION" == "12."* ]]; then
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        elif [[ "$CUDA_VERSION" == "11."* ]]; then
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        else
            log_warning "CUDA版本不支持，安装CPU版本"
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        fi
    else
        log_info "未检测到CUDA，安装CPU版本"
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
    
    log_success "PyTorch安装完成"
}

# 安装项目依赖
install_dependencies() {
    log_step "安装项目依赖..."
    
    # 安装基础依赖
    pip install -r requirements.txt
    
    log_success "项目依赖安装完成"
}

# 下载预训练模型
download_models() {
    log_step "下载预训练模型..."
    
    # 创建模型目录
    mkdir -p models
    
    # 下载Real-ESRGAN模型
    if [ ! -f "models/RealESRGAN_x4plus.pth" ]; then
        log_info "下载Real-ESRGAN x4 模型..."
        wget -O models/RealESRGAN_x4plus.pth \
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    fi
    
    if [ ! -f "models/RealESRGAN_x2plus.pth" ]; then
        log_info "下载Real-ESRGAN x2 模型..."
        wget -O models/RealESRGAN_x2plus.pth \
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
    fi
    
    # 下载EDSR模型
    if [ ! -f "models/EDSR_x4.pth" ]; then
        log_info "下载EDSR x4 模型..."
        wget -O models/EDSR_x4.pth \
            "https://github.com/sanghyun-son/EDSR-PyTorch/releases/download/v1.0.0/edsr_x4-4f62e9ef.pt"
    fi
    
    log_success "预训练模型下载完成"
}

# 验证安装
verify_installation() {
    log_step "验证安装..."
    
    # 测试Python导入
    python3 -c "
import torch
import torchvision
import numpy as np
import cv2
import open3d as o3d
from PIL import Image
import starlette
import uvicorn
print('✅ 所有核心依赖导入成功')
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA设备数量: {torch.cuda.device_count()}')
    print(f'当前CUDA设备: {torch.cuda.get_device_name(0)}')
"
    
    log_success "安装验证完成"
}

# 创建启动脚本
create_launch_script() {
    log_step "创建启动脚本..."
    
    cat > start_server.sh << 'EOF'
#!/bin/bash

# 3D高斯散射Web应用启动脚本

# 激活虚拟环境
source venv/bin/activate

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export XDG_RUNTIME_DIR=/tmp
export DISPLAY=:0

# 启动应用
echo "🚀 启动3D高斯散射Web应用..."
echo "🌐 访问地址: http://localhost:6006"
echo "📊 按 Ctrl+C 停止服务器"

python3 app.py
EOF
    
    chmod +x start_server.sh
    log_success "启动脚本创建完成: start_server.sh"
}

# 主函数
main() {
    echo -e "${CYAN}"
    echo "=================================================="
    echo "  3D高斯散射Web应用 - 自动安装脚本"
    echo "  版本: 1.0.0"
    echo "  作者: 田飞 & Claude 3.5 Sonnet"
    echo "=================================================="
    echo -e "${NC}"
    
    # 检查是否在项目目录
    if [ ! -f "requirements.txt" ] || [ ! -f "app.py" ]; then
        log_error "请在项目根目录运行此脚本"
        exit 1
    fi
    
    # 检测操作系统
    detect_os
    
    # 安装步骤
    install_system_dependencies
    check_python
    create_virtual_env
    install_pytorch
    install_dependencies
    download_models
    verify_installation
    create_launch_script
    
    echo -e "${GREEN}"
    echo "=================================================="
    echo "  🎉 安装完成！"
    echo "=================================================="
    echo -e "${NC}"
    echo "启动应用:"
    echo "  ./start_server.sh"
    echo ""
    echo "或者手动启动:"
    echo "  source venv/bin/activate"
    echo "  python3 app.py"
    echo ""
    echo "访问地址: http://localhost:6006"
    echo ""
    echo "如有问题，请检查日志或联系开发者。"
}

# 运行主函数
main "$@"