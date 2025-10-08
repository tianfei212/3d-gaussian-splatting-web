@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM 3D高斯散射Web应用 - Windows自动安装脚本
REM 支持Windows 10/11系统
REM 自动安装所有依赖包和大模型

echo.
echo ================================================================
echo   3D高斯散射Web应用 - Windows自动安装脚本
echo   版本: 1.0.0
echo   作者: 田飞 ^& Claude 3.5 Sonnet
echo ================================================================
echo.

REM 检查管理员权限
net session >nul 2>&1
if %errorLevel% == 0 (
    echo [INFO] 检测到管理员权限
) else (
    echo [WARNING] 建议以管理员身份运行此脚本
)

REM 检查是否在项目目录
if not exist "requirements.txt" (
    echo [ERROR] 未找到 requirements.txt，请在项目根目录运行此脚本
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] 未找到 app.py，请在项目根目录运行此脚本
    pause
    exit /b 1
)

echo [STEP] 检查Python环境...

REM 检查Python是否安装
python --version >nul 2>&1
if %errorLevel% neq 0 (
    echo [ERROR] 未找到Python，请先安装Python 3.8或更高版本
    echo [INFO] 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM 获取Python版本
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo [INFO] Python版本: %PYTHON_VERSION%

REM 检查Python版本是否满足要求
python -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1
if %errorLevel% neq 0 (
    echo [ERROR] Python版本过低，需要Python 3.8或更高版本
    pause
    exit /b 1
)

echo [SUCCESS] Python版本满足要求

REM 检查pip
echo [STEP] 检查pip...
python -m pip --version >nul 2>&1
if %errorLevel% neq 0 (
    echo [ERROR] pip未安装或不可用
    pause
    exit /b 1
)

echo [SUCCESS] pip可用

REM 创建虚拟环境
echo [STEP] 创建Python虚拟环境...
if not exist "venv" (
    python -m venv venv
    if %errorLevel% neq 0 (
        echo [ERROR] 虚拟环境创建失败
        pause
        exit /b 1
    )
    echo [SUCCESS] 虚拟环境创建成功
) else (
    echo [INFO] 虚拟环境已存在
)

REM 激活虚拟环境
echo [INFO] 激活虚拟环境...
call venv\Scripts\activate.bat
if %errorLevel% neq 0 (
    echo [ERROR] 虚拟环境激活失败
    pause
    exit /b 1
)

echo [SUCCESS] 虚拟环境已激活

REM 升级pip
echo [STEP] 升级pip...
python -m pip install --upgrade pip setuptools wheel
if %errorLevel% neq 0 (
    echo [WARNING] pip升级失败，继续安装...
)

REM 检测CUDA
echo [STEP] 检测CUDA环境...
nvidia-smi >nul 2>&1
if %errorLevel% == 0 (
    echo [INFO] 检测到NVIDIA GPU
    for /f "tokens=*" %%i in ('nvidia-smi --query-gpu^=driver_version --format^=csv^,noheader^,nounits 2^>nul') do set GPU_DRIVER=%%i
    echo [INFO] GPU驱动版本: !GPU_DRIVER!
    
    REM 安装CUDA版本的PyTorch
    echo [STEP] 安装PyTorch (CUDA版本)...
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
) else (
    echo [INFO] 未检测到CUDA，安装CPU版本
    echo [STEP] 安装PyTorch (CPU版本)...
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
)

if %errorLevel% neq 0 (
    echo [ERROR] PyTorch安装失败
    pause
    exit /b 1
)

echo [SUCCESS] PyTorch安装完成

REM 安装项目依赖
echo [STEP] 安装项目依赖...
python -m pip install -r requirements.txt
if %errorLevel% neq 0 (
    echo [ERROR] 项目依赖安装失败
    pause
    exit /b 1
)

echo [SUCCESS] 项目依赖安装完成

REM 创建模型目录
echo [STEP] 创建模型目录...
if not exist "models" mkdir models

REM 下载核心模型
echo [STEP] 下载核心模型...
python download_models.py --category super_resolution
if %errorLevel% neq 0 (
    echo [WARNING] 模型下载失败，可以稍后手动下载
)

REM 验证安装
echo [STEP] 验证安装...
python -c "import torch; import torchvision; import numpy as np; import cv2; import open3d as o3d; from PIL import Image; import starlette; import uvicorn; print('✅ 所有核心依赖导入成功'); print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); import sys; sys.exit(0)"

if %errorLevel% neq 0 (
    echo [ERROR] 安装验证失败
    pause
    exit /b 1
)

echo [SUCCESS] 安装验证完成

REM 创建启动脚本
echo [STEP] 创建启动脚本...
(
echo @echo off
echo chcp 65001 ^>nul
echo.
echo REM 3D高斯散射Web应用启动脚本
echo.
echo echo 🚀 启动3D高斯散射Web应用...
echo echo 🌐 访问地址: http://localhost:6006
echo echo 📊 按 Ctrl+C 停止服务器
echo.
echo REM 激活虚拟环境
echo call venv\Scripts\activate.bat
echo.
echo REM 设置环境变量
echo set PYTHONPATH=%%PYTHONPATH%%;%%CD%%
echo.
echo REM 启动应用
echo python app.py
echo.
echo pause
) > start_server.bat

echo [SUCCESS] 启动脚本创建完成: start_server.bat

REM 创建环境检查脚本
echo [STEP] 创建环境检查脚本...
(
echo @echo off
echo chcp 65001 ^>nul
echo.
echo echo 🧪 运行环境检查...
echo call venv\Scripts\activate.bat
echo python setup_python_env.py
echo pause
) > check_environment.bat

echo [SUCCESS] 环境检查脚本创建完成: check_environment.bat

REM 创建模型下载脚本
echo [STEP] 创建模型管理脚本...
(
echo @echo off
echo chcp 65001 ^>nul
echo.
echo echo 📦 模型管理工具
echo call venv\Scripts\activate.bat
echo.
echo if "%%1"=="" ^(
echo     echo 用法:
echo     echo   download_models.bat --list          ^(列出所有模型^)
echo     echo   download_models.bat --all           ^(下载所有模型^)
echo     echo   download_models.bat --check         ^(检查模型状态^)
echo     echo   download_models.bat --category NAME ^(下载指定类别^)
echo     pause
echo     exit /b 0
echo ^)
echo.
echo python download_models.py %%*
echo pause
) > download_models.bat

echo [SUCCESS] 模型管理脚本创建完成: download_models.bat

echo.
echo ================================================================
echo   🎉 安装完成！
echo ================================================================
echo.
echo 启动应用:
echo   start_server.bat
echo.
echo 或者手动启动:
echo   1. call venv\Scripts\activate.bat
echo   2. python app.py
echo.
echo 其他工具:
echo   check_environment.bat  - 环境检查
echo   download_models.bat    - 模型管理
echo.
echo 访问地址: http://localhost:6006
echo.
echo 如有问题，请检查日志或联系开发者。
echo.

pause