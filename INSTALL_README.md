# 3D高斯散射Web应用 - 安装指南

## 🚀 快速安装

### Linux/macOS 系统

```bash
# 1. 进入项目目录
cd python_3dgs

# 2. 运行安装脚本
./install.sh
```

### Windows 系统

```cmd
# 1. 进入项目目录
cd python_3dgs

# 2. 运行安装脚本（建议以管理员身份运行）
install.bat
```

## 📋 系统要求

### 最低要求
- **操作系统**: Ubuntu 18.04+, CentOS 7+, macOS 10.15+, Windows 10+
- **Python**: 3.8 或更高版本
- **内存**: 8GB RAM
- **存储**: 5GB 可用空间

### 推荐配置
- **GPU**: NVIDIA GPU (支持CUDA 11.8+)
- **内存**: 16GB RAM
- **存储**: 10GB 可用空间

## 🛠️ 安装脚本功能

### 主安装脚本

#### `install.sh` (Linux/macOS)
- ✅ 自动检测操作系统
- ✅ 安装系统依赖包
- ✅ 检查Python版本
- ✅ 创建虚拟环境
- ✅ 安装PyTorch (自动检测CUDA)
- ✅ 安装项目依赖
- ✅ 下载核心模型
- ✅ 验证安装
- ✅ 创建启动脚本

#### `install.bat` (Windows)
- ✅ 检查管理员权限
- ✅ 检查Python环境
- ✅ 创建虚拟环境
- ✅ 安装PyTorch (自动检测CUDA)
- ✅ 安装项目依赖
- ✅ 下载核心模型
- ✅ 验证安装
- ✅ 创建启动脚本

### 辅助脚本

#### `setup_python_env.py`
- 🔍 Python环境检查
- 📦 依赖包验证
- 🧪 功能测试
- 📊 系统信息报告

#### `download_models.py`
- 📥 模型下载管理
- 🔐 SHA256校验
- 📊 下载进度显示
- 🗂️ 分类管理

## 🎯 使用方法

### 启动应用

#### Linux/macOS
```bash
# 使用启动脚本
./start_server.sh

# 或手动启动
source venv/bin/activate
python app.py
```

#### Windows
```cmd
# 使用启动脚本
start_server.bat

# 或手动启动
call venv\Scripts\activate.bat
python app.py
```

### 访问应用
打开浏览器访问: http://localhost:6006

### 模型管理

#### 列出所有模型
```bash
# Linux/macOS
python download_models.py --list

# Windows
download_models.bat --list
```

#### 下载指定类别模型
```bash
# 下载超分辨率模型
python download_models.py --category super_resolution

# 下载所有模型
python download_models.py --all
```

#### 检查模型状态
```bash
python download_models.py --check
```

### 环境检查

#### Linux/macOS
```bash
python setup_python_env.py
```

#### Windows
```cmd
check_environment.bat
```

## 🔧 故障排除

### 常见问题

#### 1. Python版本过低
```bash
# 升级Python到3.8+
# Ubuntu/Debian
sudo apt update && sudo apt install python3.8

# CentOS/RHEL
sudo yum install python38

# macOS
brew install python@3.8
```

#### 2. CUDA不可用
- 检查NVIDIA驱动是否安装
- 确认CUDA版本兼容性
- 可以使用CPU版本继续运行

#### 3. 内存不足
- 关闭其他应用程序
- 使用较小的模型
- 调整批处理大小

#### 4. 网络问题
```bash
# 使用国内镜像
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ -r requirements.txt
```

### 日志查看

#### 安装日志
- Linux/macOS: 查看终端输出
- Windows: 查看命令提示符输出

#### 应用日志
- 应用运行时会在终端显示详细日志
- 错误信息会高亮显示

## 📦 模型说明

### 超分辨率模型
- **RealESRGAN_x4plus**: 4倍超分辨率，适合照片
- **RealESRGAN_x2plus**: 2倍超分辨率，速度更快
- **EDSR_x4**: 4倍超分辨率，适合动画

### 深度估计模型
- **MiDaS_small**: 轻量级深度估计

### 特征提取模型
- **CLIP_ViT_B32**: 图像-文本特征提取

### 3D模型
- **pretrained_gaussians**: 预训练高斯散射点云

## 🔄 更新说明

### 更新依赖
```bash
# 激活虚拟环境
source venv/bin/activate  # Linux/macOS
# 或
call venv\Scripts\activate.bat  # Windows

# 更新依赖
pip install -r requirements.txt --upgrade
```

### 更新模型
```bash
# 强制重新下载所有模型
python download_models.py --all --force
```

## 📞 技术支持

如果遇到问题，请：

1. 检查系统要求是否满足
2. 查看错误日志
3. 运行环境检查脚本
4. 联系开发者

---

**开发者**: 田飞 & Claude 3.5 Sonnet  
**版本**: 1.0.0  
**更新时间**: 2024年10月