"""
3D Gaussian Splatting 处理模块
简化版本，用于从多视角图像生成3D点云
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import open3d as o3d
from pathlib import Path
import json
import logging
import time
from typing import List, Tuple, Optional
import trimesh
import torchvision.transforms as transforms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SuperResolutionModule:
    """专用的4K超分辨率模块"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.dtype = torch.float32
        
        # 预定义的超分辨率算法
        self.algorithms = {
            'bicubic': self._bicubic_upscale,
            'lanczos': self._lanczos_upscale,
            'edsr': self._edsr_upscale,
            'real_esrgan': self._real_esrgan_upscale
        }
        
        logger.info(f"超分辨率模块初始化完成，设备: {device}")
    
    def upscale_to_4k(self, image: np.ndarray, algorithm: str = 'bicubic') -> np.ndarray:
        """将图像超分到4K分辨率 (3840x2160)"""
        try:
            height, width = image.shape[:2]
            target_width, target_height = 3840, 2160
            
            # 计算缩放比例
            scale_x = target_width / width
            scale_y = target_height / height
            scale = min(scale_x, scale_y)  # 保持宽高比
            
            # 如果图像已经很大，先进行智能缩放
            if width > 2000 or height > 2000:
                # 先缩放到合适大小再超分
                intermediate_width = min(1920, width)
                intermediate_height = min(1080, height)
                image = cv2.resize(image, (intermediate_width, intermediate_height), interpolation=cv2.INTER_AREA)
                width, height = intermediate_width, intermediate_height
                scale_x = target_width / width
                scale_y = target_height / height
                scale = min(scale_x, scale_y)
            
            logger.info(f"开始4K超分: {width}x{height} -> 目标4K (缩放比例: {scale:.2f})")
            
            # 选择超分算法
            if algorithm in self.algorithms:
                upscaled = self.algorithms[algorithm](image, scale)
            else:
                logger.warning(f"未知算法 {algorithm}，使用默认bicubic")
                upscaled = self._bicubic_upscale(image, scale)
            
            # 确保输出尺寸不超过4K
            final_height, final_width = upscaled.shape[:2]
            if final_width > 3840 or final_height > 2160:
                upscaled = cv2.resize(upscaled, (3840, 2160), interpolation=cv2.INTER_AREA)
            
            # 后处理增强
            upscaled = self._post_process_enhancement(upscaled)
            
            logger.info(f"4K超分完成: {upscaled.shape[1]}x{upscaled.shape[0]}")
            return upscaled
            
        except Exception as e:
            logger.error(f"4K超分失败: {str(e)}")
            # 降级处理：简单缩放到4K
            return cv2.resize(image, (3840, 2160), interpolation=cv2.INTER_CUBIC)
    
    def _bicubic_upscale(self, image: np.ndarray, scale: float) -> np.ndarray:
        """双三次插值超分"""
        height, width = image.shape[:2]
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    def _lanczos_upscale(self, image: np.ndarray, scale: float) -> np.ndarray:
        """Lanczos插值超分"""
        height, width = image.shape[:2]
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
    
    def _edsr_upscale(self, image: np.ndarray, scale: float) -> np.ndarray:
        """EDSR风格的深度学习超分（简化版）"""
        # 这里实现一个简化的EDSR风格超分
        # 使用多层双三次插值和锐化
        height, width = image.shape[:2]
        
        # 分步超分，避免一次性放大太多
        current_scale = 1.0
        result = image.copy()
        
        while current_scale < scale:
            step_scale = min(2.0, scale / current_scale)
            new_width = int(result.shape[1] * step_scale)
            new_height = int(result.shape[0] * step_scale)
            
            # 双三次插值
            result = cv2.resize(result, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            
            # 锐化处理
            kernel = np.array([[-0.5,-1,-0.5], [-1,7,-1], [-0.5,-1,-0.5]])
            result = cv2.filter2D(result, -1, kernel)
            result = np.clip(result, 0, 255).astype(np.uint8)
            
            current_scale *= step_scale
        
        return result
    
    def _real_esrgan_upscale(self, image: np.ndarray, scale: float) -> np.ndarray:
        """Real-ESRGAN风格的超分（简化版）"""
        # 实现一个简化的Real-ESRGAN风格处理
        height, width = image.shape[:2]
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # 先用Lanczos插值
        upscaled = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
        
        # 降噪处理
        upscaled = cv2.bilateralFilter(upscaled, 9, 75, 75)
        
        # 细节增强
        lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # 对亮度通道进行CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        upscaled = cv2.merge([l, a, b])
        upscaled = cv2.cvtColor(upscaled, cv2.COLOR_LAB2BGR)
        
        return upscaled
    
    def _post_process_enhancement(self, image: np.ndarray) -> np.ndarray:
        """后处理增强"""
        try:
            # 1. 轻微降噪
            enhanced = cv2.bilateralFilter(image, 5, 50, 50)
            
            # 2. 锐化处理
            kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
            
            # 3. 对比度微调
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16,16))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            return enhanced
        except Exception as e:
            logger.warning(f"后处理增强失败: {str(e)}")
            return image
    
    def adaptive_upscale(self, image: np.ndarray, target_resolution: str = "4K") -> np.ndarray:
        """自适应超分辨率"""
        height, width = image.shape[:2]
        
        # 定义目标分辨率
        resolutions = {
            "HD": (1920, 1080),
            "2K": (2560, 1440), 
            "4K": (3840, 2160),
            "8K": (7680, 4320)
        }
        
        if target_resolution not in resolutions:
            target_resolution = "4K"
        
        target_width, target_height = resolutions[target_resolution]
        
        # 根据原图大小选择最佳算法
        pixel_count = width * height
        
        if pixel_count < 500000:  # 小于0.5MP
            algorithm = 'real_esrgan'  # 小图用更强的算法
        elif pixel_count < 2000000:  # 小于2MP
            algorithm = 'edsr'
        else:  # 大图
            algorithm = 'lanczos'
        
        scale_x = target_width / width
        scale_y = target_height / height
        scale = min(scale_x, scale_y)
        
        logger.info(f"自适应超分: {width}x{height} -> {target_resolution}, 算法: {algorithm}")
        
        return self.algorithms[algorithm](image, scale)

class SimpleGaussianSplatting:
    """简化的3D高斯散射处理器 - GPU加速版本"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        self.dtype = torch.float32
        logger.info(f"使用设备: {device}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB" if torch.cuda.is_available() else "CPU模式")
        
        # 初始化超分辨率模块
        self.super_resolution = SuperResolutionModule(device)
        
        # 预热GPU
        if self.device.type == 'cuda':
            dummy = torch.randn(100, 100, device=self.device)
            _ = dummy @ dummy.T
            del dummy
            torch.cuda.empty_cache()
    
    def enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """使用多种技术增强图像质量"""
        try:
            # 1. 双三次插值放大2倍
            height, width = image.shape[:2]
            enhanced = cv2.resize(image, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
            
            # 2. 去噪处理
            enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            # 3. 锐化处理
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
            
            # 4. 对比度增强
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            logger.info(f"图像增强完成: {width}x{height} -> {enhanced.shape[1]}x{enhanced.shape[0]}")
            return enhanced
            
        except Exception as e:
            logger.warning(f"图像增强失败，使用原图: {str(e)}")
            return image
        
    def extract_features_from_image(self, image_path: str) -> torch.Tensor:
        """从图像中提取特征点，使用GPU加速的深度估计"""
        # 读取图像并转换为tensor
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 使用SIFT提取特征点（CPU部分，无法避免）
        sift = cv2.SIFT_create(nfeatures=10000)
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        
        if descriptors is None:
            logger.warning(f"图像 {image_path} 中未检测到特征点")
            return torch.empty((0, 3), device=self.device, dtype=self.dtype)
        
        # 将图像转换为GPU tensor进行后续处理
        gray_tensor = torch.from_numpy(gray.astype(np.float32)).to(self.device) / 255.0
        gray_tensor = gray_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        
        # GPU加速的梯度计算
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                              device=self.device, dtype=self.dtype).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                              device=self.device, dtype=self.dtype).view(1, 1, 3, 3)
        
        # 计算梯度
        grad_x = F.conv2d(gray_tensor, sobel_x, padding=1)
        grad_y = F.conv2d(gray_tensor, sobel_y, padding=1)
        gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2)
        
        # 归一化
        gradient_norm = (gradient_magnitude - gradient_magnitude.min()) / (gradient_magnitude.max() - gradient_magnitude.min() + 1e-8)
        brightness_norm = gray_tensor
        
        # 移除batch和channel维度
        gradient_norm = gradient_norm.squeeze()
        brightness_norm = brightness_norm.squeeze()
        
        # 提取关键点坐标并转换为GPU tensor
        keypoint_coords = torch.tensor([[kp.pt[0], kp.pt[1]] for kp in keypoints], 
                                     device=self.device, dtype=self.dtype)
        
        # GPU加速的深度估计
        x_coords = keypoint_coords[:, 0].long().clamp(0, gray.shape[1] - 1)
        y_coords = keypoint_coords[:, 1].long().clamp(0, gray.shape[0] - 1)
        
        # 批量获取亮度和梯度值
        brightness_values = brightness_norm[y_coords, x_coords]
        gradient_values = gradient_norm[y_coords, x_coords]
        
        # 批量深度计算
        base_depth = 2.0 + (1.0 - brightness_values) * 3.0
        depth_variation = gradient_values * 2.0
        
        # 添加随机噪声
        noise = torch.randn_like(depth_variation, device=self.device) * depth_variation * 0.5
        z_values = base_depth + noise
        z_values = torch.clamp(z_values, 0.5, 8.0)
        
        # 组合3D坐标
        points_3d = torch.stack([keypoint_coords[:, 0], keypoint_coords[:, 1], z_values], dim=1)
        
        logger.info(f"GPU加速提取到 {len(points_3d)} 个特征点")
        return points_3d
    
    def generate_gaussian_points(self, feature_points: torch.Tensor, num_gaussians: int = 40000, image_width: int = 800, image_height: int = 600, point_density: int = 5, depth_layers: int = 3) -> torch.Tensor:
        """基于特征点生成高斯点云，使用GPU加速计算，确保低点数时的质量"""
        
        # 确保最小点数以保证可视化质量 - 扩大1000倍密度以保留极致细节
        min_points_for_quality = 1000000  # 最小点数，从100,000提高到1,000,000以获得极致质量
        effective_num_gaussians = max(num_gaussians, min_points_for_quality)
        
        if len(feature_points) == 0:
            logger.warning("没有特征点，生成结构化随机点云")
            # GPU加速生成结构化随机点云
            x_range = image_width
            y_range = image_height
            
            # 生成球形结构点
            sphere_points = effective_num_gaussians // 2
            theta = torch.rand(sphere_points, device=self.device) * 2 * np.pi
            phi = torch.rand(sphere_points, device=self.device) * np.pi
            r = torch.rand(sphere_points, device=self.device) * (min(x_range, y_range) * 0.2) + min(x_range, y_range) * 0.1
            
            x_sphere = r * torch.sin(phi) * torch.cos(theta) + x_range / 2
            y_sphere = r * torch.sin(phi) * torch.sin(theta) + y_range / 2
            z_sphere = r * torch.cos(phi) + 2.0
            
            # 生成平面结构点
            plane_points = effective_num_gaussians - sphere_points
            x_plane = torch.rand(plane_points, device=self.device) * (x_range - 1)
            y_plane = torch.rand(plane_points, device=self.device) * (y_range - 1)
            z_plane = 0.1 + torch.distributions.Exponential(0.5).sample((plane_points,)).to(self.device)
            
            # 合并所有点
            x_all = torch.cat([x_sphere, x_plane])
            y_all = torch.cat([y_sphere, y_plane])
            z_all = torch.cat([z_sphere, z_plane])
            
            points = torch.stack([x_all, y_all, z_all], dim=1)
            return points
        
        # GPU加速的点云生成
        num_features = len(feature_points)
        points_per_feature = max(1, effective_num_gaussians // (num_features * depth_layers))
        
        # 根据密度参数计算噪声尺度，低点数时增加密度补偿
        density_factor = point_density / 5.0  # 标准化密度因子
        if num_gaussians < min_points_for_quality:
            # 低点数时增加极致密度补偿 - 提高到100倍
            density_factor *= 100.0
            logger.info(f"低点数检测({num_gaussians})，应用极致密度补偿(100x)，实际生成{effective_num_gaussians}个点")
        
        noise_scale_x = image_width * 0.01 * density_factor
        noise_scale_y = image_height * 0.01 * density_factor
        
        gaussians_list = []
        
        # 为每个特征点生成多个深度层的点
        for depth_layer in range(depth_layers):
            depth_offset = depth_layer * 0.5  # 增加深度间距
            scale_factor = 1.0 + depth_layer * 0.6  # 增加尺度因子
            
            # 扩展特征点，根据密度参数调整每层点数
            points_multiplier = max(1, int(points_per_feature * density_factor))
            expanded_features = feature_points.unsqueeze(1).repeat(1, points_multiplier, 1)
            expanded_features = expanded_features.view(-1, 3)
            
            # 添加深度偏移
            expanded_features[:, 2] += depth_offset
            
            # 生成高斯噪声 - 进一步增加噪声强度以获得更丰富的细节
            noise_x = torch.randn(len(expanded_features), device=self.device) * noise_scale_x * scale_factor
            noise_y = torch.randn(len(expanded_features), device=self.device) * noise_scale_y * scale_factor
            noise_z = torch.randn(len(expanded_features), device=self.device) * 0.5 * scale_factor  # 从0.3增加到0.5
            
            # 应用噪声
            gaussian_points = expanded_features.clone()
            gaussian_points[:, 0] += noise_x
            gaussian_points[:, 1] += noise_y
            gaussian_points[:, 2] += noise_z
            
            # 限制在图像范围内
            gaussian_points[:, 0] = torch.clamp(gaussian_points[:, 0], 0, image_width - 1)
            gaussian_points[:, 1] = torch.clamp(gaussian_points[:, 1], 0, image_height - 1)
            
            gaussians_list.append(gaussian_points)
        
        # 合并所有层的点
        gaussians = torch.cat(gaussians_list, dim=0)
        
        # 如果点数不够，添加网格采样点
        remaining_points = effective_num_gaussians - len(gaussians)
        if remaining_points > 0:
            grid_density = int(np.sqrt(remaining_points))
            
            # 创建网格坐标
            i_coords = torch.arange(grid_density, device=self.device, dtype=self.dtype)
            j_coords = torch.arange(grid_density, device=self.device, dtype=self.dtype)
            i_grid, j_grid = torch.meshgrid(i_coords, j_coords, indexing='ij')
            
            x_step = image_width / grid_density
            y_step = image_height / grid_density
            
            # 生成网格点 - 增加随机性和密度
            grid_x = i_grid.flatten() * x_step + torch.rand(grid_density * grid_density, device=self.device) * x_step * 0.8 - x_step * 0.4
            grid_y = j_grid.flatten() * y_step + torch.rand(grid_density * grid_density, device=self.device) * y_step * 0.8 - y_step * 0.4
            
            # 限制在图像范围内
            grid_x = torch.clamp(grid_x, 0, image_width - 1)
            grid_y = torch.clamp(grid_y, 0, image_height - 1)
            
            # 基于距离的深度估计
            center_x, center_y = image_width / 2, image_height / 2
            distance_from_center = torch.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
            max_distance = np.sqrt(center_x**2 + center_y**2)
            
            grid_z = 1.0 + (distance_from_center / max_distance) * 4.0 + torch.randn(len(grid_x), device=self.device) * 0.5
            grid_z = torch.clamp(grid_z, 0.5, 8.0)
            
            additional_points = torch.stack([grid_x, grid_y, grid_z], dim=1)[:remaining_points]
            gaussians = torch.cat([gaussians, additional_points], dim=0)
        
        # 如果还不够，添加随机点
        final_remaining = effective_num_gaussians - len(gaussians)
        if final_remaining > 0:
            random_x = torch.rand(final_remaining, device=self.device) * (image_width - 1)
            random_y = torch.rand(final_remaining, device=self.device) * (image_height - 1)
            random_z = torch.distributions.Exponential(1.5).sample((final_remaining,)).to(self.device) + 0.5
            
            random_points = torch.stack([random_x, random_y, random_z], dim=1)
            gaussians = torch.cat([gaussians, random_points], dim=0)
        
        # 确保精确的点数 - 如果用户设置的点数很低，返回更多点以保证质量
        gaussians = gaussians[:effective_num_gaussians]
        
        logger.info(f"GPU加速生成了 {len(gaussians)} 个高斯点")
        return gaussians
    
    def extract_colors_from_image(self, points: torch.Tensor, image: np.ndarray, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
        """从原图中提取颜色信息，使用GPU加速的双线性插值"""
        if len(points) == 0:
            return torch.empty((0, 3), device=self.device, dtype=self.dtype), torch.empty((0,), device=self.device, dtype=self.dtype)
        
        # 将图像转换为GPU tensor
        image_tensor = torch.from_numpy(image.astype(np.float32)).to(self.device) / 255.0
        
        # 提取坐标
        x_coords = points[:, 0]
        y_coords = points[:, 1]
        z_coords = points[:, 2]
        
        # 计算整数坐标和小数部分
        x_int = torch.floor(x_coords).long()
        y_int = torch.floor(y_coords).long()
        x_frac = x_coords - x_int.float()
        y_frac = y_coords - y_int.float()
        
        # 确保坐标在图像范围内
        x_int = torch.clamp(x_int, 0, width - 1)
        y_int = torch.clamp(y_int, 0, height - 1)
        x_int_plus = torch.clamp(x_int + 1, 0, width - 1)
        y_int_plus = torch.clamp(y_int + 1, 0, height - 1)
        
        # GPU加速的双线性插值
        # 获取四个角的颜色值
        c00 = image_tensor[y_int, x_int]  # 左上
        c10 = image_tensor[y_int, x_int_plus]  # 右上
        c01 = image_tensor[y_int_plus, x_int]  # 左下
        c11 = image_tensor[y_int_plus, x_int_plus]  # 右下
        
        # 扩展小数部分以匹配颜色维度
        x_frac = x_frac.unsqueeze(1)  # [N, 1]
        y_frac = y_frac.unsqueeze(1)  # [N, 1]
        
        # 双线性插值
        c0 = c00 * (1 - x_frac) + c10 * x_frac  # 上边插值
        c1 = c01 * (1 - x_frac) + c11 * x_frac  # 下边插值
        colors = c0 * (1 - y_frac) + c1 * y_frac  # 最终插值
        
        # GPU加速的深度效果
        z_min, z_max = torch.min(z_coords), torch.max(z_coords)
        if z_max > z_min:
            depth_norm = (z_coords - z_min) / (z_max - z_min)
            depth_factor = 0.85 + 0.15 * (1.0 - depth_norm)
            depth_factor = depth_factor.unsqueeze(1)  # [N, 1]
            colors = colors * depth_factor
            
            # 基于深度的点大小计算
            # 近处的点更大，远处的点更小
            point_sizes = 1.0 + (1.0 - depth_norm) * 1.5  # 大小范围：0.5 到 2.5
            point_sizes = torch.clamp(point_sizes, 0.3, 3.0)  # 限制大小范围
        else:
            # 如果深度范围为0，使用默认大小
            point_sizes = torch.ones_like(z_coords)
        
        logger.info(f"GPU加速提取了 {len(colors)} 个点的颜色和大小")
        return colors, point_sizes
    
    def create_point_cloud(self, points: np.ndarray, colors: Optional[np.ndarray] = None, point_sizes: Optional[np.ndarray] = None) -> o3d.geometry.PointCloud:
        """创建Open3D点云对象"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        if colors is None:
            # 生成彩色点云（基于高度着色）
            z_values = points[:, 2]
            z_normalized = (z_values - z_values.min()) / (z_values.max() - z_values.min() + 1e-8)
            colors = np.zeros((len(points), 3))
            colors[:, 0] = z_normalized  # 红色通道
            colors[:, 1] = 1.0 - z_normalized  # 绿色通道
            colors[:, 2] = 0.5  # 蓝色通道
            
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # 如果有点大小信息，记录日志但不直接存储到点云对象
        # Open3D的PointCloud对象不支持自定义属性，点大小信息将在渲染时使用
        if point_sizes is not None:
            logger.info(f"点云包含大小信息，范围: {point_sizes.min():.2f} - {point_sizes.max():.2f}")
            # 可以考虑将点大小信息编码到颜色的alpha通道或其他方式
            # 目前先记录日志，确保功能正常运行
        
        return pcd
    
    def save_optimized_ply(self, points: np.ndarray, colors: np.ndarray, output_path: str, point_sizes: Optional[np.ndarray] = None) -> None:
        """优化的PLY文件保存方法，兼容Blender并提高保存速度"""
        import struct
        
        # 确保颜色值在0-255范围内
        if colors.max() <= 1.0:
            colors_uint8 = (colors * 255).astype(np.uint8)
        else:
            colors_uint8 = colors.astype(np.uint8)
        
        num_points = len(points)
        
        # PLY文件头部
        header = f"""ply
format binary_little_endian 1.0
comment Created by 3D Gaussian Splatting - Optimized for Blender
element vertex {num_points}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
        
        # 写入PLY文件
        with open(output_path, 'wb') as f:
            # 写入头部
            f.write(header.encode('ascii'))
            
            # 批量写入顶点数据
            for i in range(num_points):
                # 位置数据 (float32)
                f.write(struct.pack('<fff', 
                    float(points[i, 0]), 
                    float(points[i, 1]), 
                    float(points[i, 2])
                ))
                # 颜色数据 (uint8)
                f.write(struct.pack('<BBB', 
                    colors_uint8[i, 0], 
                    colors_uint8[i, 1], 
                    colors_uint8[i, 2]
                ))
        
        logger.info(f"优化PLY文件已保存: {output_path} ({num_points:,} 点)")
        
        # 验证文件大小
        file_size = Path(output_path).stat().st_size
        expected_size = len(header.encode('ascii')) + num_points * (3 * 4 + 3 * 1)  # 3 floats + 3 bytes
        logger.info(f"文件大小: {file_size:,} 字节 (预期: {expected_size:,} 字节)")
    
    def process_single_image(self, image_path: str, output_dir: str, sampling_points: int = 50000000, gaussian_points: int = 20000000, point_density: int = 150, depth_layers: int = 50, enable_4k_upscale: bool = True, upscale_algorithm: str = 'real_esrgan', camera_elevation: float = 0.0, camera_azimuth: float = 0.0, preview_width: int = 1600, preview_height: int = 1200, progress_callback=None) -> str:
        """处理单张图像生成点云 - GPU加速版本，支持4K超分"""
        try:
            logger.info(f"GPU加速处理图像: {image_path}")
            start_time = time.time()
            
            if progress_callback:
                progress_callback("加载图像", "正在加载和预处理图像...")
            
            # 加载原始图像
            image = cv2.imread(image_path)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image_rgb.shape[:2]
            
            # 4K超分处理
            if enable_4k_upscale:
                if progress_callback:
                    progress_callback("4K超分处理", f"正在进行4K超分处理，算法: {upscale_algorithm}")
                logger.info(f"开始4K超分处理，算法: {upscale_algorithm}")
                image_rgb = self.super_resolution.upscale_to_4k(image_rgb, algorithm=upscale_algorithm)
                height, width = image_rgb.shape[:2]
                logger.info(f"4K超分完成，新尺寸: {width}x{height}")
                
                # 保存超分后的图像用于特征提取
                temp_upscaled_path = f"/tmp/upscaled_{Path(image_path).name}"
                cv2.imwrite(temp_upscaled_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
                feature_extraction_path = temp_upscaled_path
            else:
                feature_extraction_path = image_path
            
            if progress_callback:
                progress_callback("特征提取", "正在提取图像特征点...")
            
            # GPU加速提取特征点（使用超分后的图像）
            feature_points = self.extract_features_from_image(feature_extraction_path)
            logger.info(f"GPU提取到 {len(feature_points)} 个特征点")
            
            if progress_callback:
                progress_callback("生成高斯点云", f"正在生成{gaussian_points}个高斯点...")
            
            # 使用用户指定的高斯点数
            logger.info(f"使用用户设置的高斯点数: {gaussian_points}")
            
            # GPU加速生成高斯点云
            with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda'):
                gaussian_points_tensor = self.generate_gaussian_points(
                    feature_points, 
                    num_gaussians=gaussian_points, 
                    image_width=width, 
                    image_height=height,
                    point_density=point_density,
                    depth_layers=depth_layers
                )
                logger.info(f"GPU生成 {len(gaussian_points_tensor)} 个高斯点，图像尺寸 {width}x{height}")
                
                if progress_callback:
                    progress_callback("颜色映射", "正在提取颜色信息...")
                
                # GPU加速提取颜色信息和点大小
                colors, point_sizes = self.extract_colors_from_image(gaussian_points_tensor, image_rgb, width, height)
            
            if progress_callback:
                progress_callback("数据处理", "正在转换数据格式...")
            
            # 转换为CPU numpy数组用于Open3D
            gaussian_points_cpu = gaussian_points_tensor.cpu().numpy()
            colors_cpu = colors.cpu().numpy()
            point_sizes_cpu = point_sizes.cpu().numpy()
            
            # 保存必要信息用于元数据
            point_count = len(gaussian_points_tensor)
            feature_count = len(feature_points)
            
            # 清理GPU内存
            del gaussian_points_tensor, colors, feature_points
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            

            
            if progress_callback:
                progress_callback("保存文件", "正在保存优化PLY文件...")
            
            # 保存点云文件
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            ply_file = output_path / f"pointcloud_{Path(image_path).stem}.ply"
            
            # 使用优化的PLY保存方法，提高速度并确保Blender兼容性
            self.save_optimized_ply(gaussian_points_cpu, colors_cpu, str(ply_file), point_sizes_cpu)
            
            # 同时创建Open3D点云对象用于预览生成
            point_cloud = self.create_point_cloud(gaussian_points_cpu, colors_cpu, point_sizes_cpu)
            
            if progress_callback:
                progress_callback("生成预览", "正在生成预览图像...")
            
            # 生成预览图像
            preview_file = output_path / f"preview_{Path(image_path).stem}.png"
            self.generate_preview_image(point_cloud, str(preview_file), sampling_points=sampling_points, camera_elevation=camera_elevation, camera_azimuth=camera_azimuth, preview_width=preview_width, preview_height=preview_height)
            
            # 保存原始图像尺寸信息和预览图尺寸信息
            metadata_file = output_path / f"metadata_{Path(image_path).stem}.json"
            metadata = {
                "original_image_width": width,
                "original_image_height": height,
                "preview_image_width": preview_width,
                "preview_image_height": preview_height,
                "point_count": point_count,
                "feature_points": feature_count,
                "camera_elevation": camera_elevation,
                "camera_azimuth": camera_azimuth
            }
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            logger.info(f"点云已保存到: {ply_file}")
            logger.info(f"元数据已保存到: {metadata_file}")
            return str(ply_file)
            
        except Exception as e:
            logger.error(f"处理图像时出错: {str(e)}")
            raise
    
    def generate_fast_gpu_preview(self, point_cloud: o3d.geometry.PointCloud, output_path: str, sampling_points: int = 50000000, camera_elevation: float = 0.0, camera_azimuth: float = 0.0, preview_width: int = 1600, preview_height: int = 1200):
        """使用GPU加速生成快速预览图像"""
        try:
            points = np.asarray(point_cloud.points)
            colors = np.asarray(point_cloud.colors) if point_cloud.has_colors() else None
            
            logger.info(f"GPU渲染详情: 使用PyTorch GPU加速渲染 (原始点数: {len(points)}, 设备: {self.device})")
            
            # 转换为GPU张量
            points_tensor = torch.from_numpy(points).float().to(self.device)
            
            # 智能采样：使用用户指定的采样点数
            max_points = sampling_points  # 使用用户设置的采样点数
            if len(points_tensor) > max_points:
                indices = torch.randperm(len(points_tensor), device=self.device)[:max_points]
                points_tensor = points_tensor[indices]
                if colors is not None:
                    colors = colors[indices.cpu().numpy()]
                logger.info(f"GPU采样: 从{len(points)}个点采样到{max_points}个点以优化性能")
            else:
                logger.info(f"GPU渲染: 直接渲染全部{len(points_tensor)}个点")
            
            # 设置图像参数 - 使用用户指定的尺寸
            img_width, img_height = preview_width, preview_height
            
            # 创建投影矩阵（简单的正交投影）
            # 计算点云边界
            min_vals = points_tensor.min(dim=0)[0]
            max_vals = points_tensor.max(dim=0)[0]
            center = (min_vals + max_vals) / 2
            scale = (max_vals - min_vals).max() / 2
            
            # 使用用户指定的相机角度
            elev, azim = camera_elevation, camera_azimuth
            elev_rad = torch.tensor(np.radians(elev), device=self.device, dtype=torch.float32)
            azim_rad = torch.tensor(np.radians(azim), device=self.device, dtype=torch.float32)
            
            # 旋转矩阵
            cos_elev, sin_elev = torch.cos(elev_rad), torch.sin(elev_rad)
            cos_azim, sin_azim = torch.cos(azim_rad), torch.sin(azim_rad)
            
            # 组合旋转矩阵（确保使用float32类型）
            rotation_matrix = torch.tensor([
                [cos_azim, -sin_azim * cos_elev, sin_azim * sin_elev],
                [sin_azim, cos_azim * cos_elev, -cos_azim * sin_elev],
                [0, sin_elev, cos_elev]
            ], device=self.device, dtype=torch.float32)
            
            # 应用变换
            centered_points = points_tensor - center
            rotated_points = torch.matmul(centered_points, rotation_matrix.T)
            
            # 投影到2D（使用x和y坐标）
            projected_x = rotated_points[:, 0]
            projected_y = rotated_points[:, 1]
            depth = rotated_points[:, 2]
            
            # 归一化到图像坐标
            x_norm = (projected_x - projected_x.min()) / (projected_x.max() - projected_x.min())
            y_norm = (projected_y - projected_y.min()) / (projected_y.max() - projected_y.min())
            
            # 转换到像素坐标
            x_pixels = (x_norm * (img_width - 1)).long()
            y_pixels = (y_norm * (img_height - 1)).long()
            
            # 创建图像缓冲区
            image_buffer = torch.zeros((img_height, img_width, 3), device=self.device)
            depth_buffer = torch.full((img_height, img_width), float('inf'), device=self.device)
            
            # 处理颜色
            if colors is not None:
                colors_tensor = torch.from_numpy(colors).float().to(self.device)
            else:
                # 根据深度创建颜色映射（类似plasma colormap）
                depth_norm = (depth - depth.min()) / (depth.max() - depth.min())
                # 简单的plasma风格颜色映射
                colors_tensor = torch.stack([
                    0.05 + 0.9 * depth_norm,  # R
                    0.1 + 0.8 * torch.sin(depth_norm * np.pi),  # G
                    0.9 - 0.8 * depth_norm   # B
                ], dim=1)
            
            # GPU加速的点渲染（向量化操作）
            valid_mask = (x_pixels >= 0) & (x_pixels < img_width) & (y_pixels >= 0) & (y_pixels < img_height)
            valid_x = x_pixels[valid_mask]
            valid_y = y_pixels[valid_mask]
            valid_depth = depth[valid_mask]
            valid_colors = colors_tensor[valid_mask]
            
            # 使用scatter操作进行高效渲染
            if len(valid_x) > 0:
                # 计算线性索引
                linear_indices = valid_y * img_width + valid_x
                
                # 按深度排序（从远到近渲染）
                depth_order = torch.argsort(valid_depth, descending=True)
                sorted_indices = linear_indices[depth_order]
                sorted_colors = valid_colors[depth_order]
                
                # 使用scatter操作批量更新图像缓冲区
                flat_image = image_buffer.view(-1, 3)
                flat_image.scatter_(0, sorted_indices.unsqueeze(1).expand(-1, 3), sorted_colors)
            
            # 转换为numpy并保存
            image_np = image_buffer.cpu().numpy()
            image_np = (image_np * 255).astype(np.uint8)
            
            # 翻转y轴（图像坐标系）
            image_np = np.flipud(image_np)
            
            # 保存图像
            from PIL import Image
            img = Image.fromarray(image_np)
            img.save(output_path)
            
            logger.info(f"GPU加速预览图像已保存到: {output_path}")
            
        except Exception as e:
             logger.warning(f"GPU预览生成失败，使用matplotlib备选方案: {str(e)}")
             self.generate_preview_image_fallback(point_cloud, output_path, camera_elevation, camera_azimuth, preview_width, preview_height)
    
    def generate_preview_image_fallback(self, point_cloud: o3d.geometry.PointCloud, output_path: str, camera_elevation: float = 0.0, camera_azimuth: float = 0.0, preview_width: int = 1600, preview_height: int = 1200):
        """matplotlib备选方案，支持相机参数和自定义尺寸"""
        try:
            points = np.asarray(point_cloud.points)
            logger.info(f"matplotlib渲染详情: 使用CPU进行3D散点图渲染 (点数: {len(points)}, 相机角度: elev={camera_elevation}°, azim={camera_azimuth}°, 尺寸: {preview_width}x{preview_height})")
            
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            import matplotlib.colors as mcolors
            
            points = np.asarray(point_cloud.points)
            colors = np.asarray(point_cloud.colors) if point_cloud.has_colors() else None
            
            # 根据预览尺寸计算图像比例
            aspect_ratio = preview_width / preview_height
            fig_width = 16
            fig_height = fig_width / aspect_ratio
            
            # 创建指定尺寸的高分辨率图像
            fig = plt.figure(figsize=(fig_width, fig_height), dpi=max(preview_width // fig_width, 100))
            ax = fig.add_subplot(111, projection='3d')
            
            # 设置黑色背景
            fig.patch.set_facecolor('black')
            ax.set_facecolor('black')
            
            if colors is not None:
                # 使用原始颜色
                ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                          c=colors, s=0.5, alpha=0.8, edgecolors='none')
            else:
                # 根据高度创建渐变色彩
                z_normalized = (points[:, 2] - points[:, 2].min()) / (points[:, 2].max() - points[:, 2].min())
                colors_mapped = plt.cm.plasma(z_normalized)
                ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                          c=colors_mapped, s=0.5, alpha=0.8, edgecolors='none')
            
            # 设置坐标轴样式
            ax.set_xlabel('X', color='white', fontsize=12)
            ax.set_ylabel('Y', color='white', fontsize=12)
            ax.set_zlabel('Z', color='white', fontsize=12)
            ax.tick_params(colors='white')
            
            # 隐藏坐标轴背景
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('gray')
            ax.yaxis.pane.set_edgecolor('gray')
            ax.zaxis.pane.set_edgecolor('gray')
            ax.xaxis.pane.set_alpha(0.1)
            ax.yaxis.pane.set_alpha(0.1)
            ax.zaxis.pane.set_alpha(0.1)
            
            # 设置标题
            ax.set_title('3D Gaussian Splatting Point Cloud', color='white', fontsize=16, pad=20)
            
            # 使用用户指定的相机角度
            ax.view_init(elev=camera_elevation, azim=camera_azimuth)
            
            # 保存指定尺寸的高质量图像
            plt.savefig(output_path, dpi=max(preview_width // fig_width, 100), bbox_inches='tight', 
                       facecolor='black', edgecolor='none', format='png')
            plt.close()
            
            logger.info(f"高质量预览图像已保存到: {output_path} (尺寸: {preview_width}x{preview_height})")
            
        except Exception as e:
            logger.warning(f"生成预览图像失败: {str(e)}")
            # 如果matplotlib也失败，创建一个简单的文本文件说明
            try:
                with open(output_path.replace('.png', '.txt'), 'w') as f:
                    f.write(f"点云包含 {len(point_cloud.points)} 个点\n")
                    f.write("预览图像生成失败，但点云文件已成功创建")
            except:
                pass
    
    def generate_preview_image(self, point_cloud: o3d.geometry.PointCloud, output_path: str, use_gpu_acceleration: bool = True, sampling_points: int = 50000000, camera_elevation: float = 0.0, camera_azimuth: float = 0.0, preview_width: int = 1600, preview_height: int = 1200):
        """生成预览图像的主入口，支持GPU加速和备选方案"""
        if use_gpu_acceleration and self.device.type == 'cuda':
            logger.info(f"预览图像生成: 使用GPU加速渲染 (设备: {self.device}, 采样点数: {sampling_points}, 相机角度: elev={camera_elevation}°, azim={camera_azimuth}°)")
            self.generate_fast_gpu_preview(point_cloud, output_path, sampling_points=sampling_points, camera_elevation=camera_elevation, camera_azimuth=camera_azimuth, preview_width=preview_width, preview_height=preview_height)
        else:
            logger.info(f"预览图像生成: 使用CPU matplotlib渲染 (设备: {self.device})")
            self.generate_preview_image_fallback(point_cloud, output_path)
    
    def process_multiple_images(self, image_paths: List[str], output_dir: str, sampling_points: int = 50000000, gaussian_points: int = 20000000, point_density: int = 150, depth_layers: int = 50, enable_4k_upscale: bool = True, upscale_algorithm: str = 'real_esrgan', camera_elevation: float = 0.0, camera_azimuth: float = 0.0, preview_width: int = 1600, preview_height: int = 1200, progress_callback=None) -> List[str]:
        """处理多张图像，支持4K超分"""
        results = []
        total_images = len(image_paths)
        
        for i, image_path in enumerate(image_paths):
            try:
                if progress_callback:
                    progress_callback(f"处理图像 {i+1}/{total_images}", f"正在处理: {Path(image_path).name}")
                
                result = self.process_single_image(image_path, output_dir, sampling_points, gaussian_points, point_density, depth_layers, enable_4k_upscale, upscale_algorithm, camera_elevation, camera_azimuth, preview_width, preview_height, progress_callback)
                results.append(result)
            except Exception as e:
                logger.error(f"处理图像 {image_path} 失败: {str(e)}")
                
        return results

class PointCloudProcessor:
    """点云后处理器"""
    
    @staticmethod
    def merge_point_clouds(ply_files: List[str], output_path: str) -> str:
        """合并多个点云文件"""
        if not ply_files:
            raise ValueError("没有点云文件可合并")
            
        merged_pcd = o3d.geometry.PointCloud()
        
        for ply_file in ply_files:
            try:
                pcd = o3d.io.read_point_cloud(ply_file)
                merged_pcd += pcd
            except Exception as e:
                logger.warning(f"读取点云文件 {ply_file} 失败: {str(e)}")
                
        # 去除重复点和噪声
        merged_pcd = merged_pcd.remove_duplicated_points()
        merged_pcd = merged_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]
        
        # 保存合并后的点云
        o3d.io.write_point_cloud(output_path, merged_pcd)
        logger.info(f"合并后的点云已保存到: {output_path}")
        
        return output_path
    
    @staticmethod
    def optimize_point_cloud(input_path: str, output_path: str) -> str:
        """优化点云质量"""
        pcd = o3d.io.read_point_cloud(input_path)
        
        # 下采样
        pcd = pcd.voxel_down_sample(voxel_size=0.02)
        
        # 估计法向量
        pcd.estimate_normals()
        
        # 移除离群点
        pcd = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]
        
        # 保存优化后的点云
        o3d.io.write_point_cloud(output_path, pcd)
        logger.info(f"优化后的点云已保存到: {output_path}")
        
        return output_path

def create_demo_point_cloud(output_path: str) -> str:
    """创建演示用的点云（当没有输入图像时）"""
    # 创建一个简单的3D形状
    points = []
    colors = []
    
    # 创建一个球体
    for i in range(5000):
        # 球坐标
        theta = np.random.uniform(0, 2 * np.pi)
        phi = np.random.uniform(0, np.pi)
        r = np.random.uniform(0.8, 1.2)
        
        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.sin(phi) * np.sin(theta)
        z = r * np.cos(phi)
        
        points.append([x, y, z])
        
        # 基于位置的颜色
        color_r = (x + 1.2) / 2.4
        color_g = (y + 1.2) / 2.4
        color_b = (z + 1.2) / 2.4
        colors.append([color_r, color_g, color_b])
    
    # 创建点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors))
    
    # 保存
    o3d.io.write_point_cloud(output_path, pcd)
    logger.info(f"演示点云已创建: {output_path}")
    
    return output_path