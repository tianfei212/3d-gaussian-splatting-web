"""
3D高斯散射Web应用
基于Starlette框架
"""

import os
import time
import uuid
import asyncio
from pathlib import Path
from typing import List

# 设置环境变量以避免GUI相关的错误
os.environ['XDG_RUNTIME_DIR'] = '/tmp'
os.environ['DISPLAY'] = ':0'

from starlette.applications import Starlette
from starlette.routing import Route, Mount, WebSocketRoute
from starlette.responses import JSONResponse, FileResponse
from starlette.requests import Request
from starlette.templating import Jinja2Templates
from starlette.staticfiles import StaticFiles
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocket
import uvicorn

from gaussian_splatting import SimpleGaussianSplatting, PointCloudProcessor, create_demo_point_cloud
from progress_tracker import progress_tracker, ProgressContext

# 配置
UPLOAD_DIR = Path("static/uploads")
OUTPUT_DIR = Path("static/outputs")
TEMPLATES_DIR = Path("templates")

# 确保目录存在
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 初始化模板
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# 初始化3DGS处理器
gaussian_processor = SimpleGaussianSplatting()

async def homepage(request: Request):
    """主页"""
    return templates.TemplateResponse("index.html", {"request": request})

async def new_layout(request: Request):
    """新布局页面"""
    return templates.TemplateResponse("layout_new.html", {"request": request})

async def process_images(request: Request):
    """处理上传的图片"""
    try:
        start_time = time.time()
        
        # 获取上传的文件和参数
        form = await request.form()
        files = form.getlist("files")
        
        # 获取滑块参数 - 超级密度设置（10倍提升）
        sampling_points = int(form.get("sampling_points", 50000000))  # 提升到5000万采样点
        gaussian_points = int(form.get("gaussian_points", 20000000))  # 提升到2000万高斯点
        
        # 获取密度参数 - 超级密度设置（10倍提升）
        point_density = int(form.get("point_density", 150))  # 提升到150的密度级别
        depth_layers = int(form.get("depth_layers", 50))     # 提升到50个深度层数
        
        # 获取4K超分参数
        enable_4k_upscale = form.get("enable_4k_upscale", "true").lower() == "true"
        upscale_algorithm = form.get("upscale_algorithm", "real_esrgan")
        
        # 获取相机角度参数
        camera_elevation = float(form.get("camera_elevation", 0.0))
        camera_azimuth = float(form.get("camera_azimuth", 0.0))
        
        # 获取预览图尺寸参数
        preview_width = int(form.get("preview_width", 1600))
        preview_height = int(form.get("preview_height", 1200))
        
        print(f"📊 用户设置 - 采样点数: {sampling_points}, 高斯点数: {gaussian_points}")
        print(f"🎯 密度设置 - 点云密度: {point_density}, 深度层数: {depth_layers}")
        print(f"🔍 超分设置 - 启用4K超分: {enable_4k_upscale}, 算法: {upscale_algorithm}")
        print(f"📷 相机设置 - 仰角: {camera_elevation}°, 方位角: {camera_azimuth}°")
        print(f"🖼️ 预览设置 - 宽度: {preview_width}, 高度: {preview_height}")
        
        if not files:
            return JSONResponse({
                "success": False,
                "error": "没有上传文件"
            }, status_code=400)
        
        # 保存上传的文件
        saved_files = []
        for file in files:
            if file.filename:
                # 生成唯一文件名
                file_extension = Path(file.filename).suffix
                unique_filename = f"{uuid.uuid4()}{file_extension}"
                file_path = UPLOAD_DIR / unique_filename
                
                # 保存文件
                content = await file.read()
                with open(file_path, "wb") as f:
                    f.write(content)
                
                saved_files.append(str(file_path))
        
        if not saved_files:
            return JSONResponse({
                "success": False,
                "error": "没有有效的图片文件"
            }, status_code=400)
        
        # 创建输出目录
        session_id = str(uuid.uuid4())
        session_output_dir = OUTPUT_DIR / session_id
        session_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 立即返回task_id，然后在后台处理
        asyncio.create_task(process_images_async(
            saved_files, session_id, session_output_dir,
            sampling_points, gaussian_points, point_density, depth_layers,
            enable_4k_upscale, upscale_algorithm, camera_elevation, camera_azimuth,
            preview_width, preview_height
        ))
        
        return JSONResponse({
            "success": True,
            "task_id": session_id,
            "message": "处理已开始，请等待完成..."
        })
        
    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": f"服务器错误: {str(e)}"
        }, status_code=500)

async def process_images_async(saved_files, session_id, session_output_dir,
                              sampling_points, gaussian_points, point_density, depth_layers,
                              enable_4k_upscale, upscale_algorithm, camera_elevation, camera_azimuth,
                              preview_width, preview_height):
    """异步处理图像"""
    start_time = time.time()
    
    try:
        # 初始化进度跟踪
        with ProgressContext(session_id, 5, "开始处理图像...") as progress:
            progress.update("准备处理", "正在初始化处理参数...")
            
            # 初始化变量
            ply_file = None
            ply_files = []
            
            if len(saved_files) == 1:
                progress.update("单图处理", "正在处理单张图像...")
                # 单张图片处理
                ply_file = gaussian_processor.process_single_image(
                    saved_files[0], 
                    str(session_output_dir),
                    sampling_points=sampling_points,
                    gaussian_points=gaussian_points,
                    point_density=point_density,
                    depth_layers=depth_layers,
                    enable_4k_upscale=enable_4k_upscale,
                    upscale_algorithm=upscale_algorithm,
                    camera_elevation=camera_elevation,
                    camera_azimuth=camera_azimuth,
                    preview_width=preview_width,
                    preview_height=preview_height
                )
            else:
                progress.update("多图处理", "正在处理多张图像...")
                # 多张图片处理
                for i, file_path in enumerate(saved_files):
                    progress.update(f"处理图像 {i+1}/{len(saved_files)}", f"正在处理第{i+1}张图像...")
                    ply = gaussian_processor.process_single_image(
                        file_path, 
                        str(session_output_dir),
                        sampling_points=sampling_points,
                        gaussian_points=gaussian_points,
                        point_density=point_density,
                        depth_layers=depth_layers,
                        enable_4k_upscale=enable_4k_upscale,
                        upscale_algorithm=upscale_algorithm,
                        camera_elevation=camera_elevation,
                        camera_azimuth=camera_azimuth,
                        preview_width=preview_width,
                        preview_height=preview_height
                    )
                    if ply:
                        ply_files.append(ply)
                
                if ply_files:
                    progress.update("合并点云", "正在合并多个点云...")
                    # 合并多个点云
                    processor = PointCloudProcessor()
                    ply_file = processor.merge_point_clouds(ply_files, str(session_output_dir / "merged_pointcloud.ply"))
            
            if not ply_file:
                raise Exception("未能生成有效的点云文件")
            
            progress.update("优化点云", "正在优化点云质量...")
            # 优化点云
            processor = PointCloudProcessor()
            optimized_ply = processor.optimize_point_cloud(ply_file, str(session_output_dir / "optimized_pointcloud.ply"))
            final_ply = optimized_ply if optimized_ply else ply_file
            
            progress.update("生成预览", "正在生成预览图像...")
            # 计算处理时间
            processing_time = round(time.time() - start_time, 2)
            
            # 检查预览图像
            preview_image = None
            point_count = "N/A"
            file_size = 0
            try:
                # 获取点云统计信息
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(final_ply)
                point_count = f"{len(pcd.points):,}"
                
                # 计算文件大小
                file_size = round(os.path.getsize(final_ply) / (1024 * 1024), 2)  # MB
                
                # 查找实际生成的预览图像文件
                # 预览图文件名格式为 preview_{image_stem}.png
                preview_files = list(session_output_dir.glob("preview_*.png"))
                if preview_files:
                    # 使用第一个找到的预览图文件
                    preview_file = preview_files[0]
                    preview_image = f"/static/outputs/{session_id}/{preview_file.name}"
                    print(f"找到预览图: {preview_image}")
                else:
                    print(f"未找到预览图文件，搜索路径: {session_output_dir}")
                    # 列出目录中的所有文件用于调试
                    all_files = list(session_output_dir.glob("*"))
                    print(f"目录中的所有文件: {[f.name for f in all_files]}")
            except Exception as e:
                print(f"处理预览图像时出错: {e}")
                preview_image = None
                point_count = "N/A"
                file_size = 0
            
            # 清理临时文件
            for file_path in saved_files:
                try:
                    os.remove(file_path)
                except:
                    pass
            
            # 通过WebSocket发送完成通知
            progress_tracker.complete_task(session_id, "处理完成")
            
            # 发送结果数据到WebSocket
            result_data = {
                "type": "task_completed",
                "task_id": session_id,
                "success": True,
                "download_url": f"/download/{session_id}/optimized_pointcloud.ply",
                "preview_image": preview_image,
                "point_count": point_count,
                "processing_time": processing_time,
                "session_id": session_id,
                "viewer_url": f"/viewer?file={session_id}/optimized_pointcloud.ply",
                "file_size": file_size
            }
            
            # 广播结果到WebSocket
            import json
            message = json.dumps(result_data)
            for websocket in progress_tracker.websocket_connections:
                try:
                    await websocket.send_text(message)
                except:
                    pass
        
    except Exception as e:
        # 通过WebSocket发送错误通知
        progress_tracker.fail_task(session_id, f"处理图片时出错: {str(e)}")

async def download_file(request: Request):
    """下载生成的点云文件"""
    session_id = request.path_params["session_id"]
    filename = request.path_params["filename"]
    
    file_path = OUTPUT_DIR / session_id / filename
    
    if not file_path.exists():
        return JSONResponse({
            "error": "文件不存在"
        }, status_code=404)
    
    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="application/octet-stream"
    )

async def demo_endpoint(request: Request):
    """演示端点 - 生成示例点云"""
    try:
        start_time = time.time()
        
        # 创建演示输出目录
        session_id = f"demo_{uuid.uuid4()}"
        session_output_dir = OUTPUT_DIR / session_id
        session_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成演示点云
        demo_ply = str(session_output_dir / "demo_pointcloud.ply")
        create_demo_point_cloud(demo_ply)
        
        # 生成预览图像
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(demo_ply)
            
            # 创建预览图像
            preview_path = str(session_output_dir / "demo_preview.png")
            vis = o3d.visualization.Visualizer()
            vis.create_window(visible=False, width=800, height=600)
            vis.add_geometry(pcd)
            
            # 设置视角
            view_control = vis.get_view_control()
            view_control.set_front([0, 0, -1])
            view_control.set_up([0, -1, 0])
            view_control.set_lookat([0, 0, 0])
            view_control.set_zoom(0.8)
            
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(preview_path)
            vis.destroy_window()
            
            preview_image = f"/static/outputs/{session_id}/demo_preview.png"
            point_count = len(pcd.points)
            
        except Exception as e:
            print(f"生成预览图像失败: {e}")
            preview_image = None
            point_count = "N/A"
        
        processing_time = round(time.time() - start_time, 2)
        
        return JSONResponse({
            "success": True,
            "download_url": f"/download/{session_id}/demo_pointcloud.ply",
            "preview_image": preview_image,
            "point_count": point_count,
            "processing_time": processing_time,
            "session_id": session_id
        })
        
    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": f"生成演示失败: {str(e)}"
        }, status_code=500)

async def health_check(request: Request):
    """健康检查端点"""
    return JSONResponse({
        "status": "healthy",
        "service": "3D Gaussian Splatting",
        "gpu_available": gaussian_processor.device.type == "cuda"
    })

async def view_pointcloud(request: Request):
    """3D点云查看器页面"""
    return templates.TemplateResponse("viewer.html", {"request": request})

async def test_viewer(request: Request):
    """测试3D查看器"""
    return FileResponse("test_viewer.html")

async def websocket_endpoint(websocket: WebSocket):
    """WebSocket端点，用于实时进度更新"""
    await websocket.accept()
    progress_tracker.register_websocket(websocket)
    
    try:
        while True:
            # 保持连接活跃
            await websocket.receive_text()
    except Exception as e:
        print(f"WebSocket连接断开: {e}")
    finally:
        progress_tracker.unregister_websocket(websocket)

async def get_metadata(request: Request):
    """获取点云元数据信息"""
    session_id = request.path_params["session_id"]
    filename = request.path_params["filename"]
    
    # 查找目录中的元数据文件
    session_dir = OUTPUT_DIR / session_id
    if not session_dir.exists():
        return JSONResponse({
            "success": False,
            "error": "会话目录不存在"
        }, status_code=404)
    
    # 搜索所有元数据文件
    metadata_files = list(session_dir.glob("metadata_*.json"))
    
    if not metadata_files:
        return JSONResponse({
            "success": False,
            "error": "元数据文件不存在"
        }, status_code=404)
    
    # 使用第一个找到的元数据文件（通常只有一个）
    metadata_path = metadata_files[0]
    
    try:
        import json
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        return JSONResponse({
            "success": True,
            "metadata": metadata
        })
    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": f"读取元数据失败: {str(e)}"
        }, status_code=500)

# 路由配置
routes = [
    Route("/", homepage),
    Route("/new", new_layout),
    Route("/process", process_images, methods=["POST"]),
    Route("/download/{session_id}/{filename}", download_file),
    Route("/metadata/{session_id}/{filename}", get_metadata),
    Route("/demo", demo_endpoint),
    Route("/viewer", view_pointcloud),
    Route("/test", test_viewer),
    Route("/health", health_check),
    WebSocketRoute("/ws/progress", websocket_endpoint),
    Mount("/static", StaticFiles(directory="static"), name="static"),
]

# 中间件配置
middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

# 创建应用
app = Starlette(debug=True, routes=routes, middleware=middleware)

if __name__ == "__main__":
    print("🚀 启动3D高斯散射Web应用...")
    print(f"📊 GPU可用: {gaussian_processor.device.type == 'cuda'}")
    print(f"🔧 设备: {gaussian_processor.device}")
    print("🌐 本地访问地址: http://localhost:6006")
    print("🌐 外部访问地址: http://127.0.0.1:6006")
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=6006,
        reload=True,
        log_level="info"
    )