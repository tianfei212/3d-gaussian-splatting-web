"""
实时进度跟踪系统
支持WebSocket实时进度更新
"""

import asyncio
import json
import time
from typing import Dict, Set, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class ProgressStatus(Enum):
    """进度状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class ProgressInfo:
    """进度信息数据类"""
    task_id: str
    status: ProgressStatus
    progress: float  # 0-100
    message: str
    current_step: str
    total_steps: int
    current_step_index: int
    start_time: float
    estimated_time_remaining: Optional[float] = None
    
    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "progress": round(self.progress, 2),
            "message": self.message,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "current_step_index": self.current_step_index,
            "start_time": self.start_time,
            "estimated_time_remaining": self.estimated_time_remaining
        }

class ProgressTracker:
    """进度跟踪器"""
    
    def __init__(self):
        self.tasks: Dict[str, ProgressInfo] = {}
        self.websocket_connections: Set = set()
        self.step_callbacks: Dict[str, Callable] = {}
        
    def register_websocket(self, websocket):
        """注册WebSocket连接"""
        self.websocket_connections.add(websocket)
        logger.info(f"WebSocket连接已注册，当前连接数: {len(self.websocket_connections)}")
        
    def unregister_websocket(self, websocket):
        """注销WebSocket连接"""
        self.websocket_connections.discard(websocket)
        logger.info(f"WebSocket连接已注销，当前连接数: {len(self.websocket_connections)}")
        
    def start_task(self, task_id: str, total_steps: int, message: str = "开始处理...") -> ProgressInfo:
        """开始新任务"""
        progress_info = ProgressInfo(
            task_id=task_id,
            status=ProgressStatus.RUNNING,
            progress=0.0,
            message=message,
            current_step="初始化",
            total_steps=total_steps,
            current_step_index=0,
            start_time=time.time()
        )
        
        self.tasks[task_id] = progress_info
        asyncio.create_task(self._broadcast_progress(progress_info))
        logger.info(f"任务开始: {task_id} - {message}")
        return progress_info
        
    def update_progress(self, task_id: str, step_index: int, step_name: str, message: str = "", progress_override: Optional[float] = None):
        """更新任务进度"""
        if task_id not in self.tasks:
            logger.warning(f"任务不存在: {task_id}")
            return
            
        progress_info = self.tasks[task_id]
        progress_info.current_step_index = step_index
        progress_info.current_step = step_name
        progress_info.message = message or f"正在执行: {step_name}"
        
        # 计算进度百分比
        if progress_override is not None:
            progress_info.progress = progress_override
        else:
            progress_info.progress = (step_index / progress_info.total_steps) * 100
            
        # 估算剩余时间
        elapsed_time = time.time() - progress_info.start_time
        if progress_info.progress > 0:
            total_estimated_time = elapsed_time * (100 / progress_info.progress)
            progress_info.estimated_time_remaining = total_estimated_time - elapsed_time
            
        asyncio.create_task(self._broadcast_progress(progress_info))
        logger.info(f"进度更新: {task_id} - {progress_info.progress:.1f}% - {step_name}")
        
    def complete_task(self, task_id: str, message: str = "处理完成"):
        """完成任务"""
        if task_id not in self.tasks:
            logger.warning(f"任务不存在: {task_id}")
            return
            
        progress_info = self.tasks[task_id]
        progress_info.status = ProgressStatus.COMPLETED
        progress_info.progress = 100.0
        progress_info.message = message
        progress_info.estimated_time_remaining = 0
        
        asyncio.create_task(self._broadcast_progress(progress_info))
        logger.info(f"任务完成: {task_id} - {message}")
        
    def fail_task(self, task_id: str, error_message: str):
        """任务失败"""
        if task_id not in self.tasks:
            logger.warning(f"任务不存在: {task_id}")
            return
            
        progress_info = self.tasks[task_id]
        progress_info.status = ProgressStatus.FAILED
        progress_info.message = f"处理失败: {error_message}"
        
        asyncio.create_task(self._broadcast_progress(progress_info))
        logger.error(f"任务失败: {task_id} - {error_message}")
        
    def get_progress(self, task_id: str) -> Optional[ProgressInfo]:
        """获取任务进度"""
        return self.tasks.get(task_id)
        
    async def _broadcast_progress(self, progress_info: ProgressInfo):
        """广播进度更新到所有WebSocket连接"""
        if not self.websocket_connections:
            return
            
        message = json.dumps({
            "type": "progress_update",
            "data": progress_info.to_dict()
        })
        
        # 移除已断开的连接
        disconnected = set()
        for websocket in self.websocket_connections:
            try:
                await websocket.send_text(message)
            except Exception as e:
                logger.warning(f"WebSocket发送失败: {e}")
                disconnected.add(websocket)
                
        # 清理断开的连接
        for websocket in disconnected:
            self.websocket_connections.discard(websocket)

# 全局进度跟踪器实例
progress_tracker = ProgressTracker()

class ProgressContext:
    """进度上下文管理器"""
    
    def __init__(self, task_id: str, total_steps: int, message: str = "开始处理..."):
        self.task_id = task_id
        self.total_steps = total_steps
        self.message = message
        self.current_step = 0
        
    def __enter__(self):
        progress_tracker.start_task(self.task_id, self.total_steps, self.message)
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            progress_tracker.complete_task(self.task_id, "处理完成")
        else:
            progress_tracker.fail_task(self.task_id, str(exc_val))
            
    def update(self, step_name: str, message: str = ""):
        """更新到下一步"""
        self.current_step += 1
        progress_tracker.update_progress(
            self.task_id, 
            self.current_step, 
            step_name, 
            message
        )
        
    def update_with_progress(self, step_name: str, progress: float, message: str = ""):
        """使用自定义进度更新"""
        progress_tracker.update_progress(
            self.task_id, 
            self.current_step, 
            step_name, 
            message,
            progress_override=progress
        )