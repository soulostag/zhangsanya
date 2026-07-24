# src/model/undo_manager.py
"""
撤回管理器
负责维护图像快照栈和处理历史记录
"""


class UndoManager:
    """撤回管理器"""

    def __init__(self):
        self._undo_stack = []  # 图像快照栈
        self._history = []    # 处理历史记录

    def push(self, snapshot: object, operation_name: str, params: dict):
        """
        保存一次操作前的快照
        :param snapshot: 操作前的图像副本
        :param operation_name: 操作名称，如 "CLAHE"
        :param params: 操作参数字典
        """
        self._undo_stack.append(snapshot)
        self._history.append((operation_name, params))

    def pop(self) -> object:
        """
        撤回上一步，返回操作前的图像快照
        :return: 图像快照，如果栈为空则返回 None
        """
        if not self._undo_stack:
            return None
        self._undo_stack.pop()
        self._history.pop()
        if self._undo_stack:
            return self._undo_stack[-1]
        return None

    def can_undo(self) -> bool:
        """是否可以撤回"""
        return len(self._undo_stack) > 0

    def get_history(self) -> list:
        """获取处理历史"""
        return list(self._history)

    def clear(self):
        """清空所有记录"""
        self._undo_stack.clear()
        self._history.clear()