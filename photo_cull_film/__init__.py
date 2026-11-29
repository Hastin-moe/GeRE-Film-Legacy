# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""胶片冲印（photo-cull-film）：照片工具的第三个模块，用 spektrafilm 做光谱级的胶片模拟。

本模块以 GPLv3 发布（因为调用了 GPLv3 的 spektrafilm），和照片工具（photo-cull，同一作者的私有软件）是两个独立的程序，
各自运行在自己的进程里，只通过本机网页接口通信。
"""
from .version import SPEKTRAFILM_COMMIT, VERSION

__all__ = ["VERSION", "SPEKTRAFILM_COMMIT"]
