# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""python3 -m photo_cull_film [--no-browser] [--port N]"""
import sys

from .server import main

sys.exit(main())
