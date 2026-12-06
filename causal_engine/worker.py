
import os
import sys
import json
import time
import traceback

from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def dispatch(task, params):
    """根据任务类型调用对应因果模块。"""

    if task == "discovery":

        from .discovery import discover_causal_graph

        return discover_causal_graph(**params)

    elif task == "diagnosis":

        from .diagnosis import diagnose_student

        return diagnose_student(**params)

    elif task == "intervention":

        from .intervention import estimate_intervention

        return estimate_intervention(**params)

    else:
        raise ValueError(f"未知因果任务: {task}")


def main():

    if len(sys.argv) != 2:
        raise ValueError("必须指定结果文件路径")

    result_path = Path(sys.argv[1])

    start_time = time.perf_counter()

    task = None

    try:
        # 从标准输入读取 JSON 请求
        request = json.load(sys.stdin)

        task = request["task"]
        params = request.get("params", {})

        if not isinstance(params, dict):
            raise ValueError("params 必须为字典")

        result = dispatch(task, params)

        response = {
            "success": True,
            "task": task,
            "result": result,
            "elapsed_seconds": round(
                time.perf_counter() - start_time,
                3
            )
        }

        # 严格检查 JSON 序列化
        json.dumps(response, allow_nan=False)

    except Exception as exc:

        response = {
            "success": False,
            "task": task,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(
                time.perf_counter() - start_time,
                3
            )
        }

    # 单独写入结果文件，避免算法日志污染 JSON
    with result_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            response,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )


if __name__ == "__main__":
    main()
