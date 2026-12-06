
import os
import json
import subprocess
import tempfile

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

CAUSAL_PYTHON = (
    ROOT / ".venv-causal" / "bin" / "python"
)

ALLOWED_TASKS = {
    "discovery",
    "diagnosis",
    "intervention"
}


class CausalClient:

    def __init__(self, timeout=600):

        self.timeout = timeout

        if not CAUSAL_PYTHON.exists():
            raise FileNotFoundError(
                f"找不到因果计算解释器: {CAUSAL_PYTHON}"
            )

    def call(self, task, **params):
        """调用独立因果计算环境。"""

        if task not in ALLOWED_TASKS:
            raise ValueError(f"不支持的因果任务: {task}")

        request = {
            "task": task,
            "params": params
        }

        env = os.environ.copy()

        # 避免继承其他 Python 环境的搜索路径
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)

        env["JAX_PLATFORMS"] = "cpu"
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        with tempfile.TemporaryDirectory(
            prefix="educfm_"
        ) as temp_dir:

            result_path = (
                Path(temp_dir) / "result.json"
            )

            command = [
                str(CAUSAL_PYTHON),
                "-m",
                "causal_engine.worker",
                str(result_path)
            ]

            try:
                process = subprocess.run(
                    command,
                    input=json.dumps(
                        request,
                        ensure_ascii=False,
                        allow_nan=False
                    ),
                    text=True,
                    encoding="utf-8",
                    capture_output=True,
                    cwd=str(ROOT),
                    env=env,
                    timeout=self.timeout
                )

            except subprocess.TimeoutExpired as exc:

                raise RuntimeError(
                    f"因果任务执行超时: {task}"
                ) from exc

            if process.returncode != 0:
                raise RuntimeError(
                    "因果计算进程异常退出:\n"
                    + process.stderr[-4000:]
                )

            if not result_path.exists():
                raise RuntimeError(
                    "因果计算未返回结果:\n"
                    + process.stderr[-4000:]
                )

            with result_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                response = json.load(file)

            if not response.get("success"):

                raise RuntimeError(
                    f"因果任务 {task} 执行失败:\n"
                    + response.get("traceback", "")
                )

            return response

    def discover(self, records, **kwargs):

        return self.call(
            "discovery",
            records=records,
            **kwargs
        )

    def diagnose(
        self,
        reference_records,
        student_records,
        nodes,
        edges,
        **kwargs
    ):

        return self.call(
            "diagnosis",
            reference_records=reference_records,
            student_records=student_records,
            nodes=nodes,
            edges=edges,
            **kwargs
        )

    def intervene(
        self,
        history_records,
        student_records,
        feature_columns,
        **kwargs
    ):

        return self.call(
            "intervention",
            history_records=history_records,
            student_records=student_records,
            feature_columns=feature_columns,
            **kwargs
        )
