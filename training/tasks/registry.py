from training.tasks.growing_2d import Growing2DTask
from training.tasks.texture_2d import Texture2DTask


def get_task(task_name: str, config: dict, logger):
    tasks = {
        "growing_2d": Growing2DTask,
        "texture_2d": Texture2DTask,
    }
    if task_name not in tasks:
        raise ValueError(f"Unknown task '{task_name}'. Valid tasks: {sorted(tasks)}")
    return tasks[task_name](config, logger)

