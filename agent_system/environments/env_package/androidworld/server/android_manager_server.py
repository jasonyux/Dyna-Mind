import sys
sys.path.insert(0, '/proj/interaction/interaction-filer/xy2437/exact-o-dev/rolloutservice')

from data_system.environments.base.manager import EnvManager
from copy import deepcopy
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
import argparse

_single_env_config_template = {
    "env_cls_module": 'data_system.environments.androidworld.env_remote',
    "env_cls_name": 'AndroidWorldDockerEnvSync',
    "init_kwargs": {}, # passed into __init__()
    "seed": None, # used by reset()
    "options": { # used by reset()
        "public_port": 55200,
    },
}


app = FastAPI()
app.manager = None


# for simplicity, we hardcode the parameters for reset, so only curl 127.0.0.1:8123/reset is needed
@app.get("/reset")
async def reset(request: Request):
    manager = app.manager
    obss, infos = manager.reset(seed=None, options=env_configs)
    return JSONResponse(content={"message": "reset"})


@app.get("/close")
async def close(request: Request):
    manager = app.manager
    manager.close()
    return JSONResponse(content={"message": "closed"})



"""
# step concurrency is acually fake, because the program directly interacts with the containers
On tea:
python tmp/android_manager_server.py --n_envs 32 --reset_concurrency 16 --step_concurrency 16 --close_concurrency 32
On adaptation:
python tmp/android_manager_server.py --n_envs 8 --reset_concurrency 4 --step_concurrency 8 --close_concurrency 8
"""
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=16)
    parser.add_argument("--reset_concurrency", type=int, default=16)
    parser.add_argument("--step_concurrency", type=int, default=16)
    parser.add_argument("--close_concurrency", type=int, default=16)
    args = parser.parse_args()
    print(f"received args: {args}")

    env_configs = []
    n_envs = args.n_envs
    for i in range(n_envs):
        env_config = deepcopy(_single_env_config_template)
        env_config["options"]["public_port"] = 55200 + i
        env_configs.append(env_config)
    manager_config = {
        "reset_concurrency": args.reset_concurrency,
        "step_concurrency": args.step_concurrency,
        "close_concurrency": args.close_concurrency,
    }

    manager = EnvManager(manager_config)
    app.manager = manager
    print((
        f"manager is ready with {n_envs} environments, and {manager.reset_concurrency} reset threads; "
        f"{manager.step_concurrency} step threads, {manager.close_concurrency} close threads"
    ))

    uvicorn.run(app, host="0.0.0.0", port=55008)