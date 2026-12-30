"""Closed-loop GR-1 evaluation with a separate Python environment for the simulator."""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ...infer import Policy

TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())


def jobs(rank, slot, episodes):
    tasks = TASKS[rank::8]
    offset = rank % len(tasks)
    tasks = tasks[offset:] + tasks[:offset]
    for seed in range(episodes):
        for i, task in enumerate(tasks):
            if (seed * len(tasks) + i) % 4 == slot:
                yield task, seed


def rollout(conn, policy, lock, task, seed):
    conn.send((task, seed, 720))
    index = 0
    while True:
        message = conn.recv()
        if message[0] == "done":
            _, steps, success = message
            return dict(task=task, seed=seed, steps=steps, success=bool(success))
        _, obs, instruction, image = message
        obs["annotation.human.coarse_action"] = instruction
        obs["video.ego_view_bg_crop_pad_res256_freq20"] = np.frombuffer(image, np.uint8).reshape(
            256, 256, 3
        )
        with lock:
            plan = policy.predict(policy.api.from_env(obs), episode_seed=seed, query_index=index)
        commands = [policy.api.to_env(plan.command(j)) for j in range(plan.length)]
        conn.send([{k: v.tolist() for k, v in cmd.items()} for cmd in commands])
        index += 1


def worker(args, policy, lock, slot):
    left, right = socket.socketpair()
    cmd = [args.sim_python, str(Path(__file__).with_name("simulator.py")), str(right.fileno())]
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID=str(args.rank))
    env.pop("PYTHONPATH", None)
    with left, right, subprocess.Popen(cmd, pass_fds=(right.fileno(),), env=env) as proc:
        right.close()
        try:
            with Connection(left.detach()) as conn:
                for task, seed in jobs(args.rank, slot, args.episodes):
                    record = rollout(conn, policy, lock, task, seed)
                    (args.out / f"{task}-{seed:04d}.json").write_text(json.dumps(record))
                conn.send(None)
            if proc.wait(timeout=60):
                raise RuntimeError("GR-1 worker failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def summarize(out, episodes):
    scores = {}
    for task in TASKS:
        wins = 0
        for seed in range(episodes):
            row = json.loads((out / f"{task}-{seed:04d}.json").read_text())
            if (task, seed) != (row["task"], row["seed"]) or type(row["success"]) is not bool:
                raise ValueError("Invalid episode record")
            wins += row["success"]
        scores[task] = dict(successes=wins, n=episodes, sr=wins / episodes)
    return dict(per_task=scores, mean_24=sum(t["sr"] for t in scores.values()) / len(scores))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", default="weights/robocasa-gr1")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--rank", type=int, choices=range(8), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("Need at least one episode")
    if args.rank is None:
        args.out.mkdir(parents=True, exist_ok=False)
        procs = []
        try:
            for i in range(8):
                cmd = [sys.executable, "-m", __spec__.name, *sys.argv[1:], "--rank", str(i)]
                procs.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))))
            if any(p.wait() for p in procs):
                raise RuntimeError("An evaluation rank failed")
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
        summary = summarize(args.out, args.episodes)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Mean success rate {summary['mean_24']:.2%}")
        return
    policy = Policy("configs/robocasa-gr1.yaml", checkpoint=args.checkpoint)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: worker(args, policy, lock, i), range(4)))


if __name__ == "__main__":
    main()
