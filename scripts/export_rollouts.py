"""Replay saved policies in dm_control and export joint trajectories for the website.

For every checkpoint written by `--save_dir` (see agents/sfm_td7*.py), run one
deterministic episode (same policy path as `test_returns`) and record the MuJoCo
joint positions each frame. Output is small JSON the site animates in three.js.

    python scripts/export_rollouts.py --ckpt_dir runs --out site_rollouts --steps 0 25000 50000 100000 200000 300000
"""
import argparse, glob, json, os, pickle, sys

import jax
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.environments import DMCEnv  # noqa: E402


def load_agent_class(method):
    if method == "csft":
        from agents.sfm_td7 import SFM_TD7, Args
    else:
        from agents.sfm_td7_org import SFM_TD7, Args
    return SFM_TD7, Args


def rollout(agent, env, frames=1000):
    physics = env.env.env.physics
    state = env.reset()
    qpos, total = [physics.data.qpos.copy()], 0.0
    for _ in range(frames):
        action = agent.get_action(state, use_checkpoint=False)
        state, reward, _, trunc = env.step(np.array(action))
        total += float(reward)
        qpos.append(physics.data.qpos.copy())
        if trunc:
            break
    return np.round(np.array(qpos), 4).tolist(), total, float(physics.timestep())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, nargs="*", default=None, help="only these training steps")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    curves = {}
    for path in sorted(glob.glob(os.path.join(a.ckpt_dir, "*", "step_*.pkl"))):
        with open(path, "rb") as fh:
            ck = pickle.load(fh)
        key = f"{ck['env']}_{ck['method']}_s{ck['seed']}"
        curves.setdefault(key, []).append([ck["step"], float(np.mean(ck["test_returns"])), float(np.std(ck["test_returns"]))])
        if a.steps is not None and ck["step"] not in a.steps:
            continue
        SFM_TD7, Args = load_agent_class(ck["method"])
        cfg = Args(env=ck["env"], seed=ck["seed"], track=False)
        env = DMCEnv(ck["env"], seed=1000 + ck["seed"])
        agent = SFM_TD7(jax.random.PRNGKey(0), env.observation_space.shape[0], env.action_space.shape[0], cfg)
        agent.encoder = agent.encoder.replace(target_params=ck["encoder_target_params"])
        agent.actor = agent.actor.replace(params=ck["actor_params"])
        qpos, ret, dt = rollout(agent, env)
        rec = {"env": ck["env"], "method": ck["method"], "seed": ck["seed"], "train_step": ck["step"],
               "episode_return": ret, "dt": dt, "joint_names": [env.env.env.physics.model.id2name(i, "joint") for i in range(env.env.env.physics.model.njnt)],
               "qpos": qpos}
        with open(os.path.join(a.out, f"{key}_step{ck['step']:07d}.json"), "w") as fh:
            json.dump(rec, fh, separators=(",", ":"))
        print(f"{key} step {ck['step']}: return {ret:.1f}, {len(qpos)} frames")
    with open(os.path.join(a.out, "curves.json"), "w") as fh:
        json.dump({k: sorted(v) for k, v in curves.items()}, fh, separators=(",", ":"))


if __name__ == "__main__":
    main()
