import hydra
import os
import json

from omegaconf import DictConfig, OmegaConf

from agents import NAME_TO_AGENT
from robotouille.robotouille_env import create_robotouille_env
from robotouille.robotouille_simulator import run_robotouille
from utils.llm_provider import load_local_env

# 在 Hydra 加载配置前读取本地环境变量，确保后续 LLM provider 能拿到密钥等配置。
load_local_env()

def _calculate_optimal_steps(environment_name: str) -> int:
    """通过 BFS 规划器计算指定环境的理论最优步数。"""
    env = create_robotouille_env(environment_name)
    obs, _ = env.reset()
    # BFS agent 不依赖 LLM，用它生成的最短动作序列作为评估时的默认步数基准。
    optimal_plan = NAME_TO_AGENT["bfs"](None).propose_actions(obs, env)
    return len(optimal_plan)

def _resolve_optimal_steps(cfg: DictConfig) -> list:
    """解析每个评估环境的最优步数；配置缺失时按环境动态计算。"""
    environment_names = list(cfg.evaluation.environment_names)
    configured_optimal_steps = OmegaConf.select(cfg, "evaluation.optimal_steps", default=[])
    if configured_optimal_steps is None:
        configured_optimal_steps = []
    else:
        # 转成普通 Python 容器，避免后续按索引读取时保留 OmegaConf 节点语义。
        configured_optimal_steps = OmegaConf.to_container(configured_optimal_steps, resolve=True)
    # 同名环境可能在配置中重复出现，缓存可避免重复运行 BFS。
    optimal_step_cache = {}
    resolved_optimal_steps = []

    for index, environment_name in enumerate(environment_names):
        # 优先使用配置文件中显式给出的最优步数，允许用户覆盖 BFS 结果。
        if index < len(configured_optimal_steps) and configured_optimal_steps[index] is not None:
            resolved_optimal_steps.append(configured_optimal_steps[index])
            continue
        if environment_name not in optimal_step_cache:
            optimal_step_cache[environment_name] = _calculate_optimal_steps(environment_name)
        resolved_optimal_steps.append(optimal_step_cache[environment_name])

    return resolved_optimal_steps

def play(cfg: DictConfig) -> None:
    """按当前 Hydra 配置运行单局游戏，可用于人工试玩或运行单个 agent。"""
    kwargs = OmegaConf.to_container(cfg.game, resolve=True)
    kwargs['llm_kwargs'] = OmegaConf.to_container(cfg.llm, resolve=True)
    # run_robotouille 将环境名和 agent 名作为显式参数，其余 game/llm 配置通过 kwargs 传入。
    environment_name = kwargs.pop('environment_name')
    agent_name = kwargs.pop('agent_name')
    run_robotouille(environment_name, agent_name, **kwargs)


def evaluate(cfg: DictConfig) -> None:
    """在多个环境和随机种子上批量评估 agent，并写出过程结果与汇总指标。"""
    log_dir_path = cfg.evaluation.log_dir_path
    os.makedirs(log_dir_path, exist_ok=True)
    environment_names = cfg.evaluation.environment_names
    optimal_steps = _resolve_optimal_steps(cfg)
    shard_count = int(OmegaConf.select(cfg, "evaluation.shard_count", default=1))
    shard_index = int(OmegaConf.select(cfg, "evaluation.shard_index", default=0))
    configured_episode_indices = OmegaConf.select(cfg, "evaluation.episode_indices", default=None)
    episode_indices = None
    if configured_episode_indices is not None:
        episode_indices = {
            int(index)
            for index in OmegaConf.to_container(configured_episode_indices, resolve=True)
        }
    if shard_count < 1:
        raise ValueError(f"evaluation.shard_count must be >= 1, got {shard_count}")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(
            f"evaluation.shard_index must be in [0, {shard_count}), got {shard_index}"
        )
    if shard_count > 1:
        print(
            f"Running evaluation shard {shard_index + 1}/{shard_count}.",
            flush=True,
        )
    results_path = os.path.join(log_dir_path, os.path.basename(cfg.evaluation.results_path))
    results = {}
    if os.path.exists(results_path):
        try:
            with open(results_path, 'r') as f:
                loaded_results = json.load(f)
            results = {
                key: value
                for key, value in loaded_results.items()
                if isinstance(value, dict) and {"done", "steps", "max_steps"} <= set(value)
            }
            print(f"Resuming evaluation from {results_path}: {len(results)} completed episodes.", flush=True)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Could not load existing results from {results_path}: {exc}. Starting fresh.", flush=True)
            results = {}
    episode_ordinal = 0
    for environment_name, max_steps in zip(environment_names, optimal_steps):
        for seed in cfg.evaluation.testing_seeds:
            current_episode_ordinal = episode_ordinal
            if episode_ordinal % shard_count != shard_index:
                episode_ordinal += 1
                continue
            if episode_indices is not None and current_episode_ordinal not in episode_indices:
                episode_ordinal += 1
                continue
            episode_ordinal += 1
            result_key = f"{environment_name}_{seed}"
            if result_key in results:
                print(f"Skipping completed episode: {result_key}", flush=True)
                continue
            log_subdir = os.path.join(log_dir_path, f"{environment_name}_{seed}")
            # 每个环境/seed 单独建子目录，视频和 LLM 日志只保留原文件名并重定向到该目录下。
            basefile_to_subdir_lambda = lambda file_path: os.path.join(log_subdir, os.path.basename(file_path)) if file_path is not None else None
            os.makedirs(log_subdir, exist_ok=True)
            kwargs = OmegaConf.to_container(cfg.game, resolve=True)
            # 未显式配置 max_steps 时，默认使用最优步数；再按倍率放宽评估步数上限。
            kwargs['max_steps'] = max_steps if kwargs.get('max_steps') is None else kwargs['max_steps']
            kwargs['max_steps'] *= kwargs.get('max_step_multiplier', 1)
            kwargs['seed'] = seed
            kwargs['video_path'] = basefile_to_subdir_lambda(kwargs['video_path'])
            kwargs['llm_kwargs'] = OmegaConf.to_container(cfg.llm, resolve=True)
            kwargs['llm_kwargs']['log_path'] = basefile_to_subdir_lambda(kwargs['llm_kwargs']['log_path'])
            # 评估维度参数不属于 game 配置本体，这里显式塞给 simulator/agent 使用。
            kwargs['ablation'] = OmegaConf.select(cfg, "evaluation.ablation", default="original")
            kwargs['ctx_len'] = OmegaConf.select(cfg, "evaluation.ctx_len", default=128)
            kwargs.pop('environment_name') # 评估循环已经用外层 environment_name 控制环境。
            agent_name = kwargs.pop('agent_name')
            done, steps = run_robotouille(environment_name, agent_name, **kwargs)
            results[result_key] = {'done': done, 'steps': steps, 'max_steps': kwargs['max_steps']}
            # 每局结束后立即落盘，长时间批量评估中断时仍能保留已完成结果。
            with open(results_path, 'w') as f:
                f.write(json.dumps(results, indent=4))
    accuracy = sum([result['done'] for result in results.values()]) / len(results)
    average_steps = sum([result['steps'] for result in results.values()]) / len(results)
    results["accuracy"] = accuracy
    results["average_steps"] = average_steps

    # 最终结果覆盖写入，包含每局明细和总体汇总指标。
    with open(results_path, 'w') as f:
        f.write(json.dumps(results, indent=4))


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # evaluation.evaluate 决定程序入口：False 跑单局，True 跑批量评估。
    if not cfg.evaluation.evaluate:
        play(cfg)
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
