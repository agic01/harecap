import time
import argparse
import os
import re
import numpy as np
from alfworld.agents.environment import get_environment
# import alfworld.agents.modules.generic as generic

from alfworld_experiment import (
    ExperimentLogger,
    load_yaml_config,
    parse_task_types,
    recap_key_from_prefix,
    task_info_from_gamefile,
    total_games,
)
from alfworld_llm import get_model, load_local_env
from MATRIX.MATRIX.session.SessionManager import SessionManager

prefixes = {
    'pick_and_place': 'matrix_put_0',
    'pick_clean_then_place': 'matrix_clean_0',
    'pick_heat_then_place': 'matrix_heat_0',
    'pick_cool_then_place': 'matrix_cool_0',
    'look_at_obj': 'matrix_examine_0',
    'pick_two_obj': 'matrix_puttwo_0'
}
cnts = [0] * 6
rs = [0] * 6

def main():
    parser = argparse.ArgumentParser()
    # parser.add_argument("task_number", help="task number")
    parser.add_argument("config_file", help="path to config file")
    # parser.add_argument("chatbot", help="ablation type")
    # parser.add_argument("ctx_len", help="ctx_len")
    parser.add_argument("-a", "--ablation", help="ablation type", default="default")
    parser.add_argument("--task-types", default=None, help="comma separated task type ids, e.g. 1,2,3")
    parser.add_argument("--max-games", type=int, default=None, help="maximum number of episodes to run")
    parser.add_argument("--ctx-len", type=int, default=128)
    parser.add_argument("--context-token-limit", type=int, default=32000)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--max-goal-verifier-blocks",
        type=int,
        default=5,
        help="maximum root-completion blocks for ALFWorld ReCAP-GV; lower values reduce runtime",
    )
    parser.add_argument(
        "--episode-timeout-seconds",
        type=int,
        default=0,
        help="maximum wall-clock seconds per episode; 0 disables timeout",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("-p", "--params", nargs="+", metavar="my.setting=value", default=[],
                        help="override params of the config file,"
                             " e.g. -p 'training.gamma=0.95'")
    args = parser.parse_args()
    if args.num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {args.num_shards}")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"--shard-index must be in [0, {args.num_shards}), got {args.shard_index}"
        )
    load_local_env()
    config = load_yaml_config(args.config_file, args.params)

    # load config
    cur_tasks = parse_task_types(args.task_types)
    # cur_tasks = [1, 2]
    # cur_tasks = [3, 4]
    # cur_tasks = [5, 6]
    # cur_task = int(args.task_number)
    config['env']['task_types'] = cur_tasks
    # total_task = task_cnt_map[cur_tasks[0]] + task_cnt_map[cur_tasks[1]]
    total_task = total_games(cur_tasks)
    if args.max_games is not None:
        total_task = min(total_task, args.max_games)
    # config = generic.load_config()
    env_type = config['env']['type'] # 'AlfredTWEnv' or 'AlfredThorEnv' or 'AlfredHybrid'

    # setup environment
    env = get_environment(env_type)(config, train_eval='eval_out_of_distribution')
    env = env.init_env(batch_size=1)

    gv_aliases = {"goal_verified", "gv", "recap_gv", "goal_verified_nl_v1", "recap_gv_nl_v1"}
    method = "harecap" if args.ablation in {"harecap", "harecap_skill"} else (
        "recap_gv_nl_v1" if args.ablation in {"goal_verified_nl_v1", "recap_gv_nl_v1"} else (
        "recap_gv" if args.ablation in gv_aliases else "recap"
        )
    )
    if args.ablation not in {"default", "harecap", "harecap_skill", *gv_aliases}:
        method = f"recap_{args.ablation}"
    output_dir = args.output_dir or f"outputs/alfworld_qwen35/{method}"
    logger = ExperimentLogger(output_dir, method=method, model=get_model(), task_types=cur_tasks)
    completed = logger.completed_episode_ids()

    session_manager = SessionManager(rule_description="You can only pick up one item at a time. Always use Inventory to check what you have in possesion when you are not sure or plan to pick up an item.",
                                     ablation=args.ablation,
                                     ctx_len=args.ctx_len,
                                     context_token_limit=args.context_token_limit,
                                     max_goal_verifier_blocks=args.max_goal_verifier_blocks)
    
    def alfworld_run(obs, command_str, task_name, deadline=None):
        actions = []
        for i in range(1, 50):
            if deadline is not None and time.perf_counter() > deadline:
                return 0, actions, i - 1, "timeout_failure"
            action_str = session_manager.step_with_obs(f"{obs}\n\nValid Actions:\n{command_str}", command_str.split('\n'), task_name)
            if deadline is not None and time.perf_counter() > deadline:
                return 0, actions, i - 1, "timeout_failure"
            if not action_str:
                return 0, actions, i - 1, "session_ended"
            actions.append(action_str)
            obs, scores, dones, infos = env.step([action_str])
            if dones[0]:
                return scores[0], actions, i, "done"
            # get random actions from admissible 'valid' commands (not available for AlfredThorEnv)
            admissible_commands = list(infos['admissible_commands']) # note: BUTLER generates commands word-by-word without using admissible_commands
            command_str = "\n".join(admissible_commands[0])
        return 0, actions, 49, "max_steps"

    start_time = time.perf_counter()
    # for _ in range(task_cnt_map[cur_task]):
    for episode_id in range(1, total_task + 1):
        # interact
        obs, infos = env.reset()
        if (episode_id - 1) % args.num_shards != args.shard_index:
            continue
        if episode_id in completed:
            print(f"[skip] episode {episode_id} already completed in {logger.episodes_path}")
            continue
        session_manager.reset_session()
        # get random actions from admissible 'valid' commands (not available for AlfredThorEnv)
        admissible_commands = list(infos['admissible_commands']) # note: BUTLER generates commands word-by-word without using admissible_commands

        command_str = "\n".join(admissible_commands[0])
        obs = '\n'.join(obs[0].split('\n\n')[1:])
        name, task_prefix, task_label = task_info_from_gamefile(infos['extra.gamefile'][0])
        episode_started = time.perf_counter()
        r = 0
        actions = []
        steps = 0
        end_reason = "unknown_task"
        deadline = (
            episode_started + args.episode_timeout_seconds
            if args.episode_timeout_seconds and args.episode_timeout_seconds > 0
            else None
        )
        for i, (k, _v) in enumerate(prefixes.items()):
            if task_prefix == k:
                goal_match = re.search(r"Your\stask\sis\sto:\s*([a-zA-Z\s]+)", obs)
                task_goal = goal_match.group(1) if goal_match else ""
                print(task_goal)
                r, actions, steps, end_reason = alfworld_run(
                    obs,
                    command_str,
                    task_name=recap_key_from_prefix(k),
                    deadline=deadline,
                )
                rs[i] += r
                cnts[i] += 1
                break
        run_summary = session_manager.get_run_summary()
        logger.append({
            "episode_id": episode_id,
            "gamefile": infos['extra.gamefile'][0],
            "game_name": name,
            "task_prefix": task_prefix,
            "task_label": task_label,
            "reward": float(r),
            "success": bool(r),
            "steps": steps,
            "end_reason": end_reason,
            "actions": actions,
            "elapsed_sec": time.perf_counter() - episode_started,
            "episode_timeout_seconds": args.episode_timeout_seconds,
            "timeout_failure": end_reason == "timeout_failure",
            "usage": run_summary.get("usage", {}),
            "habitual_action": run_summary.get("habitual_action", {}),
            "harecap_summary_file_path": run_summary.get("summary_file_path", ""),
            "ablation": args.ablation,
            "ctx_len": args.ctx_len,
            "context_token_limit": args.context_token_limit,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "max_goal_verifier_blocks": args.max_goal_verifier_blocks,
            "episode_timeout_seconds": args.episode_timeout_seconds,
        })
        print(episode_id, 'r', r, 'rs', rs, 'cnts', cnts, 'sum(rs)/sum(cnts)', sum(rs) / sum(cnts) if sum(cnts) else 0)
        print('------------\n')
    end_time = time.perf_counter()
    logger.write_summary()
    print(f"Total execution time: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
