import os
import argparse
import json
import openai
import tiktoken
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alfworld_experiment import (
    ExperimentLogger,
    load_yaml_config,
    parse_task_types,
    task_info_from_gamefile,
    total_games,
)
from alfworld_llm import (
    build_completion_kwargs,
    create_openai_client,
    get_context_token_limit,
    get_model,
    load_local_env,
    trim_history_to_token_budget,
)


# 1) Define model pricing (per 1 000 tokens)
MODEL_PRICING = {
    "gpt-4o": {
        "prompt": 0.0025,     # $0.03 per 1 000 prompt tokens
        "completion": 0.01  # $0.06 per 1 000 completion tokens
    },
    "gpt-4.1": {
        "prompt": 0.002,
        "completion": 0.008
    },
    # add other models/prices here…
}

def count_chat_tokens(messages, model):
    """Count tokens in a list of chat messages for the given model."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    # per OpenAI chat-token guidelines:
    tokens_per_message = 3
    tokens_per_name    = 1
    total = 0
    for msg in messages:
        total += tokens_per_message
        for k, v in msg.items():
            total += len(enc.encode(v))
            if k == "name":
                total += tokens_per_name
    total += 3  # assistant priming
    return total

usage_history = []
log_cost = False

def save_cost_to_json(file_path: str = "cost.json"):
    """
     json 
    """
    with open(file_path, "w") as f:
        json.dump(usage_history, f, ensure_ascii=False, indent=4)

load_local_env()
client = create_openai_client()


def llm(histroy, stop=["\n"], model=None):
    model = model or get_model()
    success = False
    while not success:
        try:
            trimmed_history = trim_history_to_token_budget(
                histroy,
                model,
                get_context_token_limit(),
            )
            histroy[:] = trimmed_history
            if log_cost:
                prompt_tokens = count_chat_tokens(histroy, model)
            
            response = client.chat.completions.create(
                **build_completion_kwargs(
                    messages=histroy,
                    model=model,
                    stop=stop,
                    response_format={"type": "json_object"},
                )
            )
                        
            response = response.choices[0].message.content
            
            histroy.append({'role': 'assistant', 'content': response})
            success = True
        except openai.BadRequestError as e:
            error_code = e.code
            error_text = str(e).lower()
            if (
                error_code == 'context_length_exceeded'
                or 'maximum context length' in error_text
                or ('context' in error_text and 'tokens' in error_text)
            ):
                assert len(histroy) > 3, "The starter prompt is too long."
                # Remove the first and second element
                del histroy[2:34]

            else:
                raise e # Raise other errors for user to handle
        except Exception as e:
            
            raise e
        if log_cost:
            # 4) Count completion tokens
            try:
                enc = tiktoken.encoding_for_model(model)
            except KeyError:
                enc = tiktoken.get_encoding("cl100k_base")
            completion_tokens = len(enc.encode(response))
            total_tokens = prompt_tokens + completion_tokens
            
            # 5) Compute cost
            pricing = MODEL_PRICING.get(model, {})
            prompt_cost = prompt_tokens/1_000 * pricing.get("prompt", 0)
            completion_cost = completion_tokens/1_000 * pricing.get("completion", 0)
            cost = prompt_cost + completion_cost
        
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "prompt_cost": prompt_cost,
                "completion_cost": completion_cost,
                "cost_usd": cost
            }
            usage_history.append(usage)
    return response

from alfworld.agents.environment import get_environment
env = None

import re
_quad_fence = re.compile(r'`+(?:json)?', re.IGNORECASE)
#from prompts import get_few_shot

def remove_json_fence(text: str) -> str:
    """
    Remove the JSON fence from the text.
    """
    # Remove the JSON fence
    text = _quad_fence.sub('', text)
    return text



def process_ob(ob):
    if ob.startswith('You arrive at loc '):
        ob = ob[ob.find('. ')+2:]    
    return ob


prompt_file = Path(__file__).with_name('alfworld_3prompts_act.json')
#prompt_file = 'alfworld_3prompts_act.json'
with open(prompt_file, 'r', encoding='utf-8') as f:
    d = json.load(f)

def generate_init_prompt(init_obs: str):

    return f"""
        
Here's the rule of the environment:
You can only pick up one item at a time. Always use Inventory to check what you have in possesion when you are not sure or plan to pick up an item.

Generate a json object with 'thought' and 'action' fields. The action must exactly match one valid action. For example:

{{"thought": "I need to inspect a likely location.", "action": "go to cabinet 1"}}

Here is the task.

{init_obs}
"""

def alfworld_run(history, to_print=True, ob='', valid_actions=''):
    if to_print:
        sys.stdout.flush()
    i = 0
    actions = []
    thoughts = []
    valid_action_list = valid_actions.split('\n') if isinstance(valid_actions, str) else list(valid_actions)
    while i < 50:
        action_str = llm(history, stop=None).strip()

        try:
            response = json.loads(remove_json_fence(action_str))
        except Exception as e:
            response = {'action': 'json parse error', 'error_message': str(e)}
            
            
        done = False
        if response.get('thought'):
            thoughts.append(str(response.get('thought')))
        if 'action' in response:
            action = response['action']
            if not action:
                action = 'error'
            
            if 'error_message' in response:
                ob = f"""Your output is not a valid JSON object. Please ensure your output is a valid JSON object with an 'action' field."""    
                i += 1
            elif action not in valid_action_list:
                i += 1
                ob = f"""{ob}
Because your output is not included in the valid actions provided in the observation. Your assumptions may not be valid.
Potential cause of the problem might be:
1. The action name is not the EXACT match of the valid action name.
Valid Actions:
{valid_actions}
"""
            else:
                observation, reward, done, info = env.step([action])
                valid_actions = "\n".join(info['admissible_commands'][0])
                valid_action_list = info['admissible_commands'][0]
                ob, reward, done = process_ob(observation[0]), info['won'][0], done[0]
                ob = f"{ob}\n\nValid Actions:\n{valid_actions}"
                i += 1
            actions.append(action)
                
            if to_print:
                print(f'Act {i}: {action}')
                sys.stdout.flush()
        
        if 'think' in response:
            ob = 'OK.'

        history.append({"role": "user", "content": ob})
        if done:
            return reward, actions, thoughts, i, "done"
    return 0, actions, thoughts, i, "max_steps"


prefixes = {
    'pick_and_place': 'put',
    'pick_clean_then_place': 'clean',
    'pick_heat_then_place': 'heat',
    'pick_cool_then_place': 'cool',
    'look_at_obj': 'examine',
    'pick_two_obj': 'puttwo'
}
cnts = [0] * 6
rs = [0] * 6


def parse_fewshot_to_json(fewshot_str):
    """
    Parses a few-shot string into a dictionary.
    The expected format is:
    - Each example is separated by two newlines.
    - Each example has a 'role' and 'content'.
    """
    examples = fewshot_str.strip().split('\n')
    user_start = examples[0] + '\n' + examples[1]
    parsed_examples = []
    
    #start from line 2 to skip the first example
    for i in range(2, len(examples)):
        line = examples[i].strip()


def parse_fewshot(fewshot_str):
    fewshot_lines = fewshot_str.strip().split('\n')
    n = len(fewshot_lines)
    i = 0
    ans = []
    is_last_think = False
    while i < n:
        l = i
        i += 1
        while i < n and not (fewshot_lines[i][:4] == 'user' or fewshot_lines[i][:9] == 'assistant'):
            i += 1
        tmp = '\n'.join(fewshot_lines[l:i])
        if tmp[:4] == 'user':
            if is_last_think:
                continue
            
            ans.append({'role': 'user', 'content': tmp[5:].strip()})
        elif tmp[:9] == 'assistant':
            start = tmp[10:].strip()
            if start.startswith('think:'):
                is_last_think = True
                continue
            else:
                is_last_think = False
                content = json.dumps({'action': start})
            ans.append({'role': 'assistant', 'content': content})
    return ans


def main():
    global env
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", help="path to config file")
    parser.add_argument("--task-types", default=None, help="comma separated task type ids, e.g. 1,2,3")
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--method-name", default="cot")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("-p", "--params", nargs="+", metavar="my.setting=value", default=[])
    args = parser.parse_args()
    if args.num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {args.num_shards}")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"--shard-index must be in [0, {args.num_shards}), got {args.shard_index}"
        )

    task_types = parse_task_types(args.task_types)
    config = load_yaml_config(args.config_file, args.params)
    config['env']['task_types'] = task_types
    total = total_games(task_types)
    if args.max_games is not None:
        total = min(total, args.max_games)

    env_type = config['env']['type']
    env = get_environment(env_type)(config, train_eval="eval_out_of_distribution")
    env = env.init_env(batch_size=1)

    output_dir = args.output_dir or f"outputs/alfworld_qwen35/{args.method_name}"
    logger = ExperimentLogger(output_dir, method=args.method_name, model=get_model(), task_types=task_types)
    completed = logger.completed_episode_ids()

    start_time = time.perf_counter()
    for episode_id in range(1, total + 1):
        ob, info = env.reset()
        if (episode_id - 1) % args.num_shards != args.shard_index:
            continue
        if episode_id in completed:
            print(f"[skip] episode {episode_id} already completed in {logger.episodes_path}")
            continue
        ob = '\n'.join(ob[0].split('\n\n')[1:])
        valid_actions = "\n".join(info['admissible_commands'][0])
        name, task_prefix, task_label = task_info_from_gamefile(info['extra.gamefile'][0])
        print(name)
        r = 0
        actions = []
        thoughts = []
        steps = 0
        end_reason = "unknown_task"
        episode_started = time.perf_counter()
        for i, (k, v) in enumerate(prefixes.items()):
            if task_prefix == k:
                history = []
                fewshot0 = d[f'react_{v}_0']
                fewshot_list = parse_fewshot(fewshot0)
                fewshot0 = '\n'.join(f"{msg['role']}: {msg['content']}" for msg in fewshot_list)
                history.append({"role": "user", "content": f"Interact with a household to solve a task. Return a json object with 'thought' and 'action' fields. Here is one example.\n{fewshot0}"})
                history.append({"role": "user", "content": generate_init_prompt(f"{ob}\n\nValid Actions:\n{valid_actions}")})
                print(k, v)
                r, actions, thoughts, steps, end_reason = alfworld_run(history, ob=ob, valid_actions=valid_actions)
                rs[i] += r
                cnts[i] += 1
                break
        logger.append({
            "episode_id": episode_id,
            "gamefile": info['extra.gamefile'][0],
            "game_name": name,
            "task_prefix": task_prefix,
            "task_label": task_label,
            "reward": float(r),
            "success": bool(r),
            "steps": steps,
            "end_reason": end_reason,
            "actions": actions,
            "thoughts": thoughts,
            "elapsed_sec": time.perf_counter() - episode_started,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
        })
        print(episode_id, 'r', r, 'rs', rs, 'cnts', cnts, 'sum(rs)/sum(cnts)', sum(rs) / sum(cnts) if sum(cnts) else 0)
        print('------------\n')

    if log_cost:
        log_cost_json_file_path = Path(output_dir) / f"cost_{args.method_name}.json"
        save_cost_to_json(str(log_cost_json_file_path))
    logger.write_summary()
    print(f"Total execution time: {time.perf_counter() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
