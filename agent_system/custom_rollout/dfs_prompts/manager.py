from agent_system.custom_rollout.dfs_prompts.sokoban_dfs_prompt import (
    format_sokoban_dfswvalue_v1_4_prompt,
)
from agent_system.custom_rollout.dfs_prompts.alfworld_dfs_prompt import (
    format_alfworld_dfswvalue_v1_prompt
)
from agent_system.custom_rollout.dfs_prompts.androidworld_dfs_prompt import (
    format_androidworld_dfswvalue_v1_prompt
)


def format_dfs_agent_prompt(
    action_seqs: list[list[dict]],
    infos: list[list[dict]],
    obss: list[list[dict]],
    prompt_name: str,
    env_name: str,
    **fmt_kwargs,
):
    ## careful that rollouts may have different length due to active_mask/won.
    assert len(action_seqs[0]) == len(obss[0]) - 1, \
        f"length mismatch, {len(action_seqs[0])=}, {len(obss[0])=}"
    assert len(action_seqs[0]) == len(infos[0]) - 1, \
        f"length mismatch, {len(action_seqs[0])=}, {len(infos[0])=}"
    
    if env_name.lower() == 'sokoban':
        if prompt_name == 'sokoban_dfswvalue_v1.4':
            return format_sokoban_dfswvalue_v1_4_prompt(action_seqs, infos, obss, **fmt_kwargs)
        else:
            raise NotImplementedError(f"prompt_name={prompt_name} is not supported for sokoban")
    elif env_name == 'alfworld/AlfredTWEnv':
        if prompt_name == 'alfworld_dfswvalue_v1':
            return format_alfworld_dfswvalue_v1_prompt(action_seqs, infos, obss, **fmt_kwargs)
        else:
            raise NotImplementedError(f"prompt_name={prompt_name} is not supported for alfworld")
    elif env_name.lower() == "androidworld":
        if prompt_name == 'androidworld_dfswvalue_v1':
            return format_androidworld_dfswvalue_v1_prompt(action_seqs, infos, obss, **fmt_kwargs)
        else:
            raise NotImplementedError(f"prompt_name={prompt_name} is not supported for androidworld")
    else:
        raise NotImplementedError(f"env_name={env_name} is not supported")