import numpy as np
from agent_system.custom_rollout.dfs_prompts.utils import (
    _extract_action, _subsample_tree_by_value,
    _shuffle_tree, _dedup_tree_by_last_obs,
    _sort_subtree_by_len_n_action,
    _calculate_tree_size,
    _shorten_branches,
    SimpleVLMClient,
)

SOKOBAN_DFSWVALUE_TEXT_PROMPT_V4 = """
You are an expert agent operating in the Sokoban environment.

# Symbols and Their Meaning
- Walls (`#`): These block movement. You can't move through or push anything into walls.
- Floor (`_`): Open spaces where you can walk and move boxes.
- Targets (`O`): The spots where boxes need to go.
- Boxes (`X`): These are what you need to push onto the targets.
- Player (`P`): That's you! You'll move around the grid to push boxes.
- Box on Target (`√`): A box successfully placed on a target.
- Player on Target (`S`): You standing on a target.

# Goal
The goal is to push all the boxes (`X`) onto the target spots (`O`). Once all boxes are on the targets, you win!

# Rules
You can only push boxes. You can't pull them, so plan ahead to avoid getting stuck.
You can't walk through or push boxes into walls (`#`).
To avoid traps, do not push boxes into corners or against walls where they can't be moved again.

# Example
For example, in the following sokoban game:
#	 #	 #	 #	 #	 #
#	 O	 X	 _	 _	 #
#	 _	 P	 _	 _	 #
#	 #	 #	 #	 #	 #
#	 #	 #	 #	 #	 #
#	 #	 #	 #	 #	 #
The player is at (2, 2), box is at (1, 2), and target is at (1, 1). To push the box at (1, 2) onto the target at (1, 1), the player needs to move to the right of the box to (1, 3), and then push the box to the left. The correct sequence of actions for this example is: "right", "up" to get to (1, 3), then "left" to push the box at (1, 2) to (1, 1).

# Current Observation
{current_observation}

{rollouts_text}

# Now, back to the current step.
Your admissible actions are ["up", "down", "left", "right"].

Now it's your turn to make a move (choose ONE action only for the current step).
You should first reason step-by-step about the current situation — observe the positions of boxes and targets, then PARAPHRASE the "Your Own Imaginations" section and choose the best plan/action for the current step. Include ALL the plans/actions in the "Your Own Imaginations" section. DO NOT describe or suggest any actions/plans NOT MENTIONED in the "Your Own Imaginations" section. Your reasoning should following the following format:
<think>Okay, let me look at the current situation. The player is (...analyze the current situation...). Let's think about a few possible plans.

Maybe we can try moving (...first action from the "Your Own Imaginations" section). This action will lead to the state where the player is (...copy over the state after this action...). Is this a good next step? Let's think:
- After (...this action...), maybe (...copy over all the next actions and observations...). Discounted success rate if continued further: around (...copy over the discounted success rate...).
- (...continue this format to include ALL other plans mentioned in the "Your Own Imaginations" section...)

Based on these simulations, (...choose the action that yields the highest discounted success rate. if tied, select the one with the fewest steps...) is the best action for the current step. This is because (...describe the best plan(s) and copy over the resulting state(s)...), which achieves (...copy over the discounted success rate...) in (...number of steps required in the best plan...) steps.
</think>
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
""".strip()


SOKOBAN_DFSWVALUE_SUMMARY_PROMPT = """
You are an expert agent operating in the Sokoban environment.

# Symbols and Their Meaning
- Walls (`#`): These block movement. You can't move through or push anything into walls.
- Floor (`_`): Open spaces where you can walk and move boxes.
- Targets (`O`): The spots where boxes need to go.
- Boxes (`X`): These are what you need to push onto the targets.
- Player (`P`): That's you! You'll move around the grid to push boxes.
- Box on Target (`√`): A box successfully placed on a target.
- Player on Target (`S`): You standing on a target.

# Goal
The goal is to push all the boxes (`X`) onto the target spots (`O`). Once all boxes are on the targets, you win!

# Rules
You can only push boxes. You can't pull them, so plan ahead to avoid getting stuck.
You can't walk through or push boxes into walls (`#`).
To avoid traps, do not push boxes into corners or against walls where they can't be moved again.

# Example
For example, in the following sokoban game:
#	 #	 #	 #	 #	 #
#	 O	 X	 _	 _	 #
#	 _	 P	 _	 _	 #
#	 #	 #	 #	 #	 #
#	 #	 #	 #	 #	 #
#	 #	 #	 #	 #	 #
The player is at (2, 2), box is at (1, 2), and target is at (1, 1). To push the box at (1, 2) onto the target at (1, 1), the player needs to move to the right of the box to (1, 3), and then push the box to the left. The correct sequence of actions for this example is: "right", "up" to get to (1, 3), then "left" to push the box at (1, 2) to (1, 1).

# Current Observation
{current_observation}

# Next Actions and Observations
{rollouts_text}
Discounted success rate if continued further: around {branch_value:.0%}.
(Note: success rates are discounted based on how many more steps is needed to complete the task.)

# Summary
Now, your task is to summarize the above {n_rollouts} observations and actions in less than 100 words, describing useful information relevant to solving the current task. DO NOT repeat the observations verbatim. DO NOT suggest new actions. DO NOT use phrases such as "action 1", "observation 1", etc., in your summary; instead, directly describe the provided action and observations. Only extract information in the observations that you think are relevant to solving the task. Keep this description as detailed as possible, but do NOT comment on or infer information beyond the provided observations.

You MUST enclose your summary as a coherent monologue in the <summary>...</summary> tags following the format below:
<summary>
Maybe do "(...copy over action 1...)". This results in (...describe observation 1...). After that, maybe "(...copy over action 2...)", which leads to (...describe observation 2...). Next, try (...continue this format to describe all the remaining actions and observations in the 'Next Actions and Observations' section). Discounted success rate if continued further: (...copy over the discounted success rate...).
</summary>
""".strip()


def _simplify_sokoban_obs_text(obs_text: str) -> str:
    for _line in obs_text.split('\n'):
        if 'Currently,' in _line:
            return _line
    raise ValueError(f"No 'Currently,' in {obs_text=}")


def _format_sokoban_branch_prompt_messages(action_seq: list, obs_seq: list, branch_value: float):
    assert len(action_seq) + 1 == len(obs_seq), \
        f"{len(action_seq)=} + 1 neq {len(obs_seq)=}"
    curr_obs_text = obs_seq[0]
    rollout_texts = []
    for i in range(len(action_seq)):
        action = action_seq[i]
        obs_text = obs_seq[i+1]
        if i == len(action_seq) - 1:
            obs_text = obs_seq[i+1]
        else:
            obs_text = _simplify_sokoban_obs_text(obs_text)
        rollout_texts.append(f"Action {i+1}: '{action}'\nObservation {i+1}:\n{obs_text}")
    all_rollout_texts = '\n'.join(rollout_texts)
    n_actions = len(action_seq)
    main_prompt = SOKOBAN_DFSWVALUE_SUMMARY_PROMPT.format(
        current_observation=curr_obs_text,
        rollouts_text=all_rollout_texts,
        n_rollouts=n_actions,
        branch_value=branch_value,
    )
    messages = [{
        "role": "user",
        "content": main_prompt,
    }]
    return messages


def format_sokoban_dfswvalue_v1_4_prompt(
    action_seqs: list[list[dict]],
    infos: list[list[dict]],
    obss: list[list[dict]],
    max_leaf: int,
    **fmt_kwargs,
):
    """
    1. entirely describe the branch using an LLM
    2. shuffles the subsampled tree as otherwise always the first action is picked
    """
    print(f"[format_sokoban_dfswvalue_v1_4_prompt] {fmt_kwargs=}")
    all_branches = []
    for r_idx in range(len(action_seqs)):
        action_seq = action_seqs[r_idx]
        obs_seq = obss[r_idx]
        info_seq = infos[r_idx]
        action_seq_text = []
        all_obs_texts = []
        all_infos = []
        for a_idx in range(len(action_seq)):
            action = action_seq[a_idx]
            obs = obs_seq[a_idx+1]
            assert obs['image'] is None, f"Multimodality is not supported yet"
            info = info_seq[a_idx+1]
            active_mask = action['active_mask']
            is_action_valid = action['is_action_valid']
            if not is_action_valid:
                continue
            if not active_mask:
                break
            extracted_action = _extract_action(action['raw_action'])
            action_seq_text.append(extracted_action)
            all_obs_texts.append(info['_text_obs'])
            all_infos.append(info)
        if len(action_seq_text) == 0:
            continue
        all_branches.append((action_seq_text, all_obs_texts, all_infos))
    all_branches = _shorten_branches(all_branches)
    hierarchy_rollout_texts = {}
    root_action_to_obs = {}
    root_action_counts = {}
    root_action_value = {}
    for action_seq_text, all_obs_texts, all_infos in all_branches:
        first_obs_text = all_obs_texts[0]
        last_obs_text = all_obs_texts[-1]
        assert last_obs_text is not None, f"last_obs_text is None, {last_obs_text=}"
        assert first_obs_text is not None, f"first_obs_text is None, {first_obs_text=}"
        simpler_first_obs_text = _simplify_sokoban_obs_text(first_obs_text)
        simpler_first_obs_text = simpler_first_obs_text.replace('Currently,', '')
        simpler_first_obs_text = simpler_first_obs_text.replace('the player is', 'the player will be')

        root_action = action_seq_text[0]
        if root_action not in root_action_counts:
            root_action_counts[root_action] = 0
        root_action_counts[root_action] += 1
        root_action_value[root_action] = all_infos[0]['value']
        if root_action not in hierarchy_rollout_texts:
            root_action_to_obs[root_action] = simpler_first_obs_text
            hierarchy_rollout_texts[root_action] = []
        hierarchy_rollout_texts[root_action].append({
            'next_actions': action_seq_text[1:],
            'all_obs_texts': all_obs_texts,
            'last_obs': _simplify_sokoban_obs_text(last_obs_text).replace('Currently,', '').replace('the player is', 'the player will be'),
            'last_obs_value': all_infos[-1]['value'],
        })
    rollout_texts = ''
    llm_client = SimpleVLMClient(
        api_provider=fmt_kwargs['api_provider'],
        base_url=fmt_kwargs['base_url'],
        api_key=fmt_kwargs['api_key'],
        model_name=fmt_kwargs['model_name'],
        max_completion_tokens=fmt_kwargs['max_completion_tokens'],
        temperature=fmt_kwargs['temperature'],
        top_p=fmt_kwargs['top_p'],
        concurency=fmt_kwargs['concurency'],
        enable_caching=fmt_kwargs['enable_caching'],
    )
    if len(hierarchy_rollout_texts) > 0:
        full_tree_size = _calculate_tree_size(hierarchy_rollout_texts)
        subsampled_tree = _subsample_tree_by_value(hierarchy_rollout_texts, max_leaf)
        subsampled_tree = _shuffle_tree(subsampled_tree)
        subsampled_tree_size = _calculate_tree_size(subsampled_tree)
        subsampled_tree = _dedup_tree_by_last_obs(subsampled_tree)
        subsampled_tree = _sort_subtree_by_len_n_action(subsampled_tree)
        deduped_tree_size = _calculate_tree_size(subsampled_tree)
        print((
            f"[format_sokoban_dfswvalue_v1_4_prompt] "
            f"full tree size: {full_tree_size}, "
            f"subsampled tree size: {subsampled_tree_size}, "
            f"deduped tree size: {deduped_tree_size} with {len(subsampled_tree)} root actions"
        ))

        _ordered_children = []
        for root_action in subsampled_tree:
            _children = subsampled_tree[root_action]
            for _child in _children:
                _next_actions = _child['next_actions']
                if len(_next_actions) == 0:
                    continue
                _all_obs_texts = _child['all_obs_texts']
                _last_obs_value = _child['last_obs_value']
                binned_value = round(_last_obs_value / 0.1) * 0.1
                binned_value = np.clip(binned_value, a_min=0.01, a_max=1.0)
                branch_prompt_messages = _format_sokoban_branch_prompt_messages(
                    _next_actions,
                    _all_obs_texts,
                    binned_value,
                )
                llm_client.append_request(messages=branch_prompt_messages)
                _ordered_children.append(_child)
        all_branch_summaries = llm_client.get_all_responses()
        assert len(all_branch_summaries) == len(_ordered_children), \
            f"{len(all_branch_summaries)=} neq {len(_ordered_children)=}"
        for _child, _summary in zip(_ordered_children, all_branch_summaries):
            _summary = _summary.replace('</summary>', '').replace('<summary>', '').strip()
            _summary = _summary[0].lower() + _summary[1:]
            _child['branch_summary_w_value'] = _summary

        _sectioned_rollout_texts = []
        for root_action in subsampled_tree:
            _obs_text = root_action_to_obs[root_action].strip()
            _sectioned_text = (
                f"- Action for current step: {root_action}. "
                f"After this action, {_obs_text}"
            )
            _children = subsampled_tree[root_action]
            _actually_added_leaves = 0
            for _child in _children:
                _next_actions = _child['next_actions']
                if len(_next_actions) == 0:
                    continue
                _branch_summary_w_value = _child['branch_summary_w_value']
                _sectioned_text += (
                    f"\n  - After {root_action}, {_branch_summary_w_value}"
                )
                _actually_added_leaves += 1
            if _actually_added_leaves == 0:
                _obs_value = root_action_value[root_action]
                binned_value = round(_obs_value / 0.1) * 0.1
                binned_value = np.clip(binned_value, a_min=0.01, a_max=1.0)
                _sectioned_text += (
                    f"\n  - After {root_action}, discounted success rate "
                    f"if continued further: around {binned_value:.0%}."
                )
            _sectioned_rollout_texts.append(_sectioned_text.strip())
        rollout_texts = '# Your Own Imaginations:\n' + '\n'.join(_sectioned_rollout_texts)
        rollout_texts = rollout_texts + '\n' + (
            '(Note: success rates are discounted based on how many more steps is needed to complete the task.)'
        )
    init_state = infos[0][0]['_text_obs']
    for _infos in infos:
        assert _infos[0]['_text_obs'] == init_state, \
            f"init state mismatch, {_infos[0]['_text_obs']=}, {init_state=}"

    new_obs_prompt = SOKOBAN_DFSWVALUE_TEXT_PROMPT_V4.format(
        current_observation=init_state,
        rollouts_text=rollout_texts,
    )
    ### output obs_text, obs_image, obs_anchor
    return new_obs_prompt, None, init_state
