from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict
import torch
import time
import copy
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory


def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos


class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    VISUAL_TEMPLATE = {
        "default": None,
    }
    TEXT_TEMPLATE = {
        "default": (ALFWORLD_TEMPLATE_NO_HIS, ALFWORLD_TEMPLATE),
        "default_w_refl": (ALFWORLD_TEMPLATE_NO_HIS, ALFWORLD_TEMPLATE_W_REFLECTION),
        "default_w_plan_w_refl": (ALFWORLD_TEMPLATE_W_PLAN_NO_HIS, ALFWORLD_TEMPLATE_W_PLAN_W_REFLECTION),
    }
    def __init__(
        self,
        envs,
        projection_f,
        env_name,
        visual_template_key,
        text_template_key,
        max_history_length: int = 2,
    ):
        assert visual_template_key in self.VISUAL_TEMPLATE, \
            f"visual_template_key must be one of {list(self.VISUAL_TEMPLATE.keys())}"
        assert text_template_key in self.TEXT_TEMPLATE, \
            f"text_template_key must be one of {list(self.TEXT_TEMPLATE.keys())}"
        
        self.memory = SimpleMemory()
        self.max_history_length = max_history_length
        super().__init__(envs, projection_f, env_name, visual_template_key, text_template_key)
        return
    
    def reset(self, **kwargs):
        print(f"[DEBUG] AlfWorldEnvironmentManager: reset kwargs: {kwargs}")
        text_obs, image_obs, infos = self.envs.reset(**kwargs)
        self.gamefile = parse_gamefile(infos)
        # initialize the history buffer
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(text_obs)

        admissible_actions = self.envs.get_admissible_commands
        full_text_obs, build_metadatas = self.build_text_obs(text_obs, admissible_actions, init=True)
        observations = {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}

        for i, info in enumerate(infos):
            build_metadata = build_metadatas[i]
            info['task_description'] = self.tasks[i]
            info['admissible_actions'] = build_metadata['reformatted_admissible_actions']
            info['build_metadata'] = build_metadata

        self.envs.record_obs(observations, infos)
        return observations, infos
    
    def step(self, text_actions: List[str]):
        raw_actions = text_actions.copy()
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        self.memory.store({
            'text_obs': self.pre_text_obs.copy(),
            'action': actions.copy()
        })

        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions, raw_actions=raw_actions)
        self.pre_text_obs = text_obs

        admissible_actions = self.envs.get_admissible_commands
        full_text_obs, build_metadatas = self.build_text_obs(text_obs, admissible_actions)
        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        # add action_valid and other relevant task data to infos
        for i, info in enumerate(infos):
            build_metadata = build_metadatas[i]
            info['is_action_valid'] = to_numpy(valids[i])
            # hard to say if it's effective since exploration is needed. so just use action_valid
            info['action_is_effective'] = valids[i] == 1
            info['task_description'] = self.tasks[i]
            info['admissible_actions'] = build_metadata['reformatted_admissible_actions']
            info['build_metadata'] = build_metadata

        next_observations = {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}
        self.envs.record_obs(next_observations, infos, rewards=rewards, dones=dones)

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")

    def build_text_obs(
        self,
        text_obs: List[str],
        admissible_actions: List[List[str]],
        init: bool = False,
    ) -> Tuple[List[str], List[dict]]:
        """
        This function builds the text observation for the agent.
        To make postprocessing/reproduction easier, also save build information such as
        step_count, history_length, action_history, current_step, etc.
        """
        postprocess_text_obs = []
        build_metadatas = []
        if not init and self.max_history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.max_history_length,
                obs_key="text_obs",
                action_key="action"
            )
            
        text_template_no_his, text_template_with_his = self.TEXT_TEMPLATE[self.text_template_key]
        for i, _ in enumerate(text_obs):
            # exclude 'help' in admissible_actions[i]
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')

            if init or self.max_history_length <= 0:
                obs = text_template_no_his.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
                build_metadata = {
                    "step_count": 0,
                    "history_length": 0,
                    "action_history": [],
                    "current_step": 1,
                    "reformatted_admissible_actions": reformatted_admissible_actions,
                }
            else:
                obs = text_template_with_his.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
                build_metadata = {
                    "step_count": len(self.memory[i]),
                    "history_length": valid_lens[i],
                    "action_history": memory_contexts[i],
                    "current_step": len(self.memory[i]) + 1,
                    "reformatted_admissible_actions": reformatted_admissible_actions,
                }
            postprocess_text_obs.append(obs)
            build_metadatas.append(build_metadata)
        return postprocess_text_obs, build_metadatas

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                # Process game file if it exists
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return  # Exit after finding the first active mask

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


class SokobanEnvironmentManager(EnvironmentManagerBase):
    ACTION_LOOKUP = {
        0: "Still",
        1: "Up",
        2: "Down",
        3: "Left",
        4: "Right",
    }
    VISUAL_TEMPLATE = {
        "default": SOKOBAN_VISUAL_TEMPLATE,
        ## newly added
        "world_model": SOKOBAN_VISUAL_WORLD_MODEL_TEMPLATE,
        "wm_simulate": SOKOBAN_VISUAL_WM_SIMULATE_TEMPLATE,
    }
    TEXT_TEMPLATE = {
        "default": (SOKOBAN_TEMPLATE_NO_HIS, SOKOBAN_TEMPLATE),
        "one_shot": (SOKOBAN_TEMPLATE_NO_HIS_ONESHOT, SOKOBAN_TEMPLATE_ONESHOT),
        "one_shot_w_plan": (SOKOBAN_TEMPLATE_NO_HIS_ONESHOT_W_PLAN, SOKOBAN_TEMPLATE_ONESHOT_W_PLAN),
        "one_shot_w_refl": (SOKOBAN_TEMPLATE_NO_HIS_ONESHOT, SOKOBAN_TEMPLATE_ONESHOT_W_REFLECTION),
        "one_shot_w_simu1": (SOKOBAN_TEMPLATE_NO_HIS_ONESHOT_W_SIMU1, SOKOBAN_TEMPLATE_ONESHOT_W_SIMU1),
        "one_shot_w_simu2": (SOKOBAN_TEMPLATE_NO_HIS_ONESHOT_W_SIMU2, SOKOBAN_TEMPLATE_ONESHOT_W_SIMU2),
    }
    
    def __init__(
        self,
        envs,
        projection_f,
        env_name,
        visual_template_key,
        text_template_key,
        max_history_length: int = 2,
    ):
        assert visual_template_key in self.VISUAL_TEMPLATE, \
            f"visual_template_key must be one of {list(self.VISUAL_TEMPLATE.keys())}"
        assert text_template_key in self.TEXT_TEMPLATE, \
            f"text_template_key must be one of {list(self.TEXT_TEMPLATE.keys())}"
        
        self.is_multi_modal = envs.mode == 'rgb_array'
        self.max_history_length = max_history_length
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, env_name, visual_template_key, text_template_key)

        print((
            f"[SOKOBAN] {self.visual_template_key=}, {self.text_template_key=}, "
            f"{self.is_multi_modal=}, {self.max_history_length=}"
        ))
        return

    def reset(self, **kwargs):
        print(f"[SOKOBAN] reset kwargs: {kwargs}")
        obs, infos = self.envs.reset(**kwargs)
        if self.is_multi_modal:
            obs = np.array(obs, obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            observations = {
                'text': self.build_text_obs(infos, init=True),
                'image': obs,
                'anchor': obs
            }
        else:
            self.pre_text_obs = obs
            observations = {
                'text': self.build_text_obs(infos, obs, init=True),
                'image': None,
                'anchor': obs
            }
        self.envs.record_obs(observations, infos)

        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        raw_actions = text_actions.copy()
        actions, valids = self.projection_f(text_actions)
        ## store (prev_s, a) into memory so that we can format prompt new s 
        self.memory.store({
            'text_obs': self.pre_text_obs.copy(),
            'action': [self.ACTION_LOOKUP[act] for act in actions]
        })

        next_obs, rewards, dones, infos = self.envs.step(actions, raw_actions=raw_actions)
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        if self.is_multi_modal:
            next_obs = np.array(next_obs, next_obs[0].dtype)
            # self.save_to_history_buffer(self.pre_text_obs, actions)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            next_observations = {
                'text': self.build_text_obs(infos),
                'image': next_obs,
                'anchor': next_obs 
            }
        else:
            # self.save_to_history_buffer(self.pre_text_obs, actions)
            self.pre_text_obs = next_obs
            next_observations = {
                'text': self.build_text_obs(infos, next_obs),
                'image': None, 
                'anchor': next_obs 
            }
        self.envs.record_obs(next_observations, infos, rewards=rewards, dones=dones)

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(self, infos, text_obs: List[str]=None, init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []

        if not init and self.max_history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                history_length=self.max_history_length,
                obs_key="text_obs",
                action_key="action"
            )
            
        visual_template = self.VISUAL_TEMPLATE[self.visual_template_key]
        text_template_no_his, text_template_with_his = self.TEXT_TEMPLATE[self.text_template_key]
        for i in range(len(infos)):
            if init or self.max_history_length <= 0:
                if self.is_multi_modal:
                    obs = visual_template
                else:
                    obs = text_template_no_his.format(
                        current_observation=text_obs[i],
                    )
            else:
                if self.is_multi_modal:
                    obs = visual_template
                else:
                    obs = text_template_with_his.format(
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def get_wm_training_template(self):
        return SOKOBAN_WORLD_MODEL_TRAINING_TEMPLATE


class AndroidWorldEnvironmentManager(EnvironmentManagerBase):
    VISUAL_TEMPLATE = {
        "ui_tars": (ANDROID_UITARS_VISUAL_TEMPLATE_NO_HIS, ANDROID_UITARS_VISUAL_TEMPLATE),
        "qwen2.5_vl": (ANDROID_QWEN25VL_VISUAL_TEMPLATE_NO_HIS, ANDROID_QWEN25VL_VISUAL_TEMPLATE),
        "qwen2.5_vl_nothink": (ANDROID_QWEN25VL_VISUAL_TEMPLATE_NO_THINK_NO_HIS, ANDROID_QWEN25VL_VISUAL_TEMPLATE_NO_THINK),
        "qwen2.5_vl_noconclusion": (ANDROID_QWEN25VL_VISUAL_TEMPLATE_NO_CONCLUSION_NO_HIS, ANDROID_QWEN25VL_VISUAL_TEMPLATE_NO_CONCLUSION),
        "qwen2.5_vl_wobs": (ANDROID_QWEN25VL_VISUAL_TEMPLATE_WOBS_NO_HIS, ANDROID_QWEN25VL_VISUAL_WOBS_TEMPLATE),
        "qwen2.5_vl_wobs_wguide": (ANDROID_QWEN25VL_VISUAL_TEMPLATE_WOBS_WGUIDELINES_NO_HIS, ANDROID_QWEN25VL_VISUAL_WOBS_WGUIDELINES_TEMPLATE),
    }
    TEXT_TEMPLATE = {
        "default": (None, None),
    }
    def __init__(
        self,
        envs,
        projection_f,
        env_name,
        visual_template_key,
        text_template_key,
        max_history_length: int = 2,
    ):
        assert visual_template_key in self.VISUAL_TEMPLATE, \
            f"visual_template_key must be one of {list(self.VISUAL_TEMPLATE.keys())}"
        assert text_template_key in self.TEXT_TEMPLATE, \
            f"text_template_key must be one of {list(self.TEXT_TEMPLATE.keys())}"
        
        self.memory = SimpleMemory()
        self.max_history_length = max_history_length
        self.is_multi_modal = envs.mode == 'screenshot'

        self.__non_empty_obs_for_padding = None
        super().__init__(envs, projection_f, env_name, visual_template_key, text_template_key)
        return
    
    def _pad_error_obs(self, obss: list, infos: list):
        error_env_idx = [obs is None for obs in obss]
        padded_obs = []
        if self.__non_empty_obs_for_padding is None:
            for obs in obss:
                if obs is not None:
                    self.__non_empty_obs_for_padding = obs
                    break
        
        for obs, info in zip(obss, infos):
            if obs is None:
                tmp_obs = copy.deepcopy(self.__non_empty_obs_for_padding)
                tmp_obs['text'] = info.get('error_msg', 'An environment error occurred.')
                padded_obs.append(tmp_obs)
                info['error'] = True
            else:
                padded_obs.append(obs)
        return padded_obs, error_env_idx
    
    def reset(self, **kwargs):
        print(f"[DEBUG] AndroidWorldEnvironmentManager: reset kwargs: {kwargs}")
        _start_time = time.time()
        obss, infos = self.envs.reset(**kwargs)
        obss, error_env_idx = self._pad_error_obs(obss, infos)
        text_obs = [obs['text'] for obs in obss]
        # initialize the history buffer
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(infos)

        full_text_obs, build_metadatas = self.build_text_obs(
            text_obs, init=True
        )
        if self.is_multi_modal:
            image_obs = [obs['image'] for obs in obss]
            _obs = np.array(image_obs, image_obs[0].dtype)
            observations = {'text': full_text_obs, 'image': _obs, 'anchor': _obs}
        else:
            observations = {'text': full_text_obs, 'image': None, 'anchor': text_obs}

        for i, info in enumerate(infos):
            build_metadata = build_metadatas[i]
            info['task_description'] = self.tasks[i]
            info['build_metadata'] = build_metadata

        self.envs.record_obs(observations, infos)

        _elapsed_time = time.time() - _start_time
        print(f"[DEBUG] AndroidWorldEnvironmentManager: reset {_elapsed_time=:.2f} took seconds")
        return observations, infos
    
    def _postprocess_action_for_memory(self, action_parser: str, actions: list[str]):
        if action_parser == "ui_tars":
            from agent_system.environments.env_package.androidworld.ui_tars_utils import add_box_token
            actions = [add_box_token(action) for action in actions]
        elif action_parser == "qwen2.5_vl":
            from agent_system.environments.env_package.androidworld.qwen25vl_utils import extract_action_for_history
            if self.visual_template_key == "qwen2.5_vl_nothink" or self.visual_template_key == "qwen2.5_vl_noconclusion":
                actions = [extract_action_for_history(action, use_conclusion=False, use_observation=False) for action in actions]
            elif self.visual_template_key == "qwen2.5_vl_wobs" or self.visual_template_key == "qwen2.5_vl_wobs_wguide":
                actions = [extract_action_for_history(action, use_conclusion=True, use_observation=True) for action in actions]
            else:
                actions = [extract_action_for_history(action) for action in actions]
        return actions
    
    def step(self, text_actions: List[str], need_rendering: bool = True):
        """
        Args:
            text_actions (List[str]): _description_
            need_rendering (bool, optional): whether the obs output actually is a real screenshot. Defaults to True.
        """
        _start_time = time.time()
        raw_actions = text_actions.copy()
        actions, _ = self.projection_f(text_actions)
        self.memory.store({
            'text_obs': self.pre_text_obs.copy(),
            'action': self._postprocess_action_for_memory(self.envs.action_parser, actions)
        })

        obss, rewards, dones, infos = self.envs.step(
            actions, raw_actions=raw_actions, need_rendering=need_rendering
        )
        obss, error_env_idx = self._pad_error_obs(obss, infos)
        text_obs = [obs['text'] for obs in obss]
        self.pre_text_obs = text_obs

        full_text_obs, build_metadatas = self.build_text_obs(text_obs)

        # add action_valid and other relevant task data to infos
        for i, info in enumerate(infos):
            build_metadata = build_metadatas[i]
            assert 'is_action_valid' in info, "AndroidWorldEnv should provide is_action_valid itself"
            info['build_metadata'] = build_metadata

        if self.is_multi_modal:
            image_obs = [obs['image'] for obs in obss]
            image_obs = np.array(image_obs, image_obs[0].dtype)
            next_observations = {'text': full_text_obs, 'image': image_obs, 'anchor': image_obs}
        else:
            next_observations = {'text': full_text_obs, 'image': None, 'anchor': text_obs}
        self.envs.record_obs(next_observations, infos, rewards=rewards, dones=dones)

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        _elapsed_time = time.time() - _start_time
        print(f"[DEBUG] AndroidWorldEnvironmentManager: step {_elapsed_time=:.2f} took seconds")
        return next_observations, rewards, dones, infos
    
    def extract_task(self, infos: List[dict]):
        for info in infos:
            task_description = info['instruction']
            self.tasks.append(task_description)
        return

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False,
    ) -> Tuple[List[str], List[dict]]:
        """
        This function builds the text observation for the agent.
        To make postprocessing/reproduction easier, also save build information such as
        step_count, history_length, action_history, current_step, etc.
        """
        postprocess_text_obs = []
        build_metadatas = []
        if not init and self.max_history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.max_history_length,
                obs_key=None,  # only fetch past actions
                action_key="action",
                return_raw="qwen2.5_vl" in self.visual_template_key
            )
            
        # text_template_no_his, text_template_with_his = self.TEXT_TEMPLATE[self.text_template_key]
        visual_template_no_his, visual_template_with_his = self.VISUAL_TEMPLATE[self.visual_template_key]
        for i, _ in enumerate(text_obs):
            if init or self.max_history_length <= 0:
                obs = visual_template_no_his.format(
                    task_description=self.tasks[i],
                )
                build_metadata = {
                    "step_count": 0,
                    "history_length": 0,
                    "action_history": [],
                    "current_step": 1,
                }
            else:
                if "qwen2.5_vl" in self.visual_template_key:
                    act_lines = [f"Step {raw_mem['step_num']}: {raw_mem['act']}" for raw_mem in memory_contexts[i]]
                    act_history = "; ".join(act_lines)
                    obs = visual_template_with_his.format(
                        task_description=self.tasks[i],
                        action_history=act_history,
                    )
                    build_metadata = {
                        "step_count": len(self.memory[i]),
                        "history_length": valid_lens[i],
                        "action_history": act_history,
                        "current_step": len(self.memory[i]) + 1,
                    }
                elif self.visual_template_key == "ui_tars":
                    obs = visual_template_with_his.format(
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                    )
                    build_metadata = {
                        "step_count": len(self.memory[i]),
                        "history_length": valid_lens[i],
                        "action_history": memory_contexts[i],
                        "current_step": len(self.memory[i]) + 1,
                    }
                else:
                    raise ValueError(f"Unsupported visual template key: {self.visual_template_key}")
            postprocess_text_obs.append(obs)
            build_metadatas.append(build_metadata)
        return postprocess_text_obs, build_metadatas


def make_envs(config):
    """
    Create enviroments 
    """ 
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    if "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': 'eval_in_distribution', # 'eval_in_distribution' or 'eval_out_of_distribution'
            'max_steps': config.env.max_steps,
            'train_split': config.env.alfworld.train_split,
            'test_split': config.env.alfworld.test_split,
        }
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs)
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=env_kwargs)
        
        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(
            _envs,
            projection_f,
            config.env.env_name,
            config.env.visual_template_key,
            config.env.text_template_key,
            config.env.max_history_length
        )
        val_envs = AlfWorldEnvironmentManager(
            _val_envs, projection_f,
            config.env.env_name,
            config.env.visual_template_key,
            config.env.text_template_key,
            config.env.max_history_length
        )
        return envs, val_envs
    elif "sokoban" in config.env.env_name.lower():
        from agent_system.environments.env_package.sokoban import build_sokoban_envs, sokoban_projection
        env_kwargs = {
            'dim_room': config.env.sokoban.dim_room,
            'num_boxes': config.env.sokoban.num_boxes,
            'max_steps': config.env.max_steps,
            'search_depth': config.env.sokoban.search_depth,
            'num_gen_steps': config.env.sokoban.num_gen_steps
        }
        _envs = build_sokoban_envs(config.env.seed, config.data.train_batch_size, group_n, mode=config.env.sokoban.mode, is_train=True, env_kwargs=env_kwargs)
        _val_envs = build_sokoban_envs(config.env.seed + 1000, config.data.val_batch_size, 1, mode=config.env.sokoban.mode, is_train=False, env_kwargs=env_kwargs)
        
        projection_f = partial(sokoban_projection)
        envs = SokobanEnvironmentManager(
            _envs, projection_f,
            config.env.env_name,
            config.env.visual_template_key,
            config.env.text_template_key,
            config.env.max_history_length
        )
        val_envs = SokobanEnvironmentManager(
            _val_envs, projection_f,
            config.env.env_name,
            config.env.visual_template_key,
            config.env.text_template_key,
            config.env.max_history_length
        )
        return envs, val_envs
    elif "androidworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.androidworld import build_androidworld_envs, androidworld_projection
        train_tasks_path = config.env.androidworld.train_tasks_path
        test_tasks_path = config.env.androidworld.test_tasks_path
        env_urls = config.env.androidworld.env_urls

        mode = config.env.androidworld.observation_type
        env_kwargs = {
            'action_parser': config.env.androidworld.action_parser,
            'max_steps': config.env.max_steps,
            'manager_vm_urls': config.env.androidworld.manager_vm_urls,
            'n_close_before_full_reset': config.env.androidworld.n_close_before_full_reset,
        }
        _envs = build_androidworld_envs(
            train_tasks_path, env_urls, config.env.seed, config.data.train_batch_size, group_n, mode,
            is_train=True, env_kwargs=env_kwargs
        )
        _val_envs = build_androidworld_envs(
            test_tasks_path, env_urls, config.env.seed + 1000, config.data.val_batch_size, 1, mode,
            is_train=False, env_kwargs=env_kwargs
        )
        
        projection_f = partial(androidworld_projection)
        envs = AndroidWorldEnvironmentManager(
            _envs,
            projection_f,
            config.env.env_name,
            config.env.visual_template_key,
            config.env.text_template_key,
            config.env.max_history_length
        )
        val_envs = AndroidWorldEnvironmentManager(
            _val_envs, projection_f,
            config.env.env_name,
            config.env.visual_template_key,
            config.env.text_template_key,
            config.env.max_history_length
        )
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)


