set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=XFORMERS

util_model_api_provider=openai
util_model_base_url=http://127.0.0.1:55550/v1
util_model_name=qwen3-235b-a22b-instruct-2507
util_model_max_threads=32
util_model_response_length=1024
util_model_temperature=0.1
util_model_enable_caching=False

use_openai_api=True
api_provider=openai
processor_model_path=Qwen/Qwen2.5-VL-7B-Instruct
model_id=Qwen2.5-VL-7B-Instruct
base_url=http://127.0.0.1:12345/v1
api_key=empty
#### SATURN
# base_url="https://qwen3-235b-a22b-instruct-2507.nvidia-oci.saturnenterprise.io/v1"
# base_url="https://pd-xy243-gpt-oss-12-d223738121d0418e98de9d14d7803154.nvidia-oci.saturnenterprise.io/v1"
# api_key=${SATURN_API_KEY}
# processor_model_path=jasonyux/DeepSeek-V3-0324-AWQ
# model_id=gpt-oss-120b
# model_id=deepseek-v3-0324-awq
#### TOGETHER
# base_url="https://api.together.xyz/v1"
# api_key=${TOGETHER_API_KEY}
# processor_model_path=jasonyux/DeepSeek-V3-0324-AWQ
# model_id=deepseek-ai/DeepSeek-V3
#### OPENAI
# base_url="https://api.openai.com/v1"
# api_key=$OPENAI_API_KEY
# processor_model_path=jasonyux/DeepSeek-V3-0324-AWQ
# model_id=gpt-5-mini-2025-08-07
# model_id=gpt-4o-2024-11-20

max_threads=16
save_raw_trajectory=True
test_mode=False


## the custom inference script only works with training dataset
## so we input train_dataset=val_dataset to enable test mode
val_data_size=128
val_batch_size=128
train_data_size=$val_data_size
train_batch_size=$val_batch_size


val_dset_fpath=data/verl-agent/text/test_sokoban_${val_data_size}.parquet
train_dset_fpath=$val_dset_fpath


num_boxes=1
# num_boxes=2
dim_room='[6, 6]'
num_gen_steps=20 # int(1.7*(room[0]+room[1]))
# dim_room='[8, 8]'
# num_gen_steps=27 # int(1.7*(room[0]+room[1]))
env_id=sokoban-enhanced-text-6x6-${num_boxes}boxes
env_mode=tiny_rgb_array_enhanced # text
max_steps=15
max_history_length=0
text_template_key="one_shot"
# text_template_key="one_shot_w_plan"
max_prompt_length=2048  # be careful deeper simulation will make the prompt too long
response_length=1024
temperature=1.0
n_repeats=1


## obv we don't do any optimization, but this is useful for measurement
enable_additional_rewards=False
addit_reward_parser=llm_e2e
penalize_unparsable_response=False
penalize_duplicate_simulations=False
penalize_incorrect_final_simulation=False
reward_good_final_simulation=False


model_id_save=$(echo $model_id | tr / -) # replace / with - in model_id
exp_name=$env_id-$model_id_save-step${max_steps}_temp${temperature}
wandb_project=dyna_rl
wandb_name=$exp_name
wandb_log_n_trajectories=1
output_dir=data/tests/$env_id/react-$model_id_save-${text_template_key}-step${max_steps}_hist${max_history_length}_temp${temperature}

export WANDB_RUN_GROUP=${env_id}_verlagent_test

rm -f logs/$exp_name.log

# the other paper says it needs 50 steps on average on this env
# wandb_project=$wandb_project \
# wandb_name=$wandb_name \
# wandb_log_n_trajectories=$wandb_log_n_trajectories \
python inference/custom_inference.py \
    output_dir=$output_dir \
    n_repeats=$n_repeats \
    test_mode=$test_mode \
    save_raw_trajectory=$save_raw_trajectory \
    data.train_files=$train_dset_fpath \
    data.val_files=$val_dset_fpath \
    data.train_batch_size=$train_batch_size \
    data.val_batch_size=1 \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$processor_model_path \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.openai_api_client.enable=$use_openai_api \
    actor_rollout_ref.rollout.openai_api_client.provider=$api_provider \
    actor_rollout_ref.rollout.openai_api_client.base_url=$base_url \
    actor_rollout_ref.rollout.openai_api_client.api_key=$api_key \
    actor_rollout_ref.rollout.openai_api_client.model_name=$model_id \
    actor_rollout_ref.rollout.openai_api_client.max_threads=$max_threads \
    actor_rollout_ref.rollout.val_kwargs.temperature=$temperature \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    algorithm.additional_rewards.enable=$enable_additional_rewards \
    algorithm.additional_rewards.tree_parser=$addit_reward_parser \
    algorithm.additional_rewards.penalize_duplicate_simulations=$penalize_duplicate_simulations \
    algorithm.additional_rewards.penalize_unparsable_response=$penalize_unparsable_response \
    algorithm.additional_rewards.penalize_incorrect_final_simulation=$penalize_incorrect_final_simulation \
    algorithm.additional_rewards.reward_good_final_simulation=$reward_good_final_simulation \
    algorithm.util_llm.response_length=$util_model_response_length \
    algorithm.util_llm.temperature=$util_model_temperature \
    algorithm.util_llm.openai_api_client.provider=$util_model_api_provider \
    algorithm.util_llm.openai_api_client.base_url=$util_model_base_url \
    algorithm.util_llm.openai_api_client.model_name=$util_model_name \
    algorithm.util_llm.openai_api_client.max_threads=$util_model_max_threads \
    algorithm.util_llm.openai_api_client.enable_caching=$util_model_enable_caching \
    agent.algorithm=react \
    env.env_name=Sokoban \
    env.seed=0 \
    env.max_steps=$max_steps \
    env.max_history_length=$max_history_length \
    env.text_template_key=$text_template_key \
    env.rollout.n=1 \
    env.sokoban.mode=$env_mode \
    env.sokoban.dim_room="$dim_room" \
    env.sokoban.num_boxes=$num_boxes \
    env.sokoban.num_gen_steps=$num_gen_steps \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$wandb_project \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1
