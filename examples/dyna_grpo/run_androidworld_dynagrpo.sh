set -x
ENGINE=${1:-vllm}
# export VLLM_ATTENTION_BACKEND=XFORMERS # this is needed because vllm-v1 gives wierd output sometimes

N_GPUS=8
N_NODES=2
TENSOR_PARALLEL_SIZE=4


### model
model_path=checkpoints/androidworld_sft/Qwen2.5-VL-32B-Instruct-fastdfswvaluev1.4-final-mixed-id_all_train_tasks_256-w-depth-dfs-d3-1.0_1.0p-3epoch-4e-6lr-6500seq/checkpoint-372
model_id=qwen32b-fastdfswvaluev1.4-final-mixed-w-depth-dfs-d3
disable_mm_preprocessor_cache=True  # use True for VL models
disable_cascade_attn=True # use True for A100
save_intermediate_outputs=False


### env
env_id=androidworld
env_name=androidworld
env_max_steps=15
env_visual_template_key="qwen2.5_vl_wobs_wguide"
env_action_parser="qwen2.5_vl"
max_history_length=2
export WANDB_RUN_GROUP=androidworld_rl_debug


max_prompt_length=12288
response_length=1024


### data and batching
train_data_size=8
val_data_size=64
train_batch_size=8
val_batch_size=64
group_size=8  # default 8
mode="mean_norm" # "mean_norm" or "mean_std_norm"

randomize_reset_seed=True
train_dset_fpath=data/verl-agent/visual/train_androidworld_${train_data_size}.parquet
val_dset_fpath=data/verl-agent/visual/test_androidworld_${val_data_size}.parquet

test_task_path=agent_system/environments/env_package/androidworld/androidworld/data/id_all_test_3_tasks.jsonl
train_task_path=agent_system/environments/env_package/androidworld/androidworld/data/id_all_train_tasks.jsonl
env_urls='["http://127.0.0.1:55200", "http://127.0.0.1:55201", "http://127.0.0.1:55202", "http://127.0.0.1:55203", "http://127.0.0.1:55204", "http://127.0.0.1:55205", "http://127.0.0.1:55206", "http://127.0.0.1:55207", "http://127.0.0.1:55810", "http://127.0.0.1:55811", "http://127.0.0.1:55812", "http://127.0.0.1:55813", "http://127.0.0.1:55814", "http://127.0.0.1:55815", "http://127.0.0.1:55816", "http://127.0.0.1:55817", "http://127.0.0.1:55818", "http://127.0.0.1:55819", "http://127.0.0.1:55820", "http://127.0.0.1:55821", "http://127.0.0.1:55822", "http://127.0.0.1:55823", "http://127.0.0.1:55824", "http://127.0.0.1:55825", "http://127.0.0.1:55826", "http://127.0.0.1:55827", "http://127.0.0.1:55828", "http://127.0.0.1:55829", "http://127.0.0.1:55830", "http://127.0.0.1:55831", "http://127.0.0.1:55832", "http://127.0.0.1:55833", "http://127.0.0.1:55610", "http://127.0.0.1:55611", "http://127.0.0.1:55612", "http://127.0.0.1:55613", "http://127.0.0.1:55614", "http://127.0.0.1:55615", "http://127.0.0.1:55616", "http://127.0.0.1:55617", "http://127.0.0.1:55618", "http://127.0.0.1:55619", "http://127.0.0.1:55620", "http://127.0.0.1:55621", "http://127.0.0.1:55622", "http://127.0.0.1:55623", "http://127.0.0.1:55624", "http://127.0.0.1:55625", "http://127.0.0.1:55626", "http://127.0.0.1:55627", "http://127.0.0.1:55628", "http://127.0.0.1:55629", "http://127.0.0.1:55630", "http://127.0.0.1:55631", "http://127.0.0.1:55632", "http://127.0.0.1:55633", "http://127.0.0.1:55634", "http://127.0.0.1:55635", "http://127.0.0.1:55636", "http://127.0.0.1:55637", "http://127.0.0.1:55638", "http://127.0.0.1:55639", "http://127.0.0.1:55640", "http://127.0.0.1:55641"]'
manager_vm_urls='["http://127.0.0.1:55008", "http://127.0.0.1:55808", "http://127.0.0.1:55608"]'
n_close_before_full_reset=1  # MAKRE SURE this is a multiple of (data size / batch size)


#### training hparam
ppo_mini_batch_size=32
ppo_micro_batch_size_per_gpu=2 # will accumulate gradient until ppo_mini_batch_size is reached
log_prob_micro_batch_size_per_gpu=2
lr=1e-6
entropy_coef=0.001
train_wm=False
wm_loop_enable=True
wm_loop_algo=self_improve_group
wm_loop_adv_estimator=grpo_w_selfimp
# wm_loop_freq=5
# policy_loop_freq=10 # about 1:2 ratio
wm_loop_freq=2
policy_loop_freq=8 # about 1:2 ratio
train_self_improve=True
self_improve_type1_sft=True
self_improve_type2_sft=True
self_improve_prompt_name=sokoban_self_improve_v2
self_improve_n=4
self_improve_max_depth=1
self_improve_summarize_before_self_improve=False
self_improve_max_summary_prompt_length=$max_prompt_length
self_improve_max_improve_prompt_length=$max_prompt_length
self_improve_utils_top_k=-1
self_improve_utils_top_p=0.95
self_improve_utils_temperature=0.7
self_improve_improve_top_k=-1
self_improve_improve_top_p=1.0
self_improve_improve_temperature=1.0
train_epochs=120


### logging and saving
save_freq=20
test_freq=20
log_val_generations=0
val_before_train=True


### run
algo=grpo
exp_name=${env_id}s${env_max_steps}_${algo}_selfimprvv2gp_${wm_loop_adv_estimator}t${train_self_improve}d${self_improve_max_depth}n${self_improve_n}wf${wm_loop_freq}pf${policy_loop_freq}t1sft${self_improve_type1_sft}t2sft${self_improve_type2_sft}_prompt${env_visual_template_key}_${model_id}_lr${lr}_ent${entropy_coef}_bsz${train_data_size}
default_local_dir=/home/checkpoints/$WANDB_RUN_GROUP/$exp_name
mv_dir=checkpoints/$WANDB_RUN_GROUP/
mkdir -p logs/$WANDB_RUN_GROUP
rm -f logs/$WANDB_RUN_GROUP/$exp_name.log

## exit if the output directory already exists
if [ -d $default_local_dir ]; then
    echo "Output directory $default_local_dir already exists. Exiting."
    exit 1
fi

ray job submit --address="http://127.0.0.1:8265" \
    --no-wait \
    -- \
    python -m verl.trainer.main_ppo \
    output_dir=$default_local_dir \
    save_intermediate_outputs=$save_intermediate_outputs \
    algorithm.adv_estimator=$algo \
    data.train_files=$train_dset_fpath \
    data.val_files=$val_dset_fpath \
    data.train_batch_size=$train_batch_size \
    data.val_batch_size=$val_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.entropy_coeff=$entropy_coef \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_PARALLEL_SIZE \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=$disable_mm_preprocessor_cache \
    actor_rollout_ref.rollout.engine_kwargs.vllm.disable_cascade_attn=$disable_cascade_attn \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=$mode \
    algorithm.world_model.enable=$train_wm \
    algorithm.wm_loop.enable=$wm_loop_enable \
    algorithm.wm_loop.algo=$wm_loop_algo \
    algorithm.wm_loop.adv_estimator=$wm_loop_adv_estimator \
    algorithm.wm_loop.wm_loop_freq=$wm_loop_freq \
    algorithm.wm_loop.policy_loop_freq=$policy_loop_freq \
    algorithm.wm_loop.train_self_improve=$train_self_improve \
    algorithm.wm_loop.self_improve_type1_sft=$self_improve_type1_sft \
    algorithm.wm_loop.self_improve_type2_sft=$self_improve_type2_sft \
    agent.self_improve.prompt_name=$self_improve_prompt_name \
    agent.self_improve.self_improve_n=$self_improve_n \
    agent.self_improve.max_depth=$self_improve_max_depth \
    agent.self_improve.summarize_before_self_improve=$self_improve_summarize_before_self_improve \
    agent.self_improve.max_summary_prompt_length=$self_improve_max_summary_prompt_length \
    agent.self_improve.max_improve_prompt_length=$self_improve_max_improve_prompt_length \
    agent.self_improve.utils_top_k=$self_improve_utils_top_k \
    agent.self_improve.utils_top_p=$self_improve_utils_top_p \
    agent.self_improve.utils_temperature=$self_improve_utils_temperature \
    agent.self_improve.improve_top_k=$self_improve_improve_top_k \
    agent.self_improve.improve_top_p=$self_improve_improve_top_p \
    agent.self_improve.improve_temperature=$self_improve_improve_temperature \
    env.env_name=androidworld \
    env.seed=0 \
    env.max_steps=$env_max_steps \
    env.max_history_length=$max_history_length \
    env.visual_template_key=$env_visual_template_key \
    env.randomize_reset_seed=$randomize_reset_seed \
    env.rollout.n=$group_size \
    env.androidworld.observation_type=screenshot \
    env.androidworld.action_parser=$env_action_parser \
    env.androidworld.train_tasks_path=$train_task_path \
    env.androidworld.test_tasks_path=$test_task_path \
    env.androidworld.env_urls="$env_urls" \
    env.androidworld.manager_vm_urls="$manager_vm_urls" \
    env.androidworld.n_close_before_full_reset=$n_close_before_full_reset \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='dyna_rl' \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=$N_NODES \
    trainer.save_freq=$save_freq \
    trainer.test_freq=$test_freq \
    trainer.total_epochs=$train_epochs \
    trainer.val_before_train=$val_before_train \
    trainer.default_local_dir=$default_local_dir \
    trainer.log_val_generations=$log_val_generations

# python scripts/model_merger_bulk.py merge \
# --backend fsdp \
# --local_dir $default_local_dir

# cp $0 $default_local_dir/train.sh

# mv $default_local_dir $mv_dir