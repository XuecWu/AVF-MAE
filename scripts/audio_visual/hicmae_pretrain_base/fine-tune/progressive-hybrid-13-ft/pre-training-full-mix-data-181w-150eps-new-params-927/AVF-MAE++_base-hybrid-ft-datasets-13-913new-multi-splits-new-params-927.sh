server=205
pretrain_dataset='181w-full-data-base-model-progressive-data-new-hybrid-multi-splits-913-updated-new-params-test-927'
# dataset
finetune_dataset='HYBRID-FT-DATASETS-13-913-UPDATED'
num_labels=13
# model
model_dir="AVF-MAE++_pretrain_base"
ckpts=(149) # 长度为1
# input
input_size=160
input_size_audio=256
sr=4
# parameter
lr=1e-3
epochs=100

splits=(1)  # 长度为1

for i in "${!splits[@]}";
do
  split=${splits[$i]}
  ckpt=${ckpts[$i]}

  # output directory
  OUTPUT_DIR="./saved/model/927-training-${pretrain_dataset}/${finetune_dataset}/audio_visual/${model_dir}/checkpoint-${ckpt}/eval_split0${split}_lr_${lr}_epoch_${epochs}_server${server}"
  if [ ! -d "$OUTPUT_DIR" ]; then
    mkdir -p $OUTPUT_DIR
  fi

  # path to split files
  DATA_PATH="./saved/data/${finetune_dataset}/audio_visual/single/split0${split}"

  # path to pre-trained model [181w预训练数据-100eps-A6000权重] [2024.9.27 11.05 new added]
  MODEL_PATH="./saved/model/pre-train/TEST-N-14-full-mix-data-final-model-base-pretrain-150eps-new-params-927/pretraining-base-mix-data-overall-181w-final-model-renew-parms-919/audio_visual/AVF-MAE++_pretrain_base/checkpoint-${ckpt}.pth"

  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 \
      --master_port 13297 \
      run_class_finetuning_av.py \
      --model avit_dim512_patch16_160_a256 \
      --data_set ${finetune_dataset^^} \
      --nb_classes ${num_labels} \
      --data_path ${DATA_PATH} \
      --finetune ${MODEL_PATH} \
      --log_dir ${OUTPUT_DIR} \
      --output_dir ${OUTPUT_DIR} \
      --batch_size 32 \
      --num_sample 1 \
      --input_size ${input_size} \
      --input_size_audio ${input_size_audio} \
      --short_side_size ${input_size} \
      --depth 10 \
      --depth_audio 10 \
      --fusion_depth 2 \
      --save_ckpt_freq 1000 \
      --num_frames 16 \
      --sampling_rate ${sr} \
      --opt adamw \
      --lr ${lr} \
      --opt_betas 0.9 0.999 \
      --weight_decay 0.05 \
      --epochs ${epochs} \
      --dist_eval \
      --test_num_segment 2 \
      --test_num_crop 2 \
      --attn_type local_global \
      --lg_region_size 2 5 10 \
      --lg_region_size_audio 4 4 \
      --lg_classify_token_type region \
      --num_workers 48
done
echo "The progressive training of new hybrid-ft-datasets using base model (181w pretraining data) and new params of 927 is Done!"