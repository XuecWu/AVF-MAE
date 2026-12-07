server=205
pretrain_dataset='109w-data-large-model-progressive-data-new-hybrid-multi-splits-913-updated-test-914'
# dataset
finetune_dataset='HYBRID-FT-DATASETS-13-913-UPDATED'
num_labels=13
# model
model_dir="AVF-MAE++_pretrain_large"
ckpts=(99 99 99 99 99 99) # 长度为6
# input
input_size=160
input_size_audio=256
sr=4
# parameter
lr=1e-3
epochs=100

splits=(1 2 3 4 5 6)  # 长度为6

for i in "${!splits[@]}";
do
  split=${splits[$i]}
  ckpt=${ckpts[$i]}

  # output directory
  OUTPUT_DIR="./saved/model/training-${pretrain_dataset}/${finetune_dataset}/audio_visual/${model_dir}/checkpoint-${ckpt}/eval_split0${split}_lr_${lr}_epoch_${epochs}_server${server}"
  if [ ! -d "$OUTPUT_DIR" ]; then
    mkdir -p $OUTPUT_DIR
  fi

  # path to split files
  DATA_PATH="./saved/data/${finetune_dataset}/audio_visual/single/split0${split}"

  # path to pre-trained model [基于原始的预训练权重来进行学习, 相当于把s1(微调数据集的预训练)给取消掉, 此处演变为1对多的关系]
  MODEL_PATH="./saved/model/pre-train/TEST-N-10-mix-data-109w-final-model-large-pretrain-100eps-829/pretraining-mix-data-109w-four-parts_final-model-825/audio_visual/hicmae_pretrain_large/checkpoint-${ckpt}.pth"

  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 \
      --master_port 13297 \
      run_class_finetuning_av.py \
      --model avit_dim640_patch16_160_a256 \
      --data_set ${finetune_dataset^^} \
      --nb_classes ${num_labels} \
      --data_path ${DATA_PATH} \
      --finetune ${MODEL_PATH} \
      --log_dir ${OUTPUT_DIR} \
      --output_dir ${OUTPUT_DIR} \
      --batch_size 24 \
      --num_sample 1 \
      --input_size ${input_size} \
      --input_size_audio ${input_size_audio} \
      --short_side_size ${input_size} \
      --depth 12 \
      --depth_audio 12 \
      --fusion_depth 2 \
      --save_ckpt_freq 10 \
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
      --num_workers 32
done
echo "The progressive training of hybrid-ft-datasets for large model using new split files is Done!"