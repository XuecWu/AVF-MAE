server=205
pretrain_dataset='AVF-MAE++_huge-progressive-CREMA-D-6-all-splits-1001'
# dataset
finetune_dataset='CREMA-D'
num_labels=6
# model
model_dir="AVF-MAE++_pretrain_huge"
ckpts=("best" "best" "best" "best" "best") # 长度为5, 输出的内容不会加双引号
# input
input_size=160
input_size_audio=256
sr=4
# parameters
lr=2e-4 # 从渐进式预训练的3e-4下降为2e-4, 先调下参看看效果 [2024.9.23 19.38分记录]
epochs=100
warmup_lr=1e-6
min_lr=1e-6
warmup_epochs=5

splits=(1 2 3 4 5) # 长度为5, 即为使用5组预训练权重即可

for i in "${!splits[@]}";
do
  split=${splits[$i]}
  ckpt=${ckpts[$i]}

  # output directory
  OUTPUT_DIR="./saved/model/1001-finetuning-${pretrain_dataset}/${finetune_dataset}_${num_labels}/audio_visual/${model_dir}/checkpoint-${ckpt}/eval_split0${split}_lr_${lr}_epoch_${epochs}_server${server}"
  if [ ! -d "$OUTPUT_DIR" ]; then
    mkdir -p $OUTPUT_DIR
  fi

  # path to split files [确定标签文件的地址] [6 classes]
  DATA_PATH="./saved/data/${finetune_dataset}/audio_visual/emos-6/split0${split}"

  # path to pre-trained model [存放渐进式训练第一阶段最佳权重的地址, 共计五个split]
  MODEL_PATH="./saved/model/new-109w-data-huge-model-progressive-data-new-hybrid-multi-splits-913-updated-new-params-920/HYBRID-FT-DATASETS-13-913-UPDATED/audio_visual/AVF-MAE++_pretrain_huge/checkpoint-99/eval_split0${split}_lr_3e-4_epoch_100_server${server}/checkpoint-${ckpt}.pth"

  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -m torch.distributed.launch --nproc_per_node=6 \
      --master_port 13298 \
      run_class_finetuning_av.py \
      --model avit_dim768_patch16_160_a256 \
      --data_set ${finetune_dataset^^} \
      --nb_classes ${num_labels} \
      --data_path ${DATA_PATH} \
      --finetune ${MODEL_PATH} \
      --log_dir ${OUTPUT_DIR} \
      --output_dir ${OUTPUT_DIR} \
      --batch_size 12 \
      --num_sample 1 \
      --input_size ${input_size} \
      --input_size_audio ${input_size_audio} \
      --short_side_size ${input_size} \
      --depth 15 \
      --depth_audio 15 \
      --fusion_depth 2 \
      --save_ckpt_freq 1000 \
      --num_frames 16 \
      --sampling_rate ${sr} \
      --opt adamw \
      --lr ${lr} \
      --warmup_lr ${warmup_lr} \
      --min_lr ${min_lr} \
      --warmup_epochs ${warmup_epochs} \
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
echo "The targeted fine-tuning of huge model on CREMA-D-6 dataset is Done!"
