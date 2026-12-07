server=205
model="hicmae_pretrain_base"
# 加载base版本在109w混合数据下, A6000上预训练200eps的权重, 来进行初始化 [2024.8.26 23.29]
MODEL_PATH="./saved/model/pre-train/TEST-9-mix-data-109w-final-model-pretrain-200-eps-825/Pretrain-base-mix-data-109w-final-model-200eps-200.pth"

splits=(1) # 完整情况下应为 (1 2 3 4 5 6)
for split in "${splits[@]}";
do
  # 渐进式语义信息注入--5w samples [已将编码错误的视频删除 2024.8.27 12.42] [将验证集的数据删除 2024.8.29 17.09]
  DATA_PATH="./saved/data/progressive-pretrain-s1-seven-datasets-new/audio_visual/split0${split}/hybrid-pretrain-s${split}.csv"
  # 输出路径
  OUTPUT_DIR="./saved/model/progressive-pretrain-s1-new-data-829/audio_visual/${model}/logs_split0${split}_server${server}"
  if [ ! -d "$OUTPUT_DIR" ]; then
    mkdir -p $OUTPUT_DIR
  fi

  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 \
          --master_port 17328 \
          run_mae_pretraining_av.py \
          --data_path ${DATA_PATH} \
          --finetune ${MODEL_PATH} \
          --mask_type tube \
          --mask_ratio 0.9 \
          --input_size 160 \
          --mask_ratio_audio 0.8125 \
          --input_size_audio 256 \
          --decoder_mask_type run_cell \
          --decoder_mask_ratio 0.5 \
          --decoder_mask_type_audio random \
          --decoder_mask_ratio_audio 0.5 \
          --model pretrain_hicmae_dim512_patch16_160_a256 \
          --encoder_depth 10 \
          --decoder_depth 4 \
          --encoder_depth_audio 10 \
          --decoder_depth_audio 4 \
          --encoder_fusion_depth 2 \
          --batch_size 64 \
          --num_frames 16 \
          --sampling_rate 4 \
          --opt adamw \
          --opt_betas 0.9 0.95 \
          --warmup_epochs 5 \
          --save_ckpt_freq 10 \
          --epochs 100 \
          --log_dir ${OUTPUT_DIR} \
          --output_dir ${OUTPUT_DIR} \
          --lr 3e-4 \
          --num_workers 20 \
          --roll_mag_aug True \
          --return_intermediate_features 3 6 9 \
          --loss_weight 0.0025 \
          --inter_contrastive_temperature 0.07 \
          --attn_type local_global \
          --lg_region_size 2 5 10 \
          --lg_region_size_audio 4 4 \
          --use_frame_diff_as_target
done
echo "Done!"