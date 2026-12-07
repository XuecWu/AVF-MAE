server=205
pretrain_dataset='progressive-training-828-test-new'
# dataset
finetune_dataset='MAFW'
num_labels=11
# model
model_dir="hicmae_pretrain_base"
ckpts=(99)
# input
input_size=160
input_size_audio=256
sr=4
# parameters
lr=5e-4
epochs=50
warmup_lr=1e-6
min_lr=1e-6
warmup_epochs=3

splits=(1 2 3 4 5)
for split in "${splits[@]}";
do
  for ckpt in "${ckpts[@]}";
  do
    # output directory
    OUTPUT_DIR="./saved/model/finetuning-progressive-training-828-test-new/${finetune_dataset}/audio_visual/${pretrain_dataset}_${model_dir}/checkpoint-${ckpt}/eval_split0${split}_lr_${lr}_epoch_${epochs}_size${input_size}_a${input_size_audio}_sr${sr}_server${server}"
    if [ ! -d "$OUTPUT_DIR" ]; then
      mkdir -p $OUTPUT_DIR
    fi
    # path to split files [确定标签文件的地址]
    DATA_PATH="./saved/data/${finetune_dataset}/audio_visual/single/split0${split}"
    # path to pre-trained model [存放预训练权重的地址]
    MODEL_PATH="./saved/model/training-s2-progressive-pretrain-s1-827/HYBRID-FT-DATASETS-13/audio_visual/progressive-pretrain-s1-827_hicmae_pretrain_base/checkpoint-99/eval_split01_lr_1e-3_epoch_100_size160_a256_sr4_server204/checkpoint-best.pth"

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=6 \
        --master_port 13298 \
        run_class_finetuning_av.py \
        --model avit_dim512_patch16_160_a256 \
        --data_set ${finetune_dataset^^} \
        --nb_classes ${num_labels} \
        --data_path ${DATA_PATH} \
        --finetune ${MODEL_PATH} \
        --log_dir ${OUTPUT_DIR} \
        --output_dir ${OUTPUT_DIR} \
        --batch_size 20 \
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
        --num_workers 24
  done
done
echo "Done!"