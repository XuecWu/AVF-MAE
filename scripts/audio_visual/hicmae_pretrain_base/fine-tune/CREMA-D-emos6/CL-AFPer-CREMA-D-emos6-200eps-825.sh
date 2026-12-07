server=204
pretrain_dataset='mix-data-109w-CL-AFPer-200eps-825'
# dataset
finetune_dataset='CREMA-D'
num_labels=6
# model
model_dir="hicmae_pretrain_base"
ckpts=(99)
# input
input_size=160
input_size_audio=256
sr=4
# parameter
lr=1e-3
epochs=200

splits=(1 2 3 4 5)
for split in "${splits[@]}";
do
  for ckpt in "${ckpts[@]}";
  do
    # output directory
    OUTPUT_DIR="./saved/model/finetuning-mix-data-109w-CL-AFPer-200eps-825/${finetune_dataset}_${num_labels}/audio_visual/${pretrain_dataset}_${model_dir}/checkpoint-${ckpt}/eval_split0${split}_lr_${lr}_epoch_${epochs}_size${input_size}_a${input_size_audio}_sr${sr}_server${server}"
    if [ ! -d "$OUTPUT_DIR" ]; then
      mkdir -p $OUTPUT_DIR
    fi
    # path to split files [确定标签文件的地址]
    DATA_PATH="./saved/data/${finetune_dataset}/audio_visual/emos-6/split0${split}"
    # path to pre-trained model [存放预训练权重的地址]
    MODEL_PATH="./saved/model/pre-train/mix-data-109w-both-local-atts-LGBlock-overall-fusion-811/audio_visual/${model_dir}/checkpoint-${ckpt}.pth"

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.launch --nproc_per_node=4 \
        --master_port 13301 \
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
done
echo "Done!"