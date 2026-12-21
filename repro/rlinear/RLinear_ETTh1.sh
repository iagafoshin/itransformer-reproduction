# RLinear в формате скриптов TSLib. Скрипта авторов для TSLib нет, файл составлен нами.
# Гиперпараметры из script.md репозитория RLinear (github.com/plumprc/RTSF, коммит 0fec001):
#   --batch_size 128 --learning_rate 0.005 --model Linear --rev
# и из значений по умолчанию его run.py: dropout 0.1, train_epochs 15, patience 10, lradj type1.
model_name=RLinear

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --batch_size 128 \
  --learning_rate 0.005 \
  --dropout 0.1 \
  --train_epochs 15 \
  --patience 10 \
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_192 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --batch_size 128 \
  --learning_rate 0.005 \
  --dropout 0.1 \
  --train_epochs 15 \
  --patience 10 \
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_336 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --batch_size 128 \
  --learning_rate 0.005 \
  --dropout 0.1 \
  --train_epochs 15 \
  --patience 10 \
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_720 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --batch_size 128 \
  --learning_rate 0.005 \
  --dropout 0.1 \
  --train_epochs 15 \
  --patience 10 \
  --itr 1
