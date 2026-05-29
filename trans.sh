#export CUDA_VISIBLE_DEVICES=5
nohup python -u translate.py -model experiments/checkpoints2/model_step_300000.pt -gpu 0 -src data2/src-test.txt -output pred.txt -beam_size 10 -n_best 10 -batch_size 512 -replace_unk -max_length 200 -fast > trans.out &



rem 注释的显卡设置，若需指定显卡可去掉rem并改为set CUDA_VISIBLE_DEVICES=0
rem set CUDA_VISIBLE_DEVICES=5
python -u translate.py -model experiments\checkpoints2\model_step_10.pt -gpu 0 -src data2\src-test.txt -output pred.txt -beam_size 10 -n_best 10 -batch_size 512 -replace_unk -max_length 200 -fast > trans.out


rem 注释显卡设置，单显卡默认用0即可
rem set CUDA_VISIBLE_DEVICES=0
python -u translate.py -model experiments\checkpoints2\model_step_10.pt -gpu 0 -src data2\src-test.txt -output pred.txt -beam_size 2 -n_best 1 -batch_size 16 -replace_unk -max_length 50 > trans.out